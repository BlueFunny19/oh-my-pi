import type { Api, FetchImpl, Model } from "@oh-my-pi/pi-ai";
import {
	MAX_REGISTRATION_ERROR_BYTES,
	MissingApiKeyError,
	OAuthError,
	OAuthRefreshUnavailableError,
	registrationAccessError,
	RegistrationError,
} from "@oh-my-pi/pi-ai/error";
import { authPolicyFor, authProviders } from "@oh-my-pi/pi-catalog/compat/auth";
import { parseChatGPTModels } from "@oh-my-pi/pi-catalog/discovery/chatgpt";
import { readModelCache, writeModelCacheAsync } from "@oh-my-pi/pi-catalog/model-cache";
import {
	DEFAULT_CACHE_TTL_MS,
	fingerprintStaticModels,
	type ModelRefreshStrategy,
} from "@oh-my-pi/pi-catalog/model-manager";
import { getBundledModels } from "@oh-my-pi/pi-catalog/models";
import { readBoundedJson } from "@oh-my-pi/pi-utils/bounded-json";
import type { AuthStorage } from "../session/auth-storage";
import {
	type ProviderDiscoveryState,
	RUNTIME_DYNAMIC_MODEL_FETCH_TIMEOUT_MS,
	withModelDiscoveryTimeout,
} from "./model-provider-discovery";

const providers = authProviders().filter(
	policy => policy.registrationModels && policy.responsesBearerBaseUrl && policy.registrationHook,
);
const MAX_CATALOG_BYTES = 8 * 1024 * 1024;

interface RegistrationCatalog {
	key: string;
	models?: Model<Api>[];
	state: ProviderDiscoveryState;
}

export type RegistrationCatalogSnapshot = readonly RegistrationCatalog[];

interface SelectedRegistration {
	provider: string;
	key: string;
	sessionId?: string;
	credentialId: number;
	pinned: boolean;
}

/**
 * Unlike providers that pool accounts, each session reads a single registration's
 * ordered roster. Keep it out of the provider-wide catalog, including on disk.
 */
export class RegistrationModelCatalogs {
	#catalogs = new Map<string, RegistrationCatalog>();
	#pending = new Map<string, Promise<boolean>>();
	#lastAttempt = new Map<string, number>();
	#projections = new WeakMap<Model<Api>[], { roster: Model<Api>[]; result: Model<Api>[] }>();

	constructor(
		private readonly auth: AuthStorage,
		private readonly fetch: FetchImpl,
		private readonly cacheDbPath: string | undefined,
		private readonly enabled: (provider: string) => boolean,
	) {}

	snapshot(): RegistrationCatalogSnapshot {
		return Array.from(this.#catalogs.values());
	}

	restore(snapshot: RegistrationCatalogSnapshot): void {
		this.#catalogs = new Map(snapshot.map(catalog => [catalog.key, catalog]));
	}

	#key(provider: string, sessionId?: string, prospective?: ReadonlyMap<string, string>): string | undefined {
		if (!this.enabled(provider) || !this.auth.credentials.has(provider)) return undefined;
		try {
			const hash = prospective?.get(provider) ?? this.auth.oauth.identity(provider, sessionId)?.registrationHash;
			return hash ? `${provider}:registration:${hash}` : undefined;
		} catch {
			// An unreadable session binding is never a reason to try the default account.
			return undefined;
		}
	}

	#selected(provider: string, sessionId?: string): SelectedRegistration | undefined {
		const key = this.#key(provider, sessionId);
		if (!key) return undefined;
		try {
			if (!this.auth.keys.source(provider, { sessionId })) return undefined;
			const active = this.auth.oauth.accounts(provider, sessionId).find(account => account.active);
			if (!active) return undefined;
			return { provider, sessionId, key, credentialId: active.credentialId, pinned: active.pinned === true };
		} catch {
			return undefined;
		}
	}

	discoverable(sessionId?: string): string[] {
		return providers.filter(({ id }) => this.#selected(id, sessionId)).map(({ id }) => id);
	}

	#read(provider: string, key: string): RegistrationCatalog | undefined {
		const existing = this.#catalogs.get(key);
		if (existing) return existing;
		const cached = readModelCache(key, DEFAULT_CACHE_TTL_MS, Date.now, this.cacheDbPath);
		if (!cached?.payloadAuthoritative || cached.models.some(model => model.provider !== provider)) return undefined;
		const catalog: RegistrationCatalog = {
			key,
			models: cached.models,
			state: {
				provider,
				status: "cached",
				optional: true,
				stale: !cached.fresh,
				models: cached.models.map(model => model.id),
				fetchedAt: cached.updatedAt,
			},
		};
		this.#catalogs.set(key, catalog);
		return catalog;
	}

	state(provider: string, sessionId?: string): ProviderDiscoveryState | undefined {
		if (!authPolicyFor(provider)?.registrationModels) return undefined;
		const key = this.#key(provider, sessionId);
		return key ? this.#read(provider, key)?.state : undefined;
	}

	project(models: Model<Api>[], sessionId?: string, prospective?: ReadonlyMap<string, string>): Model<Api>[] {
		for (const { id } of providers) {
			const key = this.#key(id, sessionId, prospective);
			if (!key) continue;
			const roster = this.#read(id, key)?.models;
			if (!roster) continue;
			const previous = this.#projections.get(models);
			if (previous?.roster === roster) {
				models = previous.result;
				continue;
			}
			const index = models.findIndex(model => model.provider === id);
			if (index < 0) continue;
			const result = [
				...models.slice(0, index),
				...roster,
				...models.slice(index + 1).filter(model => model.provider !== id),
			];
			this.#projections.set(models, { roster, result });
			models = result;
		}
		return models;
	}

	async refresh(
		strategy: ModelRefreshStrategy,
		filter?: ReadonlySet<string>,
		sessionId?: string,
		view?: { revalidateMs: number; retryMs: number },
	): Promise<boolean> {
		let changed = false;
		for (const { id } of providers) {
			if (filter && !filter.has(id)) continue;
			const selection = this.#selected(id, sessionId);
			if (!selection) continue;
			const { key } = selection;
			const previous = this.#read(id, key);
			if (strategy === "offline") continue;
			const pending = this.#pending.get(key);
			if (pending) {
				changed = (await pending) || changed;
				continue;
			}
			const now = Date.now();
			if (view && previous && now - (this.#lastAttempt.get(key) ?? 0) < view.retryMs) continue;
			if (
				strategy !== "online" &&
				previous?.models &&
				previous.state.status !== "unavailable" &&
				now - (previous.state.fetchedAt ?? 0) < (view?.revalidateMs ?? DEFAULT_CACHE_TTL_MS)
			)
				continue;
			this.#lastAttempt.set(key, now);
			const request = this.#discover(selection, previous).finally(() => this.#pending.delete(key));
			this.#pending.set(key, request);
			changed = (await request) || changed;
		}
		return changed;
	}

	#current(selected: SelectedRegistration): boolean {
		const active = this.#selected(selected.provider, selected.sessionId);
		return active?.key === selected.key && active.credentialId === selected.credentialId;
	}

	async #fetchModels(selected: SelectedRegistration, signal: AbortSignal): Promise<Model<Api>[] | undefined> {
		const { provider, credentialId, pinned, sessionId } = selected;
		const policy = authPolicyFor(provider);
		if (!policy?.registrationModels || !policy.responsesBearerBaseUrl) return undefined;
		const endpoint = `${policy.responsesBearerBaseUrl}/models`;
		let rejectedAccessToken: string | undefined;
		for (let attempt = 0; attempt < 2; attempt++) {
			if (signal.aborted || !this.#current(selected)) return undefined;
			// Resolving with a session id binds a new registration on first use.
			// Merely opening a picker must not establish that binding.
			const access = await this.auth.oauth.access(provider, pinned ? sessionId : undefined, {
				signal,
				recordAffinity: false,
				...(rejectedAccessToken && { forceRefresh: true, refreshReason: "auth-recovery", rejectedAccessToken }),
			});
			if (!access?.accessToken || access.credentialId !== credentialId || signal.aborted || !this.#current(selected))
				return undefined;
			// Use only the compiled destination. Never forward custom provider
			// headers or a gateway URL, and never follow an authenticated redirect.
			const response = await this.fetch(endpoint, {
				method: "GET",
				redirect: "error",
				signal,
				headers: { Authorization: `Bearer ${access.accessToken}`, Accept: "application/json" },
			});
			if (!response.redirected && response.status >= 400) {
				const body = await readBoundedJson(response, MAX_REGISTRATION_ERROR_BYTES).catch(() => undefined);
				const failure = new RegistrationError(provider, body, {
					status: response.status,
					headers: response.headers,
					accessToken: access.accessToken,
					discovery: true,
				});
				if (response.status !== 401 || attempt !== 0 || failure.code) throw failure;
				rejectedAccessToken = access.accessToken;
				continue;
			}
			if (response.status !== 200 || response.redirected) {
				await response.body?.cancel();
				return undefined;
			}
			return parseChatGPTModels(provider, await readBoundedJson(response, MAX_CATALOG_BYTES));
		}
		return undefined;
	}

	async #discover(selected: SelectedRegistration, previous?: RegistrationCatalog): Promise<boolean> {
		const { provider, key } = selected;
		// Error bodies can describe an account or repeat a bearer. Publish only
		// a local diagnostic and retain this registration's last good list.
		let diagnostic: string | undefined;
		const models = await withModelDiscoveryTimeout(RUNTIME_DYNAMIC_MODEL_FETCH_TIMEOUT_MS, signal =>
			this.#fetchModels(selected, signal),
		).catch((error: unknown) => {
			if (error instanceof RegistrationError) diagnostic = error.message;
			else if (
				error instanceof MissingApiKeyError ||
				error instanceof OAuthError ||
				error instanceof OAuthRefreshUnavailableError
			)
				diagnostic = registrationAccessError(provider, error).message;
			return undefined;
		});
		if (!this.#current(selected)) return false;
		if (!models) {
			this.#catalogs.set(key, {
				key,
				models: previous?.models,
				state: {
					provider,
					status: "unavailable",
					stale: true,
					optional: true,
					models: previous?.state.models ?? [],
					fetchedAt: previous?.state.fetchedAt,
					error: diagnostic ?? "Could not refresh the selected account's model list.",
				},
			});
			return true;
		}
		const fetchedAt = Date.now();
		this.#catalogs.set(key, {
			key,
			models,
			state: {
				provider,
				status: models.length ? "ok" : "empty",
				optional: true,
				stale: false,
				fetchedAt,
				models: models.map(model => model.id),
			},
		});
		await writeModelCacheAsync(
			key,
			fetchedAt,
			models,
			true,
			fingerprintStaticModels(getBundledModels(provider)),
			this.cacheDbPath,
		);
		return true;
	}
}
