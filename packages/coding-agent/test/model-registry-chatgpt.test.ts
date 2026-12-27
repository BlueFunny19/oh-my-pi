import { afterEach, beforeEach, expect, spyOn, test } from "bun:test";
import type { FetchImpl } from "@oh-my-pi/pi-ai";
import { OAuthRefreshUnavailableError } from "@oh-my-pi/pi-ai/error";
import {
	clearChatGPTRegistration,
	saveChatGPTRegistration,
	selectChatGPTRegistration,
} from "@oh-my-pi/pi-ai/oauth/openai-chatgpt-state";
import { Effort } from "@oh-my-pi/pi-catalog/effort";
import { closeModelCache } from "@oh-my-pi/pi-catalog/model-cache";
import { ModelRegistry } from "@oh-my-pi/pi-coding-agent/config/model-registry";
import {
	resolveCliModel,
	resolveSessionModelSelector,
	sessionModelDiscoveryProviders,
} from "@oh-my-pi/pi-coding-agent/config/model-resolver";
import { Settings } from "@oh-my-pi/pi-coding-agent/config/settings";
import {
	buildBrowserItems,
	scopedRolePool,
	sortModelItems,
} from "@oh-my-pi/pi-coding-agent/modes/view-model/overlays/model-browser";
import { AuthStorage } from "@oh-my-pi/pi-coding-agent/session/auth-storage";
import {
	clampAutoThinkingEffort,
	newSessionThinkingLevel,
	resolveConfiguredThinkingLevel,
} from "@oh-my-pi/pi-coding-agent/thinking/levels";
import { getAgentDir, setAgentDir, TempDir } from "@oh-my-pi/pi-utils";

const provider = "openai-chatgpt";
const providers = new Set([provider]);
const grant = (id: string) => ({
	type: "oauth" as const,
	access: "access-" + id,
	refresh: "refresh-" + id,
	clientId: "client-" + id,
	subject: "subject-" + id,
	issuer: "https://auth.openai.com",
	scope: "chatgpt.tokens.use.direct",
	expires: Date.now() + 3_600_000,
});
const first = grant("first");
const second = grant("second");

let dir: TempDir;
let originalDir: string;
let auth: AuthStorage;
const refreshed: string[] = [];
const registries: ModelRegistry[] = [];

beforeEach(async () => {
	originalDir = getAgentDir();
	dir = TempDir.createSync("omp-subscription-models-");
	setAgentDir(dir.path());
	auth = await AuthStorage.create(":memory:", {
		copilotBillingProbe: false,
		refreshOAuthCredentialMints: true,
		refreshOAuthCredential: async (_provider, _credentialId, current) => {
			refreshed.push(current.access);
			return { ...current, access: current.access + "-rotated", refresh: current.refresh + "-rotated" };
		},
	});
	await auth.credentials.set(provider, [first, second]);
	await saveChatGPTRegistration(first);
	await saveChatGPTRegistration(second);
	await selectChatGPTRegistration(first);
});

afterEach(async () => {
	for (const registry of registries.splice(0)) registry.dispose();
	auth.close();
	closeModelCache();
	refreshed.length = 0;
	setAgentDir(originalDir);
	await dir.remove();
});

function registry(fetch: FetchImpl): ModelRegistry {
	const result = new ModelRegistry(auth, dir.join("models.yml"), { fetch, settings: Settings.isolated() });
	registries.push(result);
	return result;
}

const listed = (slug: string) => ({ slug, visibility: "list" });
const ids = (models: ModelRegistry, sessionId?: string) =>
	models.getAvailableForProviders(providers, "chat", sessionId).map(model => model.id);

test("the picker uses only listed ChatGPT slugs in server order and does not bind a browsing session", async () => {
	const requests: Request[] = [];
	const models = registry(async (input, init) => {
		requests.push(new Request(input instanceof Request ? input.url : String(input), init));
		return Response.json({
			models: [
				{ slug: "hidden", visibility: "hide" },
				{
					...listed("z-first"),
					display_name: "Visible model",
					priority: 999,
					context_window: 128000,
					max_context_window: 512000,
					input_modalities: ["text", "image"],
					supported_reasoning_levels: [{ effort: "low" }, { effort: "high" }],
					default_reasoning_level: "high",
					service_tiers: [{ id: "priority" }],
					base_url: "https://example.invalid/v1",
					prefer_websockets: true,
					use_responses_lite: true,
				},
				{ slug: "missing-visibility" },
				{ ...listed("a-second"), priority: 1 },
				{ ...listed("z-first"), display_name: "Duplicate" },
			],
		});
	});

	await models.refreshProvider(provider, "online", { sessionId: "view" });
	const browser = buildBrowserItems(models.getAvailableForProviders(providers, "chat", "view"));
	sortModelItems(browser);
	expect(browser.map(item => item.id)).toEqual(["z-first", "a-second"]);
	const model = models.find(provider, "z-first", "view");
	expect(model).toMatchObject({
		name: "Visible model",
		api: "openai-responses",
		baseUrl: "https://api.openai.com/v1",
		contextWindow: 128000,
		maxContextWindow: 512000,
		input: ["text", "image"],
		thinking: { mode: "effort", efforts: ["low", "high"], defaultLevel: "high" },
		serviceTiers: ["priority"],
	});
	expect(models.find(provider, "gpt-6.2-sol")).toBeUndefined();
	expect(auth.sessions.registrationHash(provider, "view")).toBeUndefined();
	expect(
		requests.map(request => [request.method, request.url, request.redirect, request.headers.get("authorization")]),
	).toEqual([["GET", "https://api.openai.com/v1/models", "error", "Bearer access-first"]]);
});

test("only listed SIWC Astra gains opt-in Persistent without changing advertised depths or the offline default", async () => {
	const id = "gpt-6.3-astra";
	const online = registry(async () =>
		Response.json({
			models: [
				{
					...listed(id),
					supported_reasoning_levels: [{ effort: "low" }, { effort: "high" }],
					default_reasoning_level: "high",
				},
				{ ...listed("gpt-6.2-sol"), supported_reasoning_levels: ["low", "persistent"] },
				{ slug: "gpt-6.3-astra-wm", visibility: "hide" },
			],
		}),
	);
	await online.refreshProvider(provider, "online");
	const offline = registry(async () => {
		throw new Error("offline");
	});
	await offline.refreshProvider(provider, "offline");
	expect(ids(offline)).toEqual([id, "gpt-6.2-sol"]);
	const astra = resolveCliModel({ cliModel: provider + "/" + id, modelRegistry: offline }).model!;
	expect(astra.thinking?.efforts).toEqual([Effort.Low, Effort.High, Effort.Persistent]);
	expect(resolveConfiguredThinkingLevel(astra, Effort.Persistent)).toBe(Effort.Persistent);
	expect(clampAutoThinkingEffort(astra, Effort.Max)).toBe(Effort.High);
	expect(newSessionThinkingLevel(astra, undefined, Effort.Low)).toBe(Effort.High);
	expect(offline.find(provider, "gpt-6.2-sol")!.thinking?.efforts).toEqual([Effort.Low]);
});

test("an old session retains its registration's roster when the default changes, even after an offline restart", async () => {
	const headers: string[] = [];
	const models = registry(async (_input, init) => {
		const header = new Headers(init?.headers).get("authorization") ?? "";
		headers.push(header);
		return Response.json({ models: [listed(header === "Bearer access-first" ? "one" : "two")] });
	});
	await auth.keys.get(provider, "old");
	const binding = auth.sessions.registrationHash(provider, "old");
	expect(binding).toBeDefined();
	await models.refreshProvider(provider, "online", { sessionId: "old" });
	await selectChatGPTRegistration(second);
	expect(ids(models)).not.toContain("one");
	await models.refreshProvider(provider, "online");
	expect(ids(models)).toEqual(["two"]);
	expect(ids(models, "old")).toEqual(["one"]);
	expect(models.find(provider, "two", "old")).toBeUndefined();
	expect(models.find(provider, "one", "old")?.id).toBe("one");
	const scope = [models.find(provider, "one", "old")!, models.find(provider, "two")!];
	expect(
		scopedRolePool(scope, models, "old")
			.filter(model => model.provider === provider)
			.map(model => model.id),
	).toEqual(["one"]);
	expect(
		models
			.getAll("all", "old")
			.filter(row => row.provider === provider)
			.map(row => row.id),
	).toEqual(["one"]);
	expect(models.getProviderModels(provider, "all").map(row => row.id)).toEqual(["two"]);
	expect(ids(models, "old")).toEqual(["one"]);
	expect(
		models
			.getAvailable("chat", "fork", new Map([[provider, binding!]]))
			.filter(row => row.provider === provider)
			.map(row => row.id),
	).toEqual(["one"]);
	const offline = registry(async () => {
		headers.push("unexpected");
		throw new Error("offline");
	});
	await offline.refreshProvider(provider, "offline");
	expect(ids(offline)).toEqual(["two"]);
	expect(ids(offline, "old")).toEqual(["one"]);
	await clearChatGPTRegistration(second);
	expect(ids(offline)).toEqual([]);
	expect(ids(offline, "old")).toEqual(["one"]);
	expect(headers).toEqual(["Bearer access-first", "Bearer access-second"]);
});

test("a worker can restore and switch to a session-only model after the default registration signed out", async () => {
	const sessionId = "restored";
	await auth.keys.get(provider, sessionId);
	await clearChatGPTRegistration(first);
	const requested: string[] = [];
	const owner = registry(async (_input, init) => {
		requested.push(new Headers(init?.headers).get("authorization") ?? "");
		return Response.json({ models: [listed("session-only")] });
	});
	// Separate databases make it observable when a worker misses a discovery delta.
	const mirror = new ModelRegistry(auth, dir.join("mirror.yml"), {
		owner,
		cacheDbPath: dir.join("mirror.db"),
		settings: Settings.isolated(),
	});
	registries.push(mirror);
	const batches: string[] = [];
	const subscription = owner.subscribeMirror(batch => {
		batches.push(JSON.stringify(batch));
		mirror.applyMirrorBatch(structuredClone(batch));
	});
	try {
		mirror.applyMirrorBatch(structuredClone(subscription.snapshot));
		const selector = provider + "/session-only";
		const candidates = sessionModelDiscoveryProviders(mirror, [selector], new Set(), sessionId);
		await mirror.refreshDiscoverableProviders(candidates, "online-if-uncached", sessionId);
		expect(resolveSessionModelSelector(mirror, selector, sessionId)?.model.id).toBe("session-only");
		expect(resolveCliModel({ cliModel: selector, modelRegistry: mirror, sessionId }).model?.id).toBe("session-only");
		expect(resolveSessionModelSelector(mirror, selector)).toBeUndefined();
		expect(ids(mirror)).toEqual([]);
		expect(requested).toEqual(["Bearer access-first"]);
		expect(batches.join("")).not.toMatch(/access-first|refresh-first|subject-first|client-first/);
	} finally {
		subscription.unsubscribe();
	}
});

test("browsing revalidates once per registration and does not send a bearer through a configured provider", async () => {
	const requests: string[] = [];
	const models = registry(async (_input, init) => {
		requests.push(new Headers(init?.headers).get("authorization") ?? "");
		return Response.json({ models: [listed("visible-" + requests.length)] });
	});
	await models.refreshIfStale("browse");
	await models.refreshIfStale("browse");
	expect(ids(models, "browse")).toEqual(["visible-1"]);
	await selectChatGPTRegistration(second);
	await models.refreshIfStale("browse");
	expect(ids(models, "browse")).toEqual(["visible-2"]);
	expect(auth.sessions.registrationHash(provider, "browse")).toBeUndefined();
	await Bun.write(
		dir.join("models.yml"),
		JSON.stringify({
			providers: { [provider]: { baseUrl: "https://example.invalid/v1", apiKey: "custom-key" } },
		}),
	);
	await models.refreshProvider(provider, "online");
	expect(requests).toEqual(["Bearer access-first", "Bearer access-second"]);
	expect(models.find(provider, "visible-2")).toBeUndefined();
});

test("a failed or malformed refresh keeps the last good list; a valid empty list replaces it on disk", async () => {
	const replies = [
		Response.json({ models: [listed("previous")] }),
		new Response("private response", { status: 503 }),
		Response.json({ data: [{ id: "api-key-model" }] }),
		Response.json({ models: [{ visibility: "list", slug: "bad\nslug" }] }),
		Response.json({ models: [] }),
	];
	const models = registry(async () => replies.shift()!);
	await models.refreshProvider(provider, "online");
	for (let i = 0; i < 3; i++) {
		await models.refreshProvider(provider, "online");
		expect(ids(models)).toEqual(["previous"]);
		expect(models.getProviderDiscoveryState(provider)).toMatchObject({ status: "unavailable", stale: true });
		expect(models.getProviderDiscoveryState(provider)?.error).not.toContain("private response");
		expect(models.getDiscoveryFailures({ runtimeOnly: false }).map(state => state.provider)).toContain(provider);
	}
	await models.refreshProvider(provider, "online");
	expect(ids(models)).toEqual([]);
	expect(models.getProviderDiscoveryState(provider)?.status).toBe("empty");
	const reopened = registry(async () => {
		throw new Error("offline");
	});
	expect(ids(reopened)).toEqual([]);
});

test("concurrent discovery refreshes reuse one 401 recovery on the pinned account, never the new default", async () => {
	await auth.keys.get(provider, "original");
	await selectChatGPTRegistration(second);
	const requests: string[] = [];
	const models = registry(async (_input, init) => {
		requests.push(new Headers(init?.headers).get("authorization") ?? "");
		if (requests.length === 1) return Response.json({ error: { code: "expired" } }, { status: 401 });
		return Response.json({ models: [listed("rotated-model")] });
	});
	const refresh = () => models.refreshProvider(provider, "online", { sessionId: "original" });
	await Promise.all([refresh(), refresh()]);
	expect(requests).toEqual(["Bearer access-first", "Bearer access-first-rotated"]);
	expect(refreshed).toEqual(["access-first"]);
	expect(ids(models, "original")).toEqual(["rotated-model"]);
	expect(ids(models)).not.toContain("rotated-model");
	expect(await auth.keys.get(provider)).toBe("access-second");
});

test("a 401 arriving after a registration switch cannot refresh either account or replace the new list", async () => {
	const started = Promise.withResolvers<void>();
	const delayed = Promise.withResolvers<Response>();
	const requests: string[] = [];
	const models = registry(async (_input, init) => {
		requests.push(new Headers(init?.headers).get("authorization") ?? "");
		if (requests.length === 1) {
			started.resolve();
			return delayed.promise;
		}
		return Response.json({ models: [listed("new-default")] });
	});
	const original = models.refreshProvider(provider, "online");
	await started.promise;
	await selectChatGPTRegistration(second);
	await models.refreshProvider(provider, "online");
	delayed.resolve(Response.json({ error: { code: "expired" } }, { status: 401 }));
	await original;
	expect(requests).toEqual(["Bearer access-first", "Bearer access-second"]);
	expect(refreshed).toEqual([]);
	expect(ids(models)).toEqual(["new-default"]);
});

test("a temporary login outage retains the roster without asking for reauthorization or exposing the token", async () => {
	const models = registry(async () => Response.json({ models: [listed("known")] }));
	await models.refreshProvider(provider, "online");
	const refresh = spyOn(auth.oauth, "access").mockRejectedValueOnce(
		new OAuthRefreshUnavailableError(provider, new Error("Bearer private credential")),
	);
	try {
		await models.refreshProvider(provider, "online");
		const outage = models.getProviderDiscoveryState(provider);
		expect(outage?.error).toContain("temporarily unavailable");
		expect(outage?.error).not.toMatch(/private credential|\/login/);
		expect(ids(models)).toEqual(["known"]);
	} finally {
		refresh.mockRestore();
	}
});

test("admission diagnostics stay with the selected registration and retain its last usable list", async () => {
	const responses = [
		Response.json({ models: [listed("known")] }),
		Response.json(
			{ detail: "chatpass_v2_scope_not_authorized" },
			{ status: 401, headers: { "x-request-id": "req_grant" } },
		),
		Response.json(
			{ detail: { code: "subscription_sharing_usage_limit_exceeded", message: "private account details" } },
			{ status: 429 },
		),
		Response.json({ models: [listed("new")] }),
	];
	const models = registry(async () => responses.shift()!);
	await models.refreshProvider(provider, "online");
	await models.refreshProvider(provider, "online");
	const denied = models.getProviderDiscoveryState(provider);
	expect(denied?.error).toContain("chatpass_v2_scope_not_authorized");
	expect(denied?.error).toContain("req_grant");
	expect(refreshed).toEqual([]);
	expect(ids(models)).toEqual(["known"]);
	await models.refreshProvider(provider, "online");
	const limited = models.getProviderDiscoveryState(provider);
	expect(limited?.error).toContain("https://chatgpt.com/settings/usage");
	expect(limited?.error).not.toContain("private account details");
	expect(ids(models)).toEqual(["known"]);
	await selectChatGPTRegistration(second);
	expect(models.getProviderDiscoveryState(provider)?.error).toBeUndefined();
	await models.refreshProvider(provider, "online");
	expect(ids(models)).toEqual(["new"]);
	await selectChatGPTRegistration(first);
	expect(models.getProviderDiscoveryState(provider)?.error).toBe(limited?.error);
});

test("a terminal grant error and a redirect never initiate credential recovery or another request", async () => {
	const requests: string[] = [];
	const models = registry(async input => {
		requests.push(String(input));
		if (requests.length === 1)
			return Response.json({ error: { code: "subscription_sharing_invalid_user" } }, { status: 401 });
		return Response.redirect("https://other.invalid/models");
	});
	await models.refreshProvider(provider, "online");
	await models.refreshProvider(provider, "online");
	expect(requests).toEqual(["https://api.openai.com/v1/models", "https://api.openai.com/v1/models"]);
	expect(refreshed).toEqual([]);
	expect(ids(models)).toEqual(["gpt-6.2-sol"]);
});
