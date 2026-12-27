import { isRecord, sanitizeText } from "@oh-my-pi/pi-utils";
import { buildModel } from "../build";
import { authPolicyFor } from "../compat/auth";
import { Effort, THINKING_EFFORTS } from "../effort";
import { getBundledModel } from "../models";
import {
	OPENAI_COMPAT_DISCOVERY_DEFAULT_CONTEXT_WINDOW,
	OPENAI_COMPAT_DISCOVERY_DEFAULT_MAX_TOKENS,
} from "../provider-models/openai-compat";
import type { Model, ThinkingConfig } from "../types";
import { parseCodexModelEntry } from "./codex";

function advertisedThinking(entry: Record<string, unknown>): ThinkingConfig | undefined {
	const levels = entry.supported_reasoning_levels;
	if (!Array.isArray(levels)) return undefined;
	const offered = new Set(levels.map(level => (isRecord(level) ? level.effort : level)));
	const efforts = THINKING_EFFORTS.filter(effort => offered.has(effort));
	if (!efforts.length) return undefined;
	const defaultLevel = efforts.find(
		effort => effort !== Effort.Persistent && effort === entry.default_reasoning_level,
	);
	return { mode: "effort", efforts, ...(defaultLevel && { defaultLevel }) };
}

/**
 * The subscription catalog is an ordered list of visible slugs. Codex's
 * aliases, transport options, priority sort and account union do not apply.
 * An empty list is authoritative, while a malformed response keeps the cache.
 */
export function parseChatGPTModels(provider: string, payload: unknown): Model<"openai-responses">[] | undefined {
	const policy = authPolicyFor(provider);
	const baseUrl = policy?.responsesBearerBaseUrl;
	if (!policy?.registrationModels || !baseUrl || !isRecord(payload) || !Array.isArray(payload.models))
		return undefined;
	if (payload.models.length > 10_000) return undefined;

	const models: Model<"openai-responses">[] = [];
	const seen = new Set<string>();
	for (const entry of payload.models) {
		if (!isRecord(entry) || entry.visibility !== "list") continue;
		const id = entry.slug;
		if (typeof id !== "string" || !id || /\s/u.test(id) || sanitizeText(id) !== id) return undefined;
		if (seen.has(id)) continue;
		const row = parseCodexModelEntry(entry);
		if (!row) return undefined;
		seen.add(id);

		// Use a matching bundled row only for missing metadata. Never inherit
		// an API-key model's endpoint, request aliases or hosted capabilities.
		const reference = getBundledModel(provider, id) ?? getBundledModel("openai", id);
		const contextWindow =
			row.contextWindow ??
			row.maxContextWindow ??
			reference?.contextWindow ??
			OPENAI_COMPAT_DISCOVERY_DEFAULT_CONTEXT_WINDOW;
		const thinking = advertisedThinking(entry);
		models.push(
			buildModel<"openai-responses">({
				id,
				name: sanitizeText(row.name).replace(/\s+/gu, " ").trim() || id,
				provider,
				priority: models.length,
				api: "openai-responses",
				baseUrl,
				contextWindow,
				...(row.maxContextWindow && { maxContextWindow: row.maxContextWindow }),
				maxTokens: Math.min(contextWindow, reference?.maxTokens ?? OPENAI_COMPAT_DISCOVERY_DEFAULT_MAX_TOKENS),
				input: Array.isArray(entry.input_modalities) ? row.input : (reference?.input ?? ["text"]),
				cost: reference?.cost ?? { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
				reasoning: row.reasoning ?? reference?.reasoning,
				...(thinking && { thinking }),
				...(row.persistentTurnBudget && { persistentTurnBudget: row.persistentTurnBudget }),
				...(row.serviceTiers && { serviceTiers: row.serviceTiers }),
			}),
		);
	}
	return models;
}
