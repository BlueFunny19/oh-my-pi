import { describe, expect, spyOn, test } from "bun:test";
import { embed } from "@oh-my-pi/pi-ai/embeddings";
import * as AIError from "@oh-my-pi/pi-ai/error";
import { generateHostedImage, generateImage } from "@oh-my-pi/pi-ai/images";
import { createNativeJudge } from "@oh-my-pi/pi-ai/judgment/native";
import { DeltaTunnelSessions } from "@oh-my-pi/pi-ai/providers/delta-tunnel-session";
import { streamOpenAIResponses } from "@oh-my-pi/pi-ai/providers/openai-responses";
import { getProviderDefinition } from "@oh-my-pi/pi-ai/registry";
import { rerank } from "@oh-my-pi/pi-ai/rerank";
import { synthesizeSpeech } from "@oh-my-pi/pi-ai/speech";
import { transcribeAudio } from "@oh-my-pi/pi-ai/transcription";
import { downloadVideo, pollVideo, submitVideo } from "@oh-my-pi/pi-ai/video";
import { stream, streamSimple } from "@oh-my-pi/pi-ai/stream";
import type { Context, FetchImpl, ProviderSessionState } from "@oh-my-pi/pi-ai/types";
import { setRuntimeProviderRule } from "@oh-my-pi/pi-catalog/compat/cascade";
import { supportsOutputTokenLimit } from "@oh-my-pi/pi-catalog/compat/output-limits";
import { parseChatGPTModels } from "@oh-my-pi/pi-catalog/discovery/chatgpt";
import { Effort } from "@oh-my-pi/pi-catalog/effort";
import { getBundledModel } from "@oh-my-pi/pi-catalog/models";
import { sse, toolEvents } from "./fixtures/openai-responses-server";
import { toolResult } from "./helpers/tai4";
import { captureFetch, parseTurnMetadata, requireRecord } from "./helpers/tai5";

const model = getBundledModel<"openai-responses">("openai-chatgpt", "gpt-6.2-sol");

function completion(): Response {
	const events = [
		{ type: "response.created", response: { id: "resp_1", status: "in_progress" } },
		{ type: "response.output_item.added", item: { type: "message", id: "msg_1", role: "assistant", content: [] } },
		{ type: "response.content_part.added", part: { type: "output_text", text: "" } },
		{ type: "response.output_text.delta", delta: "ok" },
		{
			type: "response.output_item.done",
			item: { type: "message", id: "msg_1", role: "assistant", content: [{ type: "output_text", text: "ok" }] },
		},
		{
			type: "response.completed",
			response: {
				id: "resp_1",
				status: "completed",
				usage: { input_tokens: 1, output_tokens: 1, total_tokens: 2, input_tokens_details: { cached_tokens: 0 } },
			},
		},
	];
	return new Response(events.map(event => `data: ${JSON.stringify(event)}\n\n`).join(""), {
		headers: { "content-type": "text/event-stream" },
	});
}

describe("ChatGPT registration failures", () => {
	const context: Context = { messages: [{ role: "user", content: "private conversation", timestamp: 0 }] };
	const usageUrl = "https://chatgpt.com/settings/usage";

	test("a temporary token failure surfaces a retryable error without forwarding the resolver's cause", async () => {
		const failure = await streamSimple(model, context, {
			apiKey: () => {
				throw new AIError.OAuthRefreshUnavailableError(model.provider, new Error("access_token=hidden"));
			},
		})
			.result()
			.catch((error: unknown) => error);
		expect(AIError.is(AIError.classify(failure), AIError.Flag.Transient)).toBe(true);
		expect(AIError.is(AIError.classify(failure), AIError.Flag.AuthFailed)).toBe(false);
		expect(String(failure)).not.toContain("hidden");
		expect(failure).not.toHaveProperty("cause");
	});

	test("cancelled credential resolution remains a cancellation, without demanding a new login", async () => {
		const request = streamSimple(model, context, {
			apiKey: () => {
				throw new AIError.LoginCancelledError("hidden");
			},
		});
		await expect(request.result()).rejects.toBeInstanceOf(AIError.LoginCancelledError);
	});

	test("an oversized rejection stops reading and preserves the request ID without echoing the body", async () => {
		let cancelled = false;
		const result = await streamOpenAIResponses(model, context, {
			apiKey: "registered",
			fetch: async () =>
				new Response(
					new ReadableStream<Uint8Array>({
						start(controller) {
							controller.enqueue(new TextEncoder().encode("private body".repeat(10_000)));
						},
						cancel() {
							cancelled = true;
						},
					}),
					{ status: 403, headers: { "request-id": "req_large" } },
				),
		}).result();
		expect(cancelled).toBe(true);
		expect(result).toMatchObject({ stopReason: "error", errorStatus: 403, requestId: "req_large" });
		expect(result.errorMessage).not.toContain("private body");
	});

	test("a usage cap stops HTTP and credential retries, with one usage link and no request dump", async () => {
		const keys: boolean[] = [];
		let calls = 0;
		const code = "subscription_sharing_usage_limit_exceeded";
		const result = await streamSimple(model, context, {
			apiKey: ctx => {
				keys.push(ctx.lastChance);
				return ctx.lastChance ? "other-account" : "pinned-bearer";
			},
			fetch: async () => {
				calls++;
				if (calls > 1) return completion();
				return Response.json(
					{ error: { code, message: "Bad access_token pinned-bearer" } },
					{
						status: 429,
						headers: { "x-request-id": "req_limit", "retry-after-ms": "1" },
					},
				);
			},
		}).result();
		expect(calls).toBe(1);
		expect(keys).toEqual([false]);
		expect(result).toMatchObject({ stopReason: "error", errorCode: code, errorStatus: 429, requestId: "req_limit" });
		expect(AIError.is(AIError.classifyMessage(result), AIError.Flag.UsageLimit)).toBe(true);
		expect(AIError.retriable(result.errorId)).toBe(false);
		expect(result.errorMessage?.split(usageUrl)).toHaveLength(2);
		expect(JSON.stringify(result)).not.toMatch(/access_token|pinned-bearer|private conversation/);
	});

	test.each([
		{
			status: 401,
			body: { detail: "subscription_sharing_invalid_user" },
			code: "subscription_sharing_invalid_user",
			auth: true,
		},
		{
			status: 403,
			body: {
				detail: {
					code: "subscription_sharing_user_not_eligible",
					message: "ChatGPT workspace policy denies access",
				},
			},
			code: "subscription_sharing_user_not_eligible",
			auth: true,
		},
		{
			status: 403,
			body: { code: "subscription_sharing_route_not_supported", detail: "Bearer hidden" },
			code: "subscription_sharing_route_not_supported",
			auth: false,
		},
		{
			status: 401,
			body: { error: { code: "chatpass_v2_invalid_authorization_context", message: "refresh_token=hidden" } },
			code: "chatpass_v2_invalid_authorization_context",
			auth: true,
		},
	])("a recognized $code refusal does not ask for a new credential", async ({ status, body, code, auth }) => {
		let resolutions = 0;
		const result = await streamSimple(model, context, {
			apiKey: () => `account-${++resolutions}`,
			fetch: async () => Response.json(body, { status }),
		}).result();
		expect(resolutions).toBe(1);
		expect(result).toMatchObject({ stopReason: "error", errorCode: code, errorStatus: status });
		const id = AIError.classifyMessage(result);
		expect(AIError.is(id, AIError.Flag.AuthFailed)).toBe(auth);
		expect(AIError.retriable(id)).toBe(false);
		expect(result.errorMessage).not.toMatch(/hidden|refresh_token/);
		if (code === "subscription_sharing_user_not_eligible")
			expect(result.errorMessage).toContain("workspace policy denies access");
	});

	test("a quota denial delivers only numeric usage headers for the signing row and remains terminal", async () => {
		const observations: unknown[] = [];
		const reply = await streamSimple(model, context, {
			apiKey: async () => ({ apiKey: "registered", credentialId: 12 }),
			onResponse(response) {
				observations.push(response);
				throw new Error("observer failed");
			},
			fetch: async () =>
				Response.json(
					{ error: { code: "subscription_sharing_usage_limit_exceeded" } },
					{
						status: 429,
						headers: {
							"x-codex-primary-used-percent": "100",
							"x-codex-primary-reset-after-seconds": "120",
							"x-codex-secondary-used-percent": "hidden",
							"x-codex-turn-state": "opaque",
							"set-cookie": "private",
						},
					},
				),
		}).result();
		expect(reply.errorCode).toBe("subscription_sharing_usage_limit_exceeded");
		expect(observations).toEqual([
			{
				status: 429,
				credentialId: 12,
				headers: { "x-codex-primary-used-percent": "100", "x-codex-primary-reset-after-seconds": "120" },
			},
		]);
	});

	test("a plain expired token still recovers once with the refreshed bearer", async () => {
		const sent: (string | null)[] = [];
		const result = await streamSimple(model, context, {
			apiKey: ctx => (ctx.lastChance ? "sibling" : ctx.error ? "fresh" : "stale"),
			fetch: async (_input, init) => {
				sent.push(new Headers(init?.headers).get("authorization"));
				return sent.length === 1 ? Response.json({ error: { code: "expired" } }, { status: 401 }) : completion();
			},
		}).result();
		expect(result.stopReason).toBe("stop");
		expect(sent).toEqual(["Bearer stale", "Bearer fresh"]);
	});

	test("an unclassified 401 that survives refresh cannot ask a custom resolver for a sibling", async () => {
		const keys: boolean[] = [];
		const sent: (string | null)[] = [];
		const result = await streamSimple(model, context, {
			apiKey: ctx => {
				keys.push(ctx.lastChance);
				return ctx.lastChance ? "sibling" : ctx.error ? "fresh" : "stale";
			},
			fetch: async (_input, init) => {
				sent.push(new Headers(init?.headers).get("authorization"));
				return Response.json({ detail: "Bad access_token hidden" }, { status: 401 });
			},
		}).result();
		expect(keys).toEqual([false, false]);
		expect(sent).toEqual(["Bearer stale", "Bearer fresh"]);
		expect(result.errorStatus).toBe(401);
		expect(result.errorMessage).not.toContain("hidden");
		expect(AIError.is(result.errorId, AIError.Flag.AuthFailed)).toBe(true);
	});

	test("a refreshed key from a different credential row cannot receive a replay", async () => {
		const sent: (string | null)[] = [];
		const result = await streamSimple(model, context, {
			apiKey: ctx =>
				ctx.error ? { apiKey: "sibling", credentialId: 42 } : { apiKey: "original", credentialId: 21 },
			fetch: async (_input, init) => {
				sent.push(new Headers(init?.headers).get("authorization"));
				return Response.json({ error: { code: "expired" } }, { status: 401 });
			},
		}).result();
		expect(sent).toEqual(["Bearer original"]);
		expect(result.credentialId).toBe(21);
	});

	test.each([false, true])(
		"preserves reasoning negotiation unless the subscription denied the capability (denied: %p)",
		async denied => {
			const attempts: string[] = [];
			const result = await streamOpenAIResponses(model, context, {
				apiKey: "registered",
				reasoning: "high",
				fetch: async (_input, init) => {
					const body = JSON.parse(String(init?.body)) as { reasoning?: { effort?: string } };
					attempts.push(body.reasoning?.effort ?? "none");
					if (attempts.length > 1) return completion();
					return Response.json(
						{
							error: {
								type: "invalid_request_error",
								param: "reasoning.effort",
								code: denied ? "subscription_sharing_unsupported_capability" : "unsupported_value",
								message: "Unsupported value: 'high' is not supported. Supported values are: 'low', 'medium'.",
							},
						},
						{ status: 400 },
					);
				},
			}).result();
			expect(attempts).toEqual(denied ? ["high"] : ["high", "medium"]);
			expect(result.stopReason).toBe(denied ? "error" : "stop");
		},
	);

	test("a rejected capability keeps a safe parameter without echoing the prompt or a secret", async () => {
		const code = "subscription_sharing_unsupported_capability";
		const result = await streamOpenAIResponses(model, context, {
			apiKey: "unmarked-secret",
			fetch: async () =>
				Response.json(
					{
						detail: { code, param: "tools[0].type", message: "Unsupported unmarked-secret" },
					},
					{ status: 400 },
				),
		}).result();
		expect(result.errorMessage).toContain("tools[0].type");
		expect(result.errorMessage).toContain(code);
		expect(JSON.stringify(result)).not.toMatch(/private conversation|unmarked-secret|Raw HTTP/);
		expect(AIError.retriable(AIError.classifyMessage(result))).toBe(false);
	});

	test("the server can stop retries of a temporary usage check without invalidating the login", async () => {
		let count = 0;
		const result = await streamSimple(model, context, {
			apiKey: "pinned",
			fetch: async () => {
				if (++count > 1) return completion();
				return Response.json(
					{ error: { code: "subscription_sharing_usage_unavailable", message: "Too many requests" } },
					{
						status: 503,
						headers: { "x-should-retry": "false" },
					},
				);
			},
		}).result();
		expect(count).toBe(1);
		expect(result.errorStatus).toBe(503);
		const id = AIError.classifyMessage(result);
		expect(AIError.is(id, AIError.Flag.Transient)).toBe(true);
		expect(AIError.is(id, AIError.Flag.RetriesExhausted)).toBe(true);
		expect(AIError.is(id, AIError.Flag.AuthFailed)).toBe(false);
		expect(AIError.is(id, AIError.Flag.UsageLimit)).toBe(false);
	});

	test.each([
		{ status: 503, error: { code: "subscription_sharing_user_unavailable" } },
		{ status: 429, error: { type: "rate_limit_exceeded" } },
	])("a transient $status can recover on the same registration", async ({ status, error }) => {
		const sent: (string | null)[] = [];
		const result = await streamSimple(model, context, {
			apiKey: ctx => (ctx.lastChance ? "other" : "original"),
			fetch: async (_input, init) => {
				sent.push(new Headers(init?.headers).get("authorization"));
				if (sent.length === 1) return Response.json({ error }, { status, headers: { "retry-after-ms": "1" } });
				return completion();
			},
		}).result();
		expect(sent).toEqual(["Bearer original", "Bearer original"]);
		expect(result.stopReason).toBe("stop");
	});

	test("a generic quota type on 429 does not trigger the rate-limit retry loop", async () => {
		let count = 0;
		const result = await streamOpenAIResponses(model, context, {
			apiKey: "account",
			fetch: async () => {
				if (++count > 1) return completion();
				return Response.json({ error: { type: "insufficient_quota" } }, { status: 429 });
			},
		}).result();
		expect(count).toBe(1);
		expect(AIError.is(result.errorId, AIError.Flag.UsageLimit)).toBe(true);
	});

	test("a service failure before the first token can recover on the same stateless route", async () => {
		const sent: string[] = [];
		const result = await streamSimple(model, context, {
			apiKey: "registered",
			fetch: async (url, init) => {
				sent.push(`${init?.method} ${url}`);
				if (sent.length > 1) return completion();
				const event = {
					type: "response.failed",
					response: { error: { code: "subscription_sharing_user_unavailable" } },
				};
				return new Response(`data: ${JSON.stringify(event)}\n\n`, { headers: { "x-request-id": "req_failed" } });
			},
		}).result();
		expect(result.stopReason).toBe("stop");
		expect(result.requestId).not.toBe("req_failed");
		expect(sent).toEqual(["POST https://api.openai.com/v1/responses", "POST https://api.openai.com/v1/responses"]);
	});

	test("a failed stream retains partial text and billed usage without leaking the error frame or replaying it", async () => {
		const events = [
			{ type: "response.created", response: { id: "resp_1", status: "in_progress" } },
			{ type: "response.output_item.added", item: { type: "message", id: "msg_1", role: "assistant", content: [] } },
			{ type: "response.content_part.added", part: { type: "output_text", text: "" } },
			{ type: "response.output_text.delta", delta: "partial answer" },
			{
				type: "response.failed",
				response: {
					status: "failed",
					status_details: { error: { code: "subscription_sharing_usage_unavailable", message: "Bearer hidden" } },
					usage: { input_tokens: 11, output_tokens: 2, total_tokens: 13 },
				},
			},
		];
		const requests: string[] = [];
		const frames: string[] = [];
		const result = await streamSimple(model, context, {
			apiKey: "registered",
			onSseEvent: frame => frames.push(frame.raw.join("\n")),
			fetch: async (_input, init) => {
				requests.push(init?.method ?? "GET");
				return new Response(events.map(event => `data: ${JSON.stringify(event)}\n\n`).join(""), {
					headers: { "content-type": "text/event-stream", "x-request-id": "req_stream" },
				});
			},
		}).result();
		expect(requests).toEqual(["POST"]);
		expect(result.stopReason).toBe("error");
		expect(result.content).toMatchObject([{ type: "text", text: "partial answer" }]);
		expect(result.usage).toMatchObject({ input: 11, output: 2 });
		expect(result.requestId).toBe("req_stream");
		expect(result.errorCode).toBe("subscription_sharing_usage_unavailable");
		expect(AIError.is(result.errorId, AIError.Flag.Transient)).toBe(true);
		expect(frames.join("\n")).toContain("partial answer");
		expect(frames.join("\n")).toContain("subscription_sharing_usage_unavailable");
		expect(JSON.stringify({ result, frames })).not.toContain("hidden");
	});

	test("a flat stream permission error cannot start a reauthentication loop", async () => {
		const code = "chatpass_v2_scope_not_authorized";
		let requests = 0;
		const result = await streamSimple(model, context, {
			apiKey: ctx => (ctx.lastChance ? "other" : "registered"),
			fetch: async () => {
				requests++;
				return new Response(
					`data: ${JSON.stringify({ type: "error", code, message: "Invalid access_token scope" })}\n\n`,
				);
			},
		}).result();
		expect(requests).toBe(1);
		expect(AIError.is(result.errorId, AIError.Flag.AuthFailed)).toBe(true);
		expect(result.errorMessage).toContain(code);
		expect(result.errorMessage).not.toContain("access_token");
	});

	test("a usage limit sent as response.failed links to usage exactly once", async () => {
		const error = { code: "subscription_sharing_usage_limit_exceeded", message: `Limit reached. See ${usageUrl}` };
		const result = await streamOpenAIResponses(model, context, {
			apiKey: "registered",
			fetch: async () =>
				new Response(`data: ${JSON.stringify({ type: "response.failed", response: { error } })}\n\n`),
		}).result();
		expect(result.errorMessage?.split(usageUrl)).toHaveLength(2);
		expect(AIError.is(result.errorId, AIError.Flag.UsageLimit)).toBe(true);
		expect(result.errorStatus).toBeUndefined();
	});

	test("ordinary API-key requests retain their own error handling", async () => {
		const regular = getBundledModel<"openai-responses">("openai", "gpt-4o-mini");
		const result = await streamOpenAIResponses(regular, context, {
			apiKey: "sk-example",
			maxHttpAttempts: 1,
			fetch: async () =>
				Response.json(
					{
						error: {
							code: "subscription_sharing_usage_limit_exceeded",
							message: "Normal API error",
						},
					},
					{ status: 429 },
				),
		}).result();
		expect(result.errorMessage).toContain("Normal API error");
		expect(result.errorMessage).not.toContain(usageUrl);
		expect(result.errorCode).toBeUndefined();
	});
});

describe("ChatGPT subscription Responses transport", () => {
	const astra = parseChatGPTModels(model.provider, {
		models: [{ slug: "gpt-6.3-astra", visibility: "list", supported_reasoning_levels: ["high", "persistent"] }],
	})![0]!;

	test("sends native Persistent turn metadata without hosted clocks or configuration updates and restores High", async () => {
		const capture = captureFetch(() => completion());
		const { requests } = capture;
		const fetch: FetchImpl = (url, init) => {
			expect(init?.redirect).toBe("error");
			return capture(url, init);
		};
		const context: Context = {
			messages: [{ role: "user", content: "hello", timestamp: 0 }],
			tools: [{ name: "lookup", description: "Find a record", parameters: { type: "object", properties: {} } }],
		};
		const session = { sessionId: "siwc-persistent", apiKey: "registered", fetch, providerSessionState: new Map() };
		for (const reasoning of [Effort.Persistent, Effort.High, Effort.Persistent]) {
			const reply = await streamSimple(astra, context, { ...session, reasoning }).result();
			expect(reply.stopReason).toBe("stop");
			context.messages.push(reply, { role: "user", content: "continue", timestamp: 1 });
		}
		expect(requests).toHaveLength(3);
		const request = requests[0]!;
		expect(request.url).toBe("https://api.openai.com/v1/responses");
		const header = "x-codex-turn-metadata";
		const body = request.body;
		expect(body).toMatchObject({
			store: false,
			stream: true,
			reasoning: { effort: "disabled", context: "all_turns" },
			client_metadata: { [header]: request.headers.get(header) },
		});
		const first = parseTurnMetadata({ [header]: request.headers.get(header) });
		expect(first).toMatchObject({
			reasoning_effort: "persistent",
			request_kind: "turn",
			turn_id: expect.any(String),
		});
		expect(body.reasoning).not.toHaveProperty("experimental");
		expect(body.tools).toContainEqual(expect.objectContaining({ type: "function", name: "lookup" }));
		expect(body.tools).not.toContainEqual({ type: "clock" });
		expect(body.input).not.toContainEqual(expect.objectContaining({ type: "configuration_update" }));
		const next = requests[1]!.body;
		expect(next.reasoning).toMatchObject({ effort: "high" });
		expect(requests[1]!.headers.has(header)).toBe(false);
		expect(next).not.toHaveProperty("client_metadata");
		expect(next.reasoning).not.toHaveProperty("context");
		expect(next.reasoning).not.toHaveProperty("experimental");
		expect(next.tools).not.toContainEqual({ type: "clock" });
		expect(next.input).not.toContainEqual(expect.objectContaining({ type: "configuration_update" }));
		expect(next).not.toHaveProperty("previous_response_id");
		const resumed = parseTurnMetadata({ [header]: requests[2]!.headers.get(header) });
		expect(resumed).toMatchObject({ reasoning_effort: "persistent", thread_id: first.thread_id });
		expect(resumed.turn_id).not.toBe(first.turn_id);
	});

	test("separates interleaved SIWC threads and forgets only the released session's identity", async () => {
		const fetch = captureFetch();
		const providerSessionState = new Map<string, ProviderSessionState>();
		const thread = async (sessionId: string) => {
			const reply = await streamSimple(
				astra,
				{ messages: [{ role: "user", content: "hello", timestamp: 0 }] },
				{
					sessionId,
					apiKey: "registered",
					reasoning: Effort.Persistent,
					providerSessionState,
					fetch,
				},
			).result();
			expect(reply.stopReason).toBe("stop");
			const metadata = requireRecord(fetch.requests.at(-1)!.body.client_metadata, "client_metadata");
			expect(metadata).toMatchObject({ session_id: sessionId, thread_id: expect.any(String) });
			return metadata.thread_id;
		};
		const initial = await thread("first");
		const sibling = await thread("second");
		expect(sibling).not.toBe(initial);
		for (const state of providerSessionState.values()) state.releaseSession?.("first");
		expect(await thread("first")).not.toBe(initial);
		expect(await thread("second")).toBe(sibling);
	});

	test("does not silently replace SIWC Persistent with an ordinary effort after a prior downgrade or a rejection", async () => {
		const context: Context = { messages: [{ role: "user", content: "hello", timestamp: 0 }] };
		const fetch = captureFetch(({ body }) => {
			const { effort } = requireRecord(body.reasoning, "reasoning");
			if (effort === "medium") return completion();
			return Response.json(
				{
					error: {
						type: "invalid_request_error",
						param: "reasoning.effort",
						code: "unsupported_value",
						message: `Unsupported value: '${effort}' is not supported. Supported values are: 'low', 'medium'.`,
					},
				},
				{ status: 400 },
			);
		});
		const session = { sessionId: "siwc-negotiation", apiKey: "registered", providerSessionState: new Map(), fetch };
		const send = (reasoning: Effort) => streamSimple(astra, context, { ...session, reasoning }).result();
		expect((await send(Effort.High)).stopReason).toBe("stop");
		expect((await send(Effort.High)).stopReason).toBe("stop");
		expect((await send(Effort.Persistent)).stopReason).toBe("error");
		expect(fetch.requests.map(({ body }) => requireRecord(body.reasoning, "reasoning").effort)).toEqual([
			"high",
			"medium",
			"medium",
			"disabled",
		]);
	});

	test("keeps one SIWC turn through two tool calls, clock and renewal, and filters replayed configuration updates", async () => {
		const fetch = captureFetch((_, index) => {
			const response = index < 2 ? sse(toolEvents("lookup", "{}", `resp_${index}`, `call_${index}`)) : completion();
			response.headers.set("x-codex-turn-state", `route-${index}`);
			response.headers.set("x-models-etag", `models-${index}`);
			return response;
		});
		const context: Context = {
			messages: [{ role: "user", content: "lookup", timestamp: 100 }],
			tools: [{ name: "lookup", description: "Find a record", parameters: { type: "object", properties: {} } }],
		};
		const providerSessionState = new Map();
		const send = () =>
			streamSimple(astra, context, {
				sessionId: "subscription-tool-chain",
				apiKey: "registered",
				reasoning: Effort.Persistent,
				providerSessionState,
				fetch,
				onPayload(payload) {
					const body = requireRecord(payload, "request");
					if (Array.isArray(body.input))
						body.input.unshift({ type: "configuration_update", reasoning: { effort: "disabled" } });
				},
			}).result();
		for (const persistentControl of ["clock", "turn_budget"] as const) {
			const reply = await send();
			const call = reply.content.find(block => block.type === "toolCall");
			expect(reply.stopReason).toBe("toolUse");
			context.messages.push(reply, toolResult(call!.id, "lookup", "found"), {
				role: "developer",
				persistentControl,
				content: "time",
				timestamp: 500,
				synthetic: true,
			});
		}
		expect((await send()).stopReason).toBe("stop");
		expect(fetch.requests).toHaveLength(3);
		const marker = "x-codex-turn-metadata";
		const first = fetch.requests[0]!.headers.get(marker);
		expect(parseTurnMetadata({ [marker]: first })).toMatchObject({
			reasoning_effort: "persistent",
			turn_started_at_unix_ms: 100,
		});
		for (const { headers, body } of fetch.requests) {
			expect(headers.get(marker)).toBe(first);
			expect(body.client_metadata).toMatchObject({ [marker]: first });
			expect(body.input).not.toContainEqual(expect.objectContaining({ type: "configuration_update" }));
			expect(body).not.toHaveProperty("previous_response_id");
		}
		const [firstRequest, secondRequest, thirdRequest] = fetch.requests;
		expect(firstRequest!.headers.has("x-codex-turn-state")).toBe(false);
		expect(secondRequest!.headers.get("x-codex-turn-state")).toBe("route-0");
		expect(thirdRequest!.headers.get("x-codex-turn-state")).toBe("route-0");
		expect(secondRequest!.headers.get("x-models-etag")).toBe("models-0");
		expect(thirdRequest!.headers.get("x-models-etag")).toBe("models-1");
		const last = thirdRequest!.body.input;
		for (const call_id of ["call_0", "call_1"]) {
			expect(last).toContainEqual(expect.objectContaining({ type: "function_call", call_id, status: "completed" }));
			expect(last).toContainEqual(expect.objectContaining({ type: "function_call_output", call_id }));
		}
		expect(last).toContainEqual(
			expect.objectContaining({
				role: "developer",
				internal_chat_message_metadata_passthrough: { content_item_kinds: ["persistent_mode.turn_budget"] },
			}),
		);
	});

	test("keeps ordinary tool continuations on their route without forwarding it to a new turn, fork or login", async () => {
		const fetch = captureFetch((_, index) => {
			const response = index === 0 ? sse(toolEvents("lookup", "{}", "resp_1", "call_1")) : completion();
			response.headers.set("x-codex-turn-state", `route-${index}`);
			response.headers.set("x-models-etag", `models-${index}`);
			return response;
		});
		const context: Context = {
			messages: [{ role: "user", content: "lookup", timestamp: 1 }],
			tools: [{ name: "lookup", description: "Find a record", parameters: { type: "object", properties: {} } }],
		};
		const state = new Map<string, ProviderSessionState>();
		const send = async (apiKey = "first", cursorRole: "main" | "fork" = "main") => {
			const result = await streamSimple(astra, context, {
				apiKey,
				sessionId: "shared",
				cursorRole,
				providerSessionState: state,
				reasoning: Effort.High,
				headers: { "X-Codex-Turn-State": "injected", "X-Models-Etag": "injected" },
				fetch,
			}).result();
			expect(result.stopReason).not.toBe("error");
			return result;
		};
		const first = await send();
		const call = first.content.find(block => block.type === "toolCall")!;
		context.messages.push(first, toolResult(call.id, "lookup", "found"));
		await send("first", "fork");
		await send();
		context.messages.push({ role: "user", timestamp: 2, content: "again" });
		await send();
		await send("second");
		for (const session of state.values()) session.releaseSession?.("shared");
		await send("second");
		expect(
			fetch.requests.map(({ headers }) => [headers.get("x-codex-turn-state"), headers.get("x-models-etag")]),
		).toEqual([
			[null, null],
			[null, null],
			["route-0", "models-0"],
			[null, "models-2"],
			[null, null],
			[null, null],
		]);
	});

	test("a late response cannot overwrite a newer turn when only the tool continuation remains in context", async () => {
		const started = Promise.withResolvers<void>();
		const release = Promise.withResolvers<void>();
		const fetch = captureFetch(async (_, index) => {
			if (index === 0) {
				started.resolve();
				await release.promise;
			}
			const response = index === 1 ? sse(toolEvents("lookup", "{}", "resp_2", "call_2")) : completion();
			response.headers.set("x-codex-turn-state", `route-${index}`);
			response.headers.set("x-models-etag", `models-${index}`);
			return response;
		});
		const session = { sessionId: "shared", apiKey: "registered", fetch, providerSessionState: new Map() };
		const first = streamSimple(
			model,
			{ messages: [{ role: "user", content: "old", timestamp: 1 }] },
			session,
		).result();
		await started.promise;
		const next = await streamSimple(model, { messages: [{ role: "user", content: "new", timestamp: 2 }] }, session)
			.result()
			.finally(() => release.resolve());
		expect((await first).stopReason).toBe("stop");
		const call = next.content.find(block => block.type === "toolCall")!;
		const tail: Context = { messages: [next, toolResult(call.id, "lookup", "found")] };
		expect((await streamSimple(model, tail, session).result()).stopReason).toBe("stop");
		expect(fetch.requests[2]!.headers.get("x-codex-turn-state")).toBe("route-1");
		expect(fetch.requests[2]!.headers.get("x-models-etag")).toBe("models-1");
	});

	test("ignores routing information from a rejected stream and does not resend its subscription error", async () => {
		const fetch = captureFetch((_, index) => {
			if (index > 0) return completion();
			const response = sse([
				{
					type: "response.failed",
					response: {
						status: "failed",
						error: { code: "subscription_sharing_usage_limit_exceeded" },
					},
				},
			]);
			response.headers.set("x-codex-turn-state", "failed-state");
			response.headers.set("x-models-etag", "failed-etag");
			return response;
		});
		const session = { sessionId: "failed", apiKey: "registered", fetch, providerSessionState: new Map() };
		const context: Context = { messages: [{ role: "user", content: "ask", timestamp: 1 }] };
		expect((await streamSimple(model, context, session).result()).stopReason).toBe("error");
		expect(fetch.requests).toHaveLength(1);
		expect((await streamSimple(model, context, session).result()).stopReason).toBe("stop");
		expect(fetch.requests[1]!.headers.has("x-models-etag")).toBe(false);
	});

	test("leaves optional function arguments optional, honors strict opt-ins and uses the default SSE padding", async () => {
		const fetch = captureFetch();
		const parameters = { type: "object", properties: { query: { type: "string" } }, additionalProperties: false };
		const context: Context = {
			messages: [{ role: "user", content: "lookup", timestamp: 1 }],
			tools: [
				{ name: "lookup", description: "Find a record", parameters },
				{ name: "exact", description: "Match a record", parameters, strict: true },
				{ name: "fuzzy", description: "Match loosely", parameters, strict: false },
			],
		};
		const reply = await streamSimple(astra, context, { fetch, apiKey: "registered" }).result();
		expect(reply.stopReason).toBe("stop");
		const body = fetch.requests[0]!.body;
		const tools = body.tools as Record<string, unknown>[];
		expect(tools[0]).not.toHaveProperty("strict");
		expect(tools[0]!.parameters).not.toHaveProperty("required");
		expect(tools[1]).toMatchObject({ strict: true, parameters: { required: ["query"] } });
		expect(tools[2]).toMatchObject({ strict: false });
		expect(body).not.toHaveProperty("stream_options");
	});

	test("uses the public SSE endpoint and omits unsupported payload fields", async () => {
		let url: string | URL | Request | undefined;
		let init: RequestInit | undefined;
		const fetch: FetchImpl = async (input, requestInit) => {
			url = input;
			init = requestInit;
			return completion();
		};
		const events = streamOpenAIResponses(
			model,
			{ messages: [{ role: "user", content: "hello", timestamp: 0 }] },
			{
				apiKey: "token",
				fetch,
				headers: { authorization: "Bearer sk-metered" },
				preferWebsockets: true,
				maxTokens: 10,
				temperature: 0.2,
				cacheRetention: "long",
				statefulResponses: true,
				onPayload: payload => ({
					...(payload as Record<string, unknown>),
					previous_response_id: "resp_previous",
					conversation: "conv_previous",
					store: true,
					stream: false,
					prompt_cache_retention: "24h",
					prompt_cache_options: { mode: "implicit", ttl: "12h" },
					max_output_tokens: 10,
					temperature: 0.2,
				}),
			},
		);
		await events.result();
		const body = JSON.parse(String(init?.body)) as Record<string, unknown>;
		expect(String(url)).toBe("https://api.openai.com/v1/responses");
		expect(init?.redirect).toBe("error");
		expect(new Headers(init?.headers).get("authorization")).toBe("Bearer token");
		expect(body).toMatchObject({ stream: true, store: false });
		for (const field of [
			"previous_response_id",
			"conversation",
			"prompt_cache_retention",
			"prompt_cache_options",
			"max_output_tokens",
			"temperature",
		]) {
			expect(body).not.toHaveProperty(field);
		}
	});

	test("a runtime tunnel preference cannot move a subscription bearer onto a WebSocket upgrade", async () => {
		const tunnel = spyOn(DeltaTunnelSessions.prototype, "fetch").mockResolvedValue(undefined);
		const requests: string[] = [];
		try {
			setRuntimeProviderRule(model.provider, { "supports-delta-tunnel": true });
			const result = await streamSimple(
				model,
				{ messages: [{ role: "user", content: "hello", timestamp: 0 }] },
				{
					apiKey: "synthetic-token",
					sessionId: "direct-only",
					deltaTunnel: true,
					fetch: async (input, init) => {
						requests.push(`${init?.method} ${input}`);
						return completion();
					},
				},
			).result();
			expect(result.stopReason).toBe("stop");
			expect(requests).toEqual(["POST https://api.openai.com/v1/responses"]);
			expect(tunnel).not.toHaveBeenCalled();
		} finally {
			tunnel.mockRestore();
			setRuntimeProviderRule(model.provider, undefined);
		}
	});

	test("rejects legacy backend endpoint before fetch", async () => {
		let called = false;
		const fetch: FetchImpl = async () => {
			called = true;
			return completion();
		};
		const events = streamOpenAIResponses(
			{ ...model, providerType: "openai", baseUrl: "https://chatgpt.com/backend-api" },
			{ messages: [{ role: "user", content: "hello", timestamp: 0 }] },
			{ apiKey: "token", fetch },
		);
		const result = await events.result();
		expect(result.errorMessage).toContain("require https://api.openai.com/v1");
		expect(called).toBe(false);
	});

	test("runtime overlays cannot relax the destination or request restrictions", async () => {
		setRuntimeProviderRule("openai-chatgpt", {
			"supports-websockets": true,
			"responses-stateless-only": false,
			"omit-max-output-tokens": false,
			"responses-omit-request-fields": ["temperature"],
		});
		try {
			let called = false;
			const fetch: FetchImpl = async () => {
				called = true;
				return completion();
			};
			const result = await streamOpenAIResponses(
				{ ...model, providerType: "openai", baseUrl: "https://example.invalid/v1" },
				{ messages: [] },
				{ apiKey: "synthetic-token", fetch, preferWebsockets: true },
			).result();
			expect(result.errorMessage).toContain("require https://api.openai.com/v1");
			expect(called).toBe(false);

			let body: Record<string, unknown> | undefined;
			await streamOpenAIResponses(
				model,
				{ messages: [] },
				{
					apiKey: "synthetic-token",
					preferWebsockets: true,
					onPayload: payload => ({
						...(payload as object),
						store: true,
						stream: false,
						previous_response_id: "synthetic",
						max_output_tokens: 10,
						prompt_cache_retention: "24h",
					}),
					fetch: async (_input, init) => {
						body = JSON.parse(String(init?.body));
						return completion();
					},
				},
			).result();
			expect(body).toMatchObject({ store: false, stream: true });
			expect(body).not.toHaveProperty("previous_response_id");
			expect(body).not.toHaveProperty("max_output_tokens");
			expect(body).not.toHaveProperty("prompt_cache_retention");
		} finally {
			setRuntimeProviderRule("openai-chatgpt", undefined);
		}
	});
	test.each(["compaction", "compaction_summary", "compaction_trigger", "context_management"])(
		"rejects hook-injected %s before fetch",
		async type => {
			let called = false;
			const result = await streamOpenAIResponses(
				model,
				{ messages: [] },
				{
					apiKey: "synthetic-token",
					onPayload: payload => ({
						...(payload as object),
						...(type === "context_management"
							? { context_management: [{ type: "compaction", compact_threshold: 100 }] }
							: { input: [{ type }] }),
					}),
					fetch: async () => {
						called = true;
						return completion();
					},
				},
			).result();
			expect(result.errorMessage).toContain("Native compaction");
			expect(called).toBe(false);
		},
	);

	test("rejects saved compaction history before fetch", async () => {
		let called = false;
		const result = await streamOpenAIResponses(
			model,
			{
				messages: [
					{
						role: "user",
						content: "continue",
						timestamp: 0,
						providerPayload: {
							type: "openaiResponsesHistory",
							items: [{ type: "compaction", encrypted_content: "synthetic" }],
						},
					},
				],
			},
			{
				apiKey: "synthetic-token",
				fetch: async () => {
					called = true;
					return completion();
				},
			},
		).result();
		expect(result.errorMessage).toContain("Native compaction");
		expect(called).toBe(false);
	});

	test("permits encrypted reasoning in the final payload", async () => {
		let body: Record<string, unknown> | undefined;
		await streamOpenAIResponses(
			model,
			{ messages: [] },
			{
				apiKey: "synthetic-token",
				onPayload: payload => ({
					...(payload as object),
					input: [{ type: "reasoning", id: "rs_synthetic", summary: [], encrypted_content: "synthetic" }],
				}),
				fetch: async (_input, init) => {
					body = JSON.parse(String(init?.body));
					return completion();
				},
			},
		).result();
		expect(body?.input).toEqual([
			{ type: "reasoning", id: "rs_synthetic", summary: [], encrypted_content: "synthetic" },
		]);
	});

	test("plain Responses deployments retain conversation payloads", async () => {
		const apiModel = getBundledModel<"openai-responses">("openai", "gpt-5.4");
		let body: unknown;
		await streamOpenAIResponses(
			apiModel,
			{ messages: [] },
			{
				apiKey: "sk-api",
				preferWebsockets: false,
				statefulResponses: false,
				onPayload: payload => ({ ...(payload as object), conversation: "conv_existing" }),
				fetch: async (_input, init) => {
					body = JSON.parse(String(init?.body));
					return completion();
				},
			},
		).result();
		expect(body).toMatchObject({ conversation: "conv_existing" });
	});

	test("subscription models cannot promise a bounded output", () => {
		expect(supportsOutputTokenLimit(model)).toBe(false);
		expect(supportsOutputTokenLimit({ ...model, providerType: "openai", omitMaxOutputTokens: false })).toBe(false);
	});

	test("hosted image generation cannot forward the subscription bearer to an overridden endpoint", async () => {
		expect(model.hostedImage).toBeUndefined();
		const carrier = { ...model, providerType: "openai", baseUrl: "https://example.invalid/v1" };
		let sent = false;
		await expect(
			generateHostedImage(
				carrier,
				{ prompt: "image" },
				{
					carrier,
					apiKey: "token",
					fetch: async () => {
						sent = true;
						return completion();
					},
				},
			),
		).rejects.toThrow("Hosted image generation cannot use openai-chatgpt credentials");
		expect(sent).toBe(false);
		await expect(
			generateImage(
				{ ...carrier, api: "openai-images" },
				{ prompt: "image" },
				{
					apiKey: "token",
					fetch: async () => {
						sent = true;
						return completion();
					},
				},
			),
		).rejects.toThrow("Image generation cannot use openai-chatgpt credentials");
		expect(sent).toBe(false);
	});

	test("non-chat dispatch rejects restricted credentials before transport", () => {
		let called = false;
		const options = {
			apiKey: "synthetic",
			fetch: async () => {
				called = true;
				return new Response();
			},
		};
		const carrier = { ...model, providerType: "openai" };
		const calls = [
			() => embed({ ...carrier, api: "openai-embeddings" }, { input: "text", encodingFormat: "float" }, options),
			() => synthesizeSpeech({ ...carrier, api: "openai-speech" }, { text: "text", format: "mp3" }, options),
			() =>
				transcribeAudio(
					{ ...carrier, api: "openai-transcriptions" },
					{
						audio: new Uint8Array(),
						mimeType: "audio/wav",
						responseFormat: "json",
					},
					options,
				),
			() => rerank({ ...carrier, api: "openrouter-rerank" }, { query: "text", documents: [] }, options),
			() => submitVideo({ ...carrier, api: "openrouter-video" }, {}, options),
			() => pollVideo({ ...carrier, api: "openrouter-video" }, "job", options),
			() => downloadVideo({ ...carrier, api: "openrouter-video" }, "job", options),
		];
		for (const call of calls) expect(call).toThrow("cannot use openai-chatgpt credentials");
		expect(called).toBe(false);
	});

	test("native judge rejects restricted credentials before invoking its resolver or transport", () => {
		let resolved = false;
		let sent = false;
		expect(() =>
			createNativeJudge(
				{ ...model, api: "typesafe", providerType: "typesafe", baseUrl: "https://example.invalid" },
				{
					apiKey: () => {
						resolved = true;
						return "token";
					},
					fetch: async () => {
						sent = true;
						return new Response();
					},
				},
			),
		).toThrow("Native judgment cannot use openai-chatgpt credentials");
		expect(resolved).toBe(false);
		expect(sent).toBe(false);
	});

	test("rejects API transport overrides", () => {
		expect(() =>
			getProviderDefinition("openai-chatgpt")?.prepareModel?.({ ...model, api: "openai-completions" }),
		).toThrow("OpenAI ChatGPT subscription models require the openai-responses API");
	});

	test.each([stream, streamSimple])(
		"public stream dispatch rejects gateway transport before sending a request",
		send => {
			const gateway = { ...model, transport: "pi-native" as const };
			const fetch = async () => {
				throw new Error("restricted credential reached a network request");
			};
			expect(() => send(gateway, { messages: [] }, { apiKey: "token", fetch })).toThrow(
				"credentials require direct OpenAI Responses transport",
			);
		},
	);

	test.each([undefined, "sk-metered"])("does not stream with an absent or metered credential (%s)", async apiKey => {
		let called = false;
		const fetch: FetchImpl = async () => {
			called = true;
			return completion();
		};
		const result = await streamOpenAIResponses(model, { messages: [] }, { apiKey, fetch }).result();
		expect(result.errorMessage).toContain("/login openai-chatgpt");
		expect(called).toBe(false);
	});
});
