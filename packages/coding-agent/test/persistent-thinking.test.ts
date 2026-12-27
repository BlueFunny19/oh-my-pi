import { describe, expect, it } from "bun:test";
import type { Context, Model, SimpleStreamOptions, UserMessage } from "@oh-my-pi/pi-ai";
import { buildTransformedCodexRequestBody } from "@oh-my-pi/pi-ai/providers/openai-codex-responses";
import { buildParams } from "@oh-my-pi/pi-ai/providers/openai-responses";
import { parseChatGPTModels } from "@oh-my-pi/pi-catalog/discovery/chatgpt";
import { Effort } from "@oh-my-pi/pi-catalog/effort";
import { getBundledModel } from "@oh-my-pi/pi-catalog/models";
import { PersistentThinking } from "@oh-my-pi/pi-coding-agent/session/persistent-thinking";

const model = getBundledModel<"openai-codex-responses">("openai-codex", "gpt-6.3-astra");
const persistent = { reasoning: Effort.Persistent, sessionId: "root" } satisfies SimpleStreamOptions;
const start = Date.UTC(2026, 11, 10, 4);
const hour = 3_600_000;
const user = (timestamp: number): UserMessage => ({ role: "user", timestamp, content: "Keep watching the deployment" });
const first: Context = { messages: [user(start)] };
const extended: Context = { messages: [...first.messages, user(start + 1_000)] };

function times(context: Context): string[] {
	return context.messages.flatMap(message => {
		if (message.role !== "developer" || typeof message.content !== "string") return [];
		return message.content.match(/\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z/g) ?? [];
	});
}

describe("Persistent turn controls", () => {
	it("tags distinct Codex instructions and budget, keeping the first configuration across retries and renewals", async () => {
		const mode = new PersistentThinking({ root: true });
		const options = { ...persistent, providerSessionState: new Map() };
		const send = (context: Context, now: number) =>
			buildTransformedCodexRequestBody(model, mode.transform(context, model, options, start, now), options);
		const initial = await send(first, start);
		const instructions = {
			role: "developer",
			internal_chat_message_metadata_passthrough: { content_item_kinds: ["persistent_mode.instructions"] },
		};
		const budget = {
			role: "developer",
			internal_chat_message_metadata_passthrough: { content_item_kinds: ["persistent_mode.turn_budget"] },
		};
		const update = { type: "configuration_update", reasoning: { effort: "disabled" } };
		const input = initial.input!;
		expect(input).toContainEqual(expect.objectContaining(instructions));
		expect(input).toContainEqual(
			expect.objectContaining({
				...budget,
				content: [{ type: "input_text", text: expect.stringContaining("2026-12-11T04:00:00.000Z") }],
			}),
		);
		expect(input).toContainEqual(update);
		expect((await send(first, start + 3000)).input).toEqual(input);
		const renewed = (await send(extended, start + 13 * hour)).input!;
		expect(renewed.slice(0, input.length)).toEqual(input);
		const added = renewed.slice(input.length);
		expect(added).toContainEqual(expect.objectContaining(budget));
		expect(added).not.toContainEqual(expect.objectContaining(instructions));
		expect(added).not.toContainEqual(update);
	});

	it("sends marked SIWC instructions once and renews the marked budget without configuration updates", () => {
		const astra = parseChatGPTModels("openai-chatgpt", {
			models: [
				{
					visibility: "list",
					slug: "gpt-6.3-astra",
					supported_reasoning_levels: ["high", "max"],
					model_messages: { persistent_turn_budget: { budget_seconds: 120, refresh_interval_seconds: 60 } },
				},
			],
		})![0]!;
		const mode = new PersistentThinking({ root: true });
		const initial = mode.transform(first, astra, persistent, start, start);
		const next = mode.transform(extended, astra, persistent, start, start + 60_000);
		expect(times(initial)).toEqual(["2026-12-10T04:00:00.000Z", "2026-12-10T04:02:00.000Z"]);
		expect(times(next).at(-1)).toBe("2026-12-10T04:03:00.000Z");
		const { params } = buildParams(astra, initial, persistent, undefined);
		const control = (kind: string) => ({
			role: "developer",
			type: "message",
			internal_chat_message_metadata_passthrough: { content_item_kinds: [`persistent_mode.${kind}`] },
		});
		expect(params.reasoning).toMatchObject({ effort: "disabled", context: "all_turns" });
		expect(params.input).toMatchObject([{ role: "user" }, control("instructions"), control("turn_budget")]);
		const renewed = buildParams(astra, next, persistent, undefined).params.input!;
		expect(renewed.slice(0, 3)).toEqual(params.input!);
		expect(renewed.slice(3)).toMatchObject([
			{ role: "user" },
			{
				...control("turn_budget"),
				content: [{ type: "input_text", text: expect.stringContaining("2026-12-10T04:03:00.000Z") }],
			},
		]);
	});

	it("keeps retries and earlier requests byte-stable, renews from the actual wake, and restores the deadline after compaction", () => {
		const mode = new PersistentThinking({ root: true });
		const send = (context: Context, now: number) => mode.transform(context, model, persistent, start, now);
		const initial = send(first, start + 500);
		expect(times(initial)).toEqual(["2026-12-10T04:00:00.500Z", "2026-12-11T04:00:00.000Z"]);
		expect(send(first, start + 3_000)).toEqual(initial);
		const next = send(extended, start + 11 * hour);
		expect(next.messages.slice(0, initial.messages.length)).toEqual(initial.messages);
		expect(mode.replayPrefix(extended.messages, 2, model)).toEqual([...initial.messages, extended.messages[1]!]);
		expect(times(next)).toEqual([...times(initial), "2026-12-10T15:00:00.000Z"]);
		const wake = start + 26 * hour;
		const renewed = send({ messages: [...extended.messages, user(wake)] }, wake);
		expect(times(renewed)).toEqual([...times(next), "2026-12-11T06:00:00.000Z", "2026-12-12T06:00:00.000Z"]);
		const compacted = send({ messages: [user(wake)] }, wake + 1_000);
		expect(times(compacted)).toEqual(["2026-12-11T06:00:01.000Z", "2026-12-12T06:00:00.000Z"]);
		expect(first.messages).toEqual([user(start)]);
	});

	it("honors a fixed catalog budget across requests and gives a new run a fresh deadline", () => {
		const mode = new PersistentThinking({ root: true });
		const fixed: Model = { ...model, persistentTurnBudget: { budgetSeconds: 30 } };
		const initial = mode.transform(first, fixed, persistent, start, start);
		expect(times(initial).at(-1)).toBe("2026-12-10T04:00:30.000Z");
		const late = mode.transform(extended, fixed, persistent, start, start + hour);
		expect(times(late)).toEqual([...times(initial), "2026-12-10T05:00:00.000Z"]);
		const next = mode.transform(extended, fixed, persistent, start + hour, start + hour);
		expect(times(next).at(-1)).toBe("2026-12-10T05:00:30.000Z");
	});

	it("never extends the runtime deadline or grants a subagent an independent time budget", () => {
		const root = new PersistentThinking({ root: true, deadline: start + 5_000 });
		const child = new PersistentThinking({ root: false });
		expect(times(root.transform(first, model, persistent, start, start))).toEqual([
			"2026-12-10T04:00:00.000Z",
			"2026-12-10T04:00:05.000Z",
		]);
		expect(times(child.transform(first, model, persistent, start, start))).toEqual(["2026-12-10T04:00:00.000Z"]);
	});

	it("retires an active mode once and does not leak clocks into unsupported models or a new session", () => {
		const mode = new PersistentThinking({ root: true });
		const ordinary = { ...persistent, reasoning: Effort.Max };
		expect(mode.transform(first, model, ordinary, start, start)).toBe(first);
		expect(mode.transform(first, model, { ...persistent, forceReasoningOff: true }, start, start)).toBe(first);
		const initial = mode.transform(first, model, persistent, start, start);
		const off = mode.transform(extended, model, ordinary, start, start + hour);
		expect(off.messages.slice(0, initial.messages.length)).toEqual(initial.messages);
		expect(off.messages.slice(initial.messages.length)).toMatchObject([
			extended.messages[1]!,
			{ role: "developer", persistentControl: "disabled" },
		]);
		expect(times(off)).toEqual(times(initial));
		expect(mode.transform(extended, model, ordinary, start, start + 2 * hour)).toEqual(off);
		expect(mode.transform(first, model, { ...ordinary, sessionId: "other" }, start, start)).toBe(first);
		const unsupported = getBundledModel("openai-codex", "gpt-6.2-astra");
		expect(mode.transform(first, unsupported, persistent, start, start)).toBe(first);
	});

	it("resends the sent controls when the conversation continues as a fork, a cut fork, or a clone", () => {
		const mode = new PersistentThinking({ root: true });
		mode.transform(first, model, persistent, start, start);
		const sent = mode.transform(extended, model, persistent, start, start + hour);
		const followUp: Context = { messages: [...extended.messages, user(start + 2 * hour)] };
		const prefix = (context: Context) => context.messages.slice(0, sent.messages.length);

		// A fork continues the transcript under a new provider session id.
		const forked = new PersistentThinking({ root: true });
		forked.inherit(mode, "root");
		forked.rekey("root", "fork");
		expect(
			prefix(forked.transform(followUp, model, { ...persistent, sessionId: "fork" }, start, start + 2 * hour)),
		).toEqual(sent.messages);

		// A clone (`/tan`) starts from the source's controls under its own id.
		const clone = new PersistentThinking({ root: true });
		clone.inherit(mode, "clone");
		expect(
			prefix(clone.transform(followUp, model, { ...persistent, sessionId: "clone" }, start, start + 2 * hour)),
		).toEqual(sent.messages);

		// A side request after a branch switch, before the next main turn, replays the still-anchored controls.
		const switched: Context = { messages: [first.messages[0]!, user(start + 7_000), user(start + 8_000)] };
		const side = mode.replaySideTurn(switched, 2, model, "root");
		expect(side.messages.slice(0, 2)).toEqual([first.messages[0]!, sent.messages[1]!]);

		// A cut fork keeps the controls its remaining history still anchors.
		const cut = new PersistentThinking({ root: true });
		cut.inherit(mode, "root");
		const rewritten: Context = { messages: [first.messages[0]!, user(start + 5_000)] };
		const afterCut = cut.transform(rewritten, model, persistent, start, start + 3 * hour);
		const firstControl = sent.messages[1]!;
		expect(afterCut.messages.slice(0, 2)).toEqual([first.messages[0]!, firstControl]);
	});
});
