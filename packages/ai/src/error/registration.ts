import { authPolicyFor } from "@oh-my-pi/pi-catalog/compat/auth";
import type { CompiledRegistrationError } from "@oh-my-pi/pi-catalog/compat/types";
import { toNumber } from "@oh-my-pi/pi-catalog/utils";
import { isRecord } from "@oh-my-pi/pi-utils";
import { readBoundedBody } from "@oh-my-pi/pi-utils/bounded-json";
import type { RawSseEvent } from "../types";
import type { OpenAIHttpError } from "./classes";
import { parseJsonBody } from "./rate-limit";
import { getShouldRetryFromHeaders } from "../utils/retry-after";

export const MAX_REGISTRATION_ERROR_BYTES = 64 * 1024;

/** The shared HTTP transport clones retryable errors before decoding them. Bound the body before either read. */
export async function boundRegistrationResponse(response: Response, signal: AbortSignal): Promise<Response> {
	if (response.status < 400 || !response.body) return response;
	const body = await readBoundedBody(response, MAX_REGISTRATION_ERROR_BYTES, { signal }).catch(() => null);
	signal.throwIfAborted();
	const headers = new Headers(response.headers);
	headers.delete("content-encoding");
	headers.delete("content-length");
	return new Response(body && !body.truncated ? body.bytes : null, { status: response.status, headers });
}

interface RegistrationFailureOptions {
	status?: number;
	headers?: Headers;
	requestId?: string;
	/** For rejecting an exact echo, never retained on the error. */
	accessToken: string;
	/** Discovery diagnostics can outlive the request. Do not store server prose in them. */
	discovery?: boolean;
}

export function registrationErrorRule(provider?: string, code?: string): CompiledRegistrationError | undefined {
	if (!provider || !code) return undefined;
	const rules = authPolicyFor(provider)?.registrationErrors;
	return rules && Object.hasOwn(rules, code) ? rules[code] : undefined;
}

export function isTerminalRegistrationError(message: { provider?: string; errorCode?: string }): boolean {
	const rule = registrationErrorRule(message.provider, message.errorCode);
	return rule !== undefined && rule.kind !== "unavailable" && rule.kind !== "rate-limit";
}

// Admission failures may be flat or use detail instead of error. A failed
// Responses event can carry the very same envelope under response.status_details.
function details(payload: unknown): {
	code?: string;
	type?: string;
	message?: unknown;
	param?: unknown;
	requestId?: unknown;
} {
	if (!isRecord(payload)) return {};
	const body = isRecord(payload.response) ? payload.response : payload;
	const statusDetails = isRecord(body.status_details) ? body.status_details : undefined;
	const error = body.error ?? statusDetails?.error ?? body.detail;
	const detail = isRecord(error) ? error : body;
	const code = detail.code ?? body.code ?? (typeof error === "string" ? error : undefined);
	return {
		code: typeof code === "string" ? code : undefined,
		type: typeof detail.type === "string" ? detail.type : undefined,
		message: detail.message ?? (typeof error === "string" ? error : undefined),
		param: detail.param,
		requestId: detail.request_id ?? body.request_id ?? payload.request_id,
	};
}

function recognizedCode(provider: string, fields: { code?: string; type?: string }): string | undefined {
	if (registrationErrorRule(provider, fields.code)) return fields.code;
	if (registrationErrorRule(provider, fields.type)) return fields.type;
	return undefined;
}

export function isRegistrationFailureEvent(event: unknown): boolean {
	return (
		isRecord(event) &&
		(event.type === "error" ||
			event.type === "response.failed" ||
			(isRecord(event.response) && event.response.status === "failed"))
	);
}

export function registrationErrorCode(provider: string, payload: unknown): string | undefined {
	return recognizedCode(provider, details(payload));
}

/** Raw observers run before the event decoder. Record the recognized code, never the original error frame. */
export function registrationDebugFrame(provider: string, frame: RawSseEvent): RawSseEvent {
	const payload = parseJsonBody(frame.data);
	if (frame.event !== "error" && frame.event !== "response.failed" && !isRegistrationFailureEvent(payload))
		return frame;
	const code = registrationErrorCode(provider, payload);
	const data = JSON.stringify({ type: "error", code });
	return { event: "error", data, raw: ["event: error", `data: ${data}`] };
}

const UNSAFE =
	/[\p{Cc}\p{Cf}]|(?:access|refresh|session|id|auth)[ _-]?token|bearer\b|(?:authorization|token|secret)["']?\s*[:=]|(?:api|private)[ _-]?key|password|client[ _-]?secret|cookie|sk-[\w-]+|eyJ[\w-]+\.[\w-]+|[a-z0-9_-]{48,}/iu;

function safeText(value: unknown, accessToken: string, limit: number): string | undefined {
	if (
		typeof value !== "string" ||
		value.length > limit ||
		UNSAFE.test(value) ||
		(accessToken && value.includes(accessToken))
	)
		return undefined;
	return value.trim() || undefined;
}

/** Let the usual Responses parameter negotiation see only ordinary validation errors. */
export function canRepairRegistrationRequest(provider: string, error: OpenAIHttpError, accessToken: string): boolean {
	if (error.status !== 400 && error.status !== 422) return false;
	const fields = details(error.captured.bodyJson);
	return !recognizedCode(provider, fields) && safeText(fields.message, accessToken, 512) !== undefined;
}

/** On a failed request expose only numeric usage observations, never arbitrary error headers. */
export function registrationQuotaHeaders(headers: Headers | undefined): Record<string, string> | undefined {
	if (!headers) return undefined;
	const snapshot: Record<string, string> = {};
	let hasUsage = false;
	for (const key of ["primary", "secondary"]) {
		for (const field of ["used-percent", "window-minutes", "reset-at", "reset-after-seconds"]) {
			const name = `x-codex-${key}-${field}`;
			const value = toNumber(headers.get(name));
			if (value === undefined || value < 0) continue;
			snapshot[name] = String(value);
			if (field === "used-percent") hasUsage = true;
		}
	}
	return hasUsage ? snapshot : undefined;
}

export function registrationHeaderId(headers: Headers | undefined, accessToken: string): string | undefined {
	if (!headers) return undefined;
	for (const name of ["x-request-id", "request-id", "openai-request-id"]) {
		const id = registrationRequestId(headers.get(name), accessToken);
		if (id) return id;
	}
	return undefined;
}

function registrationRequestId(value: unknown, accessToken: string): string | undefined {
	const id = safeText(value, accessToken, 128);
	return id && /^[\w-]+$/.test(id) ? id : undefined;
}

export class RegistrationError extends Error {
	readonly code?: string;
	readonly requestId?: string;
	readonly status?: number;
	readonly headers?: Headers;
	readonly transient: boolean;

	constructor(provider: string, payload: unknown, options: RegistrationFailureOptions) {
		const { status, headers, accessToken } = options;
		const fields = details(payload);
		const code = recognizedCode(provider, fields);
		const rule = registrationErrorRule(provider, code);
		const requestId =
			registrationHeaderId(headers, accessToken) ??
			registrationRequestId(fields.requestId, accessToken) ??
			options.requestId;
		const param = safeText(fields.param, accessToken, 96);
		const serverText = options.discovery ? undefined : safeText(fields.message, accessToken, 512);
		const fallback =
			status === 401 || status === 403
				? "ChatGPT authentication failed. Check the selected account and sign in again."
				: status === 429
					? "ChatGPT is rate limiting requests. Try again later."
					: status && status >= 500
						? "ChatGPT is temporarily unavailable. Try again later."
						: "The ChatGPT request failed.";
		let message = serverText && serverText !== code ? serverText : (rule?.message ?? fallback);
		if (rule?.kind === "request" && param && /^[a-zA-Z_][\w.[\]-]*$/.test(param)) {
			message += ` (parameter: ${param})`;
		}
		const usageUrl = rule?.kind === "quota" ? authPolicyFor(provider)?.manageUrl : undefined;
		if (usageUrl && !message.includes(usageUrl)) message += ` ${usageUrl}`;
		const labels = [status && `HTTP ${status}`, rule && code, requestId].filter(Boolean);
		super(labels.length ? `${message} [${labels.join(", ")}]` : message);
		this.name = "RegistrationError";
		this.status = status;
		this.code = code;
		this.requestId = requestId;
		this.transient = rule
			? rule.kind === "unavailable" || rule.kind === "rate-limit"
			: status === 429 || (status !== undefined && status >= 500);
		// Keep backoff instructions only. Never attach a request, raw body or sensitive headers.
		if (headers && this.transient) {
			this.headers = new Headers();
			const retry = getShouldRetryFromHeaders(headers);
			if (retry !== undefined) this.headers.set("x-should-retry", String(retry));
			for (const name of ["retry-after", "retry-after-ms"]) {
				const value = safeText(headers.get(name), accessToken, 64);
				if (value) this.headers.set(name, value);
			}
		}
	}
}
