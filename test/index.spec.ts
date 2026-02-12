import { createExecutionContext, env, SELF, waitOnExecutionContext } from "cloudflare:test";
import { describe, expect, it } from "vitest";

import worker, {
  buildAiInput,
  buildCompletionResponse,
  buildCorsHeaders,
  buildErrorResponse,
  buildJsonResponse,
  buildModelList,
  handleChatCompletions,
  handleHealth,
  handleListModels,
  handleOptions,
  hashMessages,
  isAllowedOrigin,
  isSupportedModel,
  isChatMessage,
  isChatMessageArray,
  isNumber,
  isRecord,
  isString,
  resolveModel,
  toRoleScopedInput,
} from "../src/index";
import type { ChatMessage } from "../src/index";

const IncomingRequest = Request<unknown, IncomingRequestCfProperties>;

interface ErrorBody {
  error: { message: string; type: string; code: string | null };
}

interface StatusBody {
  status: string;
}

interface ModelListBody {
  object: string;
  data: Array<{ id: string }>;
}

const parseJson = async <T>(response: Response): Promise<T> => {
  const text = await response.text();
  const parsed: unknown = JSON.parse(text);
  return parsed as T;
};

// ─── Type Guard Tests ───

describe("isChatMessage", () => {
  it("returns true for valid message", () => {
    expect(isChatMessage({ role: "user", content: "hello" })).toBe(true);
  });

  it("returns true for message with extra fields", () => {
    expect(isChatMessage({ role: "user", content: "hello", extra: 123 })).toBe(true);
  });

  it("returns false for null", () => {
    expect(isChatMessage(null)).toBe(false);
  });

  it("returns false for undefined", () => {
    expect(isChatMessage(undefined)).toBe(false);
  });

  it("returns false for string", () => {
    expect(isChatMessage("hello")).toBe(false);
  });

  it("returns false for number", () => {
    expect(isChatMessage(42)).toBe(false);
  });

  it("returns false for missing role", () => {
    expect(isChatMessage({ content: "hello" })).toBe(false);
  });

  it("returns false for missing content", () => {
    expect(isChatMessage({ role: "user" })).toBe(false);
  });

  it("returns false for numeric role", () => {
    expect(isChatMessage({ role: 123, content: "hello" })).toBe(false);
  });

  it("returns false for numeric content", () => {
    expect(isChatMessage({ role: "user", content: 123 })).toBe(false);
  });

  it("returns false for empty object", () => {
    expect(isChatMessage({})).toBe(false);
  });
});

describe("isChatMessageArray", () => {
  it("returns true for array with one valid message", () => {
    expect(isChatMessageArray([{ role: "user", content: "hello" }])).toBe(true);
  });

  it("returns true for array with multiple valid messages", () => {
    expect(
      isChatMessageArray([
        { role: "system", content: "you are helpful" },
        { role: "user", content: "hello" },
      ]),
    ).toBe(true);
  });

  it("returns false for empty array", () => {
    expect(isChatMessageArray([])).toBe(false);
  });

  it("returns false for non-array", () => {
    expect(isChatMessageArray("hello")).toBe(false);
  });

  it("returns false for null", () => {
    expect(isChatMessageArray(null)).toBe(false);
  });

  it("returns false for array with invalid messages", () => {
    expect(isChatMessageArray([{ role: "user" }])).toBe(false);
  });

  it("returns false if any message is invalid", () => {
    expect(isChatMessageArray([{ role: "user", content: "hello" }, { role: "user" }])).toBe(false);
  });
});

describe("isString", () => {
  it("returns true for string", () => {
    expect(isString("hello")).toBe(true);
  });

  it("returns true for empty string", () => {
    expect(isString("")).toBe(true);
  });

  it("returns false for number", () => {
    expect(isString(42)).toBe(false);
  });

  it("returns false for null", () => {
    expect(isString(null)).toBe(false);
  });

  it("returns false for undefined", () => {
    expect(isString(undefined)).toBe(false);
  });
});

describe("isNumber", () => {
  it("returns true for number", () => {
    expect(isNumber(42)).toBe(true);
  });

  it("returns true for zero", () => {
    expect(isNumber(0)).toBe(true);
  });

  it("returns true for float", () => {
    expect(isNumber(0.5)).toBe(true);
  });

  it("returns false for string", () => {
    expect(isNumber("42")).toBe(false);
  });

  it("returns false for null", () => {
    expect(isNumber(null)).toBe(false);
  });

  it("returns false for undefined", () => {
    expect(isNumber(undefined)).toBe(false);
  });
});

describe("isSupportedModel", () => {
  it("returns true for a known text generation model", () => {
    expect(isSupportedModel("@cf/qwen/qwen3-30b-a3b-fp8")).toBe(true);
  });

  it("returns true for another known model", () => {
    expect(isSupportedModel("@cf/meta/llama-3-8b-instruct")).toBe(true);
  });

  it("returns false for unknown model", () => {
    expect(isSupportedModel("@hf/thebloke/llama-2-13b-chat-awq")).toBe(false);
  });

  it("returns false for alias string", () => {
    expect(isSupportedModel("qwen3-30b")).toBe(false);
  });

  it("returns false for empty string", () => {
    expect(isSupportedModel("")).toBe(false);
  });
});

// ─── Pure Function Tests ───

describe("isAllowedOrigin", () => {
  it("allows chrome extension origins", () => {
    expect(isAllowedOrigin("chrome-extension://abc123")).toBe(true);
  });

  it("allows moz extension origins", () => {
    expect(isAllowedOrigin("moz-extension://abc123")).toBe(true);
  });

  it("rejects https origins", () => {
    expect(isAllowedOrigin("https://evil.com")).toBe(false);
  });

  it("rejects null origin", () => {
    expect(isAllowedOrigin(null)).toBe(false);
  });

  it("rejects empty string", () => {
    expect(isAllowedOrigin("")).toBe(false);
  });
});

describe("buildCorsHeaders", () => {
  it("includes origin for allowed extension origins", () => {
    const headers = buildCorsHeaders("chrome-extension://abc123");
    expect(headers["Access-Control-Allow-Origin"]).toBe("chrome-extension://abc123");
  });

  it("sets empty origin for disallowed origins", () => {
    const headers = buildCorsHeaders("https://evil.com");
    expect(headers["Access-Control-Allow-Origin"]).toBe("");
  });

  it("sets empty origin for null", () => {
    const headers = buildCorsHeaders(null);
    expect(headers["Access-Control-Allow-Origin"]).toBe("");
  });

  it("includes required CORS headers", () => {
    const headers = buildCorsHeaders(null);
    expect(headers["Access-Control-Allow-Methods"]).toBe("POST, OPTIONS");
    expect(headers["Access-Control-Allow-Headers"]).toBe("Content-Type, Authorization");
    expect(headers["Access-Control-Max-Age"]).toBe("86400");
  });
});

describe("resolveModel", () => {
  it("returns default model for undefined", () => {
    expect(resolveModel(undefined)).toBe("@cf/qwen/qwen3-30b-a3b-fp8");
  });

  it("returns default model for empty string", () => {
    expect(resolveModel("")).toBe("@cf/qwen/qwen3-30b-a3b-fp8");
  });

  it("resolves known alias", () => {
    expect(resolveModel("llama-4-scout")).toBe("@cf/meta/llama-4-scout-17b-16e-instruct");
  });

  it("resolves qwen3-30b alias", () => {
    expect(resolveModel("qwen3-30b")).toBe("@cf/qwen/qwen3-30b-a3b-fp8");
  });

  it("resolves gemma-3-12b alias", () => {
    expect(resolveModel("gemma-3-12b")).toBe("@cf/google/gemma-3-12b-it");
  });

  it("passes through known text generation model names", () => {
    expect(resolveModel("@cf/meta/llama-3-8b-instruct")).toBe("@cf/meta/llama-3-8b-instruct");
  });

  it("returns default for unknown full model name", () => {
    expect(resolveModel("@hf/thebloke/llama-2-13b-chat-awq")).toBe("@cf/qwen/qwen3-30b-a3b-fp8");
  });

  it("returns default for unknown alias", () => {
    expect(resolveModel("unknown-model")).toBe("@cf/qwen/qwen3-30b-a3b-fp8");
  });
});

describe("hashMessages", () => {
  it("produces consistent hash for same messages", async () => {
    const messages: ChatMessage[] = [{ role: "user", content: "hello" }];
    const hash1 = await hashMessages(messages);
    const hash2 = await hashMessages(messages);
    expect(hash1).toBe(hash2);
  });

  it("produces different hashes for different messages", async () => {
    const hash1 = await hashMessages([{ role: "user", content: "hello" }]);
    const hash2 = await hashMessages([{ role: "user", content: "world" }]);
    expect(hash1).not.toBe(hash2);
  });

  it("returns a 64-char hex string", async () => {
    const hash = await hashMessages([{ role: "user", content: "test" }]);
    expect(hash).toMatch(/^[0-9a-f]{64}$/);
  });
});

describe("toRoleScopedInput", () => {
  it("converts messages to RoleScopedChatInput format", () => {
    const messages: ChatMessage[] = [
      { role: "system", content: "you are helpful" },
      { role: "user", content: "hello" },
    ];
    const result = toRoleScopedInput(messages);
    expect(result).toEqual([
      { role: "system", content: "you are helpful" },
      { role: "user", content: "hello" },
    ]);
  });

  it("handles empty array", () => {
    expect(toRoleScopedInput([])).toEqual([]);
  });
});

describe("buildCompletionResponse", () => {
  it("creates valid ChatCompletionResponse structure", () => {
    const usage: UsageTags = { prompt_tokens: 10, completion_tokens: 20, total_tokens: 30 };
    const response = buildCompletionResponse("Hello!", "@cf/qwen/qwen3-30b-a3b-fp8", usage);

    expect(response.object).toBe("chat.completion");
    expect(response.model).toBe("@cf/qwen/qwen3-30b-a3b-fp8");
    expect(response.choices).toHaveLength(1);
    expect(response.choices[0].index).toBe(0);
    expect(response.choices[0].message.role).toBe("assistant");
    expect(response.choices[0].message.content).toBe("Hello!");
    expect(response.choices[0].finish_reason).toBe("stop");
    expect(response.usage).toEqual(usage);
    expect(response.id).toMatch(/^chatcmpl-/);
    expect(response.created).toBeGreaterThan(0);
  });
});

describe("buildModelList", () => {
  it("returns list object with model entries", () => {
    const list = buildModelList();
    expect(list.object).toBe("list");
    expect(list.data.length).toBeGreaterThan(0);
  });

  it("includes qwen3-30b alias", () => {
    const list = buildModelList();
    const qwen = list.data.find((m) => m.id === "qwen3-30b");
    expect(qwen).toBeDefined();
    expect(qwen?.owned_by).toBe("cloudflare");
    expect(qwen?._workers_ai_model).toBe("@cf/qwen/qwen3-30b-a3b-fp8");
  });

  it("all entries have correct shape", () => {
    const list = buildModelList();
    for (const model of list.data) {
      expect(model.object).toBe("model");
      expect(typeof model.id).toBe("string");
      expect(typeof model._workers_ai_model).toBe("string");
    }
  });
});

describe("buildJsonResponse", () => {
  it("creates a JSON response with correct content type", async () => {
    const response = buildJsonResponse({ foo: "bar" }, 200, null);
    expect(response.headers.get("Content-Type")).toBe("application/json");
    expect(response.status).toBe(200);
    const body = await parseJson<Record<string, unknown>>(response);
    expect(body).toEqual({ foo: "bar" });
  });

  it("includes extra headers", async () => {
    const response = buildJsonResponse({}, 200, null, { "X-Custom": "value" });
    expect(response.headers.get("X-Custom")).toBe("value");
  });
});

describe("buildErrorResponse", () => {
  it("creates error response with correct structure", async () => {
    const response = buildErrorResponse("test error", 400, null);
    expect(response.status).toBe(400);
    const body = await parseJson<ErrorBody>(response);
    expect(body.error.message).toBe("test error");
    expect(body.error.type).toBe("invalid_request_error");
    expect(body.error.code).toBeNull();
  });

  it("supports custom type and code", async () => {
    const response = buildErrorResponse("fail", 502, null, "api_error", "model_error");
    const body = await parseJson<ErrorBody>(response);
    expect(body.error.type).toBe("api_error");
    expect(body.error.code).toBe("model_error");
  });
});

describe("buildAiInput", () => {
  it("includes messages", () => {
    const messages: ChatMessage[] = [{ role: "user", content: "hi" }];
    const input = buildAiInput(messages, { messages });
    expect(input.messages).toEqual([{ role: "user", content: "hi" }]);
  });

  it("includes optional numeric parameters when present", () => {
    const messages: ChatMessage[] = [{ role: "user", content: "hi" }];
    const input = buildAiInput(messages, {
      messages,
      temperature: 0.7,
      max_tokens: 100,
      top_p: 0.9,
      frequency_penalty: 0.5,
      presence_penalty: 0.5,
    });
    expect(input.temperature).toBe(0.7);
    expect(input.max_tokens).toBe(100);
    expect(input.top_p).toBe(0.9);
    expect(input.frequency_penalty).toBe(0.5);
    expect(input.presence_penalty).toBe(0.5);
  });

  it("omits optional parameters when not provided", () => {
    const messages: ChatMessage[] = [{ role: "user", content: "hi" }];
    const input = buildAiInput(messages, { messages });
    expect(input.temperature).toBeUndefined();
    expect(input.max_tokens).toBeUndefined();
    expect(input.top_p).toBeUndefined();
    expect(input.frequency_penalty).toBeUndefined();
    expect(input.presence_penalty).toBeUndefined();
  });
});

// ─── Route Handler Tests ───

describe("handleOptions", () => {
  it("returns 204 with CORS headers for extension origin", () => {
    const request = new IncomingRequest("https://example.com/v1/chat/completions", {
      method: "OPTIONS",
      headers: { Origin: "chrome-extension://abc123" },
    });
    const response = handleOptions(request);
    expect(response.status).toBe(204);
    expect(response.headers.get("Access-Control-Allow-Origin")).toBe("chrome-extension://abc123");
  });
});

describe("handleHealth", () => {
  it("returns 200 with ok status", async () => {
    const response = handleHealth(null);
    expect(response.status).toBe(200);
    const body = await parseJson<StatusBody>(response);
    expect(body.status).toBe("ok");
  });
});

describe("handleListModels", () => {
  it("returns model list", async () => {
    const response = handleListModels(null);
    expect(response.status).toBe(200);
    const body = await parseJson<ModelListBody>(response);
    expect(body.object).toBe("list");
    expect(body.data.length).toBeGreaterThan(0);
  });
});

// ─── Integration Tests (via worker.fetch) ───

describe("worker routing", () => {
  it("returns health on GET /", async () => {
    const request = new IncomingRequest("https://example.com/");
    const ctx = createExecutionContext();
    const response = await worker.fetch(request, env, ctx);
    await waitOnExecutionContext(ctx);
    expect(response.status).toBe(200);
    const body = await parseJson<StatusBody>(response);
    expect(body.status).toBe("ok");
  });

  it("returns health on GET /health", async () => {
    const request = new IncomingRequest("https://example.com/health");
    const ctx = createExecutionContext();
    const response = await worker.fetch(request, env, ctx);
    await waitOnExecutionContext(ctx);
    expect(response.status).toBe(200);
  });

  it("returns 404 for unknown routes", async () => {
    const request = new IncomingRequest("https://example.com/unknown");
    const ctx = createExecutionContext();
    const response = await worker.fetch(request, env, ctx);
    await waitOnExecutionContext(ctx);
    expect(response.status).toBe(404);
  });

  it("handles OPTIONS preflight", async () => {
    const request = new IncomingRequest("https://example.com/v1/chat/completions", {
      method: "OPTIONS",
      headers: { Origin: "chrome-extension://test" },
    });
    const ctx = createExecutionContext();
    const response = await worker.fetch(request, env, ctx);
    await waitOnExecutionContext(ctx);
    expect(response.status).toBe(204);
  });

  it("returns model list on GET /v1/models", async () => {
    const request = new IncomingRequest("https://example.com/v1/models");
    const ctx = createExecutionContext();
    const response = await worker.fetch(request, env, ctx);
    await waitOnExecutionContext(ctx);
    expect(response.status).toBe(200);
    const body = await parseJson<ModelListBody>(response);
    expect(body.object).toBe("list");
  });

  it("returns 400 for invalid JSON on POST /v1/chat/completions", async () => {
    const request = new IncomingRequest("https://example.com/v1/chat/completions", {
      method: "POST",
      body: "not json",
      headers: { "Content-Type": "application/json" },
    });
    const ctx = createExecutionContext();
    const response = await worker.fetch(request, env, ctx);
    await waitOnExecutionContext(ctx);
    expect(response.status).toBe(400);
    const body = await parseJson<ErrorBody>(response);
    expect(body.error.message).toContain("Invalid JSON");
  });

  it("returns 400 for missing messages", async () => {
    const request = new IncomingRequest("https://example.com/v1/chat/completions", {
      method: "POST",
      body: JSON.stringify({ model: "qwen3-30b" }),
      headers: { "Content-Type": "application/json" },
    });
    const ctx = createExecutionContext();
    const response = await worker.fetch(request, env, ctx);
    await waitOnExecutionContext(ctx);
    expect(response.status).toBe(400);
    const body = await parseJson<ErrorBody>(response);
    expect(body.error.message).toContain("messages is required");
  });

  it("returns 400 for empty messages array", async () => {
    const request = new IncomingRequest("https://example.com/v1/chat/completions", {
      method: "POST",
      body: JSON.stringify({ messages: [] }),
      headers: { "Content-Type": "application/json" },
    });
    const ctx = createExecutionContext();
    const response = await worker.fetch(request, env, ctx);
    await waitOnExecutionContext(ctx);
    expect(response.status).toBe(400);
  });

  it("returns 400 for invalid messages (missing content)", async () => {
    const request = new IncomingRequest("https://example.com/v1/chat/completions", {
      method: "POST",
      body: JSON.stringify({ messages: [{ role: "user" }] }),
      headers: { "Content-Type": "application/json" },
    });
    const ctx = createExecutionContext();
    const response = await worker.fetch(request, env, ctx);
    await waitOnExecutionContext(ctx);
    expect(response.status).toBe(400);
  });

  it("returns 400 for stream: true", async () => {
    const request = new IncomingRequest("https://example.com/v1/chat/completions", {
      method: "POST",
      body: JSON.stringify({
        messages: [{ role: "user", content: "hi" }],
        stream: true,
      }),
      headers: { "Content-Type": "application/json" },
    });
    const ctx = createExecutionContext();
    const response = await worker.fetch(request, env, ctx);
    await waitOnExecutionContext(ctx);
    expect(response.status).toBe(400);
    const body = await parseJson<ErrorBody>(response);
    expect(body.error.code).toBe("unsupported_stream");
  });

  it("rejects non-extension origins in CORS for OPTIONS", async () => {
    const request = new IncomingRequest("https://example.com/v1/chat/completions", {
      method: "OPTIONS",
      headers: { Origin: "https://evil.com" },
    });
    const ctx = createExecutionContext();
    const response = await worker.fetch(request, env, ctx);
    await waitOnExecutionContext(ctx);
    expect(response.headers.get("Access-Control-Allow-Origin")).toBe("");
  });

  it("allows moz-extension origins in CORS", async () => {
    const request = new IncomingRequest("https://example.com/v1/chat/completions", {
      method: "OPTIONS",
      headers: { Origin: "moz-extension://abc123" },
    });
    const ctx = createExecutionContext();
    const response = await worker.fetch(request, env, ctx);
    await waitOnExecutionContext(ctx);
    expect(response.headers.get("Access-Control-Allow-Origin")).toBe("moz-extension://abc123");
  });
});

// ─── SELF Integration Tests ───

describe("SELF integration", () => {
  it("health check via SELF", async () => {
    const response = await SELF.fetch("https://example.com/");
    expect(response.status).toBe(200);
    const body = await parseJson<StatusBody>(response);
    expect(body.status).toBe("ok");
  });

  it("model list via SELF", async () => {
    const response = await SELF.fetch("https://example.com/v1/models");
    expect(response.status).toBe(200);
  });

  it("404 via SELF", async () => {
    const response = await SELF.fetch("https://example.com/nonexistent");
    expect(response.status).toBe(404);
  });
});

// ─── isRecord Tests ───

describe("isRecord", () => {
  it("returns true for plain object", () => {
    expect(isRecord({ a: 1 })).toBe(true);
  });

  it("returns true for empty object", () => {
    expect(isRecord({})).toBe(true);
  });

  it("returns true for array (arrays are objects)", () => {
    expect(isRecord([])).toBe(true);
  });

  it("returns false for null", () => {
    expect(isRecord(null)).toBe(false);
  });

  it("returns false for undefined", () => {
    expect(isRecord(undefined)).toBe(false);
  });

  it("returns false for string", () => {
    expect(isRecord("hello")).toBe(false);
  });

  it("returns false for number", () => {
    expect(isRecord(42)).toBe(false);
  });

  it("returns false for boolean", () => {
    expect(isRecord(true)).toBe(false);
  });
});

// ─── KV Cache and AI Call Tests ───

interface ChatCompletionResponseBody {
  id: string;
  object: string;
  model: string;
  choices: Array<{ message: { content: string } }>;
  usage: { prompt_tokens: number; completion_tokens: number; total_tokens: number };
}

describe("handleChatCompletions with KV cache", () => {
  it("returns cached response on KV cache hit", async () => {
    const messages = [{ role: "user", content: "cached-test-message" }];
    const cacheKey = await hashMessages(messages);
    const cachedResponse = JSON.stringify({
      id: "chatcmpl-cached",
      object: "chat.completion",
      created: 1000,
      model: "@cf/qwen/qwen3-30b-a3b-fp8",
      choices: [
        { index: 0, message: { role: "assistant", content: "cached!" }, finish_reason: "stop" },
      ],
      usage: { prompt_tokens: 5, completion_tokens: 10, total_tokens: 15 },
    });

    // Pre-populate KV cache
    await env.SUMMARY_KV.put(cacheKey, cachedResponse);

    const request = new IncomingRequest("https://example.com/v1/chat/completions", {
      method: "POST",
      body: JSON.stringify({ messages }),
      headers: { "Content-Type": "application/json" },
    });
    const ctx = createExecutionContext();
    const response = await worker.fetch(request, env, ctx);
    await waitOnExecutionContext(ctx);

    expect(response.status).toBe(200);
    expect(response.headers.get("X-Cache")).toBe("HIT");
    const body = await parseJson<ChatCompletionResponseBody>(response);
    expect(body.id).toBe("chatcmpl-cached");
    expect(body.choices[0].message.content).toBe("cached!");
  });

  it("returns 502 when AI binding throws", async () => {
    const messages = [{ role: "user", content: "unique-uncached-message-for-ai-error" }];

    const request = new IncomingRequest("https://example.com/v1/chat/completions", {
      method: "POST",
      body: JSON.stringify({ messages }),
      headers: { "Content-Type": "application/json" },
    });
    const ctx = createExecutionContext();
    const response = await worker.fetch(request, env, ctx);
    await waitOnExecutionContext(ctx);

    // env.AI is not a real AI binding in tests, so it should throw
    expect(response.status).toBe(502);
    const body = await parseJson<ErrorBody>(response);
    expect(body.error.type).toBe("api_error");
    expect(body.error.code).toBe("model_error");
  });

  it("returns CORS headers on cached response", async () => {
    const messages = [{ role: "user", content: "cors-cache-test" }];
    const cacheKey = await hashMessages(messages);
    await env.SUMMARY_KV.put(cacheKey, JSON.stringify({ dummy: true }));

    const request = new IncomingRequest("https://example.com/v1/chat/completions", {
      method: "POST",
      body: JSON.stringify({ messages }),
      headers: {
        "Content-Type": "application/json",
        "Origin": "chrome-extension://test123",
      },
    });
    const ctx = createExecutionContext();
    const response = await worker.fetch(request, env, ctx);
    await waitOnExecutionContext(ctx);

    expect(response.headers.get("X-Cache")).toBe("HIT");
    expect(response.headers.get("Access-Control-Allow-Origin")).toBe("chrome-extension://test123");
  });

  it("returns error message from Error instance on AI failure", async () => {
    const messages = [{ role: "user", content: "error-instance-test-unique" }];

    const request = new IncomingRequest("https://example.com/v1/chat/completions", {
      method: "POST",
      body: JSON.stringify({ messages }),
      headers: { "Content-Type": "application/json" },
    });
    const ctx = createExecutionContext();
    const response = await worker.fetch(request, env, ctx);
    await waitOnExecutionContext(ctx);

    expect(response.status).toBe(502);
    const body = await parseJson<ErrorBody>(response);
    expect(body.error.message.length).toBeGreaterThan(0);
  });
});

describe("handleChatCompletions with mock AI", () => {
  const makeRequest = (messages: Array<{ role: string; content: string }>): Request =>
    new Request("https://example.com/v1/chat/completions", {
      method: "POST",
      body: JSON.stringify({ messages }),
      headers: { "Content-Type": "application/json" },
    });

  it("returns completion from AI response with response field", async () => {
    const mockEnv = {
      ...env,
      AI: {
        run: () =>
          Promise.resolve({
            response: "hello from AI",
            usage: { prompt_tokens: 3, completion_tokens: 5, total_tokens: 8 },
          }),
      },
    } as unknown as Env;
    const ctx = createExecutionContext();
    const response = await handleChatCompletions(
      makeRequest([{ role: "user", content: "mock-ai-record-response" }]),
      mockEnv,
      ctx,
      null,
    );
    await waitOnExecutionContext(ctx);

    expect(response.status).toBe(200);
    expect(response.headers.get("X-Cache")).toBe("MISS");
    const body = await parseJson<ChatCompletionResponseBody>(response);
    expect(body.choices[0].message.content).toBe("hello from AI");
    expect(body.usage.prompt_tokens).toBe(3);
    expect(body.usage.completion_tokens).toBe(5);
    expect(body.usage.total_tokens).toBe(8);
  });

  it("returns completion when AI returns a plain string", async () => {
    const mockEnv = {
      ...env,
      AI: { run: () => Promise.resolve("plain string response") },
    } as unknown as Env;
    const ctx = createExecutionContext();
    const response = await handleChatCompletions(
      makeRequest([{ role: "user", content: "mock-ai-string-response" }]),
      mockEnv,
      ctx,
      null,
    );
    await waitOnExecutionContext(ctx);

    expect(response.status).toBe(200);
    const body = await parseJson<ChatCompletionResponseBody>(response);
    expect(body.choices[0].message.content).toBe("plain string response");
  });

  it("returns empty content when AI returns unexpected type", async () => {
    const mockEnv = {
      ...env,
      AI: { run: () => Promise.resolve(42) },
    } as unknown as Env;
    const ctx = createExecutionContext();
    const response = await handleChatCompletions(
      makeRequest([{ role: "user", content: "mock-ai-unexpected-type" }]),
      mockEnv,
      ctx,
      null,
    );
    await waitOnExecutionContext(ctx);

    expect(response.status).toBe(200);
    const body = await parseJson<ChatCompletionResponseBody>(response);
    expect(body.choices[0].message.content).toBe("");
  });

  it("uses default usage when AI response has no usage field", async () => {
    const mockEnv = {
      ...env,
      AI: { run: () => Promise.resolve({ response: "no usage" }) },
    } as unknown as Env;
    const ctx = createExecutionContext();
    const response = await handleChatCompletions(
      makeRequest([{ role: "user", content: "mock-ai-no-usage" }]),
      mockEnv,
      ctx,
      null,
    );
    await waitOnExecutionContext(ctx);

    expect(response.status).toBe(200);
    const body = await parseJson<ChatCompletionResponseBody>(response);
    expect(body.usage.prompt_tokens).toBe(0);
    expect(body.usage.completion_tokens).toBe(0);
    expect(body.usage.total_tokens).toBe(0);
  });

  it("caches successful AI response in KV", async () => {
    const messages = [{ role: "user", content: "mock-ai-cache-write-test" }];
    const mockEnv = {
      ...env,
      AI: { run: () => Promise.resolve({ response: "cached result" }) },
    } as unknown as Env;
    const ctx = createExecutionContext();
    await handleChatCompletions(makeRequest(messages), mockEnv, ctx, null);
    await waitOnExecutionContext(ctx);

    const cacheKey = await hashMessages(messages);
    const cached = await env.SUMMARY_KV.get(cacheKey);
    expect(cached).not.toBeNull();
    const parsed = JSON.parse(cached as string) as Record<string, unknown>;
    expect((parsed["choices"] as Array<{ message: { content: string } }>)[0].message.content).toBe(
      "cached result",
    );
  });

  it("includes CORS headers on AI response", async () => {
    const mockEnv = {
      ...env,
      AI: { run: () => Promise.resolve({ response: "cors test" }) },
    } as unknown as Env;
    const ctx = createExecutionContext();
    const response = await handleChatCompletions(
      makeRequest([{ role: "user", content: "mock-ai-cors" }]),
      mockEnv,
      ctx,
      "chrome-extension://abc123",
    );
    await waitOnExecutionContext(ctx);

    expect(response.headers.get("Access-Control-Allow-Origin")).toBe("chrome-extension://abc123");
  });
});
