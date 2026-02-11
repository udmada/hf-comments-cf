// ─── Type Definitions ───

interface ChatMessage {
  role: string;
  content: string;
}

interface ChatCompletionRequest {
  model?: string;
  messages?: unknown;
  temperature?: number;
  max_tokens?: number;
  top_p?: number;
  frequency_penalty?: number;
  presence_penalty?: number;
  stream?: boolean;
}

interface ChatCompletionResponse {
  id: string;
  object: "chat.completion";
  created: number;
  model: string;
  choices: Array<{
    index: number;
    message: {
      role: "assistant";
      content: string;
    };
    finish_reason: "stop" | "length";
  }>;
  usage: {
    prompt_tokens: number;
    completion_tokens: number;
    total_tokens: number;
  };
}

interface ChatCompletionError {
  error: {
    message: string;
    type: string;
    code: string | null;
  };
}

interface ModelEntry {
  id: string;
  object: "model";
  created: number;
  owned_by: string;
  _workers_ai_model: string;
}

// ─── Constants ───

const DEFAULT_MODEL_ALIAS = "qwen3-30b";

const MODEL_MAP: Readonly<Record<string, keyof AiModels>> = {
  "qwen3-30b": "@cf/qwen/qwen3-30b-a3b-fp8",
  "llama-4-scout": "@cf/meta/llama-4-scout-17b-16e-instruct",
  "llama-3-8b": "@cf/meta/llama-3-8b-instruct",
  "llama-3.2-3b": "@cf/meta/llama-3.2-3b-instruct",
  "gemma-3-12b": "@cf/google/gemma-3-12b-it",
  "qwen2.5-coder-32b": "@cf/qwen/qwen2.5-coder-32b-instruct",
} as const;

const CACHE_TTL_SECONDS = 86400;

const ALLOWED_ORIGIN_PATTERNS: ReadonlyArray<RegExp> = [
  /^chrome-extension:\/\//,
  /^moz-extension:\/\//,
];

// ─── Type Guards ───

const isRecord = (value: unknown): value is Record<string, unknown> =>
  typeof value === "object" && value !== null;

const isChatMessage = (value: unknown): value is ChatMessage => {
  if (!isRecord(value)) {
    return false;
  }
  return typeof value["role"] === "string" && typeof value["content"] === "string";
};

const isChatMessageArray = (value: unknown): value is ChatMessage[] =>
  Array.isArray(value) && value.length > 0 && value.every(isChatMessage);

const isString = (value: unknown): value is string => typeof value === "string";

const isNumber = (value: unknown): value is number => typeof value === "number";

const isAiModelKey = (value: string): value is keyof AiModels =>
  value.startsWith("@cf/") || value.startsWith("@hf/");

// ─── Pure Functions ───

const isAllowedOrigin = (origin: string | null): boolean =>
  origin !== null && ALLOWED_ORIGIN_PATTERNS.some((pattern) => pattern.test(origin));

const buildCorsHeaders = (origin: string | null): Record<string, string> => ({
  "Access-Control-Allow-Origin": isAllowedOrigin(origin) && origin !== null ? origin : "",
  "Access-Control-Allow-Methods": "POST, OPTIONS",
  "Access-Control-Allow-Headers": "Content-Type, Authorization",
  "Access-Control-Max-Age": "86400",
});

const buildJsonResponse = (
  body: unknown,
  status: number,
  origin: string | null,
  extraHeaders: Record<string, string> = {},
): Response =>
  new Response(JSON.stringify(body), {
    status,
    headers: {
      "Content-Type": "application/json",
      ...buildCorsHeaders(origin),
      ...extraHeaders,
    },
  });

const buildErrorResponse = (
  message: string,
  status: number,
  origin: string | null,
  type = "invalid_request_error",
  code: string | null = null,
): Response => {
  const body: ChatCompletionError = {
    error: { message, type, code },
  };
  return buildJsonResponse(body, status, origin);
};

const resolveModel = (requestedModel: string | undefined): keyof AiModels => {
  if (requestedModel === undefined || requestedModel === "") {
    return MODEL_MAP[DEFAULT_MODEL_ALIAS];
  }
  const mapped = MODEL_MAP[requestedModel];
  if (mapped !== undefined) {
    return mapped;
  }
  if (isAiModelKey(requestedModel)) {
    return requestedModel;
  }
  return MODEL_MAP[DEFAULT_MODEL_ALIAS];
};

const hashMessages = async (messages: ReadonlyArray<ChatMessage>): Promise<string> => {
  const data = new TextEncoder().encode(JSON.stringify(messages));
  const hashBuffer = await crypto.subtle.digest("SHA-256", data);
  const hashArray = Array.from(new Uint8Array(hashBuffer));
  return hashArray.map((b) => b.toString(16).padStart(2, "0")).join("");
};

const toRoleScopedInput = (messages: ReadonlyArray<ChatMessage>): RoleScopedChatInput[] =>
  messages.map((m) => ({
    role: m.role,
    content: m.content,
  }));

const buildCompletionResponse = (
  content: string,
  model: string,
  usage: UsageTags,
): ChatCompletionResponse => ({
  id: `chatcmpl-${crypto.randomUUID()}`,
  object: "chat.completion",
  created: Math.floor(Date.now() / 1000),
  model,
  choices: [
    {
      index: 0,
      message: {
        role: "assistant",
        content,
      },
      finish_reason: "stop",
    },
  ],
  usage,
});

const buildModelList = (): { object: "list"; data: ModelEntry[] } => ({
  object: "list",
  data: Object.entries(MODEL_MAP).map(([alias, workersAiModel]) => ({
    id: alias,
    object: "model" as const,
    created: 0,
    owned_by: "cloudflare",
    _workers_ai_model: workersAiModel,
  })),
});

// ─── Route Handlers ───

const handleOptions = (request: Request): Response =>
  new Response(null, {
    status: 204,
    headers: buildCorsHeaders(request.headers.get("Origin")),
  });

const handleHealth = (origin: string | null): Response =>
  buildJsonResponse({ status: "ok" }, 200, origin);

const handleListModels = (origin: string | null): Response =>
  buildJsonResponse(buildModelList(), 200, origin);

const buildAiInput = (
  messages: ReadonlyArray<ChatMessage>,
  body: ChatCompletionRequest,
): AiTextGenerationInput => ({
  messages: toRoleScopedInput(messages),
  ...(isNumber(body.max_tokens) ? { max_tokens: body.max_tokens } : {}),
  ...(isNumber(body.temperature) ? { temperature: body.temperature } : {}),
  ...(isNumber(body.top_p) ? { top_p: body.top_p } : {}),
  ...(isNumber(body.frequency_penalty) ? { frequency_penalty: body.frequency_penalty } : {}),
  ...(isNumber(body.presence_penalty) ? { presence_penalty: body.presence_penalty } : {}),
});

const handleChatCompletions = async (
  request: Request,
  env: Env,
  ctx: ExecutionContext,
  origin: string | null,
): Promise<Response> => {
  let body: ChatCompletionRequest;
  try {
    body = await request.json();
  } catch {
    return buildErrorResponse("Invalid JSON in request body", 400, origin);
  }

  if (!isChatMessageArray(body.messages)) {
    return buildErrorResponse(
      "messages is required and must be a non-empty array of {role, content} objects",
      400,
      origin,
    );
  }

  if (body.stream === true) {
    return buildErrorResponse(
      "Streaming is not supported",
      400,
      origin,
      "invalid_request_error",
      "unsupported_stream",
    );
  }

  const messages: ReadonlyArray<ChatMessage> = body.messages;
  const resolvedModel = resolveModel(body.model);

  // KV cache lookup
  const cacheKey = await hashMessages(messages);
  const cached = await env.SUMMARY_KV.get(cacheKey, "text");
  if (cached !== null) {
    return new Response(cached, {
      headers: {
        "Content-Type": "application/json",
        "X-Cache": "HIT",
        ...buildCorsHeaders(origin),
      },
    });
  }

  // Call Workers AI
  const aiInput = buildAiInput(messages, body);

  let aiResponse: AiTextGenerationOutput;
  try {
    aiResponse = (await env.AI.run(resolvedModel, aiInput)) as AiTextGenerationOutput;
  } catch (err: unknown) {
    const message = err instanceof Error ? err.message : "Workers AI inference failed";
    return buildErrorResponse(message, 502, origin, "api_error", "model_error");
  }

  const responseContent = isString(aiResponse.response) ? aiResponse.response : "";
  const usage: UsageTags = aiResponse.usage ?? {
    prompt_tokens: 0,
    completion_tokens: 0,
    total_tokens: 0,
  };

  const completionResponse = buildCompletionResponse(responseContent, resolvedModel, usage);
  const responseBody = JSON.stringify(completionResponse);

  // Cache the response (fire-and-forget)
  ctx.waitUntil(
    env.SUMMARY_KV.put(cacheKey, responseBody, {
      expirationTtl: CACHE_TTL_SECONDS,
    }).catch(() => {
      // Silently ignore cache write failures
    }),
  );

  return new Response(responseBody, {
    headers: {
      "Content-Type": "application/json",
      "X-Cache": "MISS",
      ...buildCorsHeaders(origin),
    },
  });
};

// ─── Main Handler ───

export default {
  async fetch(request, env, ctx): Promise<Response> {
    const url = new URL(request.url);
    const origin = request.headers.get("Origin");

    if (request.method === "OPTIONS") {
      return handleOptions(request);
    }

    if (url.pathname === "/v1/chat/completions" && request.method === "POST") {
      return handleChatCompletions(request, env, ctx, origin);
    }

    if (url.pathname === "/v1/models" && request.method === "GET") {
      return handleListModels(origin);
    }

    if (url.pathname === "/" || url.pathname === "/health") {
      return handleHealth(origin);
    }

    return buildErrorResponse("Not found", 404, origin);
  },
} satisfies ExportedHandler<Env>;

// ─── Exports for testing ───

export {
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
  isAiModelKey,
  isChatMessage,
  isRecord,
  isChatMessageArray,
  isNumber,
  isString,
  resolveModel,
  toRoleScopedInput,
};

export type { ChatCompletionError, ChatCompletionRequest, ChatCompletionResponse, ChatMessage };
