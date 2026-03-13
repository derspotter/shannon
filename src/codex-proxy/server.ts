import http from 'node:http';
import { randomUUID } from 'node:crypto';
import { getValidCodexCredential } from './auth.js';

const HOST = process.env.HOST || '0.0.0.0';
const PORT = Number.parseInt(process.env.PORT || '8000', 10);
const UPSTREAM_URL = 'https://chatgpt.com/backend-api/codex/responses';
const PROXY_API_KEY = (process.env.OPENAI_CODEX_PROXY_API_KEY || 'shannon-codex-proxy-key').trim();

type ChatCompletionTool = {
  type: 'function';
  function: {
    name: string;
    description?: string;
    parameters?: Record<string, unknown>;
    strict?: boolean;
  };
};

type ChatCompletionToolCall = {
  id: string;
  type: 'function';
  function: {
    name: string;
    arguments: string;
  };
};

type ChatMessage = {
  role: 'system' | 'user' | 'assistant' | 'tool';
  content?: string | Array<Record<string, unknown>> | null;
  tool_call_id?: string;
  tool_calls?: ChatCompletionToolCall[];
};

type ChatCompletionRequest = {
  model: string;
  messages: ChatMessage[];
  tools?: ChatCompletionTool[];
  tool_choice?: string | Record<string, unknown>;
  max_tokens?: number;
  max_completion_tokens?: number;
  temperature?: number;
  top_p?: number;
  stream?: boolean;
};

type ResponsesInputItem = Record<string, unknown>;
type ResponsesPayload = {
  model: string;
  stream: true;
  store: false;
  instructions: string;
  input: ResponsesInputItem[];
  tools?: Array<Record<string, unknown>>;
  tool_choice?: string | Record<string, unknown>;
  max_output_tokens?: number;
  temperature?: number;
  top_p?: number;
  text: {
    format: {
      type: 'text';
    };
  };
};

type ResponsesEvent = {
  type?: string;
  item_id?: string;
  response?: {
    id?: string;
    created_at?: number;
    model?: string;
    usage?: {
      input_tokens?: number;
      output_tokens?: number;
      total_tokens?: number;
    };
    output?: Array<Record<string, unknown>>;
  };
  item?: Record<string, unknown>;
  output_index?: number;
  delta?: string;
};

function sendJson(
  res: http.ServerResponse,
  statusCode: number,
  payload: Record<string, unknown>,
): void {
  const body = JSON.stringify(payload);
  res.writeHead(statusCode, {
    'content-type': 'application/json; charset=utf-8',
    'content-length': Buffer.byteLength(body),
  });
  res.end(body);
}

async function readRequestBody(req: http.IncomingMessage): Promise<string> {
  const chunks: Buffer[] = [];
  for await (const chunk of req) {
    chunks.push(Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk));
  }
  return Buffer.concat(chunks).toString('utf8');
}

function extractText(value: unknown): string {
  if (typeof value === 'string') {
    return value;
  }
  if (!Array.isArray(value)) {
    return '';
  }

  const parts: string[] = [];
  for (const part of value) {
    if (!part || typeof part !== 'object') {
      continue;
    }
    const record = part as Record<string, unknown>;
    const type = typeof record.type === 'string' ? record.type : '';
    if ((type === 'text' || type === 'input_text' || type === 'output_text') && typeof record.text === 'string') {
      parts.push(record.text);
    }
  }
  return parts.join('');
}

function normalizeUserContent(content: ChatMessage['content']): Array<Record<string, unknown>> {
  if (typeof content === 'string') {
    return [{ type: 'input_text', text: content }];
  }
  if (!Array.isArray(content)) {
    return [{ type: 'input_text', text: '' }];
  }

  const parts: Array<Record<string, unknown>> = [];
  for (const part of content) {
    if (!part || typeof part !== 'object') {
      continue;
    }
    const record = part as Record<string, unknown>;
    const type = typeof record.type === 'string' ? record.type : '';
    if ((type === 'text' || type === 'input_text') && typeof record.text === 'string') {
      parts.push({ type: 'input_text', text: record.text });
      continue;
    }
    if (type === 'image_url') {
      const imageUrl = record.image_url;
      const url =
        typeof imageUrl === 'string'
          ? imageUrl
          : imageUrl && typeof imageUrl === 'object' && typeof (imageUrl as Record<string, unknown>).url === 'string'
            ? ((imageUrl as Record<string, unknown>).url as string)
            : undefined;
      if (url) {
        parts.push({ type: 'input_image', image_url: url });
      }
    }
  }

  return parts.length > 0 ? parts : [{ type: 'input_text', text: extractText(content) }];
}

function normalizeAssistantContent(content: ChatMessage['content']): Array<Record<string, unknown>> {
  const text = extractText(content);
  if (!text) {
    return [];
  }
  return [{ type: 'output_text', text }];
}

function normalizeToolChoice(
  toolChoice: ChatCompletionRequest['tool_choice'],
): string | Record<string, unknown> | undefined {
  if (!toolChoice) {
    return undefined;
  }
  if (typeof toolChoice === 'string') {
    return toolChoice;
  }
  const type = typeof toolChoice.type === 'string' ? toolChoice.type : undefined;
  if (type !== 'function') {
    return toolChoice;
  }
  const fn = toolChoice.function;
  const name =
    fn && typeof fn === 'object' && typeof (fn as Record<string, unknown>).name === 'string'
      ? ((fn as Record<string, unknown>).name as string)
      : undefined;
  return name ? { type: 'function', name } : toolChoice;
}

function translateRequest(body: ChatCompletionRequest): ResponsesPayload {
  const systemMessages = body.messages
    .filter((message) => message.role === 'system')
    .map((message) => extractText(message.content))
    .filter((text) => text.length > 0);

  const input: ResponsesInputItem[] = [];
  for (const message of body.messages) {
    if (message.role === 'system') {
      continue;
    }

    if (message.role === 'user') {
      input.push({
        role: 'user',
        content: normalizeUserContent(message.content),
      });
      continue;
    }

    if (message.role === 'assistant') {
      const content = normalizeAssistantContent(message.content);
      if (content.length > 0) {
        input.push({
          role: 'assistant',
          content,
        });
      }

      for (const toolCall of message.tool_calls || []) {
        input.push({
          type: 'function_call',
          call_id: toolCall.id,
          name: toolCall.function.name,
          arguments: toolCall.function.arguments || '',
        });
      }
      continue;
    }

    if (message.role === 'tool' && message.tool_call_id) {
      input.push({
        type: 'function_call_output',
        call_id: message.tool_call_id,
        output: extractText(message.content),
      });
    }
  }

  const tools =
    body.tools?.map((tool) => ({
      type: 'function',
      name: tool.function.name,
      description: tool.function.description,
      parameters: tool.function.parameters || {
        type: 'object',
        properties: {},
      },
      strict: tool.function.strict ?? true,
    })) || undefined;

  const payload: ResponsesPayload = {
    model: body.model,
    stream: true,
    store: false,
    instructions: systemMessages.join('\n\n') || 'You are a helpful assistant.',
    input,
    text: {
      format: {
        type: 'text',
      },
    },
  };

  if (tools && tools.length > 0) {
    payload.tools = tools;
  }

  const toolChoice = normalizeToolChoice(body.tool_choice);
  if (toolChoice) {
    payload.tool_choice = toolChoice;
  }

  if (typeof body.max_completion_tokens === 'number') {
    payload.max_output_tokens = body.max_completion_tokens;
  } else if (typeof body.max_tokens === 'number') {
    payload.max_output_tokens = body.max_tokens;
  }

  if (typeof body.temperature === 'number') {
    payload.temperature = body.temperature;
  }

  if (typeof body.top_p === 'number') {
    payload.top_p = body.top_p;
  }

  return payload;
}

function parseSseBlock(block: string): { event?: string; data?: string } {
  const lines = block.split('\n');
  let event: string | undefined;
  const dataLines: string[] = [];
  for (const line of lines) {
    if (line.startsWith('event:')) {
      event = line.slice('event:'.length).trim();
      continue;
    }
    if (line.startsWith('data:')) {
      dataLines.push(line.slice('data:'.length).trim());
    }
  }
  const data = dataLines.join('\n');
  return {
    ...(event ? { event } : {}),
    ...(data ? { data } : {}),
  };
}

function buildChunk(params: {
  id: string;
  created: number;
  model: string;
  delta: Record<string, unknown>;
  finishReason?: 'stop' | 'tool_calls';
}): Record<string, unknown> {
  return {
    id: params.id,
    object: 'chat.completion.chunk',
    created: params.created,
    model: params.model,
    choices: [
      {
        index: 0,
        delta: params.delta,
        finish_reason: params.finishReason ?? null,
      },
    ],
  };
}

function buildCompletionResponse(response: NonNullable<ResponsesEvent['response']>): Record<string, unknown> {
  const output = response.output || [];
  const toolCalls = output
    .filter((item) => item.type === 'function_call')
    .map((item) => ({
      id: typeof item.call_id === 'string' ? item.call_id : randomUUID(),
      type: 'function',
      function: {
        name: typeof item.name === 'string' ? item.name : 'tool',
        arguments: typeof item.arguments === 'string' ? item.arguments : '',
      },
    }));

  const text = output
    .filter((item) => item.type === 'message')
    .flatMap((item) => {
      const content = Array.isArray(item.content) ? item.content : [];
      return content
        .filter(
          (part): part is Record<string, unknown> =>
            !!part && typeof part === 'object' && (part as Record<string, unknown>).type === 'output_text',
        )
        .map((part) => (typeof part.text === 'string' ? part.text : ''));
    })
    .join('');

  return {
    id: response.id || `chatcmpl_${randomUUID().replace(/-/g, '')}`,
    object: 'chat.completion',
    created: response.created_at || Math.floor(Date.now() / 1000),
    model: response.model || 'gpt-5.4',
    choices: [
      {
        index: 0,
        message: {
          role: 'assistant',
          content: text || null,
          ...(toolCalls.length > 0 ? { tool_calls: toolCalls } : {}),
        },
        finish_reason: toolCalls.length > 0 && !text ? 'tool_calls' : 'stop',
      },
    ],
    usage: {
      prompt_tokens: response.usage?.input_tokens || 0,
      completion_tokens: response.usage?.output_tokens || 0,
      total_tokens: response.usage?.total_tokens || 0,
    },
  };
}

async function collectCompletedResponse(upstream: Response): Promise<Record<string, unknown>> {
  if (!upstream.body) {
    throw new Error('Codex upstream did not return a response body');
  }

  const reader = upstream.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  let completedResponse: NonNullable<ResponsesEvent['response']> | undefined;

  while (true) {
    const { done, value } = await reader.read();
    if (done) {
      break;
    }
    buffer += decoder.decode(value, { stream: true });

    let boundary = buffer.indexOf('\n\n');
    while (boundary !== -1) {
      const block = buffer.slice(0, boundary);
      buffer = buffer.slice(boundary + 2);
      boundary = buffer.indexOf('\n\n');

      const parsed = parseSseBlock(block);
      if (!parsed.data) {
        continue;
      }
      const event = JSON.parse(parsed.data) as ResponsesEvent;
      if (event.type === 'response.completed' && event.response) {
        completedResponse = event.response;
      }
    }
  }

  if (!completedResponse) {
    throw new Error('Codex upstream stream completed without a response.completed event');
  }

  return buildCompletionResponse(completedResponse);
}

async function proxyStreamingResponse(
  reqBody: ChatCompletionRequest,
  upstream: Response,
  res: http.ServerResponse,
): Promise<void> {
  if (!upstream.body) {
    throw new Error('Codex upstream did not return a response body');
  }

  res.writeHead(200, {
    'content-type': 'text/event-stream; charset=utf-8',
    'cache-control': 'no-cache',
    connection: 'keep-alive',
  });

  const reader = upstream.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  let responseId = `chatcmpl_${randomUUID().replace(/-/g, '')}`;
  let created = Math.floor(Date.now() / 1000);
  let model = reqBody.model;
  let roleSent = false;
  const toolCallItemIndexes = new Map<string, number>();

  const writeChunk = (payload: Record<string, unknown>): void => {
    res.write(`data: ${JSON.stringify(payload)}\n\n`);
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) {
      break;
    }
    buffer += decoder.decode(value, { stream: true });

    let boundary = buffer.indexOf('\n\n');
    while (boundary !== -1) {
      const block = buffer.slice(0, boundary);
      buffer = buffer.slice(boundary + 2);
      boundary = buffer.indexOf('\n\n');

      const parsed = parseSseBlock(block);
      if (!parsed.data) {
        continue;
      }

      const event = JSON.parse(parsed.data) as ResponsesEvent;

      if (event.type === 'response.created' && event.response) {
        responseId = event.response.id || responseId;
        created = event.response.created_at || created;
        model = event.response.model || model;
        continue;
      }

      if (event.type === 'response.output_item.added' && event.item?.type === 'function_call') {
        const index = event.output_index ?? toolCallItemIndexes.size;
        const callId =
          typeof event.item.call_id === 'string'
            ? event.item.call_id
            : `call_${randomUUID().replace(/-/g, '')}`;
        const itemId = typeof event.item.id === 'string' ? event.item.id : undefined;
        if (itemId) {
          toolCallItemIndexes.set(itemId, index);
        }
        writeChunk(
          buildChunk({
            id: responseId,
            created,
            model,
            delta: {
              ...(roleSent ? {} : { role: 'assistant' }),
              tool_calls: [
                {
                  index,
                  id: callId,
                  type: 'function',
                  function: {
                    name: typeof event.item.name === 'string' ? event.item.name : 'tool',
                    arguments: '',
                  },
                },
              ],
            },
          }),
        );
        roleSent = true;
        continue;
      }

      if (event.type === 'response.function_call_arguments.delta' && event.item_id && typeof event.delta === 'string') {
        const index = toolCallItemIndexes.get(event.item_id) ?? 0;
        writeChunk(
          buildChunk({
            id: responseId,
            created,
            model,
            delta: {
              tool_calls: [
                {
                  index: index ?? 0,
                  function: {
                    arguments: event.delta,
                  },
                },
              ],
            },
          }),
        );
        continue;
      }

      if (event.type === 'response.output_text.delta' && typeof event.delta === 'string') {
        writeChunk(
          buildChunk({
            id: responseId,
            created,
            model,
            delta: {
              ...(roleSent ? {} : { role: 'assistant' }),
              content: event.delta,
            },
          }),
        );
        roleSent = true;
        continue;
      }

      if (event.type === 'response.completed' && event.response) {
        const hasToolCalls = (event.response.output || []).some((item) => item.type === 'function_call');
        const hasText = (event.response.output || []).some((item) => item.type === 'message');
        writeChunk(
          buildChunk({
            id: responseId,
            created,
            model,
            delta: {},
            finishReason: hasToolCalls && !hasText ? 'tool_calls' : 'stop',
          }),
        );
        res.write('data: [DONE]\n\n');
        res.end();
        return;
      }
    }
  }

  res.write('data: [DONE]\n\n');
  res.end();
}

function isAuthorized(req: http.IncomingMessage): boolean {
  const auth = req.headers.authorization;
  if (!PROXY_API_KEY) {
    return true;
  }
  return auth === `Bearer ${PROXY_API_KEY}`;
}

function extractUpstreamError(status: number, body: string): string {
  try {
    const parsed = JSON.parse(body) as Record<string, unknown>;
    const detail =
      typeof parsed.detail === 'string'
        ? parsed.detail
        : parsed.error && typeof parsed.error === 'object' && typeof (parsed.error as Record<string, unknown>).message === 'string'
          ? ((parsed.error as Record<string, unknown>).message as string)
          : undefined;
    return detail || `Codex upstream request failed (${status})`;
  } catch {
    return body || `Codex upstream request failed (${status})`;
  }
}

const server = http.createServer(async (req, res) => {
  try {
    if (req.method === 'GET' && req.url === '/health') {
      sendJson(res, 200, { ok: true });
      return;
    }

    if (!isAuthorized(req)) {
      sendJson(res, 401, {
        error: {
          message: 'Unauthorized',
          type: 'invalid_request_error',
        },
      });
      return;
    }

    if (req.method !== 'POST' || req.url !== '/v1/chat/completions') {
      sendJson(res, 404, {
        error: {
          message: 'Not found',
          type: 'invalid_request_error',
        },
      });
      return;
    }

    const rawBody = await readRequestBody(req);
    const body = JSON.parse(rawBody) as ChatCompletionRequest;
    const payload = translateRequest(body);
    const credential = await getValidCodexCredential();

    const upstream = await fetch(UPSTREAM_URL, {
      method: 'POST',
      headers: {
        'content-type': 'application/json',
        authorization: `Bearer ${credential.accessToken}`,
        ...(credential.accountId ? { 'chatgpt-account-id': credential.accountId } : {}),
      },
      body: JSON.stringify(payload),
    });

    if (!upstream.ok) {
      const upstreamBody = await upstream.text();
      sendJson(res, upstream.status, {
        error: {
          message: extractUpstreamError(upstream.status, upstreamBody),
          type: 'api_error',
        },
      });
      return;
    }

    if (body.stream) {
      await proxyStreamingResponse(body, upstream, res);
      return;
    }

    const completion = await collectCompletedResponse(upstream);
    sendJson(res, 200, completion);
  } catch (error) {
    sendJson(res, 500, {
      error: {
        message: error instanceof Error ? error.message : String(error),
        type: 'server_error',
      },
    });
  }
});

server.listen(PORT, HOST, () => {
  console.log(`codex-proxy listening on http://${HOST}:${PORT}`);
});
