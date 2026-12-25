import { fileURLToPath } from 'node:url';
import process from 'node:process';

const MAX_BYTES = 1024 * 1024;
// The tool wraps JSON in a text field and the transport encodes it once more.
const MAX_REPLY_BYTES = 7 * MAX_BYTES + 8192;
const textResult = (value) => ({ content: [{ type: 'text', text: JSON.stringify(value) }] });

export function createScopedMcp({ memoryIds = [], datasetIds = [] }, { readMemory, searchMemory, searchKnowledge }) {
  if (![memoryIds, datasetIds].every((ids) => Array.isArray(ids) && ids.length <= 50 && ids.every((id) => typeof id === 'string' && id.length > 0 && id.length <= 160))) {
    throw new Error('invalid MCP resource scope');
  }
  const pages = new Set(memoryIds);
  const datasets = [...new Set(datasetIds)];
  const tools = [];
  const annotations = { readOnlyHint: true, destructiveHint: false, openWorldHint: false };
  if (pages.size) {
    tools.push({
      name: 'ragflow_memory_read',
      description: 'Read a Memory page explicitly selected for this session.',
      inputSchema: { type: 'object', properties: { id: { type: 'string', enum: [...pages] } }, required: ['id'], additionalProperties: false },
      annotations,
    });
    tools.push({
      name: 'ragflow_memory_search',
      description: 'Find cited lines within Memory pages explicitly selected for this session.',
      inputSchema: { type: 'object', properties: { query: { type: 'string', minLength: 1, maxLength: 512 } }, required: ['query'], additionalProperties: false },
      annotations,
    });
  }
  if (datasets.length) tools.push({
    name: 'ragflow_knowledge_search',
    description: 'Search Knowledge datasets explicitly selected for this session.',
    inputSchema: { type: 'object', properties: { query: { type: 'string', minLength: 1, maxLength: 2000 } }, required: ['query'], additionalProperties: false },
    annotations,
  });

  async function call(name, args, signal) {
    if (!tools.some((tool) => tool.name === name) || !args || typeof args !== 'object' || Array.isArray(args)) throw new Error('invalid MCP tool call');
    const key = name === 'ragflow_memory_read' ? 'id' : 'query';
    const maxLength = name === 'ragflow_memory_search' ? 512 : 2000;
    if (Object.keys(args).length !== 1 || typeof args[key] !== 'string' || !args[key].trim() || args[key].length > maxLength) throw new Error('invalid MCP arguments');
    let result;
    if (name === 'ragflow_memory_read') {
      if (!pages.has(args.id)) throw new Error('Memory page is outside this session scope');
      result = await readMemory(args.id);
    } else if (name === 'ragflow_memory_search') {
      result = await searchMemory(args.query, [...pages]);
    } else {
      result = await searchKnowledge(args.query, [...datasets], signal);
    }
    const response = textResult(result);
    if (Buffer.byteLength(JSON.stringify(response)) > MAX_REPLY_BYTES - 4096) throw new Error('MCP result exceeds the response limit');
    return response;
  }

  return async (message, signal) => {
    if (!message || message.jsonrpc !== '2.0' || typeof message.method !== 'string') return { jsonrpc: '2.0', id: message?.id ?? null, error: { code: -32600, message: 'Invalid Request' } };
    if (message.id === undefined) return null;
    const response = { jsonrpc: '2.0', id: message.id };
    if (message.method === 'initialize') {
      const versions = ['2024-11-05', '2025-03-26', '2025-06-18', '2025-11-25'];
      response.result = { protocolVersion: versions.includes(message.params?.protocolVersion) ? message.params.protocolVersion : versions.at(-1), capabilities: { tools: {} }, serverInfo: { name: 'ragflow-session-context', version: '0.1.0' } };
    } else if (message.method === 'ping') response.result = {};
    else if (message.method === 'tools/list') response.result = { tools };
    else if (message.method === 'tools/call') {
      try { response.result = await call(message.params?.name, message.params?.arguments, signal); }
      catch { response.result = { ...textResult({ error: 'Context unavailable, invalid arguments, or resource outside the approved session scope.' }), isError: true }; }
    } else response.error = { code: -32601, message: 'Method not found' };
    return response;
  };
}

export async function searchKnowledge(question, datasetIds, signal) {
  const port = Number(process.env.RAGFLOW_DESKTOP_API_PORT || 19380);
  const response = await fetch(`http://127.0.0.1:${port}/api/v1/retrieval`, {
    method: 'POST', redirect: 'error', signal: AbortSignal.any([signal, AbortSignal.timeout(25_000)]),
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ dataset_ids: datasetIds, question, page_size: 5 }),
  });
  if (!response.ok) throw new Error('Knowledge retrieval unavailable');
  const { code, data } = await readResponse(response);
  if (code !== 0 || !Array.isArray(data?.chunks)) throw new Error('Invalid retrieval response');
  return data.chunks.filter(chunk => datasetIds.includes(chunk.dataset_id || chunk.kb_id))
    .slice(0, 5).map(chunk => ({
      dataset_id: chunk.dataset_id || chunk.kb_id, id: chunk.id, document_id: chunk.document_id,
      document_name: chunk.document_keyword ?? chunk.document_name, content: chunk.content,
    }));
}

async function readResponse(response, limit = MAX_BYTES) {
  const chunks = [];
  let size = 0;
  for await (const part of response.body) {
    size += part.length;
    if (size > limit) throw new Error('Context response exceeds the response limit');
    chunks.push(part);
  }
  return JSON.parse(Buffer.concat(chunks).toString('utf8'));
}

export function sessionMcpDescriptor(endpoint, capability) {
  const url = new URL(endpoint);
  if (url.protocol !== 'http:' || url.hostname !== '127.0.0.1' || url.username || url.password || url.search || url.hash || !/^\/v1\/sessions\/[^/]+\/mcp$/.test(url.pathname)) throw new Error('MCP requires a loopback session endpoint');
  if (typeof capability !== 'string' || capability.length < 32) throw new Error('MCP requires a session capability');
  const env = { RAGFLOW_MCP_ENDPOINT: url.href, RAGFLOW_MCP_CAPABILITY: capability };
  const command = process.execPath;
  const args = [fileURLToPath(import.meta.url)];
  return {
    acp: { name: 'ragflow_session', command, args, env: Object.entries(env).map(([name, value]) => ({ name, value })) },
    stdio: { command, args, env },
  };
}

async function stdio() {
  const endpoint = process.env.RAGFLOW_MCP_ENDPOINT;
  const capability = process.env.RAGFLOW_MCP_CAPABILITY;
  sessionMcpDescriptor(endpoint, capability);
  let pending = Buffer.alloc(0);
  for await (const chunk of process.stdin) {
    pending = Buffer.concat([pending, chunk]);
    let newline;
    while ((newline = pending.indexOf(10)) !== -1) {
      if (newline > MAX_BYTES) throw new Error('MCP frame exceeds the request limit');
      const frame = pending.subarray(0, newline);
      pending = pending.subarray(newline + 1);
      if (!frame.length) continue;
      let message;
      try { message = JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(frame)); }
      catch { process.stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: null, error: { code: -32700, message: 'Parse error' } })}\n`); continue; }
      if (message?.id === undefined) continue;
      let result;
      try {
        const response = await fetch(endpoint, { method: 'POST', headers: { authorization: `Bearer ${capability}`, 'content-type': 'application/json' }, body: JSON.stringify(message), redirect: 'error', signal: AbortSignal.timeout(30_000) });
        if (!response.ok) throw new Error('MCP endpoint unavailable');
        result = await readResponse(response, MAX_REPLY_BYTES);
      } catch { result = { jsonrpc: '2.0', id: message.id, error: { code: -32603, message: 'Session context unavailable' } }; }
      if (result) process.stdout.write(`${JSON.stringify(result)}\n`);
    }
    if (pending.length > MAX_BYTES) throw new Error('MCP frame exceeds the request limit');
  }
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  stdio().catch(() => { process.stderr.write('RAGFlow session MCP transport failed\n'); process.exitCode = 1; });
}
