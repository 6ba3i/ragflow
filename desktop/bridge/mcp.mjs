import { fileURLToPath } from 'node:url';
import process from 'node:process';

const MAX_BYTES = 1024 * 1024;
const textResult = (value) => ({ content: [{ type: 'text', text: JSON.stringify(value) }] });

export function createScopedMcp({ memoryIds = [], datasetIds = [] }, { readMemory, searchKnowledge }) {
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
      description: 'Find literal text within Memory pages explicitly selected for this session.',
      inputSchema: { type: 'object', properties: { query: { type: 'string', minLength: 1, maxLength: 2000 } }, required: ['query'], additionalProperties: false },
      annotations,
    });
  }
  if (datasets.length) tools.push({
    name: 'ragflow_knowledge_search',
    description: 'Search Knowledge datasets explicitly selected for this session.',
    inputSchema: { type: 'object', properties: { query: { type: 'string', minLength: 1, maxLength: 2000 } }, required: ['query'], additionalProperties: false },
    annotations,
  });

  async function call(name, args) {
    if (!tools.some((tool) => tool.name === name) || !args || typeof args !== 'object' || Array.isArray(args)) throw new Error('invalid MCP tool call');
    const key = name === 'ragflow_memory_read' ? 'id' : 'query';
    if (Object.keys(args).length !== 1 || typeof args[key] !== 'string' || !args[key].trim() || args[key].length > 2000) throw new Error('invalid MCP arguments');
    let result;
    if (name === 'ragflow_memory_read') {
      if (!pages.has(args.id)) throw new Error('Memory page is outside this session scope');
      result = await readMemory(args.id);
    } else if (name === 'ragflow_memory_search') {
      result = [];
      for (const id of pages) {
        const page = await readMemory(id);
        const index = page.content.toLowerCase().indexOf(args.query.toLowerCase());
        if (index !== -1) result.push({ id, revision: page.revision, excerpt: page.content.slice(Math.max(0, index - 100), index + 400) });
      }
    } else {
      result = await searchKnowledge(args.query, [...datasets]);
    }
    const response = textResult(result);
    if (Buffer.byteLength(JSON.stringify(response)) > MAX_BYTES) throw new Error('MCP result exceeds the response limit');
    return response;
  }

  return async (message) => {
    if (!message || message.jsonrpc !== '2.0' || typeof message.method !== 'string') return { jsonrpc: '2.0', id: message?.id ?? null, error: { code: -32600, message: 'Invalid Request' } };
    if (message.id === undefined) return null;
    const response = { jsonrpc: '2.0', id: message.id };
    if (message.method === 'initialize') {
      const versions = ['2024-11-05', '2025-03-26', '2025-06-18', '2025-11-25'];
      response.result = { protocolVersion: versions.includes(message.params?.protocolVersion) ? message.params.protocolVersion : versions.at(-1), capabilities: { tools: {} }, serverInfo: { name: 'ragflow-session-context', version: '0.1.0' } };
    } else if (message.method === 'ping') response.result = {};
    else if (message.method === 'tools/list') response.result = { tools };
    else if (message.method === 'tools/call') {
      try { response.result = await call(message.params?.name, message.params?.arguments); }
      catch { response.result = { ...textResult({ error: 'Context unavailable, invalid arguments, or resource outside the approved session scope.' }), isError: true }; }
    } else response.error = { code: -32601, message: 'Method not found' };
    return response;
  };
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
    codex: { command, args, env },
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
        const chunks = [];
        let size = 0;
        for await (const part of response.body) {
          size += part.length;
          if (size > MAX_BYTES) throw new Error('MCP response exceeds the response limit');
          chunks.push(part);
        }
        result = JSON.parse(Buffer.concat(chunks).toString('utf8'));
      } catch { result = { jsonrpc: '2.0', id: message.id, error: { code: -32603, message: 'Session context unavailable' } }; }
      if (result) process.stdout.write(`${JSON.stringify(result)}\n`);
    }
    if (pending.length > MAX_BYTES) throw new Error('MCP frame exceeds the request limit');
  }
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  stdio().catch(() => { process.stderr.write('RAGFlow session MCP transport failed\n'); process.exitCode = 1; });
}
