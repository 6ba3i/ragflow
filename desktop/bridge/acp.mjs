import { randomUUID } from 'node:crypto';
function safeError(message) {
  return {
    message: typeof message === 'string' ? message.slice(0, 500) : 'ACP provider error',
  };
}

function textPrompt(value, provider) {
  if (typeof value === 'string') return [{ type: 'text', text: value }];
  if (value && typeof value.text === 'string') return [{ type: 'text', text: value.text }];
  throw new Error(`${provider} input must contain text`);
}

function reviewTool(tool) {
  const evidence = {};
  for (const key of ['title', 'kind', 'status', 'content', 'locations', 'rawInput']) {
    if (Object.hasOwn(tool, key)) evidence[key] = tool[key];
  }
  if (Buffer.byteLength(JSON.stringify(evidence)) > 64 * 1024) return { reviewIncomplete: true };
  const input = tool.rawInput;
  const validInput = input && typeof input === 'object' && !Array.isArray(input);
  const title = typeof tool.title === 'string' ? tool.title : undefined;
  const name = title?.toLowerCase();
  const path = validInput && (input.file_path ?? input.path);
  const filePath = typeof path === 'string' && path.trim() ? path : undefined;
  const details = { tool: title, kind: typeof tool.kind === 'string' ? tool.kind : undefined, reviewIncomplete: true };
  if (Array.isArray(tool.locations) && tool.locations.length <= 32 &&
      tool.locations.every(item => typeof item?.path === 'string' && item.path.trim())) {
    details.locations = tool.locations.map(({ path, line }) => ({
      path, ...(Number.isInteger(line) && line > 0 && { line }),
    }));
  }
  if (name === 'read' || tool.kind === 'read') {
    const locations = details.locations ?? [];
    const target = filePath ?? locations[0]?.path;
    if (name !== 'read' || tool.kind !== 'read' || !target || /\p{Cc}/u.test(target) ||
        (tool.content != null && (!Array.isArray(tool.content) || tool.content.length)) ||
        (tool.locations != null && !details.locations) || locations.length > 1 ||
        (locations.length && locations[0].path !== target)) return details;
    if (input != null && (!validInput ||
        Object.keys(input).some(key => !['path', 'file_path', 'offset', 'limit'].includes(key)) ||
        (input.path !== undefined && input.path !== target) ||
        (input.file_path !== undefined && input.file_path !== target) ||
        (input.offset !== undefined && (!Number.isSafeInteger(input.offset) || input.offset < 0)) ||
        (input.limit !== undefined && (!Number.isSafeInteger(input.limit) || input.limit < 1)))) return details;
    if (!locations.length) details.locations = [{ path: target }];
    if (input?.offset !== undefined || input?.limit !== undefined) {
      details.scope = { offset: input.offset, limit: input.limit };
    }
    details.reviewIncomplete = false;
    return details;
  }
  if (Array.isArray(tool.content) && tool.content.length > 0 && tool.content.length <= 32 &&
      tool.content.every(item => item?.type === 'diff' && typeof item.path === 'string' && item.path.trim() &&
        (typeof item.oldText === 'string' || item.oldText === null) && typeof item.newText === 'string')) {
    details.content = tool.content.map(({ path, oldText, newText }) => ({ type: 'diff', path, oldText, newText }));
    details.reviewIncomplete = !['edit', 'delete', 'move'].includes(tool.kind);
  }
  if (!validInput) return details;
  if ((input.path && input.file_path && input.path !== input.file_path) ||
      (input.cwd && input.workdir && input.cwd !== input.workdir)) return { reviewIncomplete: true };
  const keysAllowed = keys => Object.keys(input).every(key => keys.includes(key));
  if (['bash', 'execute', 'shell'].includes(name) || tool.kind === 'execute') {
    details.kind = 'execute';
    if (typeof input.command === 'string' && input.command.trim()) details.command = input.command;
    const cwd = input.cwd ?? input.workdir;
    if (typeof cwd === 'string') details.cwd = cwd;
    if (input.run_in_background === true) details.reason = 'Run in the background';
    details.reviewIncomplete = !details.command || !keysAllowed([
      'command', 'cwd', 'workdir', 'description', 'timeout', 'timeoutMs', 'run_in_background',
    ]);
  } else if (['write', 'writefile'].includes(name) && filePath && typeof input.content === 'string') {
    details.kind = 'edit';
    details.reason = 'Replace the complete file contents';
    details.content = [{ type: 'diff', kind: 'update', path: filePath, oldText: null, newText: input.content }];
    details.reviewIncomplete = !keysAllowed(['file_path', 'path', 'content']);
  } else if (['edit', 'editfile'].includes(name) && filePath &&
      typeof input.old_string === 'string' && input.old_string.length && typeof input.new_string === 'string') {
    details.kind = 'edit';
    details.reason = input.replace_all === true ? 'Replace every matching occurrence' : 'Replace one matching occurrence';
    details.content = [{ type: 'diff', path: filePath, oldText: input.old_string, newText: input.new_string }];
    details.reviewIncomplete = !keysAllowed(['file_path', 'path', 'old_string', 'new_string', 'replace_all']) ||
      (input.replace_all !== undefined && typeof input.replace_all !== 'boolean');
  } else if (name === 'str_replace_editor' && filePath) {
    details.kind = 'edit';
    if (input.command === 'create' && typeof input.file_text === 'string') {
      details.reason = 'Create a file with these complete contents';
      details.content = [{ type: 'diff', path: filePath, oldText: null, newText: input.file_text }];
    } else if (input.command === 'str_replace' && typeof input.old_str === 'string' && input.old_str.length &&
        (input.new_str === undefined || typeof input.new_str === 'string')) {
      details.reason = 'Replace one matching occurrence';
      details.content = [{ type: 'diff', path: filePath, oldText: input.old_str, newText: input.new_str ?? '' }];
    }
    details.reviewIncomplete = !['create', 'str_replace'].includes(input.command) || !details.content ||
      !keysAllowed(['command', 'path', 'file_text', 'old_str', 'new_str', 'insert_line', 'view_range']) ||
      (input.insert_line != null || input.view_range != null);
  }
  return details;
}

export function createAcpAdapter(session, sendLine, publish, provider = session.provider, failSession) {
  let nextId = 1;
  let initialized = false;
  let sessionId = null;
  let active = null;
  let messageId;
  const requests = new Map();
  const tools = new Map();
  let modelOption;
  function updateModels({ configOptions, models }) {
    const option = configOptions?.find(item => item.type === 'select' && (item.category === 'model' || item.id === 'model'));
    modelOption = option?.id;
    const choices = option
      ? option.options.flatMap(group => group.options ?? [group]).map(item=>({value:item.value, label:item.name || item.value}))
      : (models?.availableModels ?? []).map(item=>({value:item.modelId, label:item.name || item.modelId}));
    publish(session,'models',{choices, currentModel:option?.currentValue ?? models?.currentModelId});
  }

  function request(method, params) {
    const id = nextId++;
    sendLine(session, { jsonrpc: '2.0', id, method, params });
    return new Promise((resolve, reject) => requests.set(id, { resolve, reject, method }));
  }

  function response(id, result) {
    sendLine(session, { jsonrpc: '2.0', id, result });
  }

  function forgetTool(itemId) {
    tools.delete(itemId);
    for (const [requestId, pending] of session.pendingApprovals) {
      if (pending.itemId !== itemId) continue;
      clearTimeout(pending.timer);
      session.pendingApprovals.delete(requestId);
      pending.deny();
      publish(session, 'request_resolved', { requestId, kind: pending.kind, itemId, status: 'expired' });
    }
  }

  function rememberTool(update) {
    const itemId = update.toolCallId;
    if (typeof itemId !== 'string' || !itemId || itemId.length > 1024) return;
    const previous = tools.get(itemId);
    const fields = {};
    for (const key of ['title', 'kind', 'status', 'content', 'locations', 'rawInput']) {
      if (Object.hasOwn(update, key)) fields[key] = update[key];
    }
    const merged = { ...previous?.tool, ...fields };
    if ('rawInput' in fields && JSON.stringify(fields.rawInput) !== JSON.stringify(previous?.tool.rawInput)) {
      if (!('content' in fields)) delete merged.content;
      if (!('locations' in fields)) delete merged.locations;
    }
    if (['completed', 'failed', 'cancelled'].includes(merged.status)) {
      forgetTool(itemId);
      return;
    }
    if (previous && JSON.stringify(merged) === JSON.stringify(previous.tool)) return;
    forgetTool(itemId);
    if (tools.size >= 32) return;
    const bounded = Buffer.byteLength(JSON.stringify(merged)) <= 64 * 1024;
    tools.set(itemId, { turnId: active, tool: bounded ? merged : {}, bounded, receivedAt: Date.now() });
  }

  function permissionRequest(id, params) {
    if (!session.ready || params.sessionId !== sessionId) {
      response(id, { outcome: { outcome: 'cancelled' } });
      return;
    }
    const requestId = randomUUID();
    const itemId = params.toolCall?.toolCallId;
    if (params.toolCall) rememberTool(params.toolCall);
    const proposal = tools.get(itemId);
    const sameTurn = proposal && proposal.turnId === active && proposal.bounded &&
      Date.now() - proposal.receivedAt < 10 * 60_000;
    const tool = { ...(sameTurn && proposal.tool), ...params.toolCall };
    const nativeName = params.toolCall?._meta?.['codebuddy.ai/toolName'];
    if (provider === 'codebuddy' && typeof nativeName === 'string' && nativeName.length < 100) {
      tool.title = nativeName;
    }
    const details = reviewTool(tool);
    if (details.command && !details.cwd) details.cwd = session.root;
    if (!active || !sameTurn || ['completed', 'failed', 'cancelled'].includes(tool.status)) details.reviewIncomplete = true;
    const nativeOptions = Array.isArray(params.options) && params.options.length <= 32 ? params.options : [];
    const optionIds = nativeOptions.map(item => item?.optionId);
    if (new Set(optionIds).size !== optionIds.length) details.reviewIncomplete = true;
    const options = nativeOptions
      .filter(item => item && ['allow_once', 'reject_once'].includes(item.kind) &&
        typeof item.optionId === 'string' && item.optionId.length > 0 && item.optionId.length <= 1024 &&
        (!details.reviewIncomplete || item.kind !== 'allow_once'))
      .map(({ kind, optionId, name }) => ({ kind, optionId, name: typeof name === 'string' ? name.slice(0, 200) : kind }));
    session.pendingApprovals.set(requestId, {
      generation: session.generation,
      kind: 'approval',
      itemId,
      deny() {
        tools.delete(itemId);
        response(id, { outcome: { outcome: 'cancelled' } });
      },
      respond(decision) {
        const selected = options.find(({ optionId }) => decision?.optionId === optionId);
        if (selected?.kind === 'allow_once' && (tools.get(itemId) !== proposal ||
            Date.now() - proposal.receivedAt >= 10 * 60_000)) throw new Error('Tool proposal changed or expired');
        response(id, { outcome: selected
          ? { outcome: 'selected', optionId: selected.optionId }
          : { outcome: 'cancelled' } });
        tools.delete(itemId);
      },
    });
    publish(session, 'approval_request', {
      requestId, itemId, turnId: active,
      nativeMethod: 'session/request_permission',
      params: { ...details, options },
    });
  }

  async function startSession(capabilities) {
    const options = { cwd: session.root, mcpServers: session.mcp ? [session.mcp.acp] : [] };
    const method = capabilities?.sessionCapabilities?.resume
      ? 'session/resume' : capabilities?.loadSession ? 'session/load' : null;
    let result;
    if (method && session.resumeId) {
      try {
        result = await request(method, { ...options, sessionId: session.resumeId });
        if (!result || (result.sessionId && result.sessionId !== session.resumeId)) {
          throw new Error('The harness returned a different session. The saved session was preserved.');
        }
      } catch (error) {
        if (provider === 'dsh' && error.message === `session is not resumable: ${session.resumeId}`) {
          throw Object.assign(error, { recovery: 'resume_unavailable' });
        }
        const missing = error.message === 'Session not found' ||
          error.message === `Session not found: ${session.resumeId}`;
        if (error.code !== -32601 && !missing) throw error;
      }
    }
    const resumed = Boolean(result && (!result.sessionId || result.sessionId === session.resumeId));
    if (!resumed) result = await request('session/new', options);
    sessionId = resumed ? session.resumeId : result.sessionId;
    if (!sessionId) throw new Error('No session ID');
    if (result.configOptions || result.models || !session.models) updateModels(result);
    session.ready = true;
    publish(session, 'ready', {
      provider, nativeSessionId: sessionId, resumed,
      capabilities: { streaming: true, approval: true, cancellation: true, resume: Boolean(method) },
    });
  }

  function handle(message) {
    if (!message || typeof message !== 'object') return true;
    if (message.id !== undefined && (message.result !== undefined || message.error !== undefined)) {
      const pending = requests.get(message.id);
      if (!pending) return true;
      requests.delete(message.id);
      if (message.error) {
        const error = safeError(message.error.message);
        if (!['initialize', 'session/new', 'session/load', 'session/resume'].includes(pending.method)) publish(session, 'provider_error', { error });
        pending.reject(Object.assign(new Error(error.message), {code:message.error.code}));
      } else {
        pending.resolve(message.result);
      }
      if (pending.method === 'initialize' && !message.error) {
        initialized = true;
        sendLine(session, { jsonrpc: '2.0', method: 'initialized', params: {} });
        startSession(message.result.agentCapabilities).catch(cause =>
          failSession(session, `Could not open ${provider}. The saved session was preserved.`, cause));
      }
      return true;
    }
    if (message.id !== undefined && message.method === 'session/request_permission') {
      permissionRequest(message.id, message.params || {});
      return true;
    }
    if (message.method === 'session/update') {
      if (sessionId && message.params?.sessionId !== sessionId) return true;
      const update = message.params?.update || {};
      const kind = update.sessionUpdate;
      if (kind === 'config_option_update') {
        updateModels(update);
      } else if (!session.ready && session.resumeId) {
        // session/load can replay old messages and tool calls before it resolves.
        return true;
      } else if (kind === 'agent_message_chunk') {
        const content = update.content || {};
        if (content.type === 'text') {
          messageId ??= randomUUID();
          publish(session, 'assistant_delta', { text: content.text || '', turnId: active, itemId:messageId });
        }
      } else if (kind === 'tool_call') {
        messageId = undefined;
        rememberTool(update);
        publish(session, 'tool_started', { itemId: update.toolCallId, turnId: active, tool: update.title || update.kind || 'tool', status: update.status || 'running' });
      } else if (kind === 'tool_call_update') {
        messageId = undefined;
        rememberTool(update);
        publish(session, 'tool_update', { itemId: update.toolCallId, turnId: active, status: update.status || 'running' });
      } else if (kind === 'plan') {
        publish(session, 'progress', { title: update.title || 'plan update' });
      } else {
        publish(session, 'protocol_event', { method: kind || 'session/update' });
      }
      return true;
    }
    publish(session, 'protocol_event', { method: message.method || 'unknown' });
    return true;
  }

  return {
    get activeTurnId() { return active; },
    onSpawn() {
      request('initialize', {
        protocolVersion: 1,
        clientCapabilities: {},
        clientInfo: { name: 'ragflow-desktop-harness', version: '0.1.0' },
      }).catch(cause => failSession(session, `Could not initialize ${provider}. Check the installed version and sign-in.`, cause));
    },
    handle,
    close() {
      tools.clear();
      for (const pending of requests.values()) pending.reject(new Error('Harness stopped'));
      requests.clear();
    },
    async selectModel(modelId) {
      if (modelOption) {
        const result = await request('session/set_config_option', { sessionId, configId: modelOption, value: modelId });
        updateModels(result);
        if (session.models.currentModel !== modelId) throw new Error('Model change was not confirmed');
      } else {
        await request('session/set_model', {sessionId, modelId});
      }
    },
    async input(value) {
      if (!initialized || !sessionId) throw new Error(`${provider} session is not ready`);
      if (active) throw new Error('Turn already active');
      const prompt = textPrompt(value, provider);
      const turnId = String(nextId);
      active = turnId;
      tools.clear();
      messageId = undefined;
      publish(session, 'turn_started', { turnId });
      try {
        const result = await request('session/prompt', { sessionId, prompt });
        publish(session, 'turn_completed', { turnId, status: result.stopReason || 'unknown' });
      } catch (error) {
        publish(session, 'turn_completed', { turnId, status: 'failed' });
        throw error;
      } finally {
        tools.clear();
        active = null;
        messageId = undefined;
      }
    },
    cancel() {
      if (!initialized || !sessionId || !active) return false;
      tools.clear();
      sendLine(session, { jsonrpc: '2.0', method: 'session/cancel', params: { sessionId } });
      return true;
    },
  };
}
