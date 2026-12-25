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

export function createAcpAdapter(session, sendLine, publish, provider = session.provider, failSession) {
  let nextId = 1;
  let initialized = false;
  let sessionId = null;
  let active = null;
  let messageId;
  const requests = new Map();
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

  function permissionRequest(id, params) {
    const requestId = randomUUID();
    const tool = params.toolCall ?? {};
    const evidence = { locations:tool.locations, content:tool.content };
    const bounded = Buffer.byteLength(JSON.stringify(evidence)) <= 64 * 1024;
    const fileChange = ['edit', 'delete', 'move'].includes(tool.kind);
    const reviewIncomplete = fileChange && (!bounded || !Array.isArray(tool.content) || !tool.content.length ||
      !tool.content.every(item => item.type === 'diff' &&
        typeof item.path === 'string' && item.path &&
        (typeof item.oldText === 'string' || typeof item.newText === 'string')));
    const options = (params.options || []).filter(({ kind, optionId }) =>
      ['allow_once', 'reject_once'].includes(kind) && typeof optionId === 'string' &&
      (!reviewIncomplete || kind !== 'allow_once'));
    session.pendingApprovals.set(requestId, {
      generation: session.generation,
      kind: 'approval',
      deny: () => response(id, { outcome: { outcome: 'cancelled' } }),
      respond(decision) {
        const selected = options.find(({ optionId }) => decision?.optionId === optionId);
        response(id, { outcome: selected
          ? { outcome: 'selected', optionId: selected.optionId }
          : { outcome: 'cancelled' } });
      },
    });
    publish(session, 'approval_request', {
      requestId,
      nativeMethod: 'session/request_permission',
      params: {
        tool:tool.title, kind:tool.kind, options,
        ...(bounded && evidence), reviewIncomplete,
      },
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
        startSession(message.result.agentCapabilities).catch(() =>
          failSession(session, `Could not open ${provider}. Check sign-in and session access, then reopen this chat. The saved session was preserved.`));
      }
      return true;
    }
    if (message.id !== undefined && message.method === 'session/request_permission') {
      permissionRequest(message.id, message.params || {});
      return true;
    }
    if (message.method === 'session/update') {
      if (sessionId && message.params?.sessionId && message.params.sessionId !== sessionId) return true;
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
        publish(session, 'tool_started', { itemId: update.toolCallId, turnId: active, tool: update.title || update.kind || 'tool', status: update.status || 'running' });
      } else if (kind === 'tool_call_update') {
        messageId = undefined;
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
      }).catch(() => failSession(session, `Could not initialize ${provider}. Check the installed version and sign-in.`));
    },
    handle,
    close() {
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
      messageId = undefined;
      publish(session, 'turn_started', { turnId });
      try {
        const result = await request('session/prompt', { sessionId, prompt });
        publish(session, 'turn_completed', { turnId, status: result.stopReason || 'unknown' });
      } catch (error) {
        publish(session, 'turn_completed', { turnId, status: 'failed' });
        throw error;
      } finally {
        active = null;
        messageId = undefined;
      }
    },
    cancel() {
      if (!initialized || !sessionId || !active) return false;
      sendLine(session, { jsonrpc: '2.0', method: 'session/cancel', params: { sessionId } });
      return true;
    },
  };
}
