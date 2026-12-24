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

export function createAcpAdapter(session, sendLine, publish, provider = session.provider) {
  let nextId = 1;
  let initialized = false;
  let sessionId = null;
  let active = false;
  const requests = new Map();

  function request(method, params) {
    const id = nextId++;
    sendLine(session, { jsonrpc: '2.0', id, method, params });
    return new Promise((resolve, reject) => requests.set(id, { resolve, reject, method }));
  }

  function response(id, result) {
    sendLine(session, { jsonrpc: '2.0', id, result });
  }

  function permissionRequest(id, params) {
    const requestId = `${session.id}:permission:${id}`;
    session.pendingApprovals.set(requestId, {
      generation: session.generation,
      kind: 'approval',
      used: false,
      respond: (decision) => {
        if (decision === 'cancel') {
          response(id, { outcome: { outcome: 'cancelled' } });
          return;
        }
        const selected = params.options?.find((option) => {
          const allow = decision === 'accept' || decision === 'acceptForSession';
          return Boolean(option.kind === (allow ? 'allow_once' : 'reject_once'));
        }) || params.options?.[0];
        response(id, { outcome: selected ? { outcome: 'selected', optionId: selected.optionId } : { outcome: 'cancelled' } });
      },
    });
    publish(session, 'approval_request', {
      requestId,
      nativeMethod: 'session/request_permission',
      params: {
        toolCall: params.toolCall || null,
        options: params.options || [],
      },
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
        publish(session, 'provider_error', { error });
        pending.reject(new Error(error.message));
      } else {
        pending.resolve(message.result);
      }
      if (pending.method === 'initialize' && !message.error) {
        initialized = true;
        sendLine(session, { jsonrpc: '2.0', method: 'initialized', params: {} });
        request('session/new', { cwd: session.root, mcpServers: [] })
          .then((result) => {
            sessionId = result.sessionId;
            session.ready = true;
            publish(session, 'ready', {
              provider,
              nativeSessionId: sessionId,
              capabilities: { streaming: true, approval: true, cancellation: true, resume: true },
            });
          })
          .catch(() => {});
      }
      return true;
    }
    if (message.id !== undefined && message.method === 'session/request_permission') {
      permissionRequest(message.id, message.params || {});
      return true;
    }
    if (message.method === 'session/update') {
      const update = message.params?.update || {};
      const kind = update.sessionUpdate;
      if (kind === 'agent_message_chunk') {
        const content = update.content || {};
        if (content.type === 'text') publish(session, 'assistant_delta', { text: content.text || '' });
      } else if (kind === 'tool_call') {
        publish(session, 'tool_started', { tool: update.title || update.kind || 'tool' });
      } else if (kind === 'tool_call_update') {
        publish(session, 'tool_update', { status: update.status || null });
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
    get activeTurnId() { return active ? 'active' : null; },
    onSpawn() {
      request('initialize', {
        protocolVersion: 1,
        clientCapabilities: {},
        clientInfo: { name: 'ragflow-desktop-harness', version: '0.1.0' },
      }).catch(() => {});
    },
    handle,
    async input(value) {
      if (!initialized || !sessionId) throw new Error(`${provider} session is not ready`);
      active = true;
      await request('session/prompt', { sessionId, prompt: textPrompt(value, provider) });
      active = false;
      publish(session, 'turn_completed', { status: 'end_turn' });
    },
    cancel() {
      if (!initialized || !sessionId || !active) return false;
      sendLine(session, { jsonrpc: '2.0', method: 'session/cancel', params: { sessionId } });
      active = false;
      return true;
    },
  };
}
