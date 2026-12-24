const approvalMethods = new Set([
  'item/commandExecution/requestApproval',
  'item/fileChange/requestApproval',
  'item/permissions/requestApproval',
]);

function textInput(value) {
  if (typeof value === 'string') return { type: 'text', text: value };
  if (value && typeof value.text === 'string') return { type: 'text', text: value.text };
  throw new Error('Codex input must contain text');
}

function safeProviderError(params) {
  const error = params?.error || {};
  return {
    message: typeof error.message === 'string' ? error.message.slice(0, 500) : 'Codex provider error',
    code: typeof error.codexErrorInfo === 'object' ? Object.keys(error.codexErrorInfo) : [],
    willRetry: Boolean(params?.willRetry),
  };
}

export function createCodexAdapter(session, sendLine, publish) {
  let nextId = 1;
  let initialized = false;
  let threadId = null;
  let activeTurnId = null;
  const completedMessages = new Set();
  let ready = false;
  const requests = new Map();

  function request(method, params) {
    const id = nextId++;
    sendLine(session, { jsonrpc: '2.0', id, method, params });
    return new Promise((resolve, reject) => requests.set(id, { resolve, reject, method }));
  }

  function respond(id, result) {
    sendLine(session, { jsonrpc: '2.0', id, result });
  }

  async function startThread() {
    const result = await request('thread/start', {
      approvalPolicy: 'on-request',
      cwd: session.root,
      ephemeral: true,
      sandbox: 'workspace-write',
    });
    threadId = result.thread.id;
    ready = true;
    session.ready = true;
    publish(session, 'ready', {
      provider: 'codex',
      nativeSessionId: threadId,
      capabilities: {
        streaming: true,
        approval: true,
        cancellation: true,
        resume: false,
      },
    });
  }

  function approval(method, id, params) {
    const requestId = `${session.id}:approval:${id}`;
    session.pendingApprovals.set(requestId, {
      generation: session.generation,
      kind: 'approval',
      used: false,
      respond: (decision) => {
        respond(id, { decision });
      },
    });
    publish(session, 'approval_request', {
      requestId,
      nativeMethod: method,
      params: {
        command: params.command ?? null,
        cwd: params.cwd ?? null,
        reason: params.reason ?? null,
        availableDecisions: params.availableDecisions ?? null,
        threadId: params.threadId ?? null,
        turnId: params.turnId ?? null,
        itemId: params.itemId ?? null,
      },
    });
  }

  function userInput(id, params) {
    const requestId = `${session.id}:input:${id}`;
    session.pendingApprovals.set(requestId, {
      generation: session.generation,
      kind: 'user_input',
      used: false,
      respond: (answers) => respond(id, { answers }),
    });
    publish(session, 'user_input_request', {
      requestId,
      questions: params.questions,
      threadId: params.threadId,
      turnId: params.turnId,
    });
  }

  function completeMessage(item, turnId) {
    if (item?.type !== 'agentMessage' || !item.text || completedMessages.has(item.id)) return;
    completedMessages.add(item.id);
    publish(session, 'assistant_message', { text: item.text, itemId: item.id, turnId });
  }

  function handle(message) {
    if (!message || typeof message !== 'object') return true;
    if (message.id !== undefined && (message.result !== undefined || message.error !== undefined)) {
      const pending = requests.get(message.id);
      if (!pending) return true;
      requests.delete(message.id);
      if (message.error) pending.reject(new Error(message.error.message || 'Codex request failed'));
      else pending.resolve(message.result);
      if (pending.method === 'initialize' && !message.error) {
        initialized = true;
        sendLine(session, { jsonrpc: '2.0', method: 'initialized' });
        startThread().catch((error) => publish(session, 'error', { error: error.message }));
      }
      return true;
    }
    if (message.id !== undefined && message.method && message.params) {
      if (approvalMethods.has(message.method)) approval(message.method, message.id, message.params);
      else if (message.method === 'item/tool/requestUserInput') userInput(message.id, message.params);
      else respond(message.id, {});
      return true;
    }
    if (message.method === 'item/agentMessage/delta') {
      publish(session, 'assistant_delta', {
        text: message.params?.delta || '',
        turnId: message.params?.turnId || activeTurnId,
        itemId: message.params?.itemId || null,
      });
      return true;
    }
    if (message.method === 'item/completed') {
      completeMessage(message.params?.item, message.params?.turnId || activeTurnId);
      return true;
    }
    if (message.method === 'turn/started') {
      completedMessages.clear();
      activeTurnId = message.params?.turn?.id || null;
      publish(session, 'turn_started', { turnId: activeTurnId });
      return true;
    }
    if (message.method === 'turn/completed') {
      const turn = message.params?.turn;
      const turnId = turn?.id || activeTurnId;
      for (const item of turn?.items || []) completeMessage(item, turnId);
      publish(session, 'turn_completed', {
        turnId,
        status: turn?.status,
        error: turn?.error ? safeProviderError(turn) : undefined,
      });
      activeTurnId = null;
      return true;
    }
    if (message.method === 'error') {
      publish(session, 'provider_error', { error: safeProviderError(message.params) });
      return true;
    }
    if (message.method === 'thread/started') {
      publish(session, 'native_thread_started', { nativeSessionId: message.params?.thread?.id || null });
      return true;
    }
    if (message.method === 'serverRequest/resolved') return true;
    publish(session, 'protocol_event', { method: message.method || 'unknown' });
    return true;
  }

  return {
    get activeTurnId() { return activeTurnId; },
    onSpawn() {
      request('initialize', {
        clientInfo: { name: 'ragflow-desktop-harness', version: '0.1.0' },
        capabilities: { experimentalApi: true, requiredHumanApproval: true },
      }).catch((error) => publish(session, 'error', { error: error.message }));
    },
    handle,
    async input(value) {
      if (!ready || !threadId) throw new Error('Codex session is not ready');
      const input = [textInput(value)];
      const result = await request('turn/start', { threadId, input });
      activeTurnId = result.turn?.id || activeTurnId;
    },
    cancel() {
      if (!initialized || !threadId || !activeTurnId) return false;
      request('turn/interrupt', { threadId, turnId: activeTurnId }).catch(() => {});
      return true;
    },
  };
}
