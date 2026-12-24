import { randomUUID } from 'node:crypto';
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
  let starting = false;
  let cancelPending = false;

  function interrupt() {
    if (!activeTurnId) {
      cancelPending = starting;
      return starting;
    }
    cancelPending = false;
    request('turn/interrupt', { threadId, turnId: activeTurnId }).catch(() => {});
    return true;
  }
  let selectedModel;
  async function listModels(currentModel) {
    const choices = [];
    let cursor;
    do {
      const page = await request('model/list', { cursor, limit:100 });
      for (const model of page.data) {
        if (!model.hidden && model.model) choices.push({value:model.model,label:model.displayName || model.model});
      }
      cursor = page.nextCursor;
    } while (cursor && choices.length < 1000);
    publish(session, 'models', {choices, currentModel});
  }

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
    const options = {
      approvalPolicy: 'on-request',
      cwd: session.root,
      ...(session.mcp && { config: { mcp_servers: { ragflow_session: session.mcp.codex } } }),
      sandbox: 'workspace-write',
    };
    let result;
    if (session.resumeId) {
      result = await request('thread/resume', {
        ...options, threadId: session.resumeId, excludeTurns: true,
      }).catch(() => null);
    }
    const resumed = Boolean(session.resumeId && result?.thread?.id === session.resumeId);
    const persist = Boolean(session.chatId && !session.mcp);
    if (!resumed) result = await request('thread/start', { ...options, ephemeral: !persist });
    threadId = result.thread.id;
    listModels(result.model).catch(()=>publish(session,'models',{choices:[],currentModel:result.model}));
    ready = true;
    session.ready = true;
    publish(session, 'ready', {
      provider: 'codex',
      nativeSessionId: threadId,
      resumed,
      capabilities: {
        streaming: true,
        approval: true,
        cancellation: true,
        resume: persist,
      },
    });
  }

  function approval(method, id, params) {
    const requestId = randomUUID();
    const permissions = method === 'item/permissions/requestApproval';
    const choices = permissions ? ['accept', 'decline'] : ['accept', 'decline', 'cancel'];
    const availableDecisions = choices.filter(choice =>
      (!params.availableDecisions || params.availableDecisions.includes(choice)) &&
      (choice !== 'accept' || !params.grantRoot));
    session.pendingApprovals.set(requestId, {
      generation: session.generation,
      nativeId: id,
      kind: 'approval',
      respond(decision) {
        if (!availableDecisions.includes(decision)) throw new Error('Unsupported approval choice');
        respond(id, permissions
          ? { permissions: decision === 'accept' ? params.permissions : {}, scope: 'turn' }
          : { decision });
      },
      deny: () => respond(id, permissions ? { permissions: {}, scope: 'turn' } : { decision: 'cancel' }),
    });
    publish(session, 'approval_request', {
      requestId, nativeMethod: method, turnId: params.turnId,
      params: {
        command: params.command, cwd: params.cwd, reason: params.reason,
        kind: params.kind, grantRoot: params.grantRoot, itemId: params.itemId,
        permissions: params.permissions ?? params.additionalPermissions,
        networkApprovalContext: params.networkApprovalContext, availableDecisions,
      },
    });
  }

  function userInput(id, params) {
    const requestId = randomUUID();
    if (params.questions.some(question => question.isSecret)) {
      respond(id, { answers: {} });
      publish(session, 'error', { error: 'Secret input requires the native harness.' });
      return;
    }
    session.pendingApprovals.set(requestId, {
      generation: session.generation, nativeId: id, kind: 'user_input',
      respond(values) {
        const answers = Object.fromEntries(params.questions.map(question => {
          const value = values[question.id];
          if (typeof value !== 'string' || !value.trim() ||
              (question.options?.length && !question.isOther &&
                !question.options.some(option => option.label === value))) {
            throw new Error('Invalid or missing answer');
          }
          return [question.id, { answers: [value] }];
        }));
        respond(id, { answers });
      },
      deny: () => respond(id, { answers: {} }),
    });
    publish(session, 'user_input_request', {
      requestId, questions: params.questions, turnId: params.turnId,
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
      else sendLine(session, { jsonrpc: '2.0', id: message.id, error: { code: -32601, message: 'Unsupported request' } });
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
    if (message.method === 'item/completed' || message.method === 'item/started') {
      const item = message.params?.item;
      const turnId = message.params?.turnId || activeTurnId;
      if (message.method === 'item/completed') completeMessage(item, turnId);
      if (['commandExecution','fileChange','mcpToolCall','dynamicToolCall','webSearch','collabAgentToolCall'].includes(item?.type)) {
        const started = message.method === 'item/started';
        publish(session, started ? 'tool_started' : 'tool_update', {
          itemId: item.id, turnId, tool: item.tool || item.type,
          status: item.status || (started ? 'running' : 'completed'),
        });
      }
      return true;
    }
    if (message.method === 'item/mcpToolCall/progress') {
      publish(session, 'tool_update', {itemId: message.params.itemId, turnId: message.params.turnId, status: 'running'});
      return true;
    }
    if (message.method === 'turn/started') {
      completedMessages.clear();
      activeTurnId = message.params?.turn?.id || null;
      publish(session, 'turn_started', { turnId: activeTurnId });
      if (cancelPending) interrupt();
      return true;
    }
    if (message.method === 'turn/completed') {
      const turn = message.params?.turn;
      const turnId = turn?.id || activeTurnId;
      if (activeTurnId && activeTurnId !== turnId) return true;
      starting = false;
      cancelPending = false;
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
    if (message.method === 'serverRequest/resolved') {
      for (const [requestId, pending] of session.pendingApprovals) {
        if (pending.nativeId === message.params?.requestId) {
          session.pendingApprovals.delete(requestId);
          clearTimeout(pending.timer);
          publish(session, 'request_resolved', { requestId });
        }
      }
      return true;
    }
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
    close() {
      for (const pending of requests.values()) pending.reject(new Error('Harness stopped'));
      requests.clear();
    },
    async selectModel(model) {
      selectedModel = model;
    },
    async input(value) {
      if (!ready || !threadId) throw new Error('Codex session is not ready');
      if (activeTurnId || starting) throw new Error('Turn already active');
      const input = [textInput(value)];
      starting = true;
      try {
        const result = await request('turn/start', { threadId, input, model:selectedModel });
        if (starting && !activeTurnId) {
          activeTurnId = result.turn.id;
          if (cancelPending) interrupt();
        }
      } finally {
        starting = false;
        cancelPending = false;
      }
    },
    cancel() {
      return initialized && threadId && interrupt();
    },
  };
}
