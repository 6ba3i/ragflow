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

export function createCodexAdapter(session, sendLine, publish, failSession) {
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
    const turnId = activeTurnId;
    request('turn/interrupt', { threadId, turnId }).catch(() => {
      if (activeTurnId === turnId) failSession(session, 'Codex rejected cancellation. Reopen the chat to continue.');
    });
    return true;
  }
  let selectedModel;
  let currentModel;
  async function listModels() {
    const choices = [];
    let cursor;
    const cursors = new Set();
    const deadline = Date.now() + 10_000;
    try {
      do {
        const page = await request('model/list', { cursor, limit:100 }, Math.max(1, deadline - Date.now()));
        for (const model of page.data) {
          if (!model.hidden && model.model) choices.push({value:model.model,label:model.displayName || model.model});
        }
        cursor = page.nextCursor;
        if (cursor && (cursors.has(cursor) || cursors.size >= 10 || choices.length >= 1000)) throw new Error('Model catalogue exceeds the discovery limit');
        cursors.add(cursor);
      } while (cursor);
      publish(session, 'models', {choices, currentModel, requestedModel:selectedModel !== currentModel ? selectedModel : undefined});
    } catch {
      publish(session, 'models', {
        choices:session.models?.choices ?? [], currentModel,
        requestedModel:selectedModel !== currentModel ? selectedModel : undefined,
        error:'Could not load Codex models. Retry model discovery.',
      });
    }
  }

  const completedMessages = new Set();
  const proposals = new Map();
  let ready = false;
  const requests = new Map();

  function request(method, params, timeoutMs) {
    const id = nextId++;
    return new Promise((resolve, reject) => {
      const timer = timeoutMs && setTimeout(() => {
        requests.delete(id);
        reject(new Error('Codex request timed out'));
      }, timeoutMs);
      requests.set(id, { resolve, reject, method, timer });
      sendLine(session, { jsonrpc: '2.0', id, method, params });
    });
  }

  function respond(id, result) {
    sendLine(session, { jsonrpc: '2.0', id, result });
  }

  async function startThread() {
    const options = {
      approvalPolicy: 'on-request',
      cwd: session.root,
      ...(session.mcp && { config: { mcp_servers: { ragflow_session: session.mcp.stdio } } }),
      sandbox: 'workspace-write',
    };
    let result;
    if (session.resumeId) {
      try {
        result = await request('thread/resume', {
          ...options, threadId: session.resumeId, excludeTurns: true,
        });
        if (result?.thread?.id !== session.resumeId) throw new Error('Codex returned a different thread. The saved session was preserved.');
      } catch (error) {
        if (error.code !== -32601 &&
            (error.code !== -32600 || error.message !== `no rollout found for thread id ${session.resumeId}`)) throw error;
      }
    }
    const resumed = Boolean(session.resumeId && result?.thread?.id === session.resumeId);
    const persist = Boolean(session.chatId && !session.mcp);
    if (!resumed) result = await request('thread/start', { ...options, ephemeral: !persist });
    threadId = result.thread.id;
    currentModel = result.model;
    void listModels();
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
    const fileChange = method === 'item/fileChange/requestApproval';
    const proposal = proposals.get(params.itemId);
    const changes = fileChange && proposal && params.threadId === threadId && params.turnId && proposal.turnId === params.turnId
      ? proposal.changes : undefined;
    const reviewIncomplete = fileChange ? !changes :
      permissions ? !params.permissions || !Object.keys(params.permissions).length :
        !params.command && !params.networkApprovalContext;
    const choices = permissions ? ['accept', 'decline'] : ['accept', 'decline', 'cancel'];
    const availableDecisions = choices.filter(choice =>
      (!params.availableDecisions || params.availableDecisions.includes(choice)) &&
      (choice !== 'accept' || (!params.grantRoot && !reviewIncomplete)));
    session.pendingApprovals.set(requestId, {
      generation: session.generation,
      nativeId: id,
      kind: 'approval',
      itemId: params.itemId,
      respond(decision) {
        if (!availableDecisions.includes(decision)) throw new Error('Unsupported approval choice');
        if (decision === 'accept' && fileChange && proposals.get(params.itemId) !== proposal) {
          throw new Error('The file proposal has changed');
        }
        proposals.delete(params.itemId);
        respond(id, permissions
          ? { permissions: decision === 'accept' ? params.permissions : {}, scope: 'turn' }
          : { decision });
      },
      deny() {
        proposals.delete(params.itemId);
        respond(id, permissions ? { permissions: {}, scope: 'turn' } : { decision: 'cancel' });
      },
    });
    publish(session, 'approval_request', {
      requestId, nativeMethod: method, turnId: params.turnId, itemId: params.itemId,
      params: {
        command: params.command, cwd: params.cwd, reason: params.reason,
        kind: params.kind, grantRoot: params.grantRoot, itemId: params.itemId,
        permissions: params.permissions ?? params.additionalPermissions,
        networkApprovalContext: params.networkApprovalContext, availableDecisions,
        changes, reviewIncomplete,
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
      clearTimeout(pending.timer);
      if (message.error) pending.reject(Object.assign(new Error(message.error.message || 'Codex request failed'), {code:message.error.code}));
      else pending.resolve(message.result);
      if (pending.method === 'initialize' && !message.error) {
        initialized = true;
        sendLine(session, { jsonrpc: '2.0', method: 'initialized' });
        startThread().catch(() => failSession(session, 'Could not open Codex. Check sign-in and session access, then reopen this chat. The saved session was preserved.'));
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
      if (item?.type === 'fileChange' && message.method === 'item/started' &&
          message.params?.threadId === threadId && typeof item.id === 'string' &&
          (proposals.size < 32 || proposals.has(item.id))) {
        const changes = Array.isArray(item.changes) && item.changes.length > 0 &&
          item.changes.length <= 32 && item.changes.every(change =>
            typeof change.path === 'string' && change.path && typeof change.diff === 'string' && change.diff) &&
          Buffer.byteLength(JSON.stringify(item.changes)) <= 64 * 1024 ? item.changes : undefined;
        proposals.set(item.id, {turnId, changes});
      }
      if (message.method === 'item/completed') proposals.delete(item?.id);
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
      proposals.clear();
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
          proposals.delete(pending.itemId);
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
      }).catch(() => failSession(session, 'Could not initialize Codex. Check the installed version and sign-in.'));
    },
    handle,
    close() {
      proposals.clear();
      for (const pending of requests.values()) {
        clearTimeout(pending.timer);
        pending.reject(new Error('Harness stopped'));
      }
      requests.clear();
    },
    async selectModel(model) {
      selectedModel = model;
      publish(session, 'models', {...session.models, currentModel, requestedModel:model !== currentModel ? model : undefined});
    },
    refreshModels: listModels,
    async input(value) {
      if (!ready || !threadId) throw new Error('Codex session is not ready');
      if (activeTurnId || starting) throw new Error('Turn already active');
      const input = [textInput(value)];
      starting = true;
      const requestedModel = selectedModel;
      try {
        const result = await request('turn/start', { threadId, input, model:requestedModel });
        if (requestedModel && requestedModel !== currentModel) {
          currentModel = requestedModel;
          publish(session, 'models', {...session.models, currentModel, requestedModel:undefined});
        }
        if (starting && !activeTurnId) {
          activeTurnId = result.turn.id;
          if (cancelPending) interrupt();
        }
      } catch (error) {
        selectedModel = currentModel;
        publish(session, 'models', {...session.models, currentModel, requestedModel:undefined});
        throw error;
      } finally {
        starting = false;
        cancelPending = false;
      }
    },
    cancel() {
      proposals.clear();
      return initialized && threadId && interrupt();
    },
  };
}
