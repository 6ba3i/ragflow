import { randomUUID } from 'node:crypto';

// Approvals enter the replay queue. Never offer to approve an action with hidden fields.
function sensitiveInput(value) {
  if (!value || typeof value !== 'object') return false;
  const sensitive = /(?:secret|password|passphrase|authorization|cookie|api[_-]?key|token|private[_-]?key)$/i;
  return Object.entries(value).some(([key, item]) =>
    (sensitive.test(key) && Boolean(item)) || sensitiveInput(item));
}

export function createClaudeAdapter(session, sendLine, publish, failSession, resumeId) {
  const persist = Boolean(session.chatId && !session.mcp);
  const nativeId = resumeId || randomUUID();
  const args = [
    '-p', '--verbose', '--input-format', 'stream-json', '--output-format', 'stream-json',
    '--include-partial-messages', '--permission-mode', 'default', '--permission-prompt-tool', 'stdio',
    ...(persist ? [resumeId ? '--resume' : '--session-id', nativeId] : ['--no-session-persistence']),
  ];
  const requests = new Map();
  let models = [];
  let active;
  const streamed = new Set();
  let streamingId;
  let hasText;
  let cancelled;
  let missingSession = false;
  let providerError;

  function request(subtype, params = {}) {
    const request_id = randomUUID();
    sendLine(session, { type: 'control_request', request_id, request: { subtype, ...params } });
    return new Promise((resolve, reject) => requests.set(request_id, { resolve, reject }));
  }

  async function selectModel(value) {
    const choice = models.find(model => model.value === value);
    if (!choice) throw new Error('Claude model unavailable');
    const result = await request('set_model', { model: value });
    if (!result?.model || (result.model !== value && result.model !== choice.resolvedModel)) {
      failSession(session, 'Claude did not confirm the model. Reopen the chat to continue.');
      throw new Error('Claude did not confirm the model');
    }
    session.savedModel = value;
  }

  async function initialize() {
    const info = await request('initialize');
    if (session.mcp) {
      const name = 'ragflow_session';
      const result = await request('mcp_set_servers', { servers: { [name]: { type: 'stdio', ...session.mcp.stdio } } });
      const status = await request('mcp_status');
      if (!result.added?.includes(name) ||
          !status.mcpServers?.some(server => server.name === name && server.status === 'connected')) {
        failSession(session, 'Claude could not connect to the selected Memory or Knowledge tools.');
        return;
      }
    }
    models = (info.models ?? []).filter(model => typeof model?.value === 'string' && model.value);
    const choices = models.map(({ value, displayName }) => ({ value, label: displayName || value }));
    if (session.savedModel) {
      if (models.some(model => model.value === session.savedModel)) {
        await selectModel(session.savedModel);
      } else {
        session.savedModel = undefined;
        publish(session, 'error', { error: 'The saved Claude model is unavailable. Using the provider default.' });
      }
    }
    publish(session, 'models', { choices, currentModel: session.savedModel || '' });
    session.ready = true;
    publish(session, 'ready', {
      provider: 'claude', nativeSessionId: persist ? nativeId : undefined, resumed: Boolean(resumeId),
      capabilities: { streaming: true, approval: true, cancellation: true, resume: persist },
    });
  }

  function respond(id, response) {
    sendLine(session, { type: 'control_response', response: { subtype: 'success', request_id: id, response } });
  }

  function control({ request_id: id, request }) {
    if (typeof id !== 'string' || !id || id.length > 256) throw new Error('Invalid request ID');
    if (request?.subtype !== 'can_use_tool') {
      sendLine(session, { type: 'control_response', response: {
        subtype: 'error', request_id: id, error: 'Unsupported Claude request',
      } });
      return;
    }
    const { tool_name: tool, input } = request;
    const deny = () => respond(id, { behavior: 'deny', message: 'Permission denied' });
    if (!active || cancelled || typeof tool !== 'string' || !input ||
        typeof input !== 'object' || Array.isArray(input)) return deny();
    if (request.isSecret || request.secret || sensitiveInput(input)) {
      deny();
      publish(session, 'error', { error: 'Sensitive input requires the native Claude Code CLI.' });
      return;
    }
    const requestId = randomUUID();
    const pending = { nativeId: id, generation: session.generation, deny };
    const common = { requestId, nativeMethod: tool, turnId: active };
    if (tool === 'AskUserQuestion') {
      if (!Array.isArray(input.questions) || !input.questions.length || input.questions.length > 4 ||
          input.questions.some(q => !q || typeof q.question !== 'string' ||
            !q.question.trim() || !Array.isArray(q.options) ||
            q.options.some(option => typeof option?.label !== 'string')) ||
          new Set(input.questions.map(q => q.question)).size !== input.questions.length) return deny();
      const questions = input.questions.map((q, index) => ({
        id: String(index), question: q.question, header: typeof q.header === 'string' ? q.header : '',
        options: q.options.map(({ label, description }) => ({
          label, description: typeof description === 'string' ? description : '',
        })),
        isOther: true, multiSelect: q.multiSelect === true,
      }));
      session.pendingApprovals.set(requestId, {
        ...pending, kind: 'user_input',
        respond(values) {
          const answers = Object.fromEntries(questions.map(q => {
            const value = values[q.id];
            const items = q.multiSelect ? value : [value];
            if (!Array.isArray(items) || !items.length || items.length > q.options.length + 1 ||
                items.some(item => typeof item !== 'string' || !item.trim())) throw new Error('Invalid answer');
            return [q.question, items.join(', ')];
          }));
          respond(id, { behavior: 'allow', updatedInput: { ...input, answers } });
        },
      });
      publish(session, 'user_input_request', { ...common, questions });
      return;
    }
    const { file_path, old_string, new_string, content, ...other } = input;
    const edit = tool === 'Edit';
    const write = tool === 'Write';
    const file = edit || write;
    const supported = file || ['Bash', 'Read', 'Glob', 'Grep', 'WebFetch', 'WebSearch', 'Agent', 'Task'].includes(tool) ||
      tool.startsWith('mcp__');
    const reviewIncomplete = !supported || Buffer.byteLength(JSON.stringify(input)) > 64 * 1024 ||
      (file && (typeof file_path !== 'string' || !file_path.trim() ||
        (edit ? typeof old_string !== 'string' || typeof new_string !== 'string' : typeof content !== 'string'))) ||
      (tool === 'Bash' && (typeof input.command !== 'string' || !input.command.trim()));
    if (write) {
      if (old_string !== undefined) other.old_string = old_string;
      if (new_string !== undefined) other.new_string = new_string;
    } else if (edit && content !== undefined) other.content = content;
    const details = file ? {
      changes: [{ path: file_path, kind: edit ? 'update' : 'Write or replace file',
        oldText: edit ? old_string : undefined, newText: edit ? new_string : content }],
      permissions: Object.keys(other).length ? other : undefined,
    } : { permissions: input, ...(tool === 'Bash' && { cwd: session.root }) };
    session.pendingApprovals.set(requestId, {
      ...pending, kind: 'approval',
      respond(decision) {
        if (decision === 'accept' && !reviewIncomplete) respond(id, { behavior: 'allow', updatedInput: input });
        else deny();
      },
    });
    publish(session, 'approval_request', {
      ...common, itemId: request.tool_use_id,
      params: { tool, reviewIncomplete, ...(!reviewIncomplete && details),
        availableDecisions: reviewIncomplete ? ['decline'] : ['accept', 'decline'] },
    });
  }

  function handle(message) {
    const { type, response, request_id, session_id } = message;
    if (type === 'control_response') {
      const pending = requests.get(response?.request_id);
      if (!pending) return true;
      requests.delete(response.request_id);
      if (response.subtype === 'success') pending.resolve(response.response);
      else pending.reject(new Error('Claude rejected the control request'));
      return true;
    }
    if (type === 'control_request') {
      control(message);
      return true;
    }
    if (type === 'control_cancel_request') {
      for (const [requestId, pending] of session.pendingApprovals) {
        if (pending.nativeId !== request_id) continue;
        clearTimeout(pending.timer);
        session.pendingApprovals.delete(requestId);
        publish(session, 'request_resolved', { requestId, kind: pending.kind, status: 'cancelled' });
      }
      return true;
    }
    if (type === 'assistant' && typeof message.error === 'string') providerError = message.error;
    if (!session.ready && type === 'result') {
      // Only a missing transcript permits a new process. Account and policy errors must stop here.
      missingSession = Boolean(resumeId && message.subtype === 'error_during_execution' &&
        message.is_error === true && Array.isArray(message.errors) && message.errors.length === 1 &&
        message.errors[0] === 'No conversation found with session ID: ' + resumeId);
      if (!missingSession) failSession(session, 'Claude could not open this session. Check Claude Code sign-in and access.', message.errors?.[0]);
      return true;
    }
    if (session_id && persist && session_id !== nativeId) {
      failSession(session, 'Claude returned a different session.');
      return true;
    }
    if (!active) return true;
    const turnId = active;
    if (type === 'result') {
      const failed = message.is_error || message.subtype !== 'success';
      if (!hasText && !failed && message.result) {
        publish(session, 'assistant_message', { turnId, text: message.result });
      }
      active = undefined;
      publish(session, 'turn_completed', {
        turnId, status: cancelled ? 'cancelled' : failed ? 'failed' : 'completed',
        ...(failed && !cancelled && { error: { code: providerError, message: 'Claude could not complete this turn.' } }),
      });
    } else if (type === 'stream_event' && !message.parent_tool_use_id) {
      const event = message.event;
      if (event.type === 'message_start') streamingId = event.message.id;
      if (event.type === 'content_block_delta' && event.delta.type === 'text_delta') {
        streamed.add(streamingId);
        hasText = true;
        publish(session, 'assistant_delta', { turnId, itemId: streamingId, text: event.delta.text });
      }
    } else if (type === 'assistant' || type === 'user') {
      const blocks = message.message?.content;
      if (!Array.isArray(blocks)) return true;
      for (const block of blocks) {
        if (block.type === 'tool_use') {
          publish(session, 'tool_started', { turnId, itemId: block.id, tool: block.name, status: 'running' });
        } else if (block.type === 'tool_result') {
          publish(session, 'tool_update', { turnId, itemId: block.tool_use_id, status: block.is_error ? 'failed' : 'completed' });
        }
      }
      // Claude can finalize separate text blocks under one message ID.
      if (type === 'assistant' && !message.parent_tool_use_id && !message.error && !streamed.has(message.message.id)) {
        const text = blocks.filter(block => block.type === 'text').map(block => block.text).join('');
        if (text) {
          hasText = true;
          publish(session, 'assistant_delta', { turnId, itemId: message.message.id, text });
        }
      }
    }
    return true;
  }

  return {
    args,
    get missingSession() { return missingSession; },
    onSpawn() {
      initialize().catch(() => {
        if (!missingSession) failSession(session, 'Could not initialize Claude Code. Check your installed version and sign-in.');
      });
    },
    handle,
    selectModel,
    input(text) {
      active = session.turn;
      providerError = undefined;
      cancelled = hasText = false;
      streamed.clear();
      streamingId = undefined;
      sendLine(session, { type: 'user', message: { role: 'user', content: text } });
      publish(session, 'turn_started', { turnId: active });
    },
    cancel() {
      const turn = active;
      cancelled = true;
      request('interrupt').catch(() => {
        if (active === turn) failSession(session, 'Claude could not interrupt this turn.');
      });
    },
    close() {
      for (const pending of requests.values()) pending.reject(new Error('Claude stopped'));
      requests.clear();
    },
  };
}
