import { randomUUID } from 'node:crypto';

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
  let streamingId;
  let hasText;
  let cancelled;
  let missingSession = false;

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
      throw new Error('Claude did not confirm the model');
    }
    session.savedModel = value;
  }

  async function initialize() {
    const info = await request('initialize');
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
      respond(request_id, { behavior: 'deny', message: 'Action unavailable' });
      return true;
    }
    if (!session.ready && type === 'result') {
      // Only a missing transcript permits a new process. Account and policy errors must stop here.
      missingSession = Boolean(resumeId && message.errors?.includes('No conversation found with session ID: ' + resumeId));
      if (!missingSession) failSession(session, 'Claude could not open this session. Check Claude Code sign-in and access.');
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
      if (!hasText && !failed && !cancelled && message.result) {
        publish(session, 'assistant_message', { turnId, text: message.result });
      }
      active = undefined;
      publish(session, 'turn_completed', {
        turnId, status: cancelled ? 'cancelled' : failed ? 'failed' : 'completed',
        ...(failed && !cancelled && { error: 'Claude could not complete this turn. Check Claude Code sign-in, model access and usage limits.' }),
      });
    } else if (type === 'stream_event' && !message.parent_tool_use_id) {
      const event = message.event;
      if (event.type === 'message_start') streamingId = event.message.id;
      if (event.type === 'content_block_delta' && event.delta.type === 'text_delta') {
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
      if (type === 'assistant' && !message.parent_tool_use_id && !message.error) {
        const text = blocks.filter(block => block.type === 'text').map(block => block.text).join('');
        if (text) {
          hasText = true;
          publish(session, 'assistant_message', { turnId, itemId: message.message.id, text });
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
      cancelled = hasText = false;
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
