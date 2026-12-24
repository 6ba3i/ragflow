import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from 'react';
import dayjs from 'dayjs';
import { useNavigate } from 'react-router';
import {
  Bot,
  Cable,
  Cpu,
  Database,
  Layers3,
  MessageSquare,
} from 'lucide-react';
import { Routes } from '@/routes-base';
import { NativeRequest, type NativeRequestEvent } from './native-request';
import './styles.css';

type ProviderName = 'codex' | 'codebuddy' | 'dsh';

type Provider = {
  provider: ProviderName;
  configured: boolean;
  available: boolean;
};

type BridgeEvent = NativeRequestEvent & {
  id: string;
  sequence?: number;
  turnId?: string;
  type: string;
  provider?: string;
  text?: string;
  error?: string | { message?: string };
  reason?: string;
  itemId?: string;
  status?: string;
  title?: string;
  tool?: string;
};

type MemoryDocument = {
  path: string;
  content: string;
  revision: string;
};

type View = 'home' | 'harnesses' | 'memory' | 'mcp' | 'models';

const bridgeUrl =
  import.meta.env.VITE_BRIDGE_URL || `http://${window.location.hostname}:43174`;
const knownProviders: Provider[] = [
  { provider: 'codex', configured: false, available: false },
  { provider: 'codebuddy', configured: false, available: false },
  { provider: 'dsh', configured: false, available: false },
];

const providerLabels: Record<ProviderName, string> = {
  codex: 'Codex',
  codebuddy: 'CodeBuddy',
  dsh: 'DeepSeek Harness',
};

const providerProtocols: Record<ProviderName, string> = {
  codex: 'Codex App Server',
  codebuddy: 'Agent Client Protocol',
  dsh: 'Agent Client Protocol',
};

const providerInitials: Record<ProviderName, string> = {
  codex: 'CX',
  codebuddy: 'CB',
  dsh: 'DS',
};

function eventText(event?: BridgeEvent) {
  if (!event) return '';
  if (typeof event.error === 'string') return event.error;
  if (event.error?.message) return event.error.message;
  return (
    event.text ||
    event.tool ||
    event.title ||
    event.reason ||
    event.status ||
    ''
  );
}

function appendEvent(events: BridgeEvent[], event: BridgeEvent) {
  if (event.type === 'protocol_event' || event.type === 'native_thread_started')
    return events;
  if (event.type === 'request_resolved') {
    return events.map((row) =>
      row.requestId === event.requestId ? event : row,
    );
  }
  if (['cancel_requested', 'turn_completed', 'terminal'].includes(event.type)) {
    events = events.filter(
      (row) => !['approval_request', 'user_input_request'].includes(row.type),
    );
  }
  if (event.type === 'tool_update' && event.itemId) {
    const index = events.findIndex(
      (row) =>
        row.type === 'tool_started' &&
        row.itemId === event.itemId &&
        row.turnId === event.turnId,
    );
    if (index >= 0) {
      const updated = events.slice();
      updated[index] = { ...events[index], status: event.status };
      return updated;
    }
  }
  const last = events.at(-1);
  if (
    event.type === 'turn_completed' &&
    event.error &&
    last?.type === 'provider_error' &&
    eventText(last) === eventText(event)
  ) {
    return [...events.slice(0, -1), event];
  }
  if (event.type === 'assistant_message' || event.type === 'assistant_delta') {
    const index = event.itemId
      ? events.findIndex(
          (row) =>
            row.itemId === event.itemId &&
            row.turnId === event.turnId &&
            row.type === 'assistant_message',
        )
      : last?.type === 'assistant_message'
        ? events.length - 1
        : -1;
    if (index >= 0) {
      const current = events[index];
      const text =
        event.type === 'assistant_message'
          ? event.text
          : (current.text ?? '') + event.text;
      const updated = events.slice();
      updated[index] = { ...current, text };
      return updated;
    }
    return [...events, { ...event, type: 'assistant_message' }];
  }
  return [...events, event];
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${bridgeUrl}${path}`, {
    ...init,
    headers: { 'content-type': 'application/json', ...(init?.headers || {}) },
  });
  const body = await response.text();
  const payload = body ? JSON.parse(body) : null;
  if (!response.ok) {
    throw new Error(
      payload?.error || `Bridge request failed (${response.status})`,
    );
  }
  return payload as T;
}

function NavButton({
  active,
  icon,
  label,
  tail,
  onClick,
}: {
  active: boolean;
  icon: ReactNode;
  label: string;
  tail?: string;
  onClick: () => void;
}) {
  return (
    <button
      className={`nav-item ${active ? 'active' : ''}`}
      onClick={onClick}
      aria-label={label}
      aria-current={active ? 'page' : undefined}
      title={label}
    >
      {icon}
      <span>{label}</span>
      {tail && <span className="nav-tail">{tail}</span>}
    </button>
  );
}

export default function HarnessDemo() {
  const navigate = useNavigate();
  const [view, setView] = useState<View>('home');
  const [attempt, setAttempt] = useState(0);
  const [bridge, setBridge] = useState<{
    capability: string;
    providers: Provider[];
    local: boolean;
    checkedAt: string;
  }>();
  const [connectionError, setConnectionError] = useState('');
  const [connecting, setConnecting] = useState(true);
  const { capability = '', providers = [] } = bridge ?? {};
  const bridgeStatus = connecting
    ? 'Connecting…'
    : bridge
      ? 'Connected'
      : 'Offline';
  const [selectedProvider, setSelectedProvider] =
    useState<ProviderName>('codex');
  const [session, setSession] = useState<{ id: string; capability: string }>();
  const sessionId = session?.capability === capability ? session.id : '';
  const [events, setEvents] = useState<BridgeEvent[]>([]);
  const [busy, setBusy] = useState(false);
  const chatScroll = useRef<HTMLDivElement>(null);
  const cursor = useRef(0);
  const [streamError, setStreamError] = useState('');
  const ready =
    !streamError &&
    !!sessionId &&
    events.some((row) => row.type === 'ready') &&
    events.at(-1)?.type !== 'terminal';
  const [turnActive, setTurnActive] = useState(false);
  const working = ready && (busy || turnActive);
  const [message, setMessage] = useState('');
  const [error, setError] = useState('');
  const [memory, setMemory] = useState<MemoryDocument>({
    path: 'MEMORY.md',
    content: '',
    revision: '',
  });
  const [memorySaving, setMemorySaving] = useState(false);

  const authorization = useMemo(
    () => ({ Authorization: `Bearer ${capability}` }),
    [capability],
  );
  const displayedProviders = providers.length ? providers : knownProviders;
  const connectedCount = providers.filter(
    (provider) => provider.available,
  ).length;

  const lastCapability = useRef('');
  const [devices, setDevices] = useState<
    { id: string; address: string; expires: number }[]
  >([]);
  const bridgeRequest = useCallback(
    <T,>(path: string, init?: RequestInit) =>
      request<T>(path, {
        ...init,
        headers: { ...init?.headers, ...authorization },
      }),
    [authorization],
  );

  useEffect(() => {
    if (view !== 'harnesses' || !bridge?.local) return;
    const controller = new AbortController();
    void bridgeRequest<{ devices: typeof devices }>('/v1/devices', {
      signal: controller.signal,
    })
      .then((result) => setDevices(result.devices))
      .catch(() => {
        if (!controller.signal.aborted)
          setConnectionError('Could not load approved browsers');
      });
    return () => controller.abort();
  }, [view, bridge, bridgeRequest]);

  async function revokeDevice(id: string) {
    try {
      await bridgeRequest('/v1/devices/' + id, { method: 'DELETE' });
      setDevices((current) => current.filter((device) => device.id !== id));
    } catch {
      setConnectionError('Could not revoke device. Reconnect to refresh.');
    }
  }

  function reconnect() {
    setAttempt((current) => current + 1);
  }

  useEffect(() => {
    const controller = new AbortController();
    const signal = AbortSignal.any([
      controller.signal,
      AbortSignal.timeout(35000),
    ]);
    async function connect() {
      setConnecting(true);
      setConnectionError('');
      try {
        const { capability, local } = await request<{
          capability: string;
          local: boolean;
        }>('/v1/bootstrap', {
          method: 'POST',
          headers: lastCapability.current
            ? { Authorization: 'Bearer ' + lastCapability.current }
            : {},
          signal,
        });
        const { providers } = await request<{ providers: Provider[] }>(
          '/v1/providers',
          {
            headers: { Authorization: `Bearer ${capability}` },
            signal,
          },
        );
        if (controller.signal.aborted) return;
        lastCapability.current = capability;
        setBridge({
          capability,
          local,
          providers,
          checkedAt: dayjs().format('HH:mm:ss'),
        });
      } catch (cause) {
        if (controller.signal.aborted) return;
        setBridge(undefined);
        setConnectionError(
          cause instanceof TypeError || signal.aborted
            ? `Cannot reach the bridge. Start it with RAGFLOW_BRIDGE_ALLOWED_ORIGINS=${window.location.origin} and try again.`
            : cause instanceof Error
              ? cause.message
              : 'Bridge connection failed',
        );
      } finally {
        if (!controller.signal.aborted) setConnecting(false);
      }
    }
    void connect();
    return () => controller.abort();
  }, [attempt]);

  const loadMemory = useCallback(async () => {
    if (!capability) return;
    setError('');
    try {
      setMemory(
        await request<MemoryDocument>('/v1/memory', { headers: authorization }),
      );
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Memory load failed');
    }
  }, [authorization, capability]);

  useEffect(() => {
    if (view === 'memory' && !memory.revision) void loadMemory();
  }, [view, memory.revision, loadMemory]);

  function openMemory() {
    setView('memory');
  }

  useEffect(() => {
    const element = chatScroll.current;
    if (element) element.scrollTop = element.scrollHeight;
  }, [events, view]);

  useEffect(() => {
    if (!sessionId || !capability) return;
    const controller = new AbortController();
    const { signal } = controller;
    let retry: ReturnType<typeof setTimeout>;
    async function listen() {
      try {
        await consumeEvents(sessionId, capability, signal);
      } catch (cause) {
        if (signal.aborted) return;
        if (cause instanceof Error && cause.name === 'SessionClosed') {
          setStreamError(cause.message);
          setSession(undefined);
          setTurnActive(false);
          return;
        }
        setStreamError('Connection lost. Restoring the conversation…');
        retry = setTimeout(listen, 1500);
      }
    }
    void listen();
    return () => {
      controller.abort();
      clearTimeout(retry);
    };
  }, [sessionId, capability, bridge?.checkedAt]);

  async function closeSession() {
    if (sessionId) {
      try {
        await request(`/v1/sessions/${sessionId}`, {
          method: 'DELETE',
          headers: authorization,
        });
      } catch (cause) {
        setError(
          cause instanceof Error ? cause.message : 'Could not end session',
        );
        return false;
      }
    }
    setSession(undefined);
    setTurnActive(false);
    setStreamError('');
    cursor.current = 0;
    return true;
  }

  async function startSession(provider = selectedProvider) {
    setBusy(true);
    setError('');
    if (!(await closeSession())) {
      setBusy(false);
      return;
    }
    setEvents([]);
    setView('home');
    setSelectedProvider(provider);
    try {
      const result = await request<{ sessionId: string }>('/v1/sessions', {
        method: 'POST',
        headers: { ...authorization, Origin: window.location.origin },
        body: JSON.stringify({ provider }),
      });
      setSession({ id: result.sessionId, capability });
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Session start failed');
    } finally {
      setBusy(false);
    }
  }

  async function consumeEvents(id: string, token: string, signal: AbortSignal) {
    const response = await fetch(
      `${bridgeUrl}/v1/sessions/${id}/events?since=${cursor.current}`,
      {
        signal,
        headers: {
          Authorization: `Bearer ${token}`,
          Origin: window.location.origin,
        },
      },
    );
    if ([401, 403, 404, 409].includes(response.status)) {
      throw Object.assign(
        new Error(
          response.status === 409
            ? 'Event history expired. Open a new chat.'
            : 'Session unavailable. Reconnect and open a new chat.',
        ),
        { name: 'SessionClosed' },
      );
    }
    if (!response.ok || !response.body) throw new Error('Event stream failed');
    if (signal.aborted) return;
    setStreamError('');
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    while (true) {
      const { done, value } = await reader.read();
      if (done) throw new Error('Stream ended');
      buffer += decoder.decode(value, { stream: true });
      const records = buffer.split('\n\n');
      buffer = records.pop() || '';
      for (const record of records) {
        const data = record
          .split('\n')
          .find((line) => line.startsWith('data: '));
        if (!data || signal.aborted) continue;
        const event = JSON.parse(data.slice(6)) as BridgeEvent;
        if (!event.sequence || event.sequence <= cursor.current) continue;
        cursor.current = event.sequence;
        if (event.type === 'turn_started') setTurnActive(true);
        if (event.type === 'turn_completed' || event.type === 'terminal')
          setTurnActive(false);
        setEvents((current) => appendEvent(current, event));
        if (event.type === 'terminal') return;
      }
    }
  }

  async function sendMessage() {
    if (!ready || working || !message.trim()) return;
    const sent = message.trim();
    setEvents((current) => [
      ...current,
      { id: `local:${Date.now()}`, type: 'user_message', text: sent },
    ]);
    setMessage('');
    setBusy(true);
    setError('');
    try {
      await request(`/v1/sessions/${sessionId}/input`, {
        method: 'POST',
        headers: { ...authorization, Origin: window.location.origin },
        body: JSON.stringify({ message: sent }),
      });
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Message failed');
    } finally {
      setBusy(false);
    }
  }

  async function respond(path: string, body: object) {
    if (!sessionId) throw new Error('Session disconnected');
    await request(`/v1/sessions/${sessionId}/${path}`, {
      method: 'POST',
      headers: authorization,
      body: JSON.stringify(body),
    });
  }

  async function cancel() {
    if (!sessionId) return;
    try {
      await respond('cancel', {});
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Cancellation failed');
    }
  }

  async function saveMemory() {
    setMemorySaving(true);
    setError('');
    try {
      const result = await request<{ path: string; revision: string }>(
        '/v1/memory',
        {
          method: 'PUT',
          headers: { ...authorization, Origin: window.location.origin },
          body: JSON.stringify({
            content: memory.content,
            revision: memory.revision,
          }),
        },
      );
      setMemory((current) => ({ ...current, ...result }));
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Memory save failed');
    } finally {
      setMemorySaving(false);
    }
  }

  function openKnowledge() {
    navigate(Routes.Datasets);
  }

  return (
    <div className="harness-demo window">
      <div className="app-shell">
        <aside className="app-sidebar">
          <div className="side-brand">
            <div className="brand-mark">R</div>
            <div className="brand-text">
              <div className="brand-name">RAGFlow</div>
              <div className="brand-sub">Desktop · Local</div>
            </div>
          </div>
          <div className="nav-label">Workspace</div>
          <NavButton
            active={view === 'home'}
            label="Home"
            tail="Chat"
            icon={<MessageSquare />}
            onClick={() => setView('home')}
          />
          <NavButton
            active={view === 'memory'}
            label="Memory"
            tail="Wiki"
            icon={<Layers3 />}
            onClick={openMemory}
          />
          <NavButton
            active={false}
            label="Knowledge"
            icon={<Database />}
            onClick={openKnowledge}
          />
          <div className="nav-label">Integrations</div>
          <NavButton
            active={view === 'models'}
            label="Models"
            icon={<Cpu />}
            onClick={() => setView('models')}
          />
          <NavButton
            active={view === 'mcp'}
            label="MCP"
            icon={<Cable />}
            onClick={() => setView('mcp')}
          />
          <NavButton
            active={view === 'harnesses'}
            label="Harnesses"
            icon={<Bot />}
            onClick={() => setView('harnesses')}
          />
          <div className="side-spacer" />
          <button
            className="side-harness-card"
            onClick={() => setView('harnesses')}
          >
            <div className="shc-top">
              <span className={`status-dot ${bridge ? 'on' : 'off'}`} />{' '}
              <span>Harnesses</span>
            </div>
            <div className="shc-count">
              {bridge ? `${connectedCount} harnesses available` : bridgeStatus}
            </div>
            <div className="shc-sub">Local bridge · native protocols</div>
          </button>
          <div className="side-user">
            <div className="avatar">Y</div>
            <div>
              <div className="su-name">You</div>
              <div className="su-sub">Local workspace</div>
            </div>
          </div>
        </aside>

        <main className="main">
          {view === 'home' && (
            <section className="screen active">
              <div className="application-shell">
                <aside className="convo-list">
                  <div className="convo-head">
                    <span>Harness chats</span>
                    <button
                      className="btn ghost sm"
                      disabled={busy}
                      onClick={() => setView('harnesses')}
                    >
                      + New
                    </button>
                  </div>
                  <div className="convo-scroll">
                    <button className="convo-item active">
                      <span className="harness-logo sm tone-blue">
                        {providerInitials[selectedProvider]}
                      </span>
                      <span className="convo-body">
                        <span className="convo-title">New harness session</span>
                        <span className="convo-snippet">
                          {providerLabels[selectedProvider]}
                        </span>
                        <span className="convo-meta">
                          <span className="dot on" />{' '}
                          {sessionId ? 'Active' : 'Ready to start'}
                        </span>
                      </span>
                    </button>
                  </div>
                </aside>
                <div className="chat-pane">
                  <div className="chat-head">
                    <div className="chat-head-left">
                      <div className="harness-logo sm tone-blue">
                        {providerInitials[selectedProvider]}
                      </div>
                      <div>
                        <div className="chat-title">
                          {providerLabels[selectedProvider]}
                        </div>
                        <div className="chat-meta">
                          {providerProtocols[selectedProvider]} · local bridge
                        </div>
                      </div>
                    </div>
                    {sessionId && (
                      <button
                        className="btn ghost sm"
                        onClick={() => void closeSession()}
                      >
                        End chat
                      </button>
                    )}
                    <button className="memory-chip" onClick={openMemory}>
                      <span className="dot on" /> Memory · Markdown vault
                    </button>
                  </div>
                  <div className="chat-scroll" ref={chatScroll}>
                    <div className="chat-thread">
                      {!sessionId && !busy && !events.length && (
                        <div className="placeholder-card">
                          <div className="eyebrow">Home / Chat</div>
                          <h2>Start a harness conversation</h2>
                          <p>
                            Choose an installed harness, start a native session
                            and keep the provider runtime and permissions under
                            your control.
                          </p>
                          <button
                            className="btn primary"
                            onClick={() => setView('harnesses')}
                          >
                            Choose Harness
                          </button>
                        </div>
                      )}
                      {events.map((event) =>
                        event.type === 'approval_request' ||
                        event.type === 'user_input_request' ? (
                          <NativeRequest
                            key={event.id}
                            event={event}
                            respond={respond}
                          />
                        ) : event.type === 'assistant_message' ? (
                          <div className="msg" key={event.id}>
                            <div className="msg-avatar tone-blue">
                              {providerInitials[selectedProvider]}
                            </div>
                            <div className="msg-content">
                              <p className="whitespace-pre-wrap break-words">
                                {event.text}
                              </p>
                            </div>
                          </div>
                        ) : event.type === 'user_message' ? (
                          <div className="msg msg-user" key={event.id}>
                            <div className="bubble-user">
                              {eventText(event)}
                            </div>
                          </div>
                        ) : event.error ? (
                          <div key={event.id} className="view-sub" role="alert">
                            {eventText(event)}
                          </div>
                        ) : event.type === 'turn_completed' &&
                          event.status === 'failed' ? (
                          <div key={event.id} role="alert">
                            The harness could not finish this turn.
                          </div>
                        ) : event.type === 'turn_completed' &&
                          !['completed', 'end_turn'].includes(
                            event.status ?? '',
                          ) ? (
                          <div key={event.id} role="status">
                            Turn ended · {event.status ?? 'unknown'}
                          </div>
                        ) : [
                            'started',
                            'ready',
                            'turn_started',
                            'turn_completed',
                          ].includes(event.type) ? null : (
                          <div className="tool-card" key={event.id}>
                            <div className="tool-head">
                              <span className="tool-name">
                                {event.tool || event.type.replaceAll('_', ' ')}
                              </span>
                              <span className="tool-arg">
                                {event.tool ? event.status : eventText(event)}
                              </span>
                            </div>
                          </div>
                        ),
                      )}
                      {sessionId &&
                        !ready &&
                        events.at(-1)?.type === 'started' && (
                          <p className="view-sub" role="status">
                            Starting {providerLabels[selectedProvider]}…
                          </p>
                        )}
                      {ready &&
                        !events.some(
                          (event) => event.type === 'user_message',
                        ) && (
                          <p className="view-sub" role="status">
                            {providerLabels[selectedProvider]} is ready. Send a
                            message to begin.
                          </p>
                        )}
                      {working && (
                        <p className="view-sub" role="status">
                          Waiting for {providerLabels[selectedProvider]}…
                        </p>
                      )}
                    </div>
                  </div>
                  <div className="composer-wrap">
                    <div className="composer">
                      <textarea
                        rows={2}
                        value={message}
                        onChange={(event) => setMessage(event.target.value)}
                        onKeyDown={(event) => {
                          if (event.key === 'Enter' && !event.shiftKey) {
                            event.preventDefault();
                            void sendMessage();
                          }
                        }}
                        placeholder={`Message ${providerLabels[selectedProvider]}…`}
                        disabled={!ready}
                      />
                      <div className="composer-foot">
                        <div className="composer-left">
                          <button
                            className="memory-attach"
                            onClick={openMemory}
                          >
                            <span className="dot on" /> Memory.md
                          </button>
                          <span className="composer-hint">
                            Native protocol events · approvals remain with the
                            harness
                          </span>
                        </div>
                        <div>
                          <button
                            className="btn ghost sm"
                            disabled={!working}
                            onClick={() => void cancel()}
                          >
                            Cancel
                          </button>{' '}
                          <button
                            className="btn primary sm"
                            disabled={!ready || working || !message.trim()}
                            onClick={() => void sendMessage()}
                          >
                            Send
                          </button>
                        </div>
                      </div>
                    </div>
                    {streamError && <div role="status">{streamError}</div>}
                    {error && eventText(events.at(-1)) !== error && (
                      <div
                        className="info-note"
                        style={{ margin: '8px auto 0', maxWidth: 720 }}
                      >
                        {error}
                      </div>
                    )}
                  </div>
                </div>
                <aside className="context-panel">
                  <div className="info-section">
                    <div className="card-kicker">Session</div>
                    <div className="server-row">
                      <span>Status</span>
                      <b>
                        <span
                          className={`status-dot ${sessionId ? 'on' : 'off'}`}
                        />{' '}
                        {working ? 'Working' : ready ? 'Ready' : 'Idle'}
                      </b>
                    </div>
                    <div className="server-row">
                      <span>Provider</span>
                      <b>{providerLabels[selectedProvider]}</b>
                    </div>
                    <div className="server-row">
                      <span>Events</span>
                      <b>{events.length}</b>
                    </div>
                  </div>
                  <div className="info-section">
                    <div className="card-kicker">Bridge</div>
                    <p className="view-sub">
                      The local bridge launches the user-installed runtime and
                      keeps credentials outside RAGFlow.
                    </p>
                  </div>
                </aside>
              </div>
            </section>
          )}

          {view === 'harnesses' && (
            <section className="screen active">
              <div className="screen-body share-scroll">
                <div className="share-head">
                  <div className="share-head-left">
                    <div className="eyebrow">Integrations / Harnesses</div>
                    <h1 className="view-title">Harnesses</h1>
                    <p className="view-sub">
                      Connect installed AI harnesses through supported local
                      machine interfaces. Authentication, permissions and
                      configuration remain owned by each harness.
                    </p>
                  </div>
                </div>
                <div className="share-grid">
                  <div className="share-main">
                    <div className="card endpoint-card">
                      <div className="card-kicker">Local bridge connection</div>
                      <div className="endpoint-row">
                        <code>{bridgeUrl}</code>
                        <span
                          className={
                            bridge && !connecting ? 'tag-green' : 'pill'
                          }
                        >
                          {bridgeStatus}
                        </span>
                      </div>
                      <div className="endpoint-meta">
                        <span>Browser origin · {window.location.origin}</span>
                      </div>
                      <div className="memory-config-foot">
                        <span className="view-sub" role="status">
                          {connecting
                            ? 'Checking the local bridge…'
                            : connectionError || (
                                <>
                                  {attempt ? 'Reconnected' : 'Connected'} at{' '}
                                  {bridge?.checkedAt} · {connectedCount} of{' '}
                                  {knownProviders.length} executables available
                                </>
                              )}
                        </span>
                        <button
                          className="btn primary"
                          disabled={busy || connecting}
                          onClick={reconnect}
                        >
                          {connecting ? 'Connecting…' : 'Reconnect'}
                        </button>
                      </div>
                    </div>
                    {bridge?.local && (
                      <div className="card">
                        <h3>Approved remote browsers</h3>
                        {devices.length === 0 && (
                          <p className="view-sub">
                            No remote browsers approved
                          </p>
                        )}
                        {devices.map((device) => (
                          <div className="server-row" key={device.id}>
                            <span>
                              {device.address} · expires{' '}
                              {dayjs(device.expires).format('HH:mm')}
                            </span>
                            <button
                              className="btn ghost sm"
                              onClick={() => void revokeDevice(device.id)}
                            >
                              Revoke
                            </button>
                          </div>
                        ))}
                      </div>
                    )}
                    <div className="section-row">
                      <h3 className="section-title">Installed harnesses</h3>
                      <span className="section-sub">
                        {capability
                          ? 'Discovered from the bridge process'
                          : 'Connect the bridge to discover executables'}
                      </span>
                    </div>
                    <div className="harness-grid">
                      {displayedProviders.map((provider) => {
                        const available = !!capability && provider.available;
                        return (
                          <article
                            className={`harness-card ${available ? '' : 'off'}`}
                            key={provider.provider}
                          >
                            <div className="harness-main">
                              <div className="harness-logo tone-blue">
                                {providerInitials[provider.provider]}
                              </div>
                              <div className="harness-info">
                                <div className="harness-name">
                                  {providerLabels[provider.provider]}{' '}
                                  <span
                                    className={`status-dot ${available ? 'on' : 'off'}`}
                                  />
                                </div>
                                <div className="harness-meta">
                                  {providerProtocols[provider.provider]}
                                </div>
                              </div>
                            </div>
                            <div className="harness-foot">
                              <span className="harness-off-note">
                                {!capability
                                  ? 'Bridge offline'
                                  : !provider.configured
                                    ? 'Not configured'
                                    : available
                                      ? 'Executable available'
                                      : 'Configured · executable unavailable'}
                              </span>
                              <button
                                className="btn ghost sm"
                                disabled={!available || connecting || busy}
                                onClick={() =>
                                  void startSession(provider.provider)
                                }
                              >
                                Open chat
                              </button>
                            </div>
                          </article>
                        );
                      })}
                    </div>
                    <div className="card scope-card">
                      <div className="card-head">
                        <div>
                          <div className="card-kicker">
                            Native provider ownership
                          </div>
                          <div className="card-title">
                            Managed chat through native protocols
                          </div>
                        </div>
                        <span className="tag-green">Local</span>
                      </div>
                      <div className="scope-toggles">
                        <div className="switch-row">
                          <div>
                            <div className="switch-title">
                              Provider authentication
                            </div>
                            <div className="switch-desc">
                              Sign-in remains in the provider runtime.
                              Executable discovery does not verify
                              authentication.
                            </div>
                          </div>
                          <span className="pill">Not checked</span>
                        </div>
                        <div className="switch-row">
                          <div>
                            <div className="switch-title">
                              Permission handling
                            </div>
                            <div className="switch-desc">
                              Session readiness and permission requests are
                              reported after the selected runtime starts.
                            </div>
                          </div>
                        </div>
                      </div>
                    </div>
                  </div>
                  <aside className="share-side">
                    <div className="card">
                      <div className="card-kicker">How it works</div>
                      <div className="steps">
                        <div className="step">
                          <span className="step-n">1</span>
                          <div>
                            <b>Discover</b>
                            <p>
                              The bridge checks explicitly configured installed
                              executables.
                            </p>
                          </div>
                        </div>
                        <div className="step">
                          <span className="step-n">2</span>
                          <div>
                            <b>Launch</b>
                            <p>
                              RAGFlow starts the selected harness with fixed
                              protocol arguments.
                            </p>
                          </div>
                        </div>
                        <div className="step">
                          <span className="step-n">3</span>
                          <div>
                            <b>Stream</b>
                            <p>
                              Structured messages and progress appear in the
                              Chat workspace.
                            </p>
                          </div>
                        </div>
                        <div className="step">
                          <span className="step-n">4</span>
                          <div>
                            <b>Respect ownership</b>
                            <p>
                              Credentials and native permission decisions stay
                              with the harness.
                            </p>
                          </div>
                        </div>
                      </div>
                    </div>
                    <div className="card">
                      <div className="card-kicker">Current status</div>
                      <div className="server-row">
                        <span>Bridge</span>
                        <b>{bridgeStatus}</b>
                      </div>
                      <div className="server-row">
                        <span>Available</span>
                        <b>
                          {connectedCount} / {providers.length || 3}
                        </b>
                      </div>
                      <div className="server-row">
                        <span>Memory</span>
                        <b>Markdown demo</b>
                      </div>
                    </div>
                  </aside>
                </div>
              </div>
            </section>
          )}

          {view === 'memory' && (
            <section className="screen active">
              <div className="memory-head">
                <div className="memory-titlebar">
                  <button
                    className="crumb-back"
                    onClick={() => setView('home')}
                  >
                    ← Chat
                  </button>
                  <div className="memory-title-wrap">
                    <div className="memory-title-row">
                      <h2 className="memory-title">Memory Wiki</h2>
                      <span className="pill builtin-pill">Markdown demo</span>
                    </div>
                    <div className="memory-sub">
                      A local Markdown document shared by the demo workspace.
                    </div>
                  </div>
                  <div className="memory-actions">
                    <button
                      className="btn ghost"
                      disabled={!capability || memorySaving}
                      onClick={loadMemory}
                    >
                      Reload
                    </button>
                    <button
                      className="btn primary"
                      disabled={!capability || memorySaving || !memory.revision}
                      onClick={() => void saveMemory()}
                    >
                      {memorySaving ? 'Saving…' : 'Save to file'}
                    </button>
                  </div>
                </div>
              </div>
              <div className="memory-panel">
                <div className="wiki-workspace">
                  <aside className="page-tree">
                    <div className="tree-scroll">
                      <button className="tree-item active">
                        <Layers3 />
                        <span className="tree-label">MEMORY.md</span>
                      </button>
                    </div>
                    <div className="vault-card">
                      <div className="vault-head">Markdown vault</div>
                      <code className="vault-path">
                        bridge-owned / memory / MEMORY.md
                      </code>
                      <div className="vault-sub">
                        Revision checked · source file
                      </div>
                    </div>
                  </aside>
                  <section className="editor-pane">
                    <div className="editor-top">
                      <div className="editor-crumbs">
                        <span>memory</span>
                        <span className="slash">/</span>
                        <span className="cur">MEMORY.md</span>
                      </div>
                      <span className="save-state saved">Revision checked</span>
                    </div>
                    <div className="editor-scroll">
                      <div className="editor-inner">
                        <textarea
                          className="source-editor"
                          value={memory.content}
                          onChange={(event) =>
                            setMemory((current) => ({
                              ...current,
                              content: event.target.value,
                            }))
                          }
                          placeholder="# Memory\n\nWrite a durable note for the next harness turn."
                          disabled={!capability || !memory.revision}
                        />
                      </div>
                    </div>
                    <div className="editor-foot">
                      <span>{memory.content.length} characters</span>
                      <span className="foot-path">bridge-owned MEMORY.md</span>
                    </div>
                  </section>
                  <aside className="page-info">
                    <div className="card-kicker">Memory status</div>
                    <div className="server-row">
                      <span>File</span>
                      <b>{memory.path}</b>
                    </div>
                    <div className="server-row">
                      <span>Revision</span>
                      <code>
                        {memory.revision
                          ? `${memory.revision.slice(0, 12)}…`
                          : 'Not loaded'}
                      </code>
                    </div>
                  </aside>
                </div>
              </div>
              {error && (
                <div className="info-note" style={{ margin: 12 }}>
                  {error}
                </div>
              )}
            </section>
          )}

          {view === 'mcp' && (
            <section className="screen active">
              <div className="screen-body share-scroll">
                <div className="share-head">
                  <div>
                    <div className="eyebrow">Integrations / MCP</div>
                    <h1 className="view-title">MCP</h1>
                    <p className="view-sub">
                      MCP exposure is a separate integration surface. The first
                      demo keeps provider chat and Memory file access
                      independent.
                    </p>
                  </div>
                </div>
                <div className="placeholder-card">
                  <h2>Memory MCP is the next integration slice</h2>
                  <p>
                    Harness lifecycle and native chat are currently connected
                    through the local bridge. Provider-specific MCP
                    configuration remains unimplemented.
                  </p>
                </div>
              </div>
            </section>
          )}
          {view === 'models' && (
            <section className="screen active">
              <div className="screen-body share-scroll">
                <div className="share-head">
                  <div>
                    <div className="eyebrow">Integrations / Models</div>
                    <h1 className="view-title">Models</h1>
                    <p className="view-sub">
                      RAGFlow model configuration remains in the existing
                      integration page.
                    </p>
                  </div>
                  <button
                    className="btn primary"
                    onClick={() =>
                      navigate(`${Routes.Integrations}${Routes.Model}`)
                    }
                  >
                    Open Models
                  </button>
                </div>
              </div>
            </section>
          )}
        </main>
      </div>
    </div>
  );
}
