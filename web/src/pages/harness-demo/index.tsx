import {
  memo,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from 'react';
import dayjs from 'dayjs';
import CopyTranscript, {
  type Chat,
  type Entry,
  type ProviderName,
} from './saved-chats';
import {
  Dialog,
  DialogContent,
  DialogTitle,
  DialogDescription,
} from '@/components/ui/dialog';
import { Button } from '@/components/ui/button';
import MemoryWorkspace from './memory';
import {
  Bot,
  Cable,
  Cpu,
  Database,
  Layers3,
  MessageSquare,
} from 'lucide-react';
import { SelectWithSearch } from '@/components/originui/select-with-search';
import { Checkbox } from '@/components/ui/checkbox';
import { Input } from '@/components/ui/input';
import { Routes } from '@/routes-base';
import { NativeRequest, type NativeRequestEvent } from './native-request';
import { ApprovalDelegation, ApprovalInbox } from './approval-devices';
import Changes from './changes';
import './styles.css';

type Provider = {
  provider: ProviderName;
  configured: boolean;
  available: boolean;
  warning?: string;
};

type Discovery = {
  providers: Provider[];
  build?: { version?: string; revision: string };
  workspace?: string;
  deviceLabel?: string;
  companionOrigin?: string;
};

type Models = {
  choices: { value: string; label: string }[];
  currentModel: string;
  requestedModel?: string;
  error?: string;
};
const recoveryHelp = {
  retrying:
    'The provider is retrying. Wait for its result before sending again.',
  sign_in: 'Sign in through the provider’s desktop CLI, then reopen this chat.',
  limit: 'The provider reported a usage limit. Wait before trying again.',
  model:
    'The selected model is unavailable. Choose an available model or reopen this chat.',
  resume_unavailable:
    'DeepSeek cannot reopen this session. You can start a separate chat with completed text. The original will stay saved.',
  interrupted:
    'The session was interrupted. Check for partial results before sending again.',
};

type BridgeEvent = NativeRequestEvent & {
  recovery?: keyof typeof recoveryHelp;
  id: string;
  sequence?: number;
  submissionId?: string;
  turnId?: string;
  type: string;
  provider?: string;
  text?: string;
  error?: string | { message?: string };
  reason?: string;
  itemId?: string;
  status?: string;
  decisions?: { status: string; outcome?: string }[];
  title?: string;
  tool?: string;
  context?: 'all' | 'recent';
  resumeFailed?: boolean;
  resumed?: boolean;
};

type View = 'home' | 'harnesses' | 'memory' | 'mcp' | 'models';

const bridgeUrl =
  import.meta.env.VITE_BRIDGE_URL ||
  `http://${window.location.hostname}:${import.meta.env.VITE_BRIDGE_PORT || 43174}`;
const attachmentKey = 'ragflow.live.' + bridgeUrl;

function rememberAttachment(sessionId?: string, attachKey?: string) {
  try {
    if (sessionId && attachKey)
      sessionStorage.setItem(
        attachmentKey,
        JSON.stringify({ sessionId, attachKey }),
      );
    else sessionStorage.removeItem(attachmentKey);
  } catch {
    // Storage can be disabled. In-page streaming and saved history still work.
  }
}

async function reattach(
  attachment: string,
  capability: string,
  signal: AbortSignal,
) {
  for (let attempt = 0; ; attempt++) {
    try {
      return await request<Chat & { sessionId: string; chatId: string }>(
        '/v1/reattach',
        {
          method: 'POST',
          body: attachment,
          signal,
          headers: { Authorization: 'Bearer ' + capability },
        },
      );
    } catch (cause) {
      if (
        attempt >= 4 ||
        !(cause instanceof Error && 'status' in cause && cause.status === 425)
      )
        throw cause;
      await new Promise((resolve) => setTimeout(resolve, 250 * (attempt + 1)));
    }
  }
}

function transcriptRows(chat: Chat): BridgeEvent[] {
  return chat.messages.map(({ id, role, text, status, decisions }) => ({
    id,
    decisions,
    text,
    status,
    type: role === 'user' ? 'user_message' : 'assistant_message',
  }));
}

const knownProviders: Provider[] = [
  { provider: 'codex', configured: false, available: false },
  { provider: 'codebuddy', configured: false, available: false },
  { provider: 'dsh', configured: false, available: false },
  { provider: 'claude', configured: false, available: false },
];

const providerLabels: Record<ProviderName, string> = {
  codex: 'Codex',
  codebuddy: 'CodeBuddy',
  dsh: 'DeepSeek Harness',
  claude: 'Claude Code',
};

const providerProtocols: Record<ProviderName, string> = {
  codex: 'Codex App Server',
  codebuddy: 'Agent Client Protocol',
  dsh: 'Agent Client Protocol',
  claude: 'Claude Code stream-json',
};

const providerInitials: Record<ProviderName, string> = {
  codex: 'CX',
  codebuddy: 'CB',
  dsh: 'DS',
  claude: 'CL',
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

function retireRequests(events: BridgeEvent[], status?: string) {
  const remaining = events.filter(
    (row) => !['approval_request', 'user_input_request'].includes(row.type),
  );
  if (!status) return remaining;
  return remaining.map((row) =>
    row.type === 'tool_started' &&
    ['running', 'pending', 'in_progress', 'inProgress'].includes(
      row.status ?? '',
    )
      ? { ...row, status }
      : row,
  );
}

function appendEvent(events: BridgeEvent[], event: BridgeEvent) {
  if (event.type === 'protocol_event' || event.type === 'native_thread_started')
    return events;
  if (event.type === 'request_resolved') {
    return events.map((row) =>
      row.requestId === event.requestId
        ? {
            ...event,
            tool: row.params?.tool || row.nativeMethod || 'Request',
            status: event.status || 'resolved',
          }
        : row,
    );
  }
  if (['cancel_requested', 'turn_completed', 'terminal'].includes(event.type)) {
    const cancelled = ['cancelled', 'interrupted'].includes(event.status ?? '');
    events = retireRequests(
      events,
      cancelled
        ? 'cancelled'
        : event.type === 'terminal'
          ? 'stopped'
          : event.type === 'turn_completed'
            ? 'unconfirmed'
            : undefined,
    );
  }
  if (
    (event.type === 'tool_started' || event.type === 'tool_update') &&
    event.itemId
  ) {
    const index = events.findIndex(
      (row) =>
        row.type === 'tool_started' &&
        row.itemId === event.itemId &&
        row.turnId === event.turnId,
    );
    if (index >= 0) {
      const updated = events.slice();
      const previous = events[index];
      updated[index] = {
        ...previous,
        tool: event.tool || previous.tool,
        status: event.status ?? previous.status,
      };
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
    const index =
      last?.type === 'assistant_message' &&
      last.turnId === event.turnId &&
      last.itemId === event.itemId
        ? events.length - 1
        : event.itemId
          ? events.findIndex(
              (row) =>
                row.itemId === event.itemId &&
                row.turnId === event.turnId &&
                row.type === 'assistant_message',
            )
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
    throw Object.assign(
      new Error(payload?.error || `Bridge request failed (${response.status})`),
      { closed: payload?.closed === true, status: response.status },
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

const ChatRow = memo(function ChatRow({
  event,
  selectedProvider,
  respond,
}: {
  event: BridgeEvent;
  selectedProvider: ProviderName;
  respond: (path: string, body: object) => Promise<void>;
}) {
  return event.type === 'approval_request' ||
    event.type === 'user_input_request' ? (
    <NativeRequest event={event} respond={respond} />
  ) : event.type === 'assistant_message' ? (
    <div className="msg">
      <div className="msg-avatar tone-blue">
        {providerInitials[selectedProvider]}
      </div>
      <div className="msg-content">
        <p className="whitespace-pre-wrap break-words">{event.text}</p>
        {event.status && <small>Partial reply · {event.status}</small>}
      </div>
    </div>
  ) : event.type === 'user_message' ? (
    <div className="msg msg-user">
      <div className="bubble-user">
        {eventText(event)}
        {event.status && <div>Incomplete turn · {event.status}</div>}
        {event.decisions?.map(({ status, outcome }, i) => (
          <div key={i}>
            Permission · {status}
            {outcome && ' · Tool ' + outcome}
          </div>
        ))}
      </div>
    </div>
  ) : event.error ? (
    <div className="view-sub" role="alert">
      {eventText(event)}
    </div>
  ) : event.type === 'turn_completed' && event.status === 'failed' ? (
    <div role="alert">The harness could not finish this turn.</div>
  ) : event.type === 'turn_completed' &&
    !['completed', 'end_turn'].includes(event.status ?? '') ? (
    <div role="status">Turn ended · {event.status ?? 'unknown'}</div>
  ) : ['started', 'ready', 'turn_started', 'turn_completed'].includes(
      event.type,
    ) ? null : (
    <div className="tool-card">
      <div className="tool-head">
        <span className="tool-name">
          {event.tool || event.type.replaceAll('_', ' ')}
        </span>
        <span className="tool-arg">
          {event.tool ? event.status : eventText(event)}
        </span>
      </div>
    </div>
  );
});

const MemoMemory = memo(MemoryWorkspace);

export default function HarnessDemo() {
  const [view, setView] = useState<View>('home');
  const [attempt, setAttempt] = useState(0);
  const [bridge, setBridge] = useState<
    Discovery & {
      capability: string;
      local: boolean;
      checkedAt: string;
    }
  >();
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
  const [chatId, setChatId] = useState('');
  const [reviewId, setReviewId] = useState('');
  useEffect(() => {
    if (sessionId) {
      setReviewId(sessionId);
      return;
    }
    const timeout = setTimeout(() => setReviewId(''), 60_000);
    return () => clearTimeout(timeout);
  }, [sessionId]);
  const [events, setEvents] = useState<BridgeEvent[]>([]);
  const [showEarlier, setShowEarlier] = useState(false);
  const firstVisible = showEarlier ? 0 : Math.max(0, events.length - 200);
  const [busy, setBusy] = useState(false);
  const chatScroll = useRef<HTMLDivElement>(null);
  const followLatest = useRef(true);
  const composer = useRef<HTMLTextAreaElement>(null);
  const cursor = useRef(0);
  const activeInput = useRef<AbortController | null>(null);
  const [sending, setSending] = useState(false);
  const [streamError, setStreamError] = useState('');
  const startup = events.find((row) => row.type === 'ready');
  const ready =
    !streamError &&
    !!sessionId &&
    !!startup &&
    events.at(-1)?.type !== 'terminal';
  const [turnActive, setTurnActive] = useState(false);
  const [recovery, setRecovery] = useState<BridgeEvent['recovery']>();
  const [stalled, setStalled] = useState(false);
  useEffect(() => {
    setStalled(false);
    if (!turnActive || streamError) return;
    const timer = window.setTimeout(() => setStalled(true), 90_000);
    return () => window.clearTimeout(timer);
  }, [events, turnActive, streamError]);
  const [models, setModels] = useState<Models>();
  const [selecting, setSelecting] = useState(false);
  const working = ready && (sending || turnActive || selecting);
  const canSwitch =
    !busy && !connecting && !turnActive && !sending && !selecting;
  const needsHistory =
    ready &&
    startup?.context &&
    !events.some((row) => row.type === 'turn_completed');
  const [message, setMessage] = useState('');
  const [pendingText, setPendingText] = useState('');
  const pendingId = useRef('');
  const originalInput = useRef({
    sessionId: '',
    includeHistory: false,
    restored: '',
  });
  function clearSubmission() {
    const restored = originalInput.current.restored;
    if (restored)
      setMessage((current) => (current === restored ? '' : current));
    pendingId.current = '';
    setPendingText('');
  }
  const canSend = ready && !busy && !working && !!message.trim();
  const [error, setError] = useState('');
  const [memoryIds, setMemoryIds] = useState<string[]>([]);
  const [datasetText, setDatasetText] = useState('');
  const datasetIds = useMemo(
    () => [...new Set(datasetText.split(/[,\s]+/).filter(Boolean))],
    [datasetText],
  );
  const [saveChat, setSaveChat] = useState(true);
  const [choosing, setChoosing] = useState(false);
  const [history, setHistory] = useState<Entry[]>();
  const [historyError, setHistoryError] = useState('');
  const [unsaved, setUnsaved] = useState('');
  const savedChat = bridge?.local && history?.find((row) => row.id === chatId);
  const [historyVersion, setHistoryVersion] = useState(0);
  const [memoryRefresh, setMemoryRefresh] = useState(0);
  const [memoryVisited, setMemoryVisited] = useState(false);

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
    { id: string; address: string; expires: number; approvalOnly?: boolean }[]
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
    let timer: ReturnType<typeof setTimeout>;
    async function refreshDevices() {
      try {
        const result = await bridgeRequest<{ devices: typeof devices }>(
          '/v1/devices',
          { signal: controller.signal },
        );
        if (!controller.signal.aborted) setDevices(result.devices);
      } catch {
        if (!controller.signal.aborted)
          setConnectionError('Could not load approved browsers');
      }
      if (!controller.signal.aborted) timer = setTimeout(refreshDevices, 5000);
    }
    void refreshDevices();
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [view, bridge, bridgeRequest]);

  async function revokeDevice(id: string) {
    try {
      await bridgeRequest('/v1/devices/' + id, { method: 'DELETE' });
      setDevices((current) => current.filter((device) => device.id !== id));
    } catch {
      setConnectionError('Could not revoke device. Reconnect to refresh.');
    }
  }

  useEffect(() => {
    if (!bridge?.local) return;
    const ctrl = new AbortController();
    setHistoryError('');
    bridgeRequest<{ chats: Entry[]; unreadable?: number }>('/v1/chats', {
      signal: ctrl.signal,
    })
      .then((result) => {
        if (ctrl.signal.aborted) return;
        setHistory(result.chats);
        if (result.unreadable)
          setHistoryError(`Unreadable chats: ${result.unreadable}.`);
      })
      .catch(() => {
        if (!ctrl.signal.aborted)
          setHistoryError('Could not load saved chats.');
      });
    return () => ctrl.abort();
  }, [bridge, bridgeRequest, historyVersion]);

  const savingOption = bridge?.local && (
    <label className="flex items-center gap-2 text-sm">
      <Checkbox
        checked={saveChat}
        onCheckedChange={(value) => setSaveChat(value === true)}
      />
      Save new chats on this desktop
    </label>
  );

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
        const discovery = await request<Discovery>('/v1/providers', {
          headers: { Authorization: `Bearer ${capability}` },
          signal,
        });
        if (controller.signal.aborted) return;
        if (local && !lastCapability.current) {
          let attachment: string | null = null;
          try {
            attachment = sessionStorage.getItem(attachmentKey);
          } catch {
            /* Storage disabled. */
          }
          if (attachment) {
            try {
              const chat = await reattach(attachment, capability, signal);
              if (controller.signal.aborted) return;
              rememberAttachment(chat.sessionId, chat.attachKey);
              setEvents(transcriptRows(chat));
              setChatId(chat.chatId);
              setSelectedProvider(chat.provider);
              setSession({ id: chat.sessionId, capability });
            } catch (cause) {
              if (controller.signal.aborted) return;
              if (
                cause instanceof Error &&
                'status' in cause &&
                cause.status === 409
              )
                rememberAttachment();
              setError(
                'Could not restore the live connection. Check saved history before sending again.',
              );
            }
          }
        }
        if (lastCapability.current && lastCapability.current !== capability) {
          setSession(undefined);
          rememberAttachment();
          setTurnActive(false);
          setStreamError('');
          cursor.current = 0;
          setEvents((current) => retireRequests(current, 'disconnected'));
        }
        lastCapability.current = capability;
        setBridge({
          ...discovery,
          capability,
          local,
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

  const returnToChat = useCallback(() => setView('home'), []);

  function openMemory() {
    setMemoryVisited(true);
    setView('memory');
  }

  useEffect(() => {
    const element = chatScroll.current;
    if (element && followLatest.current)
      element.scrollTop = element.scrollHeight;
  }, [events, view, busy]);

  useEffect(() => {
    if (ready) composer.current?.focus();
  }, [ready]);

  useEffect(() => {
    if (!sessionId || !capability) return;
    const controller = new AbortController();
    const { signal } = controller;
    let retry: ReturnType<typeof setTimeout>;
    let failures = 0;
    async function listen() {
      try {
        await consumeEvents(sessionId, capability, signal);
      } catch (cause) {
        if (signal.aborted) return;
        if (
          cause instanceof Error &&
          ['SessionClosed', 'ReplayExpired'].includes(cause.name)
        ) {
          setStreamError(cause.message);
          if (cause.name === 'SessionClosed') {
            rememberAttachment();
            setSession(undefined);
          }
          setEvents((current) => retireRequests(current, 'disconnected'));
          setTurnActive(false);
          return;
        }
        setStreamError('Connection lost. Restoring the conversation…');
        const delay = Math.min(8000, 1000 * 2 ** Math.min(3, failures++));
        retry = setTimeout(listen, delay + Math.random() * 300);
      }
    }
    void listen();
    return () => {
      controller.abort();
      clearTimeout(retry);
    };
  }, [sessionId, capability, bridge?.checkedAt]);

  useEffect(() => {
    setSending(false);
    return () => activeInput.current?.abort();
  }, [sessionId]);

  const hasUnsavedText = Boolean(
    message || pendingText || unsaved || turnActive,
  );
  useEffect(() => {
    if (!hasUnsavedText) return;
    function warn(event: BeforeUnloadEvent) {
      event.preventDefault();
      event.returnValue = '';
    }
    window.addEventListener('beforeunload', warn);
    return () => window.removeEventListener('beforeunload', warn);
  }, [hasUnsavedText]);

  const closeSession = useCallback(async () => {
    if (sessionId) {
      try {
        await request(`/v1/sessions/${sessionId}`, {
          method: 'DELETE',
          headers: authorization,
        });
      } catch (cause) {
        if (cause instanceof Error && 'closed' in cause && cause.closed) {
          setUnsaved(cause.message);
          setEvents((current) => retireRequests(current, 'stopped'));
          setSession(undefined);
          setTurnActive(false);
          return false;
        }
        if (
          !(cause instanceof Error && 'status' in cause && cause.status === 404)
        ) {
          setError(
            cause instanceof Error ? cause.message : 'Could not end session',
          );
          return false;
        }
      }
    }
    rememberAttachment();
    setSession(undefined);
    setEvents((current) => retireRequests(current, 'stopped'));
    setTurnActive(false);
    setStreamError('');
    cursor.current = 0;
    setHistoryVersion((n) => n + 1);
    return true;
  }, [sessionId, authorization]);

  async function endChat() {
    setBusy(true);
    await closeSession();
    setBusy(false);
  }

  const startSession = useCallback(
    async (target: Entry | ProviderName, fork = false) => {
      if (!canSwitch || !bridge) return;
      const reopening =
        typeof target !== 'string' && target.id === chatId && !unsaved;
      if (
        !reopening &&
        hasUnsavedText &&
        !window.confirm('Leave this chat and discard unsaved text?')
      )
        return;
      setRecovery(undefined);
      setChoosing(false);
      setBusy(true);
      setError('');
      if (!(await closeSession())) {
        setBusy(false);
        return;
      }
      setView('home');
      followLatest.current = true;
      try {
        if (typeof target === 'string') {
          const { sessionId, attachKey } = await bridgeRequest<{
            sessionId: string;
            attachKey?: string;
          }>('/v1/sessions', {
            method: 'POST',
            body: JSON.stringify({
              provider: target,
              ...(bridge.local && { memoryIds, datasetIds, saveChat }),
            }),
          });
          rememberAttachment(sessionId, attachKey);
          setEvents([]);
          setSelectedProvider(target);
          setChatId(sessionId);
          setSession({ id: sessionId, capability });
          setMemoryIds([]);
          setDatasetText('');
        } else {
          const path = '/v1/chats/' + target.id;
          let chat: Chat;
          try {
            chat = await bridgeRequest<Chat>(
              path + (fork ? '/continue-text' : '/resume'),
              {
                method: 'POST',
              },
            );
          } catch (cause) {
            // Keep the transcript accessible when the agent is offline or open elsewhere.
            chat = await bridgeRequest<Chat>(path);
            setError(
              cause instanceof Error ? cause.message : 'Could not resume chat.',
            );
          }
          rememberAttachment(chat.sessionId, chat.attachKey);
          setReviewId(chat.sessionId ?? '');
          setEvents(transcriptRows(chat));
          setSelectedProvider(chat.provider);
          setChatId(chat.chatId ?? target.id);
          if (chat.sessionId) setSession({ id: chat.sessionId, capability });
        }
        setModels(undefined);
        setShowEarlier(false);
        setUnsaved('');
        if (!reopening) {
          pendingId.current = '';
          setPendingText('');
          setMessage('');
        }
      } catch (cause) {
        setError(
          cause instanceof Error ? cause.message : 'Could not open chat.',
        );
      } finally {
        setBusy(false);
      }
    },
    [
      bridge,
      bridgeRequest,
      canSwitch,
      chatId,
      unsaved,
      capability,
      closeSession,
      datasetIds,
      hasUnsavedText,
      memoryIds,
      saveChat,
    ],
  );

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
            ? 'Event history expired. End this session and reopen the saved chat.'
            : 'Session unavailable. Reconnect and open a new chat.',
        ),
        { name: response.status === 409 ? 'ReplayExpired' : 'SessionClosed' },
      );
    }
    if (!response.ok || !response.body) throw new Error('Event stream failed');
    if (signal.aborted) return;
    setStreamError('');
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    let pending: BridgeEvent | undefined;
    let timer: ReturnType<typeof setTimeout> | undefined;
    function flush() {
      clearTimeout(timer);
      const delta = pending;
      pending = undefined;
      if (!delta || signal.aborted) return;
      cursor.current = delta.sequence!;
      setEvents((current) => appendEvent(current, delta));
    }
    try {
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
          if (event.type === 'assistant_delta') {
            if (
              pending &&
              pending.itemId === event.itemId &&
              pending.turnId === event.turnId
            ) {
              pending.text = (pending.text ?? '') + (event.text ?? '');
              pending.sequence = event.sequence;
            } else {
              flush();
              pending = event;
              timer = setTimeout(flush, 32);
            }
            continue;
          }
          flush();
          cursor.current = event.sequence;
          if (event.type === 'models') {
            const { choices, currentModel, requestedModel, error } =
              event as BridgeEvent & Models;
            const counts = new Map<string, number>();
            for (const { label } of choices)
              counts.set(label, (counts.get(label) ?? 0) + 1);
            setModels({
              currentModel,
              requestedModel,
              error,
              choices: choices.map((option) =>
                (counts.get(option.label) ?? 0) > 1
                  ? { ...option, label: `${option.label} (${option.value})` }
                  : option,
              ),
            });

            continue;
          }
          if (
            event.submissionId &&
            event.submissionId === pendingId.current &&
            ['completed', 'end_turn'].includes(event.status ?? '')
          ) {
            clearSubmission();
            setError('');
          }
          if (event.type === 'save_failed') {
            setUnsaved(eventText(event));
            continue;
          }
          if (event.type === 'history_changed') {
            setUnsaved('');
            setHistoryVersion((n) => n + 1);
            continue;
          }
          if (event.recovery) setRecovery(event.recovery);
          else if (
            [
              'turn_started',
              'user_message',
              'turn_completed',
              'ready',
            ].includes(event.type)
          ) {
            setRecovery((current) =>
              event.type === 'turn_completed' &&
              event.status === 'failed' &&
              current !== 'retrying'
                ? current
                : undefined,
            );
          }
          if (event.type === 'turn_started' || event.type === 'user_message')
            setTurnActive(true);
          if (event.type === 'turn_completed' || event.type === 'terminal')
            setTurnActive(false);
          setEvents((current) => appendEvent(current, event));
          if (event.type === 'terminal') {
            if (event.error) setUnsaved(eventText(event));
            rememberAttachment();
            setSession(undefined);
            return;
          }
        }
      }
    } finally {
      flush();
      reader.releaseLock();
    }
  }

  async function selectModel(model?: string) {
    if (
      !ready ||
      working ||
      (model !== undefined &&
        model === (models?.requestedModel ?? models?.currentModel))
    )
      return;
    setSelecting(true);
    setError('');
    try {
      await bridgeRequest<Models>(`/v1/sessions/${sessionId}/model`, {
        method: 'POST',
        body: JSON.stringify(
          model === undefined ? { refresh: true } : { model },
        ),
      });
    } catch (cause) {
      setError(
        cause instanceof Error ? cause.message : 'Model selection failed',
      );
    } finally {
      setSelecting(false);
    }
  }

  async function checkDelivery(id: string) {
    const result = await bridgeRequest<{ state: string }>(
      `/v1/sessions/${sessionId}/submissions/${id}`,
      { signal: AbortSignal.timeout(5000) },
    ).catch(() => null);
    if (pendingId.current !== id) return;
    if (result && ['completed', 'end_turn'].includes(result.state)) {
      clearSubmission();
      setError('');
    } else {
      setError(
        result && result.state !== 'unknown'
          ? `Message status · ${result.state}. Check the conversation before sending again.`
          : 'Delivery is uncertain. Check the conversation before sending again.',
      );
    }
  }

  async function sendMessage() {
    if (!canSend || activeInput.current) return;
    const sent = message.trim();
    const same = pendingId.current && pendingText.trim() === sent;
    if (
      pendingText &&
      !same &&
      !window.confirm(
        'The previous message may have run. Send this as a new message?',
      )
    )
      return;
    if (same && originalInput.current.sessionId !== sessionId) {
      await checkDelivery(pendingId.current);
      setError(
        'This message belongs to a previous session. Check its results and dismiss the warning to submit a new action.',
      );
      return;
    }
    const submissionId = same
      ? pendingId.current
      : Array.from(crypto.getRandomValues(new Uint8Array(16)), (byte) =>
          byte.toString(16).padStart(2, '0'),
        ).join('');
    if (!same)
      originalInput.current = {
        sessionId,
        includeHistory: Boolean(needsHistory),
        restored: '',
      };
    pendingId.current = submissionId;
    const controller = new AbortController();
    activeInput.current = controller;
    setPendingText(message);
    setMessage('');
    setSending(true);
    setError('');
    try {
      const result = await request<{ state: string }>(
        `/v1/sessions/${sessionId}/input`,
        {
          method: 'POST',
          headers: { ...authorization, Origin: window.location.origin },
          body: JSON.stringify({
            message: sent,
            submissionId,
            includeHistory: originalInput.current.includeHistory,
          }),
          signal: controller.signal,
        },
      );
      if (!controller.signal.aborted && pendingId.current === submissionId) {
        if (
          result &&
          ['completed', 'end_turn', 'dispatched'].includes(result.state)
        )
          clearSubmission();
        else await checkDelivery(submissionId);
      }
    } catch (cause) {
      if (!controller.signal.aborted && pendingId.current === submissionId) {
        if (!(cause instanceof Error && 'status' in cause)) {
          await checkDelivery(submissionId);
          return;
        }
        setError(cause.message);
      }
    } finally {
      if (activeInput.current === controller) activeInput.current = null;
      if (!controller.signal.aborted) setSending(false);
    }
  }

  const respond = useCallback(
    async (path: string, body: object) => {
      if (!sessionId) throw new Error('Session disconnected');
      await request(`/v1/sessions/${sessionId}/${path}`, {
        method: 'POST',
        headers: authorization,
        body: JSON.stringify(body),
      });
    },
    [sessionId, authorization],
  );

  async function cancel() {
    if (!sessionId) return;
    try {
      await respond('cancel', {});
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Cancellation failed');
    }
  }

  const historyRows = useMemo(
    () =>
      history
        ?.filter((row) => !sessionId || row.id !== chatId)
        .map((row) => (
          <button
            key={row.id}
            className={chatId === row.id ? 'convo-item active' : 'convo-item'}
            disabled={!canSwitch}
            title={
              turnActive ? 'Finish or cancel the current turn first' : row.title
            }
            onClick={() => void startSession(row)}
          >
            <span className="convo-body">
              <span className="convo-title">{row.title || 'Saved chat'}</span>
              <span className="convo-snippet">
                {providerLabels[row.provider] || row.provider} ·{' '}
                {dayjs(row.createdAt).format('MMM D, HH:mm')}
              </span>
            </span>
          </button>
        )),
    [history, sessionId, chatId, canSwitch, turnActive, startSession],
  );

  function openKnowledge() {
    window.open(Routes.Datasets, '_blank', 'noopener');
  }

  return (
    <div className="harness-demo window">
      {bridge && !bridge.local && <ApprovalInbox request={bridgeRequest} />}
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
                    <span>Chats</span>
                    <button
                      className="btn ghost sm"
                      disabled={!canSwitch}
                      onClick={() => setChoosing(true)}
                    >
                      + New
                    </button>
                  </div>
                  <div className="convo-scroll">
                    {(sessionId || (events.length > 0 && !savedChat)) && (
                      <div className="convo-item active" aria-current="true">
                        <span className="convo-body">
                          <span className="convo-title">
                            {events.find((row) => row.type === 'user_message')
                              ?.text || providerLabels[selectedProvider]}
                          </span>
                          <span className="convo-snippet">
                            {sessionId ? 'Current chat' : 'Last chat'} ·{' '}
                            {providerLabels[selectedProvider]}
                          </span>
                        </span>
                      </div>
                    )}
                    {bridge?.local ? (
                      <>
                        {historyError ? (
                          <button
                            className="btn ghost sm"
                            onClick={() => setHistoryVersion((n) => n + 1)}
                          >
                            {historyError} Retry
                          </button>
                        ) : history?.length === 0 && !sessionId ? (
                          <p className="view-sub">No saved chats yet</p>
                        ) : null}
                        {historyRows}
                      </>
                    ) : (
                      <p className="view-sub">
                        {bridge
                          ? 'History is available on the desktop.'
                          : bridgeStatus}
                      </p>
                    )}
                  </div>
                </aside>
                {busy ? (
                  <div
                    className="chat-pane items-center justify-center"
                    role="status"
                  >
                    Updating chat…
                  </div>
                ) : (
                  <>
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
                              {providerProtocols[selectedProvider]} · local
                              bridge
                            </div>
                          </div>
                        </div>
                        {bridge?.local && (reviewId || savedChat) && (
                          <Changes
                            key={reviewId || chatId}
                            sessionId={reviewId}
                            chatId={savedChat ? chatId : ''}
                            bridgeRequest={bridgeRequest}
                          />
                        )}
                        {savedChat && !unsaved && (
                          <CopyTranscript
                            key={chatId + ':' + historyVersion}
                            id={chatId}
                            disabled={
                              working || !!streamError || turnActive || sending
                            }
                            request={bridgeRequest}
                            onCompiled={() => setMemoryRefresh((n) => n + 1)}
                          />
                        )}
                        {sessionId && (
                          <button className="btn ghost sm" onClick={endChat}>
                            End chat
                          </button>
                        )}
                        <button className="memory-chip" onClick={openMemory}>
                          Memory
                        </button>
                      </div>
                      <div
                        className="chat-scroll"
                        ref={chatScroll}
                        onScroll={({ currentTarget }) => {
                          followLatest.current =
                            currentTarget.scrollHeight -
                              currentTarget.scrollTop -
                              currentTarget.clientHeight <
                            48;
                        }}
                      >
                        <div className="chat-thread">
                          {!sessionId && !events.length && (
                            <div className="placeholder-card">
                              <div className="eyebrow">Home / Chat</div>
                              <h2>Start a harness conversation</h2>
                              <p>
                                Choose an installed harness, start a native
                                session and keep the provider runtime and
                                permissions under your control.
                              </p>
                              <button
                                className="btn primary"
                                onClick={() => setChoosing(true)}
                              >
                                Choose agent
                              </button>
                            </div>
                          )}
                          {firstVisible > 0 && (
                            <button
                              className="btn ghost sm"
                              onClick={() => setShowEarlier(true)}
                            >
                              Show earlier messages
                            </button>
                          )}
                          {events.map((event, index) =>
                            index < firstVisible && !event.requestId ? null : (
                              <ChatRow
                                key={event.id}
                                event={event}
                                selectedProvider={selectedProvider}
                                respond={respond}
                              />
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
                                {providerLabels[selectedProvider]} is ready.
                                Send a message to begin.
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
                          {needsHistory && (
                            <p
                              className="view-sub mb-2"
                              id="history-notice"
                              role="status"
                            >
                              {startup.resumeFailed &&
                                'The original session could not be resumed. '}
                              Your first message will include{' '}
                              {startup.context === 'recent'
                                ? 'recent saved text'
                                : 'this saved conversation'}{' '}
                              for {providerLabels[selectedProvider]} in a new
                              session.
                            </p>
                          )}
                          <textarea
                            ref={composer}
                            aria-describedby={
                              needsHistory ? 'history-notice' : undefined
                            }
                            rows={2}
                            value={message}
                            onChange={(event) => setMessage(event.target.value)}
                            onKeyDown={(event) => {
                              if (
                                event.nativeEvent.isComposing ||
                                event.keyCode === 229
                              )
                                return;
                              if (event.key === 'Enter' && !event.shiftKey) {
                                event.preventDefault();
                                void sendMessage();
                              }
                            }}
                            placeholder={`Message ${providerLabels[selectedProvider]}…`}
                            readOnly={!ready}
                          />
                          <div className="composer-foot">
                            <div className="composer-left">
                              <label
                                htmlFor="harness-model"
                                className="sr-only"
                              >
                                Chat model
                              </label>
                              <SelectWithSearch
                                key={selecting ? 'changing' : sessionId}
                                triggerId="harness-model"
                                triggerClassName="h-8 w-[min(190px,48vw)] !bg-bg-component text-xs text-text-primary disabled:opacity-100 [&>span]:text-text-primary [&_svg]:text-text-secondary"
                                options={
                                  sessionId ? (models?.choices ?? []) : []
                                }
                                value={
                                  sessionId
                                    ? (models?.requestedModel ??
                                      models?.currentModel)
                                    : undefined
                                }
                                placeholder={
                                  !sessionId
                                    ? 'Choose an agent'
                                    : selecting
                                      ? 'Changing model…'
                                      : models
                                        ? 'Agent default'
                                        : 'Loading models…'
                                }
                                allowClear={false}
                                disabled={
                                  !ready || working || !models?.choices.length
                                }
                                onChange={(model) => void selectModel(model)}
                              />
                              {sessionId && models?.requestedModel && (
                                <span role="status">Pending next turn</span>
                              )}
                            </div>
                            <div>
                              <button
                                className="btn ghost sm"
                                disabled={!ready || !turnActive}
                                onClick={() => void cancel()}
                              >
                                Cancel
                              </button>{' '}
                              <button
                                className="btn primary sm"
                                disabled={!canSend}
                                onClick={() => void sendMessage()}
                              >
                                {needsHistory ? 'Send with history' : 'Send'}
                              </button>
                            </div>
                          </div>
                        </div>
                        {streamError && <div role="status">{streamError}</div>}
                        {stalled && (
                          <p role="status">
                            No new activity for 90 seconds. Check for a pending
                            request, wait or cancel the turn.
                          </p>
                        )}
                        {recovery && (
                          <p role="status">{recoveryHelp[recovery]}</p>
                        )}
                        {savedChat && !sessionId && !unsaved && (
                          <div className="flex flex-wrap gap-2">
                            <button
                              className="btn ghost sm"
                              disabled={!canSwitch}
                              onClick={() => void startSession(savedChat)}
                            >
                              Reopen this chat
                            </button>
                            {recovery === 'resume_unavailable' && (
                              <button
                                className="btn ghost sm"
                                disabled={!canSwitch}
                                onClick={() =>
                                  void startSession(savedChat, true)
                                }
                              >
                                Continue with saved text in a new chat
                              </button>
                            )}
                          </div>
                        )}
                        {pendingText && !sending && (
                          <div className="info-note">
                            <details>
                              <summary>
                                Check the previous message before retrying
                              </summary>
                              <p className="whitespace-pre-wrap break-words">
                                {pendingText}
                              </p>
                            </details>
                            {sessionId && pendingId.current && (
                              <button
                                className="btn ghost sm"
                                onClick={() =>
                                  void checkDelivery(pendingId.current)
                                }
                              >
                                Check delivery
                              </button>
                            )}
                            <button
                              className="btn ghost sm"
                              disabled={!!message}
                              onClick={() => {
                                originalInput.current.restored = pendingText;
                                setMessage(pendingText);
                              }}
                            >
                              Restore draft
                            </button>
                            <button
                              className="btn ghost sm"
                              onClick={() => {
                                pendingId.current = '';
                                setPendingText('');
                              }}
                            >
                              Dismiss
                            </button>
                          </div>
                        )}
                        {sessionId && models?.error && (
                          <div className="info-note" role="alert">
                            {models.error}{' '}
                            <button
                              className="btn ghost sm"
                              disabled={!ready || working}
                              onClick={() => void selectModel()}
                            >
                              Retry
                            </button>
                          </div>
                        )}
                        {unsaved && (
                          <div className="info-note" role="alert">
                            {unsaved} Copy any unsaved text before leaving this
                            chat.
                          </div>
                        )}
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
                            {working
                              ? 'Working'
                              : ready
                                ? startup?.resumed
                                  ? 'Resumed'
                                  : 'Ready'
                                : 'Idle'}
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
                          The local bridge launches the user-installed runtime
                          and keeps credentials outside RAGFlow.
                        </p>
                      </div>
                    </aside>
                  </>
                )}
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
                        {bridge && !bridge.local && (
                          <span>Pairing ID · {bridge.deviceLabel}</span>
                        )}
                      </div>
                      <div className="memory-config-foot">
                        <span className="view-sub" role="status">
                          {connecting
                            ? 'Checking the local bridge…'
                            : connectionError || (
                                <>
                                  {attempt ? 'Reconnected' : 'Connected'} at{' '}
                                  {bridge?.checkedAt} · {connectedCount} of{' '}
                                  {displayedProviders.length} executables
                                  available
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
                        <h3>Approval devices</h3>
                        <p className="view-sub">
                          {bridge.companionOrigin
                            ? 'Open on a phone to request pairing · ' +
                              bridge.companionOrigin
                            : 'Approval-only HTTPS pairing is off. Configure the optional companion to pair a phone.'}
                        </p>
                        {sessionId && (
                          <ApprovalDelegation
                            key={sessionId}
                            devices={devices}
                            sessionId={sessionId}
                            request={bridgeRequest}
                          />
                        )}
                        {devices.length === 0 && (
                          <p className="view-sub">
                            No remote browsers approved
                          </p>
                        )}
                        {devices.map((device) => (
                          <div className="server-row" key={device.id}>
                            <span>
                              {device.address} · {device.id.slice(-8)} ·{' '}
                              {device.approvalOnly
                                ? 'Approvals only'
                                : 'Harness access'}{' '}
                              · expires {dayjs(device.expires).format('HH:mm')}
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
                    {bridge?.local && (
                      <button
                        className="btn ghost"
                        onClick={() => setView('mcp')}
                      >
                        Next chat · {memoryIds.length} Memory pages ·{' '}
                        {datasetIds.length} datasets
                      </button>
                    )}
                    {savingOption}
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
                            {provider.warning && (
                              <p role="status" className="view-sub">
                                {provider.warning}
                              </p>
                            )}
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
                                disabled={
                                  !available ||
                                  connecting ||
                                  busy ||
                                  turnActive ||
                                  sending
                                }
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
                              Sign in through the harness. Review each supported
                              action in chat.
                            </p>
                          </div>
                        </div>
                      </div>
                    </div>
                    <div className="card">
                      <div className="card-kicker">Current status</div>
                      {bridge?.local && (
                        <>
                          <div className="server-row">
                            <span>UI build</span>
                            <b className="break-all">
                              {import.meta.env.VITE_HARNESS_REVISION ||
                                'unknown'}
                            </b>
                          </div>
                          <div className="server-row">
                            <span>Bridge build</span>
                            <b className="break-all">
                              {bridge.build?.version}{' '}
                              {bridge.build?.revision ?? 'unknown'}
                            </b>
                          </div>
                          <div className="server-row">
                            <span>Workspace ID</span>
                            <b>{bridge.workspace ?? 'unknown'}</b>
                          </div>
                        </>
                      )}
                      <div className="server-row">
                        <span>Bridge</span>
                        <b>{bridgeStatus}</b>
                      </div>
                      <div className="server-row">
                        <span>Available</span>
                        <b>
                          {connectedCount} / {displayedProviders.length}
                        </b>
                      </div>
                      <div className="server-row">
                        <span>Memory</span>
                        <b>
                          {bridge?.local ? 'Local Markdown' : 'Desktop only'}
                        </b>
                      </div>
                    </div>
                  </aside>
                </div>
              </div>
            </section>
          )}

          <Dialog open={choosing} onOpenChange={setChoosing}>
            <DialogContent className="max-w-[min(420px,94vw)]">
              <DialogTitle>New chat</DialogTitle>
              <DialogDescription>
                {sessionId
                  ? 'Choosing an agent ends the current session.'
                  : 'Choose an agent to start a chat.'}
              </DialogDescription>
              {displayedProviders.map(({ provider, available, warning }) => (
                <div key={provider} className="grid gap-1">
                  <Button
                    variant="outline"
                    className="justify-between"
                    disabled={!available || !bridge || !canSwitch}
                    onClick={() => void startSession(provider)}
                  >
                    {providerLabels[provider]}
                    <span className="text-xs">
                      {available ? 'Start chat' : 'Unavailable'}
                    </span>
                  </Button>
                  {warning && (
                    <p role="status" className="text-xs">
                      {warning}
                    </p>
                  )}
                </div>
              ))}
              {savingOption}
              {bridge?.local &&
                (memoryIds.length > 0 || datasetIds.length > 0) && (
                  <p>
                    {memoryIds.length} Memory pages · {datasetIds.length}{' '}
                    datasets selected
                  </p>
                )}
              {!connectedCount && (
                <Button
                  variant="ghost"
                  onClick={() => {
                    setChoosing(false);
                    setView('harnesses');
                  }}
                >
                  Check harness connection
                </Button>
              )}
            </DialogContent>
          </Dialog>
          {memoryVisited && (
            <div style={{ display: view === 'memory' ? 'contents' : 'none' }}>
              {bridge && !bridge.local ? (
                <div className="info-note">
                  Open Memory on the desktop using its loopback address.
                </div>
              ) : (
                <MemoMemory
                  connected={!!bridge?.local}
                  local={!!bridge?.local}
                  request={bridgeRequest}
                  refresh={memoryRefresh}
                  selected={memoryIds}
                  onSelect={setMemoryIds}
                  onBack={returnToChat}
                />
              )}
            </div>
          )}
          {view === 'mcp' && (
            <section className="screen active">
              <div className="screen-body share-scroll">
                <div className="share-head">
                  <h1 className="view-title">MCP · Next chat</h1>
                </div>
                {bridge?.local ? (
                  <div className="card space-y-4">
                    <p>
                      Allow the next harness to read selected pages and search
                      selected datasets. Results can reach its model. Knowledge
                      searches may use your configured embedding provider.
                    </p>
                    <p className="break-all">
                      Memory pages · {memoryIds.join(', ') || 'None selected'}
                    </p>
                    <button className="btn ghost" onClick={openMemory}>
                      Select pages in Memory
                    </button>
                    <label className="block">
                      Knowledge dataset IDs
                      <Input
                        value={datasetText}
                        onChange={(event) => setDatasetText(event.target.value)}
                        placeholder="Separate IDs with a comma or space"
                      />
                    </label>
                    <button className="btn ghost" onClick={openKnowledge}>
                      Open Knowledge
                    </button>
                    <p className="view-sub">
                      Selections clear when a session starts. End that chat to
                      withdraw access. Native tool support varies by harness.
                    </p>
                    <div className="flex flex-wrap gap-2">
                      <button
                        className="btn ghost"
                        onClick={() => {
                          setMemoryIds([]);
                          setDatasetText('');
                        }}
                      >
                        Clear selection
                      </button>
                      <button
                        className="btn primary"
                        onClick={() => setView('harnesses')}
                      >
                        Choose harness
                      </button>
                    </div>
                  </div>
                ) : (
                  <p>Connect from the local desktop to share context.</p>
                )}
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
                      window.open(
                        `${Routes.Integrations}${Routes.Model}`,
                        '_blank',
                        'noopener',
                      )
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
