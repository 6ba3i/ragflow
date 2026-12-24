import { useMemo, useState } from 'react';
import { useNavigate } from 'react-router';
import { Routes } from '@/routes-base';

type Provider = {
  provider: 'codex' | 'codebuddy' | 'dsh';
  configured: boolean;
};

type BridgeEvent = {
  id: string;
  type: string;
  provider?: string;
  text?: string;
  error?: string | { message?: string };
  reason?: string;
  nativeSessionId?: string;
  capabilities?: Record<string, boolean>;
};

type MemoryDocument = {
  path: string;
  content: string;
  revision: string;
};

const providerLabels: Record<Provider['provider'], string> = {
  codex: 'Codex app-server',
  codebuddy: 'CodeBuddy / WorkBuddy ACP',
  dsh: 'DeepSeek Harness ACP',
};

const bridgeUrl = import.meta.env.VITE_BRIDGE_URL || 'http://127.0.0.1:43174';

function eventText(event: BridgeEvent) {
  if (typeof event.error === 'string') return event.error;
  if (event.error?.message) return event.error.message;
  return (
    event.text ||
    event.reason ||
    event.nativeSessionId ||
    (event.capabilities && 'Native session ready') ||
    'Event received'
  );
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${bridgeUrl}${path}`, {
    ...init,
    headers: { 'content-type': 'application/json', ...(init?.headers || {}) },
  });
  const body = await response.text();
  const payload = body ? JSON.parse(body) : null;
  if (!response.ok)
    throw new Error(
      payload?.error || `Bridge request failed (${response.status})`,
    );
  return payload as T;
}

export default function HarnessDemo() {
  const navigate = useNavigate();
  const [workspace, setWorkspace] = useState<'chat' | 'memory'>('chat');
  const [bootstrapToken, setBootstrapToken] = useState('');
  const [capability, setCapability] = useState('');
  const [providers, setProviders] = useState<Provider[]>([]);
  const [selectedProvider, setSelectedProvider] =
    useState<Provider['provider']>('codex');
  const [sessionId, setSessionId] = useState('');
  const [events, setEvents] = useState<BridgeEvent[]>([]);
  const [message, setMessage] = useState('');
  const [busy, setBusy] = useState(false);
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

  async function loadMemory(token = capability) {
    if (!token) return;
    const result = await request<MemoryDocument>('/v1/memory', {
      headers: {
        Authorization: `Bearer ${token}`,
        Origin: window.location.origin,
      },
    });
    setMemory(result);
  }

  async function connect() {
    setBusy(true);
    setError('');
    try {
      const result = await request<{ capability: string }>('/v1/bootstrap', {
        method: 'POST',
        headers: {
          'x-ragflow-bridge-bootstrap': bootstrapToken,
          Origin: window.location.origin,
        },
      });
      const available = await request<{ providers: Provider[] }>(
        '/v1/providers',
        {
          headers: {
            Authorization: `Bearer ${result.capability}`,
            Origin: window.location.origin,
          },
        },
      );
      setCapability(result.capability);
      setProviders(available.providers);
      await loadMemory(result.capability);
    } catch (cause) {
      setError(
        cause instanceof Error ? cause.message : 'Bridge connection failed',
      );
    } finally {
      setBusy(false);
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

  async function startSession() {
    setBusy(true);
    setError('');
    setEvents([]);
    try {
      const result = await request<{ sessionId: string }>('/v1/sessions', {
        method: 'POST',
        headers: { ...authorization, Origin: window.location.origin },
        body: JSON.stringify({ provider: selectedProvider }),
      });
      setSessionId(result.sessionId);
      void consumeEvents(result.sessionId, capability).catch((cause) => {
        setError(
          cause instanceof Error ? cause.message : 'Event stream failed',
        );
      });
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Session start failed');
    } finally {
      setBusy(false);
    }
  }

  async function consumeEvents(id: string, token: string) {
    const response = await fetch(`${bridgeUrl}/v1/sessions/${id}/events`, {
      headers: {
        Authorization: `Bearer ${token}`,
        Origin: window.location.origin,
      },
    });
    if (!response.ok || !response.body) throw new Error('Event stream failed');
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const records = buffer.split('\n\n');
      buffer = records.pop() || '';
      for (const record of records) {
        const data = record
          .split('\n')
          .find((line) => line.startsWith('data: '));
        if (data)
          setEvents((current) => [
            ...current,
            JSON.parse(data.slice(6)) as BridgeEvent,
          ]);
      }
    }
  }

  async function sendMessage() {
    if (!sessionId || !message.trim()) return;
    setBusy(true);
    setError('');
    try {
      await request(`/v1/sessions/${sessionId}/input`, {
        method: 'POST',
        headers: { ...authorization, Origin: window.location.origin },
        body: JSON.stringify({ message }),
      });
      setMessage('');
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Message failed');
    } finally {
      setBusy(false);
    }
  }

  async function cancel() {
    if (!sessionId) return;
    await request(`/v1/sessions/${sessionId}/cancel`, {
      method: 'POST',
      headers: { ...authorization, Origin: window.location.origin },
    });
  }

  return (
    <div className="h-full overflow-y-auto bg-[#f7f7f8] p-6 text-[#242329]">
      <div className="mx-auto grid max-w-6xl gap-5 lg:grid-cols-[250px_1fr]">
        <aside className="rounded-2xl border border-[#e7e7eb] bg-white p-5 shadow-sm">
          <div className="mb-7 flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-[#25252c] text-sm font-semibold text-white">
              R
            </div>
            <div>
              <div className="font-semibold">RAGFlow Desktop</div>
              <div className="text-xs text-[#8b8b95]">Harness workspace</div>
            </div>
          </div>
          <div className="mb-3 text-xs font-semibold uppercase tracking-wider text-[#a0a0aa]">
            Workspace
          </div>
          <button
            className={`w-full rounded-xl px-3 py-2.5 text-left text-sm font-medium ${workspace === 'chat' ? 'bg-[#f0efff] text-[#5c51b8]' : 'text-[#6d6d77] hover:text-[#5c51b8]'}`}
            onClick={() => setWorkspace('chat')}
          >
            Chat with harnesses
          </button>
          <button
            className={`mt-2 w-full rounded-xl px-3 py-2.5 text-left text-sm font-medium ${workspace === 'memory' ? 'bg-[#f0efff] text-[#5c51b8]' : 'text-[#6d6d77] hover:text-[#5c51b8]'}`}
            onClick={() => {
              setWorkspace('memory');
              void loadMemory();
            }}
          >
            Memory
          </button>
          <button
            className="w-full px-3 py-2.5 text-left text-sm text-[#6d6d77] hover:text-[#5c51b8]"
            onClick={() => navigate(Routes.Datasets)}
          >
            Knowledge
          </button>
          <div className="mt-6 border-t border-[#eeeeF1] pt-5 text-xs leading-5 text-[#888893]">
            Providers stay installed and authenticated by you. This bridge only
            manages the local session boundary.
          </div>
        </aside>

        <main className="min-h-[680px] rounded-2xl border border-[#e7e7eb] bg-white shadow-sm">
          <header className="flex items-center justify-between border-b border-[#eeeeF1] px-6 py-4">
            <div>
              <div className="text-lg font-semibold">
                {workspace === 'chat' ? 'Harness chat' : 'Markdown Memory'}
              </div>
              <div className="text-xs text-[#8b8b95]">
                {workspace === 'chat'
                  ? 'External runtimes · local bridge · native permissions'
                  : 'Bridge-owned file · revision checked · editable Markdown'}
              </div>
            </div>
            <div className="flex items-center gap-2 text-xs text-[#777782]">
              <span
                className={`h-2 w-2 rounded-full ${capability ? 'bg-emerald-500' : 'bg-[#c8c8ce]'}`}
              />
              {capability ? 'Bridge connected' : 'Bridge disconnected'}
            </div>
          </header>

          <section className="grid gap-4 border-b border-[#eeeeF1] bg-[#fbfbfc] p-5 md:grid-cols-[1fr_auto]">
            <label className="text-xs font-medium text-[#686873]">
              One-time bridge token
              <input
                className="mt-2 w-full rounded-lg border border-[#dedee5] px-3 py-2 text-sm outline-none focus:border-[#7770d4]"
                type="password"
                value={bootstrapToken}
                onChange={(event) => setBootstrapToken(event.target.value)}
                placeholder="RAGFLOW_BRIDGE_BOOTSTRAP_TOKEN"
              />
            </label>
            <button
              className="self-end rounded-lg bg-[#292934] px-4 py-2 text-sm font-medium text-white disabled:opacity-40"
              disabled={busy || !bootstrapToken}
              onClick={connect}
            >
              Connect bridge
            </button>
          </section>

          {workspace === 'chat' ? (
            <>
              <section className="border-b border-[#eeeeF1] p-5">
                <div className="mb-3 text-xs font-medium uppercase tracking-wider text-[#9696a0]">
                  Harness
                </div>
                <div className="grid gap-3 md:grid-cols-[1fr_auto]">
                  <select
                    className="rounded-lg border border-[#dedee5] px-3 py-2.5 text-sm"
                    value={selectedProvider}
                    onChange={(event) =>
                      setSelectedProvider(
                        event.target.value as Provider['provider'],
                      )
                    }
                  >
                    {providers.length === 0 && (
                      <option value="codex">Codex app-server</option>
                    )}
                    {providers.map((provider) => (
                      <option
                        key={provider.provider}
                        value={provider.provider}
                        disabled={!provider.configured}
                      >
                        {providerLabels[provider.provider]}
                        {provider.configured ? '' : ' · unavailable'}
                      </option>
                    ))}
                  </select>
                  <button
                    className="rounded-lg border border-[#d9d9e1] px-4 py-2.5 text-sm font-medium disabled:opacity-40"
                    disabled={!capability || busy}
                    onClick={startSession}
                  >
                    New session
                  </button>
                </div>
              </section>

              <section className="min-h-[350px] space-y-3 p-6">
                {events.length === 0 && (
                  <div className="flex min-h-[300px] items-center justify-center text-sm text-[#a0a0aa]">
                    Connect a bridge and start a native harness session.
                  </div>
                )}
                {events.map((event) => (
                  <div
                    key={event.id}
                    className={`rounded-xl px-4 py-3 text-sm ${event.type === 'assistant_delta' ? 'bg-[#f0efff]' : 'bg-[#f7f7f8]'}`}
                  >
                    <div className="mb-1 text-[11px] font-semibold uppercase tracking-wider text-[#8b8b95]">
                      {event.type}
                    </div>
                    <div className="whitespace-pre-wrap text-[#44444e]">
                      {eventText(event)}
                    </div>
                  </div>
                ))}
              </section>

              <section className="border-t border-[#eeeeF1] p-5">
                <div className="flex gap-3">
                  <input
                    className="min-w-0 flex-1 rounded-lg border border-[#dedee5] px-3 py-2.5 text-sm outline-none focus:border-[#7770d4]"
                    value={message}
                    onChange={(event) => setMessage(event.target.value)}
                    onKeyDown={(event) => {
                      if (event.key === 'Enter' && !event.shiftKey) {
                        event.preventDefault();
                        void sendMessage();
                      }
                    }}
                    placeholder="Message the selected harness…"
                    disabled={!sessionId}
                  />
                  <button
                    className="rounded-lg bg-[#5c51b8] px-4 py-2.5 text-sm font-medium text-white disabled:opacity-40"
                    disabled={!sessionId || busy || !message.trim()}
                    onClick={sendMessage}
                  >
                    Send
                  </button>
                  <button
                    className="rounded-lg border border-[#d9d9e1] px-4 py-2.5 text-sm disabled:opacity-40"
                    disabled={!sessionId}
                    onClick={() => void cancel()}
                  >
                    Cancel
                  </button>
                </div>
                {error && (
                  <div className="mt-3 rounded-lg bg-red-50 px-3 py-2 text-sm text-red-700">
                    {error}
                  </div>
                )}
              </section>
            </>
          ) : (
            <section className="p-6">
              <div className="mb-3 flex items-center justify-between">
                <div>
                  <div className="text-sm font-semibold text-[#44444e]">
                    {memory.path}
                  </div>
                  <div className="text-xs text-[#9696a0]">
                    Manual edits are saved with an optimistic revision check.
                  </div>
                </div>
                <div className="flex gap-2">
                  <button
                    className="rounded-lg border border-[#d9d9e1] px-3 py-2 text-sm disabled:opacity-40"
                    disabled={!capability || memorySaving}
                    onClick={() => void loadMemory()}
                  >
                    Reload
                  </button>
                  <button
                    className="rounded-lg bg-[#5c51b8] px-3 py-2 text-sm font-medium text-white disabled:opacity-40"
                    disabled={!capability || memorySaving || !memory.revision}
                    onClick={() => void saveMemory()}
                  >
                    {memorySaving ? 'Saving…' : 'Save Markdown'}
                  </button>
                </div>
              </div>
              <textarea
                className="min-h-[520px] w-full resize-y rounded-xl border border-[#dedee5] bg-[#fbfbfc] p-4 font-mono text-sm leading-6 outline-none focus:border-[#7770d4]"
                value={memory.content}
                onChange={(event) =>
                  setMemory((current) => ({
                    ...current,
                    content: event.target.value,
                  }))
                }
                placeholder="# Memory\n\nWrite a durable note for the next harness turn."
                disabled={!capability}
              />
              {error && (
                <div className="mt-3 rounded-lg bg-red-50 px-3 py-2 text-sm text-red-700">
                  {error}
                </div>
              )}
            </section>
          )}
        </main>
      </div>
    </div>
  );
}
