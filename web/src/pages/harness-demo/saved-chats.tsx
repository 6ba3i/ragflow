import { useEffect, useState } from 'react';
import dayjs from 'dayjs';
import { Button } from '@/components/ui/button';

type Entry = { id: string; provider: string; createdAt: string; count: number };
type Chat = Entry & { messages: { id: string; role: string; text: string }[] };

export default function SavedChats({
  request,
  onBack,
  onCompiled,
}: {
  request: <T>(path: string, init?: RequestInit) => Promise<T>;
  onBack: () => void;
  onCompiled: () => void;
}) {
  const [entries, setEntries] = useState<Entry[]>();
  const [chat, setChat] = useState<Chat>();
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState('');
  useEffect(() => {
    const controller = new AbortController();
    request<{ chats: Entry[] }>('/v1/chats', { signal: controller.signal })
      .then(({ chats }) => setEntries(chats))
      .catch(() => {
        if (!controller.signal.aborted)
          setStatus('Unable to load saved chats.');
      });
    return () => controller.abort();
  }, [request]);
  async function open(id: string) {
    setBusy(true);
    setStatus('');
    try {
      setChat(await request<Chat>('/v1/chats/' + id));
    } catch {
      setStatus('Unable to open chat.');
    } finally {
      setBusy(false);
    }
  }
  async function compile() {
    if (!chat) return;
    setBusy(true);
    try {
      const result = await request<{
        path: string;
        skipped?: boolean;
        reason?: string;
      }>('/v1/chats/' + chat.id + '/compile', { method: 'POST' });
      setStatus(
        result.skipped
          ? 'Skipped · ' + result.reason
          : 'Saved in Memory · ' + result.path,
      );
      if (!result.skipped) onCompiled();
    } catch (cause) {
      setStatus(
        cause instanceof Error ? cause.message : 'Unable to save to Memory.',
      );
    } finally {
      setBusy(false);
    }
  }
  return (
    <section className="screen active">
      <div className="screen-body share-scroll space-y-4">
        <div className="flex flex-wrap items-center gap-3">
          <Button
            variant="outline"
            disabled={busy}
            onClick={() => {
              if (chat) {
                setChat(undefined);
                setStatus('');
              } else onBack();
            }}
          >
            {chat ? 'Saved chats' : 'Back to chat'}
          </Button>
          <h1 className="view-title">{chat ? chat.provider : 'Saved chats'}</h1>
          {chat && (
            <Button disabled={busy} onClick={compile}>
              Copy transcript to Memory
            </Button>
          )}
        </div>
        <p className="view-sub">
          Read-only local history. Opening a transcript sends nothing to the
          harness.
        </p>
        {status && <p role="status">{status}</p>}
        {chat ? (
          chat.messages.map((message) => (
            <article className="card" key={message.id}>
              <strong>{message.role}</strong>
              <p className="whitespace-pre-wrap break-words">{message.text}</p>
            </article>
          ))
        ) : entries?.length === 0 ? (
          <p>No saved chats. Enable saving before opening a harness.</p>
        ) : (
          entries?.map((entry) => (
            <button
              key={entry.id}
              className="convo-item"
              disabled={busy}
              onClick={() => void open(entry.id)}
            >
              {entry.provider} ·{' '}
              {dayjs(entry.createdAt).format('YYYY-MM-DD HH:mm')} ·{' '}
              {entry.count} messages
            </button>
          ))
        )}
      </div>
    </section>
  );
}
