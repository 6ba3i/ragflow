import { useEffect, useState } from 'react';

import { Button } from '@/components/ui/button';

export type Entry = {
  id: string;
  title?: string;
  provider: string;
  createdAt: string;
  count: number;
};
type Chat = Entry & { messages: { id: string; role: string; text: string }[] };

export default function SavedChats({
  request,
  id,
  onBack,
  onCompiled,
}: {
  id: string;
  request: <T>(path: string, init?: RequestInit) => Promise<T>;
  onBack: () => void;
  onCompiled: () => void;
}) {
  const [chat, setChat] = useState<Chat>();
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState('');
  useEffect(() => {
    const controller = new AbortController();
    request<Chat>('/v1/chats/' + id, { signal: controller.signal })
      .then(setChat)
      .catch(() => {
        if (!controller.signal.aborted) setStatus('Unable to open chat.');
      });
    return () => controller.abort();
  }, [request, id]);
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
          <Button variant="outline" disabled={busy} onClick={onBack}>
            Back to chat
          </Button>
          <h1 className="view-title truncate">
            {chat?.title || chat?.provider || 'Saved chat'}
          </h1>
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
        {chat?.messages.map((message) => (
          <article className="card" key={message.id}>
            <strong>{message.role}</strong>
            <p className="whitespace-pre-wrap break-words">{message.text}</p>
          </article>
        ))}
      </div>
    </section>
  );
}
