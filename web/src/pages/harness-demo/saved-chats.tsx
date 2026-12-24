import { useState } from 'react';

import { Button } from '@/components/ui/button';

export type ProviderName = 'codex' | 'codebuddy' | 'dsh' | 'claude';

export type Entry = {
  id: string;
  title?: string;
  provider: ProviderName;
  createdAt: string;
  count: number;
};
export type Chat = {
  provider: ProviderName;
  sessionId?: string;
  messages: { id: string; role: string; text: string }[];
};

export default function CopyTranscript({
  request,
  id,
  onCompiled,
}: {
  id: string;
  request: <T>(path: string, init?: RequestInit) => Promise<T>;
  onCompiled: () => void;
}) {
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState('');

  async function compile() {
    setBusy(true);
    try {
      const result = await request<{
        path: string;
        skipped?: boolean;
        reason?: string;
      }>('/v1/chats/' + id + '/compile', { method: 'POST' });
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
    <>
      <Button className="btn ghost sm" disabled={busy} onClick={compile}>
        Copy transcript to Memory
      </Button>
      {status && (
        <span className="view-sub break-words" role="status">
          {status}
        </span>
      )}
    </>
  );
}
