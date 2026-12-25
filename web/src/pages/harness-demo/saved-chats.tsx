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
export type AgentTool = { id: string; name: string; status: string };

export type Chat = {
  provider: ProviderName;
  sessionId?: string;
  attachKey?: string;
  chatId?: string;
  agents?: {
    id: string;
    parentId?: string;
    parentToolId?: string;
    turnId?: string;
    name?: string;
    description?: string;
    status: string;
    activity?: string;
    output?: string;
    tools?: AgentTool[];
  }[];
  messages: {
    id: string;
    role: string;
    text: string;
    turnId?: string;
    status?: string;
    decisions?: { status: string; outcome?: string }[];
  }[];
};

export default function CopyTranscript({
  request,
  id,
  disabled,
  onCompiled,
}: {
  id: string;
  disabled: boolean;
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
        warning?: string;
        omitted?: number;
      }>('/v1/chats/' + id + '/compile', { method: 'POST' });
      setStatus(
        result.skipped
          ? 'Skipped · ' + result.reason
          : [
              `Saved in Memory · ${result.path}`,
              result.omitted ? 'Incomplete turns omitted.' : '',
              result.warning,
            ]
              .filter(Boolean)
              .join(' '),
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
      <Button
        className="btn ghost sm"
        disabled={busy || disabled}
        onClick={compile}
      >
        Copy transcript to Memory
      </Button>
      {status && !disabled && (
        <span className="view-sub break-words" role="status">
          {status}
        </span>
      )}
    </>
  );
}
