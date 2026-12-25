import { useEffect, useRef, useState } from 'react';
import { FileDiff, RefreshCw } from 'lucide-react';

import {
  Dialog,
  DialogContent,
  DialogTitle,
  DialogDescription,
} from '@/components/ui/dialog';
import { Button } from '@/components/ui/button';
import { ChangeDiff } from './change-diff';

type Report = {
  changes: {
    path: string;
    kind: 'added' | 'deleted' | 'modified';
    beforeSize: number;
    afterSize: number;
    before?: string;
    after?: string;
    omitted?: string;
  }[];
  incomplete: boolean;
  warning: string;
};

export default function Changes({
  sessionId,
  bridgeRequest,
}: {
  sessionId: string;
  bridgeRequest: <T>(path: string, init?: RequestInit) => Promise<T>;
}) {
  const [report, setReport] = useState<Report>();
  const [open, setOpen] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const controller = useRef<AbortController>();

  useEffect(() => {
    setReport(undefined);
    setError('');
    setBusy(false);
    return () => controller.current?.abort();
  }, [sessionId]);

  async function refresh() {
    setOpen(true);
    controller.current?.abort();
    const requestController = new AbortController();
    controller.current = requestController;
    setBusy(true);
    setError('');
    try {
      const result = await bridgeRequest<Report>(
        `/v1/sessions/${encodeURIComponent(sessionId)}/changes`,
        { signal: requestController.signal },
      );
      if (!requestController.signal.aborted) setReport(result);
    } catch (cause) {
      if (!requestController.signal.aborted) {
        setError(
          cause instanceof Error ? cause.message : 'Unable to load changes.',
        );
      }
    } finally {
      if (!requestController.signal.aborted) setBusy(false);
    }
  }

  return (
    <section className="min-w-0 space-y-3" aria-label="Workspace changes">
      <Button
        type="button"
        className="btn ghost sm"
        disabled={busy}
        onClick={refresh}
      >
        {report ? <RefreshCw size={14} /> : <FileDiff size={14} />}
        {busy ? 'Loading changes' : report ? 'Refresh changes' : 'Changes'}
      </Button>
      <Dialog open={open} onOpenChange={setOpen}>
        <DialogContent className="max-h-[85vh] max-w-[min(820px,94vw)] overflow-auto">
          <DialogTitle>Workspace changes</DialogTitle>
          <DialogDescription>
            Compared with the chat folder at session start. The final report is
            available for one minute after closing.
          </DialogDescription>
          <Button variant="secondary" disabled={busy} onClick={refresh}>
            {busy ? 'Loading changes' : 'Refresh'}
          </Button>
          {error && <p role="alert">{error}</p>}
          {report && (
            <div className="min-w-0 space-y-3" aria-busy={busy}>
              <p className="view-sub break-words">{report.warning}</p>
              {report.incomplete && (
                <p role="status">
                  Snapshot limits or unavailable files prevented a complete
                  comparison. Additions and deletions may be omitted.
                </p>
              )}
              {!report.changes.length && (
                <p role="status">No changes found in the captured files.</p>
              )}
              {report.changes.map((change) => (
                <details
                  key={change.path}
                  className="min-w-0 rounded-xl border border-border-default p-3"
                >
                  <summary className="cursor-pointer break-all">
                    {change.kind} · {change.path}
                  </summary>
                  <p className="view-sub">
                    {change.beforeSize} → {change.afterSize} bytes
                  </p>
                  {change.omitted ? (
                    <p>{change.omitted}</p>
                  ) : (
                    <ChangeDiff
                      value={[
                        {
                          path: change.path,
                          oldText: change.before,
                          newText: change.after,
                        },
                      ]}
                    />
                  )}
                </details>
              ))}
            </div>
          )}
        </DialogContent>
      </Dialog>
    </section>
  );
}
