import { useEffect, useRef, useState } from 'react';
import { FileDiff, RefreshCw } from 'lucide-react';
import dayjs from 'dayjs';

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
  warning?: string;
  snapshotUnavailable?: boolean;
  activityTruncated?: boolean;
  references?: string[];
  activity?: {
    id: string;
    tool: string;
    status: string;
    at?: string;
    files: {
      path: string;
      kind: string;
      before?: string;
      after?: string;
      diff?: string;
      verified?: boolean;
    }[];
  }[];
};

export default function Changes({
  sessionId,
  chatId,
  bridgeRequest,
}: {
  sessionId: string;
  chatId: string;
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
  }, [sessionId, chatId]);

  async function refresh() {
    setOpen(true);
    setReport(undefined);
    controller.current?.abort();
    const requestController = new AbortController();
    controller.current = requestController;
    setBusy(true);
    setError('');
    try {
      const savedPath = `/v1/chats/${encodeURIComponent(chatId)}/changes`;
      const options = { signal: requestController.signal };
      let result: Report;
      try {
        result = await bridgeRequest<Report>(
          sessionId
            ? `/v1/sessions/${encodeURIComponent(sessionId)}/changes`
            : savedPath,
          options,
        );
      } catch (cause) {
        const status = (cause as { status?: number })?.status;
        if (
          !sessionId ||
          !chatId ||
          (status !== 404 && status !== 409) ||
          requestController.signal.aborted
        )
          throw cause;
        result = await bridgeRequest<Report>(savedPath, options);
      }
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
    <section className="min-w-0 space-y-3" aria-label="Chat changes">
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
          <DialogTitle>Chat changes</DialogTitle>
          <DialogDescription>
            Approved actions can include files outside the chat folder. The
            folder comparison covers this session only.
          </DialogDescription>
          <Button variant="secondary" disabled={busy} onClick={refresh}>
            {busy ? 'Loading changes' : 'Refresh'}
          </Button>
          {error && <p role="alert">{error}</p>}
          {report && (
            <div className="min-w-0 space-y-3" aria-busy={busy}>
              <h3 className="font-medium">Approved actions</h3>
              {!report.activity?.length && (
                <p role="status">
                  {report.activity
                    ? 'No approved actions were recorded.'
                    : 'This bridge does not report approved actions. Update the bridge and UI together.'}
                </p>
              )}
              {report.activityTruncated && (
                <p role="status">
                  Some approval details were unavailable or exceeded the storage
                  limits.
                </p>
              )}
              {report.activity?.map((action, index) => (
                <details
                  key={action.id}
                  className="min-w-0 rounded-xl border border-border-default p-3"
                >
                  <summary className="cursor-pointer break-words">
                    {index + 1}. {action.tool} · Approved ·{' '}
                    {action.status === 'pending'
                      ? 'Awaiting tool result'
                      : action.status === 'unknown'
                        ? 'Execution unconfirmed'
                        : `Tool reported ${action.status}`}
                    {!!action.files.length && (
                      <span className="block break-all text-text-secondary">
                        {action.files[0].verified
                          ? action.files[0].kind
                          : 'Target'}{' '}
                        · {action.files[0].path}
                        {action.files.length > 1 &&
                          ` · ${action.files.length - 1} more`}
                      </span>
                    )}
                  </summary>
                  {action.at && dayjs(action.at).isValid() && (
                    <time
                      className="block text-text-secondary"
                      dateTime={action.at}
                    >
                      {dayjs(action.at).format('MMM D, YYYY h:mm:ss A')}
                    </time>
                  )}
                  {!action.files.length && (
                    <p>
                      No file targets or content snapshots were recorded for
                      this approval.
                    </p>
                  )}
                  {action.files.map((file, fileIndex) => (
                    <div
                      key={fileIndex}
                      className="min-w-0 space-y-1 border-t border-border-default py-3"
                    >
                      <p className="break-words text-text-secondary">
                        {file.verified
                          ? 'Captured file comparison'
                          : 'Approved proposal or command target. File contents were not verified.'}
                      </p>
                      {file.before !== undefined ||
                      file.after !== undefined ||
                      file.diff !== undefined ? (
                        <ChangeDiff
                          value={[
                            {
                              path: file.path,
                              kind: file.kind,
                              oldText: file.before,
                              newText: file.after,
                              diff: file.diff,
                            },
                          ]}
                        />
                      ) : (
                        <p className="break-all">
                          {file.path} · {file.kind}
                        </p>
                      )}
                    </div>
                  ))}
                </details>
              ))}
              {!!report.references?.length && (
                <section className="min-w-0 space-y-2">
                  <h3 className="font-medium">Transcript references</h3>
                  <p>
                    The assistant mentioned these paths. A mention alone cannot
                    confirm a file change.
                  </p>
                  <ul className="space-y-1">
                    {report.references.map((path) => (
                      <li key={path} className="break-all">
                        {path}
                      </li>
                    ))}
                  </ul>
                </section>
              )}
              <h3 className="font-medium">Chat-folder comparison</h3>
              {report.warning && (
                <p className="view-sub break-words">{report.warning}</p>
              )}
              {report.snapshotUnavailable && (
                <p role="status">
                  The chat-folder comparison is no longer available.
                </p>
              )}
              {report.incomplete && (
                <p role="status">
                  Snapshot limits or unavailable files prevented a complete
                  comparison. Additions and deletions may be omitted.
                </p>
              )}
              {!report.snapshotUnavailable && !report.changes.length && (
                <p role="status">
                  No differences found in the captured chat-folder files.
                </p>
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
