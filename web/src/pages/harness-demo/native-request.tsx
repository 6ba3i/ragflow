import {
  useEffect,
  useState,
  type ChangeEvent,
  type FormEvent,
  type MouseEvent,
} from 'react';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { ChangeDiff } from './change-diff';

export type NativeRequestEvent = {
  requestId?: string;
  expiresAt?: number;
  nativeMethod?: string;
  params?: {
    options?: { optionId: string; name: string; kind: string }[];
    availableDecisions?: string[];
    command?: string;
    tool?: string;
    reason?: string;
    cwd?: string;
    kind?: string;
    permissions?: unknown;
    networkApprovalContext?: unknown;
    grantRoot?: string;
    itemId?: string;
    changes?: unknown;
    locations?: unknown;
    content?: unknown;
    reviewIncomplete?: boolean;
    capturePaths?: string[];
    saveChanges?: boolean;
    scope?: unknown;
  };
  questions?: {
    id: string;
    header: string;
    question: string;
    options?: { label: string; description: string }[];
    isOther?: boolean;
    multiSelect?: boolean;
  }[];
};

const Labels: Record<string, string> = {
  accept: 'Allow once',
  decline: 'Decline',
  cancel: 'Cancel',
};

const DetailLabels: Record<string, string> = {
  command: 'Command',
  tool: 'Tool',
  reason: 'Reason',
  cwd: 'Working directory',
  kind: 'Action',
  permissions: 'Requested permissions or tool input',
  networkApprovalContext: 'Network access',
  grantRoot: 'Requested root access',
  scope: 'Permission scope',
  locations: 'Affected locations',
  itemId: 'Action identifier',
};

export function NativeRequest({
  event,
  respond,
}: {
  event: NativeRequestEvent;
  respond: (path: string, body: object) => Promise<void>;
}) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [textAnswers, setTextAnswers] = useState<Record<string, string>>({});
  const [now, setNow] = useState(Date.now);
  const { params, questions, requestId, expiresAt } = event;
  const expired = expiresAt !== undefined && now >= expiresAt;
  useEffect(() => {
    if (expiresAt === undefined || expired) return;
    setNow(Date.now());
    const timer = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(timer);
  }, [expiresAt, expired]);
  async function send(response: object) {
    if (expiresAt !== undefined && Date.now() >= expiresAt) {
      setNow(Date.now());
      setError('This request has expired.');
      return;
    }
    setBusy(true);
    setError('');
    try {
      await respond(questions ? 'user-input' : 'approval', {
        requestId,
        ...(!questions && params?.capturePaths?.length && { capture: true }),
        ...response,
      });
    } catch (cause) {
      setBusy(false);
      setError(
        cause instanceof Error ? cause.message : 'Could not send the response',
      );
    }
  }
  function decide(e: MouseEvent<HTMLButtonElement>) {
    const { decision, optionId } = e.currentTarget.dataset;
    void send({ decision: optionId ? { optionId } : decision });
  }
  function changeTextAnswer(e: ChangeEvent<HTMLInputElement>) {
    const { name, value } = e.target;
    setTextAnswers((current) => ({ ...current, [name]: value }));
  }
  function submit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const values = new FormData(e.currentTarget);
    const answers = questions!.map(({ id, multiSelect }, i) => {
      const choices = values
        .getAll(String(i))
        .filter(
          (value): value is string =>
            typeof value === 'string' && !!value.trim(),
        );
      return [id, multiSelect ? choices : choices[0]] as const;
    });
    if (answers.some(([, answer]) => !answer?.length)) {
      setError('Please answer every question.');
      return;
    }
    void send({ answers: Object.fromEntries(answers) });
  }
  const {
    options,
    availableDecisions,
    reviewIncomplete,
    changes,
    content,
    capturePaths,
    saveChanges,
    ...details
  } = params ?? {};
  return (
    <div className="tool-card space-y-2 break-words">
      {expiresAt !== undefined && (
        <p role={expired ? 'status' : undefined}>
          {expired
            ? 'This request has expired.'
            : `Expires in ${Math.ceil((expiresAt - now) / 1000)} seconds`}
        </p>
      )}
      {questions ? (
        <form className="space-y-2" onSubmit={submit}>
          {questions.map((q, i) => (
            <fieldset key={q.id} disabled={busy || expired}>
              <legend className="font-medium">{q.header}</legend>
              <p>{q.question}</p>
              {(!q.isOther || q.multiSelect) &&
                q.options?.map((option) => (
                  <label key={option.label} className="block">
                    <input
                      required={!q.multiSelect}
                      type={q.multiSelect ? 'checkbox' : 'radio'}
                      name={String(i)}
                      value={option.label}
                    />{' '}
                    {option.label} — {option.description}
                  </label>
                ))}
              {(!q.options?.length || q.isOther) && (
                <>
                  <Input
                    required={!q.multiSelect}
                    autoComplete="off"
                    name={String(i)}
                    value={textAnswers[i] ?? ''}
                    onChange={changeTextAnswer}
                    aria-label={q.multiSelect ? 'Other answer' : q.question}
                    placeholder={q.multiSelect ? 'Other answer' : undefined}
                    list={q.multiSelect ? undefined : requestId + i.toString()}
                  />
                  {!q.multiSelect && (
                    <datalist id={requestId + i.toString()}>
                      {q.options?.map((o) => (
                        <option key={o.label} value={o.label}>
                          {o.description}
                        </option>
                      ))}
                    </datalist>
                  )}
                </>
              )}
            </fieldset>
          ))}
          <Button disabled={busy || expired} type="submit">
            Send answers
          </Button>
        </form>
      ) : (
        <>
          <strong>
            {event.nativeMethod === 'item/permissions/requestApproval'
              ? 'Grant permissions for this turn?'
              : event.nativeMethod === 'item/fileChange/requestApproval'
                ? 'Allow file changes?'
                : params?.kind === 'read'
                  ? 'Allow this file read?'
                  : 'Review requested action'}
          </strong>
          {reviewIncomplete && (
            <p role="alert">
              The harness provided too little information to approve this
              action. Decline it and review the request in the native harness.
            </p>
          )}
          {event.nativeMethod === 'item/permissions/requestApproval' && (
            <p>Permission scope is this turn.</p>
          )}
          {!!capturePaths?.length && (
            <div className="space-y-1">
              <p>
                If you approve, Changes will compare these files before and
                after the action.{' '}
                {saveChanges
                  ? 'Text up to 32 KiB per file may be saved with this chat.'
                  : 'The comparison is available only during this session and briefly after it ends.'}
              </p>
              {capturePaths.map((path) => (
                <p key={path} className="break-all">
                  {path}
                </p>
              ))}
            </div>
          )}
          {changes !== undefined && (
            <section aria-label="Proposed file changes">
              <ChangeDiff value={changes} />
            </section>
          )}
          {content !== undefined && (
            <section aria-label="Proposed content">
              <ChangeDiff value={content} />
            </section>
          )}
          {Object.entries(details).map(
            ([name, value]) =>
              value != null && (
                <div key={name}>
                  <b>{DetailLabels[name] ?? name}</b>
                  <pre className="whitespace-pre-wrap break-all">
                    {typeof value === 'string'
                      ? value
                      : JSON.stringify(value, null, 2)}
                  </pre>
                </div>
              ),
          )}
          <div className="flex flex-wrap gap-2">
            {options?.map(({ optionId, kind, name }) => (
              <Button
                key={optionId}
                type="button"
                data-option-id={optionId}
                disabled={
                  busy ||
                  expired ||
                  (reviewIncomplete &&
                    (kind === 'allow_once' || kind === 'allow_always'))
                }
                onClick={decide}
              >
                {kind === 'allow_once' ? 'Allow once' : 'Reject once'} · {name}
              </Button>
            ))}
            {(availableDecisions ?? ['cancel']).map((decision) => (
              <Button
                key={decision}
                type="button"
                data-decision={decision}
                disabled={
                  busy || expired || (reviewIncomplete && decision === 'accept')
                }
                onClick={decide}
              >
                {decision === 'accept' &&
                event.nativeMethod === 'item/permissions/requestApproval'
                  ? 'Allow for this turn'
                  : (Labels[decision] ?? decision)}
              </Button>
            ))}
          </div>
        </>
      )}
      {error && <div role="alert">{error}</div>}
    </div>
  );
}
