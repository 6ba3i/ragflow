import { useState, type FormEvent } from 'react';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';

export type NativeRequestEvent = {
  requestId?: string;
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
  };
  questions?: {
    id: string;
    header: string;
    question: string;
    options?: { label: string; description: string }[];
    isOther?: boolean;
  }[];
};

const Labels: Record<string, string> = {
  accept: 'Allow once',
  decline: 'Decline',
  cancel: 'Cancel',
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
  const { params, questions, requestId } = event;
  async function send(response: object) {
    setBusy(true);
    setError('');
    try {
      await respond(questions ? 'user-input' : 'approval', {
        requestId,
        ...response,
      });
    } catch (cause) {
      setBusy(false);
      setError(
        cause instanceof Error ? cause.message : 'Could not send the response',
      );
    }
  }
  function submit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const values = new FormData(e.currentTarget);
    void send({
      answers: Object.fromEntries(
        questions!.map(({ id }, i) => [id, values.get(String(i))]),
      ),
    });
  }
  const { options, availableDecisions, ...details } = params ?? {};
  return (
    <div className="tool-card space-y-2 break-words">
      {questions ? (
        <form className="space-y-2" onSubmit={submit}>
          {questions.map((q, i) => (
            <fieldset key={q.id} disabled={busy}>
              <legend className="font-medium">{q.header}</legend>
              <p>{q.question}</p>
              {q.options?.length && !q.isOther ? (
                q.options.map((option) => (
                  <label key={option.label} className="block">
                    <input
                      required
                      type="radio"
                      name={String(i)}
                      value={option.label}
                    />{' '}
                    {option.label} — {option.description}
                  </label>
                ))
              ) : (
                <>
                  <Input
                    required
                    autoComplete="off"
                    name={String(i)}
                    aria-label={q.question}
                    list={requestId + i.toString()}
                  />
                  <datalist id={requestId + i.toString()}>
                    {q.options?.map((o) => (
                      <option key={o.label} value={o.label}>
                        {o.description}
                      </option>
                    ))}
                  </datalist>
                </>
              )}
            </fieldset>
          ))}
          <Button disabled={busy} type="submit">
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
                : 'Review requested action'}
          </strong>
          {Object.entries(details).map(
            ([name, value]) =>
              value != null && (
                <div key={name}>
                  <b>{name}</b>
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
                disabled={busy}
                onClick={() => void send({ decision: { optionId } })}
              >
                {kind === 'allow_once' ? 'Allow once' : 'Reject once'} · {name}
              </Button>
            ))}
            {(availableDecisions ?? ['cancel']).map((decision) => (
              <Button
                key={decision}
                type="button"
                disabled={busy}
                onClick={() => void send({ decision })}
              >
                {decision === 'accept' &&
                event.nativeMethod === 'item/permissions/requestApproval'
                  ? 'Allow for this turn'
                  : Labels[decision]}
              </Button>
            ))}
          </div>
        </>
      )}
      {error && <div role="alert">{error}</div>}
    </div>
  );
}
