import { useState, type ChangeEvent, type FormEvent } from 'react';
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
    changes?: unknown;
    locations?: unknown;
    content?: unknown;
    reviewIncomplete?: boolean;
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
  const { options, availableDecisions, reviewIncomplete, ...details } =
    params ?? {};
  return (
    <div className="tool-card space-y-2 break-words">
      {questions ? (
        <form className="space-y-2" onSubmit={submit}>
          {questions.map((q, i) => (
            <fieldset key={q.id} disabled={busy}>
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
          {reviewIncomplete && (
            <p role="alert">
              Complete proposed changes are unavailable. Decline and review this
              action in the native harness.
            </p>
          )}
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
                disabled={busy || (reviewIncomplete && kind === 'allow_once')}
                onClick={() => void send({ decision: { optionId } })}
              >
                {kind === 'allow_once' ? 'Allow once' : 'Reject once'} · {name}
              </Button>
            ))}
            {(availableDecisions ?? ['cancel']).map((decision) => (
              <Button
                key={decision}
                type="button"
                disabled={busy || (reviewIncomplete && decision === 'accept')}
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
