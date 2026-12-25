export function ChangeDiff({ value }: { value: unknown }) {
  if (!Array.isArray(value)) {
    return (
      <pre className="whitespace-pre-wrap break-all">
        {JSON.stringify(value, null, 2)}
      </pre>
    );
  }
  return (
    <div className="space-y-3">
      {value.map((item: unknown, index) => {
        if (!item || typeof item !== 'object' || Array.isArray(item)) {
          return (
            <pre key={index} className="whitespace-pre-wrap break-all">
              {JSON.stringify(item)}
            </pre>
          );
        }
        const change = item as Record<string, unknown>;
        const changeKind =
          change.kind && typeof change.kind === 'object'
            ? (change.kind as Record<string, unknown>)
            : undefined;
        const inferredKind =
          change.oldText === null && typeof change.newText === 'string'
            ? 'Write or replace file'
            : change.newText === null && typeof change.oldText === 'string'
              ? 'delete'
              : undefined;
        const kind =
          typeof change.kind === 'string'
            ? change.kind
            : typeof changeKind?.type === 'string'
              ? changeKind.type
              : inferredKind;
        return (
          <section
            key={index}
            aria-label={`File change ${index + 1}`}
            className="min-w-0 space-y-1"
          >
            <h4 className="break-all font-medium">
              {typeof change.path === 'string' ? change.path : 'File change'}
            </h4>
            {kind && (
              <p className="break-words text-text-secondary">
                {kind === 'add'
                  ? 'Create file'
                  : kind === 'delete'
                    ? 'Delete file'
                    : kind === 'update'
                      ? 'Update file'
                      : kind}
              </p>
            )}
            {typeof changeKind?.move_path === 'string' && (
              <p className="break-all">Move to {changeKind.move_path}</p>
            )}
            {typeof change.diff === 'string' ? (
              <pre className="max-h-96 overflow-auto rounded-xl border border-border-button p-2">
                <code>
                  {change.diff.split('\n').map((line: string, i: number) => (
                    <span
                      key={i}
                      className={`block min-h-[1em] whitespace-pre-wrap break-all ${
                        line.startsWith('+')
                          ? 'text-state-success'
                          : line.startsWith('-')
                            ? 'text-state-error'
                            : ''
                      }`}
                    >
                      {line}
                    </span>
                  ))}
                </code>
              </pre>
            ) : (
              <>
                {typeof change.oldText === 'string' && (
                  <div>
                    <p className="font-medium">Before</p>
                    <pre className="max-h-64 overflow-auto whitespace-pre-wrap break-all text-state-error">
                      {change.oldText || '(empty)'}
                    </pre>
                  </div>
                )}
                {typeof change.newText === 'string' && (
                  <div>
                    <p className="font-medium">After</p>
                    <pre className="max-h-64 overflow-auto whitespace-pre-wrap break-all text-state-success">
                      {change.newText || '(empty)'}
                    </pre>
                  </div>
                )}
                {typeof change.oldText !== 'string' &&
                  typeof change.newText !== 'string' && (
                    <pre className="whitespace-pre-wrap break-all">
                      {JSON.stringify(change, null, 2)}
                    </pre>
                  )}
              </>
            )}
          </section>
        );
      })}
    </div>
  );
}
