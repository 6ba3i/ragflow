import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ChangeEvent,
  type MouseEvent,
} from 'react';
import dayjs from 'dayjs';
import {
  ArrowLeft,
  FileText,
  History,
  LockKeyhole,
  Plus,
  RefreshCw,
  Save,
  Search,
} from 'lucide-react';
import { ConfirmDeleteDialog } from '@/components/confirm-delete-dialog';
import { Button } from '@/components/ui/button';
import { Checkbox } from '@/components/ui/checkbox';
import { Input } from '@/components/ui/input';
import { Textarea } from '@/components/ui/textarea';
import './memory.css';

type Page = {
  path: string;
  revision: string;
  exists: boolean;
  bytes?: number;
  protected?: boolean;
};
type SearchResult = {
  path: string;
  citation: string;
  snippet: string;
  line: number;
};
type Document = Page & { content: string; warning?: string };
type Version = Page & { savedAt: string; source: string };
type Draft = { saved: Document; content: string };
type Props = {
  request: <T>(path: string, init?: RequestInit) => Promise<T>;
  connected: boolean;
  onBack: () => void;
  refresh: number;
  selected: string[];
  onSelect: (ids: string[]) => void;
  local: boolean;
};

export default function MemoryWorkspace({
  request,
  connected,
  onBack,
  selected,
  refresh,
  onSelect,
  local,
}: Props) {
  const [pages, setPages] = useState<Page[]>([]);
  const [drafts, setDrafts] = useState<Record<string, Draft>>({});
  const [active, setActive] = useState('MEMORY.md');
  const [query, setQuery] = useState('');
  const [newName, setNewName] = useState('');
  const [editing, setEditing] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [remote, setRemote] = useState<Document>();
  const [versions, setVersions] = useState<Version[]>([]);
  const [showHistory, setShowHistory] = useState(false);
  const [restoreRevision, setRestoreRevision] = useState('');
  const [discardOpen, setDiscardOpen] = useState(false);
  const [searchResults, setSearchResults] = useState<SearchResult[]>();
  const running = useRef(false);
  const refreshed = useRef<number>();
  const attemptedPage = useRef('');
  const draftsRef = useRef(drafts);
  draftsRef.current = drafts;
  const current = drafts[active];
  const dirty =
    !!current &&
    (current.content !== current.saved.content || !current.saved.exists);
  const hasDrafts = Object.values(drafts).some(
    (draft) => draft.content !== draft.saved.content,
  );
  const pageQuery = `?page=${encodeURIComponent(active)}`;

  const run = useCallback(async (operation: () => Promise<void>) => {
    if (running.current) return;
    running.current = true;
    setBusy(true);
    setError('');
    setNotice('');
    try {
      await operation();
    } catch (cause) {
      setError(
        cause instanceof Error ? cause.message : 'Memory request failed',
      );
    } finally {
      running.current = false;
      setBusy(false);
    }
  }, []);

  const refreshPages = useCallback(async () => {
    const result = await request<{ pages: Page[] }>('/v1/memory/pages');
    setPages(result.pages);
    const revisions = new Map(
      result.pages.map((page) => [page.path, page.revision]),
    );
    for (const [name, draft] of Object.entries(draftsRef.current)) {
      if (
        draft.content !== draft.saved.content ||
        !draft.saved.exists ||
        revisions.get(name) === draft.saved.revision
      )
        continue;
      const document = await request<Document>(
        `/v1/memory?page=${encodeURIComponent(name)}`,
      );
      setDrafts((previous) => {
        const latest = previous[name];
        if (
          !latest ||
          latest.content !== latest.saved.content ||
          latest.saved.revision !== draft.saved.revision
        )
          return previous;
        return {
          ...previous,
          [name]: { saved: document, content: document.content },
        };
      });
    }
  }, [request]);

  useEffect(() => {
    if (!connected) {
      attemptedPage.current = '';
      refreshed.current = undefined;
      return;
    }
    if (busy || running.current || refreshed.current === refresh) return;
    refreshed.current = refresh;
    void run(refreshPages);
  }, [connected, busy, run, refreshPages, refresh]);

  useEffect(() => {
    if (
      !connected ||
      drafts[active] ||
      busy ||
      running.current ||
      attemptedPage.current === active
    )
      return;
    attemptedPage.current = active;
    void run(async () => {
      const document = await request<Document>(
        `/v1/memory?page=${encodeURIComponent(active)}`,
      );
      setDrafts((previous) => ({
        ...previous,
        [document.path]: { saved: document, content: document.content },
      }));
    });
  }, [active, connected, drafts, busy, request, run]);

  useEffect(() => {
    if (!hasDrafts) return;
    function warnBeforeLeaving(event: BeforeUnloadEvent) {
      event.preventDefault();
      event.returnValue = '';
    }
    window.addEventListener('beforeunload', warnBeforeLeaving);
    return () => window.removeEventListener('beforeunload', warnBeforeLeaving);
  }, [hasDrafts]);

  function handlePage(event: MouseEvent<HTMLButtonElement>) {
    const name = event.currentTarget.dataset.page;
    if (!name) return;
    setActive(name);
    setRemote(undefined);
    setVersions([]);
    setShowHistory(false);
    setEditing(false);
    setError('');
    setNotice('');
  }
  function handleQuery(event: ChangeEvent<HTMLInputElement>) {
    setQuery(event.target.value);
    setSearchResults(undefined);
  }
  function handleNewName(event: ChangeEvent<HTMLInputElement>) {
    setNewName(event.target.value);
  }
  function handleContent(event: ChangeEvent<HTMLTextAreaElement>) {
    const content = event.target.value;
    setDrafts((previous) => ({
      ...previous,
      [active]: { ...previous[active], content },
    }));
  }
  function handleEditing() {
    setEditing((previous) => !previous);
  }
  function handleSelection(checked: boolean | 'indeterminate') {
    onSelect(
      checked === true
        ? [...selected.filter((name) => name !== active), active]
        : selected.filter((name) => name !== active),
    );
  }
  function handleSearch() {
    void run(async () => {
      const result = await request<{ results: SearchResult[] }>(
        `/v1/memory/search?q=${encodeURIComponent(query)}`,
      );
      setSearchResults(result.results);
    });
  }
  function handleCreate() {
    const name = newName.trim();
    if (!/^[a-zA-Z0-9][a-zA-Z0-9._-]{0,120}\.md$/.test(name)) {
      setError(
        'Use a Markdown filename such as project-notes.md. Names may contain letters, numbers, dots, underscores and dashes.',
      );
      return;
    }
    setActive(name);
    setNewName('');
    setRemote(undefined);
    setShowHistory(false);
    setEditing(true);
  }
  function handleSave() {
    if (!current || remote) return;
    void run(async () => {
      const saved = await request<Document>('/v1/memory', {
        method: 'PUT',
        body: JSON.stringify({
          path: active,
          content: current.content,
          revision: current.saved.revision,
        }),
      });
      setDrafts((previous) => ({
        ...previous,
        [active]: { saved, content: saved.content },
      }));
      setNotice(saved.warning ?? 'Saved.');
      await refreshPages();
      if (showHistory) {
        const result = await request<{ versions: Version[] }>(
          `/v1/memory/history${pageQuery}`,
        );
        setVersions(result.versions);
      }
    });
  }
  function handleReload() {
    void run(async () => {
      const document = await request<Document>(`/v1/memory${pageQuery}`);
      if (dirty) {
        setRemote(document);
      } else {
        setDrafts((previous) => ({
          ...previous,
          [active]: { saved: document, content: document.content },
        }));
      }
      await refreshPages();
    });
  }
  function handleKeepDraft() {
    if (!remote) return;
    setDrafts((previous) => ({
      ...previous,
      [active]: { ...previous[active], saved: remote },
    }));
    setRemote(undefined);
    setNotice(
      'Draft retained against the latest file revision. Review it before saving.',
    );
  }
  function handleDiscardOpen() {
    setDiscardOpen(true);
  }
  function handleDiscard() {
    const saved = remote ?? current?.saved;
    if (saved)
      setDrafts((previous) => ({
        ...previous,
        [active]: { saved, content: saved.content },
      }));
    setRemote(undefined);
    setDiscardOpen(false);
  }
  function handleHistory() {
    if (showHistory) {
      setShowHistory(false);
      return;
    }
    void run(async () => {
      const result = await request<{ versions: Version[] }>(
        `/v1/memory/history${pageQuery}`,
      );
      setVersions(result.versions);
      setShowHistory(true);
    });
  }
  function handleRestoreChoice(event: MouseEvent<HTMLButtonElement>) {
    setRestoreRevision(event.currentTarget.dataset.revision ?? '');
  }
  function handleRestoreOpen(open: boolean) {
    if (!open) setRestoreRevision('');
  }
  function handleRestore() {
    if (!current || dirty || !restoreRevision) return;
    void run(async () => {
      const saved = await request<Document>('/v1/memory/restore', {
        method: 'POST',
        body: JSON.stringify({
          path: active,
          revision: current.saved.revision,
          targetRevision: restoreRevision,
        }),
      });
      setDrafts((previous) => ({
        ...previous,
        [active]: { saved, content: saved.content },
      }));
      setRestoreRevision('');
      setNotice(
        saved.warning ?? 'Restored. The previous file remains in history.',
      );
      await refreshPages();
      const result = await request<{ versions: Version[] }>(
        `/v1/memory/history${pageQuery}`,
      );
      setVersions(result.versions);
    });
  }

  const filteredNames = useMemo(() => {
    const allNames = [
      ...new Set([
        ...pages.map((page) => page.path),
        ...Object.keys(drafts),
        active,
      ]),
    ];
    const filter = query.toLowerCase();
    if (!filter) return allNames;
    return allNames.filter(
      (name) =>
        name.toLowerCase().includes(filter) ||
        drafts[name]?.content.toLowerCase().includes(filter),
    );
  }, [pages, drafts, active, query]);

  return (
    <section className="screen active memory-workspace">
      <header className="memory-head">
        <div className="memory-titlebar">
          <Button variant="ghost" onClick={onBack}>
            <ArrowLeft /> Chat
          </Button>
          <div className="memory-title-wrap">
            <h2 className="memory-title">Memory Wiki</h2>
          </div>
          <div className="memory-actions">
            <Button
              variant="outline"
              disabled={!connected || busy}
              onClick={handleReload}
            >
              <RefreshCw /> Reload
            </Button>
            <Button
              disabled={!connected || busy || !current || !dirty || !!remote}
              onClick={handleSave}
            >
              <Save /> {busy ? 'Working...' : 'Save'}
            </Button>
          </div>
        </div>
      </header>
      <div className="memory-panel">
        <div className="wiki-workspace">
          <aside className="page-tree" aria-label="Memory pages">
            <div className="memory-search">
              <Input
                aria-label="Search memory filenames and loaded text"
                prefix={<Search size={14} />}
                value={query}
                onChange={handleQuery}
                placeholder="Search pages"
              />
              <Button
                variant="outline"
                onClick={handleSearch}
                disabled={!connected || busy || !query.trim()}
              >
                <Search /> Search all pages
              </Button>
            </div>
            <div className="tree-scroll">
              {filteredNames.map((name) => (
                <Button
                  key={name}
                  variant="ghost"
                  className={`tree-item ${active === name ? 'active' : ''}`}
                  data-page={name}
                  onClick={handlePage}
                  disabled={busy}
                  aria-current={active === name ? 'page' : undefined}
                  title={name}
                >
                  <FileText />
                  <span className="tree-label">{name}</span>
                  {drafts[name] &&
                    drafts[name].content !== drafts[name].saved.content && (
                      <span aria-label="Unsaved draft">*</span>
                    )}
                </Button>
              ))}
              {!filteredNames.length && (
                <p className="tree-empty">No matching pages</p>
              )}
            </div>
            <div className="memory-create">
              <Input
                aria-label="New memory filename"
                placeholder="project-notes.md"
                value={newName}
                onChange={handleNewName}
                disabled={busy || !connected}
              />
              <Button
                variant="outline"
                disabled={busy || !connected || !newName.trim()}
                onClick={handleCreate}
              >
                <Plus /> New page
              </Button>
            </div>
          </aside>
          <section className="editor-pane" aria-label="Memory editor">
            <div className="editor-top">
              <strong className="memory-path" title={active}>
                {active}
              </strong>
              <span role="status">
                {dirty
                  ? 'Unsaved draft'
                  : current
                    ? 'Saved'
                    : busy
                      ? 'Loading...'
                      : 'Not loaded'}
              </span>
            </div>
            {current?.saved.protected && (
              <p className="memory-alert">
                Manual edits are protected from conversation compilation.
              </p>
            )}
            <div className="memory-editor-controls">
              <Button
                variant="outline"
                onClick={handleEditing}
                disabled={!current || busy}
                aria-pressed={editing}
              >
                <LockKeyhole /> {editing ? 'Lock editing' : 'Unlock editing'}
              </Button>
              <Button
                variant="ghost"
                onClick={handleHistory}
                disabled={!current || busy || !connected}
                aria-expanded={showHistory}
              >
                <History /> History
              </Button>
              {dirty && (
                <Button
                  variant="ghost"
                  onClick={handleDiscardOpen}
                  disabled={busy}
                >
                  Discard draft
                </Button>
              )}
              <label className="memory-share">
                <Checkbox
                  checked={selected.includes(active)}
                  onCheckedChange={handleSelection}
                  disabled={!current?.saved.exists || !local}
                />{' '}
                Share with next session
              </label>
            </div>
            {remote && (
              <div className="memory-alert" role="alert">
                <p>
                  The file was reloaded. Your draft is preserved. Choose which
                  version to keep before saving.
                </p>
                <div className="memory-editor-controls">
                  <Button variant="outline" onClick={handleKeepDraft}>
                    Keep draft
                  </Button>
                  <Button variant="outline" onClick={handleDiscardOpen}>
                    Use file
                  </Button>
                </div>
              </div>
            )}
            {error && (
              <div className="memory-alert" role="alert">
                {error} Your draft is preserved. Reload to review the current
                file if the revision changed.
              </div>
            )}
            {notice && (
              <p className="memory-alert" role="status">
                {notice}
              </p>
            )}
            {searchResults && (
              <section
                className="memory-search-results"
                aria-label="Memory search results"
              >
                <h3>{searchResults.length} search results</h3>
                {searchResults.map((result) => (
                  <Button
                    key={`${result.path}:${result.line}`}
                    className="memory-result"
                    variant="ghost"
                    data-page={result.path}
                    onClick={handlePage}
                    disabled={busy}
                  >
                    <strong>{result.citation}</strong>
                    <span>{result.snippet}</span>
                  </Button>
                ))}
              </section>
            )}
            <div className="editor-scroll">
              <div className="editor-inner">
                <Textarea
                  className="source-editor"
                  aria-label={`${active} Markdown source`}
                  value={current?.content ?? ''}
                  onChange={handleContent}
                  readOnly={!editing}
                  disabled={!connected || busy || !current}
                  placeholder="# Memory"
                />
              </div>
            </div>
            <footer className="editor-foot">
              <span>{current?.content.length ?? 0} characters</span>
              <span className="memory-path">
                {current?.saved.revision.slice(0, 12) || 'Not loaded'}
              </span>
            </footer>
            {showHistory && (
              <section
                className="memory-history"
                aria-label="Memory revision history"
              >
                <h3>Revision history</h3>
                {dirty && (
                  <p>Save or discard the draft before restoring a revision.</p>
                )}
                {!versions.length && <p>No saved history yet.</p>}
                {versions.map((version) => (
                  <div key={version.revision} className="memory-version">
                    <div className="memory-version-details">
                      <time dateTime={version.savedAt}>
                        {dayjs(version.savedAt).format('YYYY-MM-DD HH:mm:ss')}
                      </time>
                      <span>
                        {version.source} · {version.bytes ?? 0} bytes
                      </span>
                      <code>{version.revision.slice(0, 12)}</code>
                    </div>
                    <Button
                      variant="outline"
                      size="sm"
                      data-revision={version.revision}
                      onClick={handleRestoreChoice}
                      disabled={
                        busy ||
                        dirty ||
                        !connected ||
                        version.revision === current?.saved.revision
                      }
                    >
                      Restore
                    </Button>
                  </div>
                ))}
              </section>
            )}
          </section>
        </div>
      </div>
      <ConfirmDeleteDialog
        open={discardOpen}
        onOpenChange={setDiscardOpen}
        title="Discard unsaved draft?"
        content={{
          title:
            'Your unsaved edits for this page will be replaced with the file version.',
        }}
        okButtonText="Use file"
        onOk={handleDiscard}
      />
      <ConfirmDeleteDialog
        open={!!restoreRevision}
        onOpenChange={handleRestoreOpen}
        title="Restore this revision?"
        content={{
          title:
            'Replace the current page with this revision. The previous saved page remains in history.',
        }}
        okButtonText="Restore"
        onOk={handleRestore}
      />
    </section>
  );
}
