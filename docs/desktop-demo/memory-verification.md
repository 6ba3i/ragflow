# Markdown Memory verification

The demo uses a small bridge-owned Markdown contract for the first external-harness iteration. `GET /v1/memory` returns the fixed `MEMORY.md` document and a SHA-256 revision. `PUT /v1/memory` requires the revision observed by the editor, writes through a temporary file and rename, and returns `409` when another writer changed the document. The file stays below the bridge's existing one-megabyte request limit and is never exposed outside the authenticated bridge boundary.

The browser page renders this contract as an editable Memory workspace. The file is separate from RAGFlow's current server-backed Memory API, so the demo does not imply that Markdown compilation, provenance extraction, automatic indexing or cross-harness synchronization already exists.

## Runtime evidence

- Empty read returned the SHA-256 revision for an empty document.
- A synthetic Markdown write returned a new revision and a subsequent read returned the exact content.
- A stale revision returned `409 memory revision conflict` without overwriting the current file.
- `npm run type-check` and the touched-file `oxlint` probe passed.

## Deliberate limits

- No LLM compilation or automatic indexing is performed.
- No provider transcript is written to the Markdown file.
- No file path supplied by the browser is accepted.
- Provenance and sharing metadata remain future contracts that need source and runtime research before implementation.
