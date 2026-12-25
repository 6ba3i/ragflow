# Codex app-server verification

> Historical verification of the JavaScript demo. For the current Go bridge, see the [desktop guide](../../desktop/bridge/README.md).

## Adapter

The first provider adapter is `desktop/bridge/codex.mjs`. It starts Codex with `codex app-server`, negotiates `initialize` and `initialized`, creates an ephemeral workspace-write thread under the bridge-owned session directory, forwards text turns, renders streamed assistant deltas, forwards native approval and user-input requests, and sends `turn/interrupt` for cancellation.

The UI is available at `/harness-demo` in Desktop routes. It keeps the bootstrap token and per-run capability in component memory and uses an authenticated fetch stream for events.

## Runtime evidence

- Local Codex executable: `/home/idriss/.nvm/versions/node/v24.13.0/bin/codex`
- Codex version: `codex-cli 0.180.0`
- A fresh isolated `CODEX_HOME` and bridge-owned working directory were used.
- The bridge reached `initialize`, `initialized`, `thread/start` and emitted a ready event with native session ID and capabilities.
- A real turn attempt was sent through the adapter. Codex returned HTTP 401 because the fresh isolated home had no user sign-in. The response was recorded as a redacted provider error and no credential was copied or inspected.
- The bridge then deleted the session and terminated the child process.
- No successful provider response, approval, cancellation or resume claim is made from this run.

To run a live turn later, sign into the explicitly selected isolated `CODEX_HOME` through Codex's native login flow. The demo does not copy the user's existing Codex profile or perform authentication on the user's behalf.
