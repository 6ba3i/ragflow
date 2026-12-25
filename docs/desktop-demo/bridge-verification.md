# Local bridge verification

> Historical verification of the JavaScript demo. For the current Go bridge, see the [desktop guide](../../desktop/bridge/README.md).

The bridge is implemented in `desktop/bridge/server.mjs` using only Node standard-library modules. It does not package or execute a vendor harness by default.

## Synthetic boundary evidence

- `node --check desktop/bridge/server.mjs` passed.
- A synthetic Node child was configured through `RAGFLOW_BRIDGE_CODEBUDDY_BIN` and fixed JSON arguments. No CodeBuddy, Codex or DSH runtime was used.
- Missing capability returned HTTP 401.
- Unexpected Origin returned HTTP 403.
- Valid bootstrap returned one in-memory capability.
- Bootstrap replay returned HTTP 401.
- A configured synthetic session returned HTTP 201 and an opaque session identifier.
- The event stream returned a `started` event with provider and session generation only.
- Cancellation returned HTTP 204 and the session entered `failed` after the synthetic child was terminated.
- The bridge did not print the bootstrap token or capability.

The bridge currently provides the process, capability, stream and lifecycle boundary. Provider-specific initialization, event translation, approval registration and native session semantics belong to the adapter phases.
