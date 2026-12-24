# RAGFlow Desktop harness bridge

This dependency-free Node process is the local process boundary for user-installed harnesses. It does not contain or distribute a harness runtime.

The UI connects automatically. The bridge checks the exact configured Host and Origin and issues an in-memory capability for subsequent requests. No manual token is required.

From the checkout root, in a shell with the provider paths configured, run:

```sh
RAGFLOW_BRIDGE_ALLOWED_ORIGINS=http://127.0.0.1:15173 node desktop/bridge/server.mjs
```

Open http://127.0.0.1:15173/harness-demo and select **Harnesses → Reconnect**. The check refreshes the provider list without launching an agent or testing provider sign-in. If you change the UI port or use localhost, set `RAGFLOW_BRIDGE_ALLOWED_ORIGINS` to the exact browser origin (scheme, hostname and port) and restart the bridge. The default is `http://127.0.0.1:15173`. The Vite flag `--strictPort` prevents a silent switch to a different port.

Provider executable paths are supplied by the operator through `RAGFLOW_BRIDGE_CODEX_BIN`, `RAGFLOW_BRIDGE_CODEBUDDY_BIN` and `RAGFLOW_BRIDGE_DSH_BIN`. Arguments are fixed by the bridge and may be overridden only through the corresponding JSON array environment variables during controlled development.

The bridge creates a fresh session directory for temporary files, preserves the launching user's native home and selected provider configuration variables, separates protocol stdout from diagnostics stderr and bounds frames, queues, diagnostics and shutdown. It never copies or parses provider credentials. Codex app-server and ACP adapters are included for the first demo providers. The bridge emits normalized events and never returns raw provider payloads.
