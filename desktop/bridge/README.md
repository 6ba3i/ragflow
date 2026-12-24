# RAGFlow Desktop harness bridge

This dependency-free Node process is the local process boundary for user-installed harnesses. It does not contain or distribute a harness runtime.

The bridge listens on loopback by default. Run `node desktop/bridge/server.mjs` from the checkout root for a local demo. The UI uses the browser hostname on port 43174 unless you set `VITE_BRIDGE_URL` when starting or building the UI.

## LAN demo on Linux

Use a trusted network. The demo uses plain HTTP. With the provider paths configured, start the bridge in the desktop user's graphical session.

```sh
unset RAGFLOW_BRIDGE_ALLOWED_HOSTS RAGFLOW_BRIDGE_ALLOWED_ORIGINS
RAGFLOW_BRIDGE_HOST=0.0.0.0 node desktop/bridge/server.mjs
```

In another terminal, from the checkout root, build and serve the desktop UI.

```sh
cd web
VITE_BRIDGE_URL='' npm run build:desktop
cd dist-desktop
../node_modules/.bin/vite preview --host 0.0.0.0 --port 15173 --strictPort --outDir .
```

Open `http://<desktop-ip>:15173/harness-demo` from the other device. The browser contacts `http://<desktop-ip>:43174` directly. Both ports must be reachable. For a remote connection, approve the device on the desktop within 30 seconds. This uses the installed `/usr/bin/zenity`. Choose **Harnesses → Reconnect** to retry. The check reads the configured provider list without sending prompts.

With `0.0.0.0`, the bridge checks that the request Host matches the receiving interface and the browser origin uses the same address on port 15173. Explicit comma-separated `RAGFLOW_BRIDGE_ALLOWED_HOSTS` and `RAGFLOW_BRIDGE_ALLOWED_ORIGINS` override their respective checks. Restart the bridge to apply changes or revoke current access.

Provider executable paths are supplied by the operator through `RAGFLOW_BRIDGE_CODEX_BIN`, `RAGFLOW_BRIDGE_CODEBUDDY_BIN` and `RAGFLOW_BRIDGE_DSH_BIN`. Arguments are fixed by the bridge and may be overridden only through the corresponding JSON array environment variables during controlled development.

The bridge creates a fresh session directory for temporary files, preserves the launching user's native home and selected provider configuration variables, separates protocol stdout from diagnostics stderr and bounds frames, queues, diagnostics and shutdown. It never copies or parses provider credentials. Codex app-server and ACP adapters are included for the first demo providers. The bridge emits normalized events and never returns raw provider payloads.
