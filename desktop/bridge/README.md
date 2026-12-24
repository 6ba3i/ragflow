# RAGFlow Desktop harness bridge

This dependency-free Node process is the local process boundary for user-installed harnesses. It does not contain or distribute a harness runtime.

The bridge keeps a per-run capability in memory. The UI obtains it through a loopback-only bootstrap request. Requests require an exact configured `Host` and `Origin`, then use the capability in an Authorization header.

Provider executable paths are supplied by the operator through `RAGFLOW_BRIDGE_CODEX_BIN`, `RAGFLOW_BRIDGE_CODEBUDDY_BIN` and `RAGFLOW_BRIDGE_DSH_BIN`. Arguments are fixed by the bridge and may be overridden only through the corresponding JSON array environment variables during controlled development.

The bridge creates a fresh session directory for temporary files, preserves the launching user's native home and selected provider configuration variables, separates protocol stdout from diagnostics stderr and bounds frames, queues, diagnostics and shutdown. It never copies or parses provider credentials. Codex app-server and ACP adapters are included for the first demo providers. The bridge emits normalized events and never returns raw provider payloads.
