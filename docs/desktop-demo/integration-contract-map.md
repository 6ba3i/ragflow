# Desktop harness integration contract map

This map records the read-only contracts used by the demo before runtime integration.

## Source and prototype

- RAGFlow source revision: `1dd85a02ba1fdddc78ef875ba73a9204fa973818`
- Prototype: `/home/idriss/Downloads/memory-wiki-desktop.html`
- Prototype SHA-256: `d5c936bb585ee8e11f70fe9d9d6f89352a3126145442cb2eaa54541f1feab99b`
- Prototype behavior includes client-side navigation, mock chat data, mock datasets, a Markdown-style editor, conflict banners and simulated external editing. These behaviors are visual references until connected to real contracts.

## Existing Desktop routes and owners

- Home and chat use `web/src/routes.desktop.tsx` and the existing next-chat pages.
- Dataset and Knowledge navigation uses the existing dataset pages and dataset artifact routes.
- The existing list route is `Routes.Memories` and uses `@/pages/memories`.
- The existing Memory detail route is `Routes.Memory` and uses `@/pages/memory` with message and setting children.
- Demo Markdown Memory must use one dedicated entry point selected after implementation confirms the route ownership. It must not reinterpret or duplicate existing RAGFlow Memory data.

## API and UI boundary

- Vite proxies `/api` and `/v1` to `http://127.0.0.1:9380/` and admin traffic to `http://127.0.0.1:9381/`, with environment overrides used by the isolated verification harness.
- The embedded UI can be skipped when the Go process receives no `--ui` flag. This enables a browser-first Vite workflow during development.
- The Desktop API binds to `127.0.0.1:%d`. The isolated API and proxy verification recorded direct and proxied status responses plus a 401 for invalid authentication.
- Desktop authentication can create a local workspace identity when no Authorization header is supplied. The demo must not rely on that behavior as bridge authentication.
- The bridge is a separate local process with its own authenticated capability boundary.

## Knowledge and Memory contracts

- Knowledge first uses authenticated RAGFlow dataset and retrieval APIs.
- Existing dataset artifact routes expose compiled Knowledge artifacts.
- Existing `/memories` routes manage RAGFlow Memory data and facts.
- Existing MCP tools cover retrieval and dataset/chat listing. Provider MCP attachment is deferred.
- Demo Markdown Memory is a separate one-file contract under a fresh demo-owned root.

## Provider discovery

| Family | Selected first-demo entry point | Observed local discovery | Status |
|---|---|---|---|
| Codex | Codex app-server | Existing investigation recorded Codex 0.180.0 initialize and EOF only | Live turns unverified |
| CodeBuddy/WorkBuddy | Explicit `codebuddy --acp` | `/home/idriss/.nvm/versions/node/v24.13.0/bin/codebuddy`, version 2.191.6. WorkBuddy also installs a bundled CLI version 2.176.0 | Live turns unverified |
| DSH | `dsh --profile acp` | `/home/idriss/.nvm/versions/node/v24.13.0/bin/dsh`, version 0.3.0-rc.5 | ACP initialize and isolated session creation verified. Installed Node 24.13.0 is below the package engine declaration `^24.22.3 || >=26.13.1`, so upgrade behavior remains a compatibility risk |

The demo will launch only an explicitly selected executable with fixed adapter arguments, an explicit working directory, an allowlisted environment and isolated profiles. It will not inspect personal provider profiles or modify native configuration.

## Phase gate

This document records source and runtime findings. The API, bridge, CodeBuddy ACP and DSH ACP probes used isolated temporary roots. Codex and CodeBuddy authenticated turns, DSH authenticated turns, resume, approval and cancellation remain separate verification gates.
