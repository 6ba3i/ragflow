# RAGFlow Desktop harness bridge

The Linux app and browser preview share the Go bridge in `internal/desktop/bridge`. Each chat starts a user-installed executable with its own native sign-in. The bridge uses Codex App Server for Codex, ACP for CodeBuddy and DeepSeek Harness, and bidirectional stream-json for Claude Code. An available executable does not guarantee a working sign-in or model.

## Linux desktop app

Open **RAGFlow Harness** from Applications. The Tauri window starts the Go engine, which serves both the UI and the bridge. Closing the window stops the engine. The Linux app uses the system WebKitGTK 4.1 runtime and `flock`. Individual providers can require Node.js. In particular, `@deepseek-ai/dsh` 0.3.0-rc.5 declares `^24.22.3 || >=26.13.1`. Node 24.13.0 is outside that range. Make the installed `codex`, `codebuddy`, `dsh` and `claude` executables available on the desktop session's PATH or set the absolute paths described below. The desktop session's Node and PATH can differ from an interactive terminal.

The default workspace is `~/.local/share/ai.infini.ragflow.harness/data`, with chat history and Memory under `bridge/`. The preview keeps its own history. Startup diagnostics are in `~/.local/share/ai.infini.ragflow.harness/logs/engine.log`. The app uses loopback ports 19391, 19393, 19394 and 43190, plus a temporary UI port.

To build the Debian package, prepare the Go desktop native libraries, model assets, web dependencies and Linux Tauri build prerequisites. From the checkout root run

```sh
(cd desktop && npm ci)
bash desktop/build.sh --release-size --bundles deb
```

The Linux harness package is version 0.4.1 and lands in `desktop/src-tauri/target/release/bundle/deb/`. The build compiles a separate frontend in `.cache/ragflow-harness-web` and links the source revision into the Go engine. Tauri supplies its package version at launch. Use `--no-engine` only with a previously built native engine that embeds the intended UI revision and bridge port. Source edits do not update an installed package. On the local Harnesses screen, compare the UI build, bridge build and workspace ID before diagnosing missing chats. The ID identifies a data directory without printing its full path. Check its version and checksum before replacing an existing installation.

Native Linux builds open the integrated harness. Other native platforms keep the ordinary Knowledge home because their shell does not yet start the harness bridge. Browser previews retain the harness home.

## Paired development

From the checkout root, use the tracked Linux launcher with Go, the existing web dependencies and Node version supported by Vite.

```sh
RAGFLOW_DEV_POLL=1 bash desktop/dev.sh
```

The launcher binds Vite and the Go bridge to `0.0.0.0` on ports 15176 and 43176. Use this on a trusted network only. Set `RAGFLOW_DEV_HOST=127.0.0.1` for local-only development. Open `http://127.0.0.1:15176/harness-demo` locally or `http://<desktop-ip>:15176/harness-demo` from another device. Both ports must be reachable. Approve the remote browser through Zenity on the desktop. Approval grants full Desktop access for up to eight hours, including saved chats, Memory, files, knowledge bases, models, MCP servers, settings and agent actions. Only approve trusted devices on a private network. HTTP does not encrypt traffic. Revoke paired devices under Harnesses. Approval-only companions keep their separate permissions. Vite checks each remote API request against the pairing while the engine stays on loopback. Ctrl-C stops the UI, bridge and any engine started by this launcher. It never stops a reused API or manages systemd services. Occupied development ports fail without stopping their listeners. Use `RAGFLOW_DEV_UI_PORT` and `RAGFLOW_DEV_BRIDGE_PORT` to choose a different pair. The bridge data defaults to `~/.local/share/ragflow-harness-dev-15176`, honoring `XDG_DATA_HOME` or an explicit `RAGFLOW_BRIDGE_HOME`. Each UI port gets its own Vite cache under `.cache/`.

The launcher checks `/api/v1/capabilities` on loopback port 19380, configurable through `RAGFLOW_DESKTOP_API_PORT`. It reuses an available desktop API; an incompatible server is rejected. Otherwise it starts the existing `bin/ragflow-desktop` with the staged assets in `desktop/src-tauri/` and `bin/resource`. The development engine uses `$RAGFLOW_BRIDGE_HOME/engine`, holds an exclusive workspace lock, and waits for API readiness before starting the bridge and UI. Its logs are in `engine/engine.log`. Its API, ingestion and sync endpoints stay on loopback; ingestion and sync use ports 19383 and 19384, configurable through `RAGFLOW_DEV_INGESTOR_PORT` and `RAGFLOW_DEV_SYNCER_PORT`. All ports must be distinct and available. Existing installed-app and preview stores are not copied or opened automatically.

The launcher compiles only the small bridge. It does not rebuild the native engine or install dependencies. If the native binary or assets are missing, prepare the desktop prerequisites, run `bash build.sh --desktop` and `bash desktop/stage-resources.sh`, then relaunch. The engine remains at its previously compiled revision even when the UI and bridge advertise the current source revision; rebuild it explicitly after native API changes.

`RAGFLOW_DEV_POLL=1` enables one-second polling for hosts that exhaust inotify watchers. Omit it to use native watching with lower idle CPU use. The launcher pairs the browser origin, bridge URL, data directory and cache, and passes a shared source revision to the UI and bridge. Executables are discovered on the launcher's PATH, with explicit `_BIN` variables taking precedence. It does not sign in, install providers or send prompts.

## Local preview

Use the project's Node version and existing web dependencies. Configure absolute executable paths in the launching environment using `RAGFLOW_BRIDGE_CODEX_BIN`, `RAGFLOW_BRIDGE_CODEBUDDY_BIN` and `RAGFLOW_BRIDGE_DSH_BIN`. Their default arguments are `app-server`, `--acp` and `--profile acp` respectively. The corresponding `_ARGS` variables accept JSON arrays. Leave unwanted providers unset.

For Claude Code, point `RAGFLOW_BRIDGE_CLAUDE_BIN` at the local `claude` executable. Sign in through Claude Code before starting a conversation. The earlier JavaScript adapter was checked with Claude Code 2.1.358. The bridge supplies the stream-json, session and permission flags. Optional `RAGFLOW_BRIDGE_CLAUDE_ARGS` is a JSON array of additional host flags prepended to those arguments. Keep credentials out of command arguments.

From the checkout root, start the bridge in one terminal.

```sh
RAGFLOW_HARNESS_REVISION="$(git describe --always --dirty --abbrev=12)" go run ./cmd/desktop-bridge
```

Build the desktop frontend and serve it in another terminal.

```sh
(cd web && VITE_BRIDGE_URL='' npm run build:desktop)
node desktop/bridge/preview.mjs
```

Open [the local workspace](http://127.0.0.1:15173/harness-demo). The UI and bridge must be upgraded together. The UI uses the browser hostname and port 43174 unless built with `VITE_BRIDGE_PORT` or an explicit `VITE_BRIDGE_URL`. When an existing bridge must stay running, start the updated bridge on a free port with `RAGFLOW_BRIDGE_PORT` and build with the matching `VITE_BRIDGE_PORT`. This keeps the browser hostname for LAN clients. A Vite preview restart serves the same compiled files until you rebuild `web/dist-desktop`. The preview accepts `RAGFLOW_PREVIEW_DIST`, `RAGFLOW_PREVIEW_HOST` and `RAGFLOW_PREVIEW_PORT`. The bridge accepts `RAGFLOW_BRIDGE_HOST` and `RAGFLOW_BRIDGE_PORT`. Both bind to loopback by default.

Run the existing Go desktop API separately for Knowledge and Models. Use `node desktop/bridge/preview.mjs` to serve the bundle. Plain `vite preview` can return the application HTML for API calls, which leaves the model list empty. Check that `/api/v1/system/version` returns JSON on the preview port. The preview proxies authorized product requests under `/api` and `/v1` to loopback port 19380. Use the same `RAGFLOW_DESKTOP_API_PORT` for preview and bridge if the API runs elsewhere on loopback. The server edition has a different authentication model.

## Chats and storage

- Each new chat gets its own working directory. Saved chats reuse that path when continued. The native process runs as the desktop user with its usual home and provider-specific environment. A separate working directory does not isolate filesystem access. Stop a turn with **Cancel** or terminate the process with **End chat**. Switching providers ends the previous chat.
- The browser retries interrupted streams using an event cursor. The bridge keeps up to 10,000 events or 8 MiB per chat and stops disconnected processes after 60 seconds. A local tab can reattach on refresh while disconnected for less than 60 seconds and all events are still available. Only a rotating attachment key and session ID are stored in tab storage. A refresh can lose unsent drafts. Closing the native app also closes its bridge. The bridge allows 32 sessions including recently finished sessions retained for replay.
- Native requests expire after ten minutes. Only supported one-time actions, turn-scoped permissions and non-secret questions are available. Review what the harness asks to do before accepting. Claude Code uses its default permission mode. When it requests a decision, the app offers one-time approval or rejection and supports single or multiple answers to Claude questions. Tool arguments can appear in the session event stream. Keep secrets out of commands and answers.
- The data directory defaults to `$XDG_DATA_HOME/ragflow-desktop-harness`, falling back to `~/.local/share/ragflow-desktop-harness`. Set `RAGFLOW_BRIDGE_HOME` to override it. The previous temporary directory is left untouched. To reuse it explicitly, select the former `$TMPDIR/ragflow-desktop-harness` directory as the bridge home after checking ownership and permissions. Use one bridge per data directory. Stop any older process using the directory before switching builds. Use a separate empty directory to try a new build without touching saved chats.
- The desktop UI enables local chat saving by default. Clear **Save new chats on this desktop** in **+ New** before choosing an agent to keep new chats out of history for this page visit. Saved chats contain user and assistant text, provenance and a native session ID when available. The limit is 512 messages or 1 MiB of text. Text may contain private data. The bridge saves user text before dispatch and marks pending work interrupted until the turn settles. It checkpoints decision summaries, reported outcomes and partial text during long replies. A failed initial write blocks dispatch. The separate Changes report can contain affected paths and file text. The bridge does not save raw commands or grant future permissions from a stored decision. On a final save error, copy unsaved text before leaving. If a send is unconfirmed, check the conversation before restoring and sending the draft again. Chats created without saving cannot be recovered from the bridge. The harness may maintain its own history.
- **Copy transcript to Memory** copies completed messages from the committed snapshot into Markdown with source references. Failed, cancelled and interrupted turns remain marked in history and are excluded from text fallback and copies. Memory accepts up to 512 pages and 1 MiB per page including provenance. Existing pages remain readable and editable at capacity. Manual edits protect the page from automatic replacement. Memory uses Markdown files, revision checks and snapshot history. Search returns matching lines with citations. External editors do not share the bridge write lock. Reload to reconcile changes before saving.
- The bridge keeps saved chats, revisions and nonempty run directories until the owner removes them. Keep this directory private. The bridge removes each process’s separate temporary directory on exit.

## Continuing a saved chat

Select a saved conversation in **Chats** to open it directly in the composer with its original agent. This ends the current idle session and starts the selected harness without sending a message. If the agent is unavailable or the chat is already open elsewhere, you can still read the transcript and copy it to Memory. Finish or cancel a running turn first. Follow-ups append to the same saved conversation. Only one window can write to a chat at a time.

- **Resumed** means the harness reopened its native session. Codex uses persistent threads for saved chats and calls `thread/resume`. Claude Code assigns each saved chat a separate UUID and reopens it with `--resume`. A missing Claude transcript offers text continuation. Other startup errors stop the session. ACP uses `session/resume` or `session/load` when advertised. The bridge displays the saved messages once and sends no transcript on native resume.
- Chats without a native ID, including scoped chats, can continue in a fresh session. Automatic fallback also applies to known missing history and unsupported resume methods. Other resume errors preserve the original session ID and stop startup. The composer explains what **Send with history** or Enter will include with the first follow-up. Long conversations include only recent text, as indicated in the composer. The agent receives that text when you send. Files, prior tool state and permissions cannot be reconstructed from text.
- If native resume fails, reopen the saved conversation to retry. Opening or closing a chat alone leaves the saved transcript unchanged. A failed first turn using saved text preserves the original native identity and marks the attempt incomplete. When DeepSeek reports an ambiguous resume refusal, **Continue with saved text in a new chat** forks the transcript and leaves the original intact.
- Memory and Knowledge access from a previous chat expires when that session ends. Selections for a new chat remain pending when continuing a saved chat.

## Agent and model selection

Choose **+ New** to pick Codex, CodeBuddy, DeepSeek Harness or Claude Code. Selecting an agent ends the current session. Opening the picker alone keeps the current chat running.

The model control below the message box lists models reported by the active harness. Codex uses `model/list` and passes a selection on the next `turn/start`. The choice stays pending until that request succeeds. Retry discovery if the model list fails to load. Claude Code reports models at initialization. The bridge confirms changes with `set_model` and restores the selected model when you reopen a saved chat. If the model disappears from the list, the app warns you and uses the provider default. ACP uses the model configuration option or the session model list when provided. A harness that supplies no choices keeps its default. The bridge does not edit provider configuration files.

## Session context

The local desktop owner can select saved Memory pages and enter Knowledge dataset IDs in **MCP**. Inspect the next chat's selection under **Harnesses**. The selection clears on session creation. The new chat can read the current contents of selected pages and search selected datasets until it ends. Retrieved data may be sent to the harness model. Knowledge retrieval can invoke configured embedding services.

The bridge supplies a session-specific stdio MCP server to the native session. Its loopback endpoint uses a separate session credential. Claude Code receives this server through its control stream. The bridge checks the connection before marking the chat ready. It disables Claude session persistence for scoped and unsaved chats. No global harness settings are edited. MCP scope only limits the tools supplied by this bridge. A harness can have its own tools, permissions and MCP servers. Native discovery and execution depend on the installed provider.

## Delivery, approvals and change review

- Upgrade the UI and bridge together. Each input requires a client-generated 32-character lowercase hexadecimal submission ID. The bridge matches the message and history choice for the same ID. It retains receipts for up to 1,024 submissions per live session and into saved history for recorded messages. **Check delivery** reads the receipt. A provider can perform an action before its response reaches the bridge. Check the results before dismissing a warning or sending another message. Recovery never sends a prompt on its own.
- Permission cards show requests the harness issues under its own policy. Review the scope, command or proposed changes before deciding. The bridge correlates ACP tool updates with the final permission request. Missing or unsupported proposals can require review in the native harness. A decision and subsequent tool outcome are shown separately when the provider supplies both. At most 32 decision summaries are stored per saved turn.
- **Changes → Approved actions** shows what you approved, what the provider reported and any file comparisons available. An approval does not prove execution. A comparison shows observed differences and can include unrelated edits. When a provider does not confirm execution, the tool result stays unconfirmed.
- On Linux, the desktop approval card lists up to eight exact files in the chat folder or under your home directory. Approving on that card allows the bridge to inspect those files before sending the decision and after the tool result, or when the turn or session ends. The bridge recognizes structured edits and some literal shell writes such as `printf` redirection. Complex commands can have unknown targets. Delegated approvals do not trigger file reads. Unverified targets and proposals are labeled separately.
- Saved chats keep up to 128 recent approvals and 512 KiB of change history, including eligible text up to 32 KiB per file. The report stays local and is excluded from transcript continuation, Memory and the delegated inbox. Older chats can show recorded outcomes and file links from assistant messages. Links never trigger file reads. Earlier file contents cannot be reconstructed.
- **Chat-folder comparison** compares the Linux chat folder against its contents at session startup. This separate snapshot expires one minute after closing. Scans are limited to two seconds, 3,000 entries, 500 files and 1 MiB of text. Hidden files, certain sensitive names, links and generated directories are skipped. Review content privately. Filters cannot identify every secret.

## Optional phone approvals on Linux

The native bridge stays on loopback. To enable a separate approval-only HTTPS page, set all four launch environment variables before starting the app. Use a private network address in `RAGFLOW_APPROVAL_HOST`, the matching HTTPS origin including its port in `RAGFLOW_APPROVAL_ORIGIN`, and paths to a trusted TLS certificate chain and private key in `RAGFLOW_APPROVAL_CERT` and `RAGFLOW_APPROVAL_KEY`. The phone must trust the certificate. Use a desktop with Zenity available. The listener stays off by default.

1. Open the address shown under **Harnesses → Approval devices** on the phone and press **Connect**. Confirm the pairing on the desktop. Keep the page open.
2. In a live desktop chat, open **Harnesses**. Match the pairing ID and choose **Delegate this chat**. One selected device receives pending permission requests, including commands, arguments and file proposals, for this live session. It receives no transcript, questions, Memory, Knowledge or session control. Only share with a trusted device.
3. The first valid response wins. Requests expire after ten minutes. Revoke delegation for this chat or revoke the device. Closing a chat ends delegation. Pairing expires after eight hours. Phone notifications appear on the open page only.

## Trusted LAN demo on Linux

Use plain HTTP only on a trusted network. Start the bridge from the graphical session with `RAGFLOW_BRIDGE_HOST=0.0.0.0` and the preview with `RAGFLOW_PREVIEW_HOST=0.0.0.0`. Open `http://<desktop-ip>:15173/harness-demo`. Both ports must be reachable. With the default LAN settings, Host must match the receiving interface and Origin must use the same address on port 15173. Comma-separated `RAGFLOW_BRIDGE_ALLOWED_HOSTS` and `RAGFLOW_BRIDGE_ALLOWED_ORIGINS` override the respective checks.

Zenity asks the desktop user to approve full workspace access within 30 seconds. Use the same bridge port for the bridge, preview and frontend build. For a custom UI port, set `RAGFLOW_DEV_UI_PORT` on the bridge to the preview port. Pairing expires after eight hours. Revoking a browser under **Harnesses** ends its sessions and denies subsequent product requests. These controls do not sandbox the native process. Do not expose the preview or bridge to the internet.
