# CodeBuddy ACP verification

> Historical verification of the JavaScript demo. For the current Go bridge, see the [desktop guide](../../desktop/bridge/README.md).

## Adapter

`desktop/bridge/acp.mjs` launches the user-installed CodeBuddy executable with `--acp`, negotiates ACP v1, creates a session in the bridge-owned working directory, forwards text prompts, maps streamed ACP session updates to bridge events, maps native permission requests to the bridge approval endpoint, and sends ACP cancellation requests. Provider errors are reduced to a bounded message before they reach the UI.

## Runtime evidence

- Local CodeBuddy executable: `/home/idriss/.nvm/versions/node/v24.13.0/bin/codebuddy`
- CodeBuddy version: `2.191.6`
- `codebuddy --acp --acp-transport stdio` returned an ACP v1 `initialize` response with streaming, permission and session-loading capabilities.
- A bridge-owned isolated home and working directory were used. The bridge reached ACP initialization, then CodeBuddy returned `Authentication required` while creating a session. The error was emitted as a bounded `provider_error` event and no profile or credential was copied or inspected.
- The probe deleted the session and terminated the child process after the authentication failure.
- A successful authenticated prompt, approval response, cancellation during a live turn and session resume remain unverified because this isolated profile is not signed in.

The demo does not replace CodeBuddy authentication. A later live run must use CodeBuddy's native sign-in flow in an explicitly selected profile owned by the user.
