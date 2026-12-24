# DSH ACP verification

## Adapter

DSH uses the same ACP adapter as CodeBuddy. The bridge launches the user-installed executable as `dsh --profile acp`, sets an isolated `DSH_HOME` under the bridge-owned session directory, negotiates ACP v1, creates a session, forwards prompts, maps session updates and permission requests, and sends ACP cancellation requests.

## Runtime evidence

- Local DSH executable: `/home/idriss/.nvm/versions/node/v24.13.0/bin/dsh`
- DSH version: `0.3.0-rc.5`
- `dsh --profile acp --help` identifies the profile as an Agent Client Protocol stdio server.
- With an isolated `HOME`, `TMPDIR` and `DSH_HOME`, the process returned ACP v1 initialization with `deepseek-harness-acp` agent information and no authentication methods. `session/new` returned a native session ID and model/reasoning configuration options.
- The bridge probe emitted `started` and `ready` events and deleted the session cleanly.
- The installed Node version is `24.13.0`, while the DSH package declares `^24.22.3 || >=26.13.1`. Runtime startup succeeded in this environment, but that engine mismatch remains a release compatibility risk.
- No provider prompt was sent, so model spend, streamed assistant output, native approval, cancellation during an active turn and resume remain unverified.

The bridge does not install or update Node, DSH, profiles or credentials.
