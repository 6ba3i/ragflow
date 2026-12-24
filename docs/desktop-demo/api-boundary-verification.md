# Desktop API boundary verification

## Change

The Desktop API listener now binds to `127.0.0.1:<port>` in `internal/server/api/server_desktop.go`. Vite accepts optional `VITE_API_PROXY_TARGET` and `VITE_ADMIN_PROXY_TARGET` values while retaining the existing `127.0.0.1:9380` and `127.0.0.1:9381` defaults.

## Evidence

- Desktop build passed with `RAGFLOW_NATIVE_LIBS_DIR=/home/idriss/ragflow-native-libs bash build.sh --desktop`.
- `bin/ragflow-desktop --help` exited successfully.
- A fresh temporary Desktop data directory migrated successfully.
- The API started on port `19381` and reported `LISTEN 127.0.0.1:19381`.
- Direct `GET /api/v1/system/status` returned HTTP 200 for the local Desktop identity behavior.
- Direct invalid Authorization returned HTTP 401 `Invalid access token`.
- Vite started on `127.0.0.1:15173` with proxy targets set to the isolated API port.
- Vite root returned HTTP 200 and proxied `GET /api/v1/system/status` returned HTTP 200 with `X-Api-Source: go`.
- Invalid Authorization through the Vite proxy returned HTTP 401.
- The host exposed only loopback addresses for this check. A non-loopback interface check was unavailable and remains unverified.

The bridge has its own authentication requirement and must not rely on Desktop local identity behavior. No provider process, provider profile, credential or external harness was accessed during this check.
