#!/usr/bin/env bash
# Start the Go bridge and Vite together. Ctrl-C stops both.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"
node_bin="${RAGFLOW_NODE:-$(command -v node)}"
host="${RAGFLOW_DEV_HOST:-0.0.0.0}"
if [[ "$host" != 0.0.0.0 && "$host" != 127.0.0.1 ]]; then
  echo "RAGFLOW_DEV_HOST must be 0.0.0.0 or 127.0.0.1." >&2
  exit 1
fi
ui_port="${RAGFLOW_DEV_UI_PORT:-15176}"
bridge_port="${RAGFLOW_DEV_BRIDGE_PORT:-43176}"
for port in "$ui_port" "$bridge_port"; do
  if ! [[ "$port" =~ ^[1-9][0-9]{3,4}$ ]] || ((port > 65535 || port < 1024)); then
    echo "Development ports must be integers between 1024 and 65535." >&2
    exit 1
  fi
done
if [ "$ui_port" = "$bridge_port" ]; then
  echo "The UI and bridge require different ports." >&2
  exit 1
fi

export RAGFLOW_BRIDGE_HOST="$host"
export RAGFLOW_DEV_UI_PORT="$ui_port"

# Check both ports before starting either process. The listeners still enforce ownership.
"$node_bin" --input-type=module - "$ui_port" "$bridge_port" <<'NODE'
import net from 'node:net';
for (const port of process.argv.slice(2)) {
  const server = net.createServer();
  await new Promise((resolve, reject) => {
    server.once('error', reject);
    server.listen(Number(port), process.env.RAGFLOW_BRIDGE_HOST, resolve);
  }).catch((error) => {
    console.error(`Development port ${port} is unavailable (${error.code}). Choose another RAGFLOW_DEV_UI_PORT or RAGFLOW_DEV_BRIDGE_PORT.`);
    process.exit(1);
  });
  await new Promise((resolve, reject) => server.close((error) => error ? reject(error) : resolve()));
}
NODE

export RAGFLOW_BRIDGE_PORT="$bridge_port"
export RAGFLOW_BRIDGE_HOME="${RAGFLOW_BRIDGE_HOME:-${XDG_DATA_HOME:-$HOME/.local/share}/ragflow-harness-dev-$ui_port}"
export RAGFLOW_DESKTOP_API_PORT="${RAGFLOW_DESKTOP_API_PORT:-19380}"
export VITE_API_PROXY_TARGET="http://127.0.0.1:$RAGFLOW_DESKTOP_API_PORT/"
export VITE_BRIDGE_URL="" VITE_BRIDGE_PORT="$bridge_port"
export VITE_CACHE_DIR="$repo_root/.cache/vite-harness-dev-$ui_port"
export VITE_HARNESS_HOME=true
VITE_HARNESS_REVISION="$(git describe --always --dirty --abbrev=12)"
export VITE_HARNESS_REVISION
export RAGFLOW_HARNESS_REVISION="$VITE_HARNESS_REVISION"
if [ "${RAGFLOW_DEV_POLL:-0}" = 1 ]; then
  export CHOKIDAR_USEPOLLING=true CHOKIDAR_INTERVAL=1000
fi
for provider in codex codebuddy dsh claude; do
  key="RAGFLOW_BRIDGE_$(printf '%s' "$provider" | tr '[:lower:]' '[:upper:]')_BIN"
  if [ -z "${!key:-}" ]; then
    export "$key=$(command -v "$provider" || true)"
  fi
done

bridge_pid=''
ui_pid=''
cleanup() {
  trap - EXIT INT TERM
  [ -z "$ui_pid" ] || kill "$ui_pid" 2>/dev/null || true
  [ -z "$bridge_pid" ] || kill "$bridge_pid" 2>/dev/null || true
  [ -z "$ui_pid" ] || wait "$ui_pid" 2>/dev/null || true
  [ -z "$bridge_pid" ] || wait "$bridge_pid" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
bridge_bin="$repo_root/.cache/desktop-bridge-$ui_port"
mkdir -p "$repo_root/.cache"
go build -o "$bridge_bin" ./cmd/desktop-bridge
"$bridge_bin" &
bridge_pid=$!
cd web
"$node_bin" ./node_modules/vite/bin/vite.js --mode desktop --host "$host" --port "$ui_port" --strictPort &
ui_pid=$!
echo "Harness development workspace at http://127.0.0.1:$ui_port/harness-demo"
if [ "$host" = 0.0.0.0 ]; then
  echo "Trusted LAN only. Open http://<desktop-ip>:$ui_port/harness-demo and approve pairing on this desktop."
fi
echo "Workspace data at $RAGFLOW_BRIDGE_HOME"
wait -n "$bridge_pid" "$ui_pid"
