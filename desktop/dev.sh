#!/usr/bin/env bash
# Start the desktop API, Go bridge and Vite. Ctrl-C stops only our processes.
set -euo pipefail
umask 077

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
api_port="${RAGFLOW_DESKTOP_API_PORT:-19380}"
for port in "$ui_port" "$bridge_port" "$api_port"; do
  if ! [[ "$port" =~ ^[1-9][0-9]{3,4}$ ]] || ((port > 65535 || port < 1024)); then
    echo "Development ports must be integers between 1024 and 65535." >&2
    exit 1
  fi
done
if [ "$ui_port" = "$bridge_port" ] || [ "$ui_port" = "$api_port" ] || [ "$bridge_port" = "$api_port" ]; then
  echo "The UI, bridge and desktop API require different ports." >&2
  exit 1
fi

export RAGFLOW_BRIDGE_HOST="$host"
export RAGFLOW_DEV_UI_PORT="$ui_port"

check_ports() {
  "$node_bin" --input-type=module - "$@" <<'NODE'
import net from 'node:net';
const [host, ...ports] = process.argv.slice(2);
for (const port of ports) {
  const server = net.createServer();
  await new Promise((resolve, reject) => {
    server.once('error', reject);
    server.listen(Number(port), host, resolve);
  }).catch((error) => {
    console.error(`Development port ${port} on ${host} is unavailable (${error.code}). Choose different development ports; existing services were left alone.`);
    process.exit(1);
  });
  await new Promise((resolve, reject) => server.close((error) => error ? reject(error) : resolve()));
}
NODE
}

# The listeners still enforce ownership after this preflight check.
check_ports "$host" "$ui_port" "$bridge_port"

desktop_api_ready() {
  "$node_bin" --input-type=module - "$api_port" <<'NODE'
let response;
try {
  response = await fetch(`http://127.0.0.1:${process.argv[2]}/api/v1/capabilities`, {
    signal: AbortSignal.timeout(1500),
  });
} catch {
  process.exit(1);
}
try {
  const body = await response.json();
  process.exit(response.ok && body.code === 0 && body.data?.desktop === true ? 0 : 2);
} catch {
  process.exit(2);
}
NODE
}

export RAGFLOW_BRIDGE_PORT="$bridge_port"
export RAGFLOW_BRIDGE_HOME="${RAGFLOW_BRIDGE_HOME:-${XDG_DATA_HOME:-$HOME/.local/share}/ragflow-harness-dev-$ui_port}"
export RAGFLOW_DESKTOP_API_PORT="$api_port"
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
engine_pid=''
cleanup() {
  trap - EXIT INT TERM
  [ -z "$ui_pid" ] || kill "$ui_pid" 2>/dev/null || true
  [ -z "$bridge_pid" ] || kill "$bridge_pid" 2>/dev/null || true
  [ -z "$engine_pid" ] || kill "$engine_pid" 2>/dev/null || true
  [ -z "$ui_pid" ] || wait "$ui_pid" 2>/dev/null || true
  [ -z "$bridge_pid" ] || wait "$bridge_pid" 2>/dev/null || true
  [ -z "$engine_pid" ] || wait "$engine_pid" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
bridge_bin="$repo_root/.cache/desktop-bridge-$ui_port"
mkdir -p "$repo_root/.cache"
go build -o "$bridge_bin" ./cmd/desktop-bridge

if desktop_api_ready; then
  echo "Reusing desktop API at http://127.0.0.1:$api_port (not stopped on exit)."
else
  api_status=$?
  if [ "$api_status" = 2 ]; then
    echo "Port $api_port serves an incompatible API. Choose another RAGFLOW_DESKTOP_API_PORT; existing services were left alone." >&2
    exit 1
  fi
  engine_bin="$repo_root/bin/ragflow-desktop"
  if [ ! -x "$engine_bin" ]; then
    echo "Desktop API is unavailable and $engine_bin is missing. Prepare the desktop native prerequisites, run bash build.sh --desktop and bash desktop/stage-resources.sh, or start a compatible desktop API and set RAGFLOW_DESKTOP_API_PORT." >&2
    exit 1
  fi
  for asset in desktop/src-tauri/conf desktop/src-tauri/deps desktop/src-tauri/deepdoc bin/resource; do
    if [ ! -d "$repo_root/$asset" ]; then
      echo "Missing native desktop assets: $asset. Prepare them with desktop/build.sh before starting development." >&2
      exit 1
    fi
  done
  ingestor_port="${RAGFLOW_DEV_INGESTOR_PORT:-19383}"
  syncer_port="${RAGFLOW_DEV_SYNCER_PORT:-19384}"
  for port in "$ingestor_port" "$syncer_port"; do
    if ! [[ "$port" =~ ^[1-9][0-9]{3,4}$ ]] || ((port > 65535 || port < 1024)); then
      echo "Development ingestion and sync ports must be integers between 1024 and 65535." >&2
      exit 1
    fi
    if [ "$port" = "$ui_port" ] || [ "$port" = "$bridge_port" ] || [ "$port" = "$api_port" ]; then
      echo "The desktop API, UI, bridge, ingestion and sync endpoints require different ports." >&2
      exit 1
    fi
  done
  if [ "$ingestor_port" = "$syncer_port" ]; then
    echo "Ingestion and sync require different ports." >&2
    exit 1
  fi
  check_ports 127.0.0.1 "$api_port" "$ingestor_port" "$syncer_port"
  engine_home="$RAGFLOW_BRIDGE_HOME/engine"
  mkdir -p "$engine_home"
  engine_home="$(cd "$engine_home" && pwd)"
  (
    cd "$engine_home"
    exec 9>desktop.lock
    flock -n 9 || { echo "Development engine workspace is already in use: $engine_home" >&2; exit 1; }
    mkdir -p internal/rag/res
    cp "$repo_root/internal/rag/res/ner.json" "$repo_root/internal/rag/res/synonym.json" internal/rag/res/
    export MODEL_ASSETS_DIR="$repo_root/desktop/src-tauri/deps"
    export RAGFLOW_DICT_PATH="$repo_root/bin/resource"
    export RAGFLOW_CONF_DIR="$repo_root/desktop/src-tauri/conf"
    export DEEPDOC_MODEL_DIR="$repo_root/desktop/src-tauri/deepdoc"
    export RAGFLOW_API_HOST=127.0.0.1 RAGFLOW_DESKTOP_HARNESS=0 RAGFLOW_MCP_ENABLED=false
    export RAGFLOW_INGESTOR_HOST=127.0.0.1 RAGFLOW_INGESTOR_PORT="$ingestor_port"
    export RAGFLOW_SYNCER_HOST=127.0.0.1 RAGFLOW_SYNCER_PORT="$syncer_port"
    exec "$engine_bin" --port "$api_port" --data-dir "$engine_home"
  ) >>"$engine_home/engine.log" 2>&1 &
  engine_pid=$!
  echo "Starting existing native desktop binary; logs: $engine_home/engine.log"
  ready=0
  for ((attempt = 0; attempt < 90; attempt++)); do
    if ! kill -0 "$engine_pid" 2>/dev/null; then
      echo "Desktop engine exited before readiness. Inspect $engine_home/engine.log." >&2
      exit 1
    fi
    if desktop_api_ready; then
      ready=1
      break
    fi
    sleep 1
  done
  if [ "$ready" != 1 ]; then
    echo "Desktop API did not become ready. Inspect $engine_home/engine.log." >&2
    exit 1
  fi
  echo "Desktop API ready at http://127.0.0.1:$api_port; engine data: $engine_home"
fi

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
if [ -n "$engine_pid" ]; then
  wait -n "$bridge_pid" "$ui_pid" "$engine_pid"
else
  wait -n "$bridge_pid" "$ui_pid"
fi
