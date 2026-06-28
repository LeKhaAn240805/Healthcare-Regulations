#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PORT="${PORT:-9088}"
HOST="${HOST:-0.0.0.0}"
CUDA_DEVICE="${CUDA_DEVICE:-1}"
PYTHON_BIN="${PYTHON_BIN:-/home/anlk/miniconda3/envs/luatyte/bin/python}"

LOG_ROOT="${LOG_ROOT:-/workspace/anlk/Luat_Y_Te}"
PID_DIR="$LOG_ROOT/pids"
API_LOG="$LOG_ROOT/api.log"
TUNNEL_LOG="$LOG_ROOT/cloudflared.log"
URL_FILE="$LOG_ROOT/public_url.txt"
API_PID_FILE="$PID_DIR/api.pid"
TUNNEL_PID_FILE="$PID_DIR/cloudflared.pid"
WAIT_SECONDS="${WAIT_SECONDS:-90}"

mkdir -p "$LOG_ROOT" "$PID_DIR"

last_url_from_log() {
  grep -Eo 'https://[-a-zA-Z0-9.]*trycloudflare.com' "$TUNNEL_LOG" | tail -n 1 || true
}

is_running() {
  local pid_file="$1"
  [[ -f "$pid_file" ]] || return 1
  local pid
  pid="$(cat "$pid_file" 2>/dev/null || true)"
  [[ -n "$pid" ]] || return 1
  kill -0 "$pid" 2>/dev/null
}

start_api_if_needed() {
  if is_running "$API_PID_FILE"; then
    echo "[LuatYTe] API da dang chay (PID $(cat "$API_PID_FILE"))."
    return
  fi

  rm -f "$API_PID_FILE"
  echo "[LuatYTe] Khoi dong API tren $HOST:$PORT (card $CUDA_DEVICE) ..."
  nohup env \
    HOST="$HOST" \
    PORT="$PORT" \
    CUDA_DEVICE="$CUDA_DEVICE" \
    PYTHON_BIN="$PYTHON_BIN" \
    bash "$ROOT_DIR/scripts/run_server_card0.sh" >> "$API_LOG" 2>&1 &
  echo $! > "$API_PID_FILE"
}

wait_for_api() {
  echo "[LuatYTe] Cho API san sang ..."
  for _ in $(seq 1 "$WAIT_SECONDS"); do
    if curl -sSf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
      return
    fi
    sleep 1
  done

  echo "[LuatYTe] API khong khoi dong thanh cong. Xem log: $API_LOG"
  exit 1
}

start_tunnel_if_needed() {
  if is_running "$TUNNEL_PID_FILE"; then
    echo "[LuatYTe] cloudflared da dang chay (PID $(cat "$TUNNEL_PID_FILE"))."
    return
  fi

  rm -f "$TUNNEL_PID_FILE"
  rm -f "$URL_FILE"
  # Reset tunnel log so URL extraction does not pick stale URL from previous runs.
  : > "$TUNNEL_LOG"
  echo "[LuatYTe] Khoi dong cloudflared tunnel ..."
  nohup "$ROOT_DIR/cloudflared" tunnel --url "http://127.0.0.1:${PORT}" --no-autoupdate >> "$TUNNEL_LOG" 2>&1 &
  echo $! > "$TUNNEL_PID_FILE"
}

extract_url() {
  local url=""
  for _ in $(seq 1 30); do
    url="$(last_url_from_log)"
    if [[ -n "$url" ]]; then
      echo "$url" > "$URL_FILE"
      echo "$url"
      return
    fi
    sleep 1
  done
}

if [[ ! -x "./cloudflared" ]]; then
  echo "[LuatYTe] Khong tim thay cloudflared hoac chua cap quyen thuc thi: ./cloudflared"
  exit 1
fi

start_api_if_needed
wait_for_api
start_tunnel_if_needed

PUBLIC_URL="$(extract_url || true)"

echo "[LuatYTe] Da chay nen va KHONG phu thuoc terminal/VS Code hien tai."
echo "[LuatYTe] API log: $API_LOG"
echo "[LuatYTe] Tunnel log: $TUNNEL_LOG"
echo "[LuatYTe] API PID: $(cat "$API_PID_FILE")"
echo "[LuatYTe] cloudflared PID: $(cat "$TUNNEL_PID_FILE")"
if [[ -n "$PUBLIC_URL" ]]; then
  echo "[LuatYTe] Public URL: $PUBLIC_URL"
else
  echo "[LuatYTe] Chua doc duoc URL tunnel. Xem log: $TUNNEL_LOG"
fi
