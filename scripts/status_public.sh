#!/usr/bin/env bash
set -euo pipefail

LOG_ROOT="${LOG_ROOT:-/workspace/anlk/Luat_Y_Te}"
PID_DIR="$LOG_ROOT/pids"
API_PID_FILE="$PID_DIR/api.pid"
TUNNEL_PID_FILE="$PID_DIR/cloudflared.pid"
API_LOG="$LOG_ROOT/api.log"
TUNNEL_LOG="$LOG_ROOT/cloudflared.log"
URL_FILE="$LOG_ROOT/public_url.txt"

last_url_from_log() {
  grep -Eo 'https://[-a-zA-Z0-9.]*trycloudflare.com' "$TUNNEL_LOG" | tail -n 1 || true
}

print_status() {
  local name="$1"
  local pid_file="$2"

  if [[ ! -f "$pid_file" ]]; then
    echo "[LuatYTe] $name: STOPPED (missing pid file)"
    return
  fi

  local pid
  pid="$(cat "$pid_file" 2>/dev/null || true)"
  if [[ -z "$pid" ]]; then
    echo "[LuatYTe] $name: STOPPED (empty pid file)"
    return
  fi

  if kill -0 "$pid" 2>/dev/null; then
    echo "[LuatYTe] $name: RUNNING (PID $pid)"
  else
    echo "[LuatYTe] $name: STOPPED (stale PID $pid)"
  fi
}

print_status "API" "$API_PID_FILE"
print_status "cloudflared" "$TUNNEL_PID_FILE"

url=""
if [[ -f "$URL_FILE" ]]; then
  url="$(tr -d '\r\n' < "$URL_FILE")"
fi
log_url="$(last_url_from_log)"
if [[ -n "$log_url" ]]; then
  url="$log_url"
  echo "$url" > "$URL_FILE"
fi

if [[ -n "$url" ]]; then
  echo "[LuatYTe] Public URL: $url"
else
  echo "[LuatYTe] Public URL: chua co"
fi

echo "[LuatYTe] API log: $API_LOG"
echo "[LuatYTe] Tunnel log: $TUNNEL_LOG"
