#!/usr/bin/env bash
set -euo pipefail

LOG_ROOT="${LOG_ROOT:-/workspace/anlk/Luat_Y_Te}"
PID_DIR="$LOG_ROOT/pids"
API_PID_FILE="$PID_DIR/api.pid"
TUNNEL_PID_FILE="$PID_DIR/cloudflared.pid"
URL_FILE="$LOG_ROOT/public_url.txt"

stop_pid_file() {
	local name="$1"
	local pid_file="$2"

	if [[ ! -f "$pid_file" ]]; then
		echo "[LuatYTe] $name chua co pid file: $pid_file"
		return
	fi

	local pid
	pid="$(cat "$pid_file" 2>/dev/null || true)"
	if [[ -z "$pid" ]]; then
		echo "[LuatYTe] $name pid file rong, bo qua"
		rm -f "$pid_file"
		return
	fi

	if kill -0 "$pid" 2>/dev/null; then
		kill "$pid" >/dev/null 2>&1 || true
		for _ in $(seq 1 15); do
			if ! kill -0 "$pid" 2>/dev/null; then
				break
			fi
			sleep 1
		done
		if kill -0 "$pid" 2>/dev/null; then
			kill -9 "$pid" >/dev/null 2>&1 || true
		fi
		echo "[LuatYTe] Da dung $name (PID $pid)"
	else
		echo "[LuatYTe] $name khong con chay (PID $pid)"
	fi

	rm -f "$pid_file"
}

stop_pid_file "cloudflared" "$TUNNEL_PID_FILE"
stop_pid_file "API" "$API_PID_FILE"
rm -f "$URL_FILE"

echo "[LuatYTe] Da dung he thong public."
