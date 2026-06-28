#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-/home/anlk/miniconda3/envs/luatyte/bin/python}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-9088}"
CUDA_DEVICE="${CUDA_DEVICE:-0}"

export CUDA_VISIBLE_DEVICES="$CUDA_DEVICE"

echo "[LuatYTe] Python: $PYTHON_BIN"
echo "[LuatYTe] CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
echo "[LuatYTe] Host: $HOST | Port: $PORT"

if [[ ! -f "data/embeddings/faiss.index" || ! -f "data/embeddings/metadata.json" ]]; then
  echo "[LuatYTe] Chua co index, dang build..."
  "$PYTHON_BIN" scripts/build_index.py
fi

exec "$PYTHON_BIN" -m uvicorn src.api.app:app --host "$HOST" --port "$PORT"
