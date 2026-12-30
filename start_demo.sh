#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "============================================================"
echo "  HybridKG-Reasoner 一键启动脚本 (Backend + Frontend)"
echo "============================================================"

# Ensure experiments & artifacts exist
if [ ! -f "$ROOT_DIR/data/experiments/results.json" ]; then
  echo "[1/3] 首次运行：生成数据集、训练对比重排器并运行基准实验..."
  "$ROOT_DIR/.venv/bin/python" "$ROOT_DIR/backend/scripts/run_experiments.py"
fi

echo "[2/3] 启动 FastAPI 后端服务 (http://127.0.0.1:8000)..."
cd "$ROOT_DIR"
"$ROOT_DIR/.venv/bin/uvicorn" backend.app.main:app --host 0.0.0.0 --port 8000 &
BACKEND_PID=$!

trap "echo '正在停止前后端服务...'; kill $BACKEND_PID 2>/dev/null || true" EXIT INT TERM

sleep 2
echo "[3/3] 启动 React 可视化前端 (http://localhost:5173)..."
cd "$ROOT_DIR/frontend"
npm run dev
