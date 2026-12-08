#!/usr/bin/env bash
# 串行完成一个baseline的153张统一计时推理和总评测，所有输出进入全新目录。
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
BASELINE="${1:?请指定 img2sim、sina 或 netlistify}"
case "$BASELINE" in
  sina) BASELINE_DIR="SINA" ;;
  img2sim) BASELINE_DIR="Img2Sim" ;;
  netlistify) BASELINE_DIR="Netlistify-main" ;;
  *) echo "不支持的baseline: $BASELINE" >&2; exit 2 ;;
esac
export OMP_NUM_THREADS=1
export DISABLE_MODEL_SOURCE_CHECK=True
export PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True
BASELINE_PYTHON="/root/autodl-tmp/conda-envs/$BASELINE/bin/python"
EVALUATION_PYTHON="/root/autodl-tmp/conda-envs/pcb312/bin/python3.12"
test -x "$BASELINE_PYTHON"
test -x "$EVALUATION_PYTHON"
mkdir -p "baseline/$BASELINE_DIR/outputs"
RUN_ROOT="$(mktemp -d "baseline/$BASELINE_DIR/outputs/timed_$(date +%Y%m%d_%H%M%S)_XXXXXX")"
echo "本次实验目录: $PROJECT_ROOT/$RUN_ROOT"
"$BASELINE_PYTHON" -B tools/run_baseline_timed.py \
  --baseline "$BASELINE" --input Final/Final_Data/Data \
  --output "$RUN_ROOT/predictions" --expected-samples 153 \
  2>&1 | tee "$RUN_ROOT/inference.log"
"$EVALUATION_PYTHON" -B "baseline/$BASELINE_DIR/evaluate_153.py" \
  --predictions "$RUN_ROOT/predictions" --data-root Final/Final_Data \
  --expected-samples 153 --ned-time-limit 60 --ned-workers 2 \
  --output-dir "$RUN_ROOT/evaluation" \
  2>&1 | tee "$RUN_ROOT/evaluation.log"
echo "时间汇总: $PROJECT_ROOT/$RUN_ROOT/predictions/timing_summary.json"
echo "总评测报告: $PROJECT_ROOT/$RUN_ROOT/evaluation/results/report.md"
