#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/root/autodl-tmp/pcb_extract_copy"
YOLO_BIN="/root/autodl-tmp/conda-envs/yolo_seg_cu124/bin/yolo"
MODEL="$PROJECT_ROOT/weights/pretrained/yolo11m-seg.pt"
DATA="$PROJECT_ROOT/runs/yolo_all_data/yolo_all_data.yaml"
RUNS_DIR="$PROJECT_ROOT/runs/yolo11_seg"
RUN_NAME="stage1_960_data_v2"

[[ -x "$YOLO_BIN" ]] || { echo "Missing YOLO executable: $YOLO_BIN" >&2; exit 1; }
[[ -f "$MODEL" ]] || { echo "Missing pretrained model: $MODEL" >&2; exit 1; }
[[ -f "$DATA" ]] || { echo "Missing dataset config: $DATA" >&2; exit 1; }
[[ ! -e "$RUNS_DIR/$RUN_NAME" ]] || {
  echo "Run directory already exists: $RUNS_DIR/$RUN_NAME" >&2
  echo "Choose a new RUN_NAME; existing results will not be overwritten." >&2
  exit 1
}

exec "$YOLO_BIN" segment train \
  model="$MODEL" \
  data="$DATA" \
  imgsz=960 \
  epochs=200 \
  batch=8 \
  device=0 \
  workers=8 \
  cache=ram \
  optimizer=AdamW \
  lr0=0.001 \
  lrf=0.01 \
  weight_decay=0.0005 \
  warmup_epochs=5 \
  cos_lr=True \
  patience=45 \
  mask_ratio=2 \
  overlap_mask=True \
  hsv_h=0.0 \
  hsv_s=0.0 \
  hsv_v=0.08 \
  degrees=0.0 \
  translate=0.05 \
  scale=0.25 \
  shear=0.0 \
  perspective=0.0 \
  fliplr=0.5 \
  flipud=0.2 \
  mosaic=0.25 \
  close_mosaic=20 \
  mixup=0.0 \
  copy_paste=0.0 \
  amp=True \
  seed=3407 \
  deterministic=True \
  plots=True \
  save=True \
  project="$RUNS_DIR" \
  name="$RUN_NAME"
