#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/pcb_extract_copy
export YOLO_CONFIG_DIR=/root/autodl-tmp/pcb_extract_copy/runs/new_yolo/yolo26_79_training_setup_20261208/ultralytics_settings
/root/autodl-tmp/conda-envs/yolo26_cu124/bin/yolo segment train cfg=/root/autodl-tmp/pcb_extract_copy/runs/new_yolo/yolo26_79_training_setup_20261208/train_args.yaml "$@"
