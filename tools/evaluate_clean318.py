#!/usr/bin/env python3
"""Evaluate the clean318 YOLO11-seg checkpoint on val and test splits."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "runs/yolo11_seg/stage1_960_clean318/weights/best.pt"
DEFAULT_DATA = ROOT / "runs/yolo_all_data/yolo_all_data.yaml"
DEFAULT_OUT = ROOT / "runs/yolo_eval/stage1_960_clean318"


def plain(value: Any) -> Any:
    if value is None:
        return None
    if hasattr(value, "item"):
        return value.item()
    return float(value)


def metric_by_class(metric: Any, attr: str, class_count: int) -> dict[int, float]:
    values = getattr(metric, attr, None)
    if values is None:
        return {}
    values = list(values)
    class_ids = list(getattr(metric, "ap_class_index", []))
    if len(class_ids) == len(values):
        return {int(i): plain(v) for i, v in zip(class_ids, values)}
    return {i: plain(values[i]) for i in range(min(class_count, len(values)))}


def instance_counts(data_root: Path, split: str, class_count: int) -> list[int]:
    counts = Counter()
    split_file = data_root / "splits" / f"{split}.txt"
    for image_line in split_file.read_text(encoding="utf-8").splitlines():
        image_path = Path(image_line.strip())
        label_path = data_root / "labels" / f"{image_path.stem}.txt"
        if not label_path.exists():
            continue
        for row in label_path.read_text(encoding="utf-8").splitlines():
            fields = row.split()
            if fields:
                counts[int(fields[0])] += 1
    return [counts[i] for i in range(class_count)]


def evaluate_split(model: YOLO, data: Path, split: str, output: Path, imgsz: int, batch: int) -> dict[str, Any]:
    metrics = model.val(
        data=str(data),
        split=split,
        imgsz=imgsz,
        batch=batch,
        device=0,
        workers=4,
        conf=0.001,
        iou=0.7,
        plots=True,
        save_json=False,
        project=str(output.parent),
        name=split,
        exist_ok=True,
        verbose=False,
    )
    names = metrics.names
    class_count = len(names)
    counts = instance_counts(data.parent, split, class_count)
    maps = {
        (kind, attr): metric_by_class(metric, attr, class_count)
        for metric, kind in ((metrics.box, "box"), (metrics.seg, "mask"))
        for attr in ("p", "r", "ap50", "maps")
    }
    rows = []
    for class_id, class_name in names.items():
        class_id = int(class_id)
        row = {"id": class_id, "name": class_name, "instances": counts[class_id]}
        for kind in ("box", "mask"):
            for attr in ("p", "r", "ap50", "maps"):
                row[f"{kind}_{attr}"] = (
                    maps[(kind, attr)].get(class_id) if counts[class_id] else None
                )
        rows.append(row)

    record = {
        "split": split,
        "model": str(DEFAULT_MODEL),
        "data": str(data),
        "imgsz": imgsz,
        "batch": batch,
        "speed": {k: plain(v) for k, v in metrics.speed.items()},
        "overall": {k: plain(v) for k, v in metrics.results_dict.items()},
        "classes": rows,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / f"{split}.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    fields = list(rows[0])
    with (output / f"{split}.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(args.model))
    results = {}
    for split in ("val", "test"):
        print(f"\n===== {split} =====")
        results[split] = evaluate_split(
            model, args.data, split, args.output, args.imgsz, args.batch
        )
        print(json.dumps(results[split]["overall"], ensure_ascii=False, indent=2))
    (args.output / "comparison.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nSaved evaluation results to: {args.output}")


if __name__ == "__main__":
    main()
