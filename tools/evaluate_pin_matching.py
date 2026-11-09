#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""引脚编号与引脚名称匹配评测脚本。"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path
from typing import Any

PIN_LINE_RE = re.compile(
    r"pin_no\s*:\s*(-?\d+)\s*,\s*pin_name\s*:\s*(.*?)\s*,\s*pin_no_bbox\s*:",
    re.IGNORECASE,
)


def normalize_text(value: Any) -> str:
    """统一大小写、全角字符和空白。"""
    text = unicodedata.normalize("NFKC", str(value or ""))
    text = text.replace("−", "-").replace("–", "-").replace("—", "-")
    return re.sub(r"\s+", "", text).upper()


def read_gt(path: Path) -> list[dict[str, Any]]:
    """读取有名称的GT配对，pin_no为0时表示通配编号。"""
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for pin in data.get("pins", []):
        name = pin.get("pin_name")
        if not pin.get("pair_evaluable", name is not None) or not name:
            continue
        number = int(pin.get("pin_no", 0))
        rows.append({
            "pin_no": number,
            "pin_name": str(name),
            "name_key": normalize_text(name),
            "wildcard": number == 0,
        })
    return rows


def read_predictions(path: Path | None) -> list[dict[str, Any]]:
    """读取pin_match.txt或chip_pin_binding.txt。"""
    if path is None or not path.exists():
        return []
    rows = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8", errors="replace").splitlines(), 1
    ):
        match = PIN_LINE_RE.search(line)
        if not match:
            continue
        rows.append({
            "pin_no": int(match.group(1)),
            "pin_name": match.group(2).strip(),
            "name_key": normalize_text(match.group(2)),
            "line_number": line_number,
            "raw_line": line,
        })
    return rows


def find_prediction_file(image_dir: Path) -> Path | None:
    for name in ("pin_match.txt", "chip_pin_binding.txt"):
        path = image_dir / "match" / name
        if path.exists():
            return path
    return None


def can_match(gt: dict[str, Any], pred: dict[str, Any]) -> bool:
    if gt["name_key"] != pred["name_key"]:
        return False
    return gt["wildcard"] and pred["pin_no"] > 0 or (
        not gt["wildcard"] and gt["pin_no"] == pred["pin_no"]
    )


def maximum_matching(
    gt_rows: list[dict[str, Any]],
    pred_rows: list[dict[str, Any]],
) -> tuple[list[tuple[int, int]], set[int], set[int]]:
    """用增广路求最大一对一匹配。"""
    candidates = {
        gi: [pi for pi, pred in enumerate(pred_rows) if can_match(gt, pred)]
        for gi, gt in enumerate(gt_rows)
    }
    pred_to_gt: dict[int, int] = {}

    def visit(gi: int, seen: set[int]) -> bool:
        for pi in candidates[gi]:
            if pi in seen:
                continue
            seen.add(pi)
            old_gi = pred_to_gt.get(pi)
            if old_gi is None or visit(old_gi, seen):
                pred_to_gt[pi] = gi
                return True
        return False

    for gi in range(len(gt_rows)):
        visit(gi, set())

    pairs = sorted((gi, pi) for pi, gi in pred_to_gt.items())
    return pairs, {gi for gi, _ in pairs}, {pi for _, pi in pairs}


def metrics(tp: int, fp: int, fn: int) -> dict[str, Any]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": precision, "recall": recall, "f1": f1,
    }


def evaluate_one(image: str, gt_rows: list[dict[str, Any]],
                 pred_rows: list[dict[str, Any]], pred_file: Path | None) -> dict[str, Any]:
    pairs, matched_gt, matched_pred = maximum_matching(gt_rows, pred_rows)
    unmatched_gt = [
        {"pin_no": row["pin_no"], "pin_name": row["pin_name"],
         "wildcard": row["wildcard"]}
        for i, row in enumerate(gt_rows) if i not in matched_gt
    ]
    extra_pred = [
        {"pin_no": row["pin_no"], "pin_name": row["pin_name"],
         "line_number": row["line_number"], "raw_line": row["raw_line"]}
        for i, row in enumerate(pred_rows) if i not in matched_pred
    ]
    has_explicit = any(not row["wildcard"] for row in gt_rows)
    has_wildcard = any(row["wildcard"] for row in gt_rows)
    if has_explicit and has_wildcard:
        group = "mixed"
    elif has_explicit:
        group = "explicit_number"
    elif has_wildcard:
        group = "wildcard_number_zero"
    else:
        group = "no_evaluable_ground_truth"
    return {
        "image": image,
        "prediction_file": str(pred_file) if pred_file else None,
        "ground_truth_count": len(gt_rows),
        "prediction_count": len(pred_rows),
        "matched_count": len(pairs),
        "all_correct": not unmatched_gt and not extra_pred,
        "metrics": metrics(len(pairs), len(pred_rows) - len(pairs),
                           len(gt_rows) - len(pairs)),
        "evaluation_group": group,
        "unmatched_ground_truth": unmatched_gt,
        "extra_predictions": extra_pred,
    }


def evaluate(gt_root: Path, pred_root: Path) -> dict[str, Any]:
    images = []
    for gt_path in sorted(gt_root.glob("*.json")):
        image = gt_path.stem
        pred_file = find_prediction_file(pred_root / image)
        images.append(evaluate_one(image, read_gt(gt_path),
                                    read_predictions(pred_file), pred_file))

    total_gt = sum(x["ground_truth_count"] for x in images)
    total_pred = sum(x["prediction_count"] for x in images)
    tp = sum(x["metrics"]["tp"] for x in images)
    fp = sum(x["metrics"]["fp"] for x in images)
    fn = sum(x["metrics"]["fn"] for x in images)
    # 按图片的GT类型分组，同一条预测只进入所在图片的一组指标。
    grouped = {}
    for group in ("explicit_number", "wildcard_number_zero", "mixed",
                  "no_evaluable_ground_truth"):
        selected = [item for item in images if item["evaluation_group"] == group]
        counts = [sum(item["metrics"][key] for item in selected)
                  for key in ("tp", "fp", "fn")]
        grouped[group] = {
            **metrics(*counts),
            "image_count": len(selected),
            "ground_truth_count": sum(item["ground_truth_count"] for item in selected),
            "prediction_count": sum(item["prediction_count"] for item in selected),
        }
    exact = sum(x["all_correct"] for x in images)
    return {
        "gt_root": str(gt_root),
        "prediction_root": str(pred_root),
        "image_count": len(images),
        "prediction_file_count": sum(x["prediction_file"] is not None for x in images),
        "total_gt": total_gt,
        "total_predictions": total_pred,
        "overall": metrics(tp, fp, fn),
        "explicit_number": grouped["explicit_number"],
        "wildcard_number_zero": grouped["wildcard_number_zero"],
        "mixed_number": grouped["mixed"],
        "no_evaluable_ground_truth": grouped["no_evaluable_ground_truth"],
        "grouping_rule": "按GT图片类型分组；混合GT单列，不把同一预测重复计入不同组。",
        "exact_image_count": exact,
        "exact_image_rate": exact / len(images) if images else 0.0,
        "images": images,
    }


def pct(value: float) -> str:
    return f"{value * 100:.2f}%"


def markdown(result: dict[str, Any]) -> str:
    def row(label: str, item: dict[str, Any]) -> str:
        return (
            f"| {label} | {item['tp']} | {item['fp']} | {item['fn']} | "
            f"{pct(item['precision'])} | {pct(item['recall'])} | {pct(item['f1'])} |"
        )

    lines = [
        "# 引脚编号与名称匹配评测",
        "",
        f"- GT目录：{result['gt_root']}",
        f"- 预测目录：{result['prediction_root']}",
        f"- 图片数：{result['image_count']}",
        f"- 找到预测文件：{result['prediction_file_count']}",
        "- 匹配口径：只检查编号与名称；忽略文本大小写、空白及全角差异。",
        "- GT编号0可匹配任意正整数；GT没有名称的记录不参与配对评测。",
        "- 分组口径：按整张图片的GT类型分组，各组预测不重复计数。",
        f"- 整图完全正确：{result['exact_image_count']}/{result['image_count']} "
        f"({pct(result['exact_image_rate'])})",
        "",
        "| 范围 | TP | FP | FN | Precision | Recall | F1 |",
        "|---|---:|---:|---:|---:|---:|---:|",
        row("全部", result["overall"]),
        row("明确编号", result["explicit_number"]),
        row("0通配编号", result["wildcard_number_zero"]),
        "",
        "## 分图片结果",
        "",
        "| 图片 | GT | 预测 | TP | FP | FN | F1 | 整图正确 |",
        "|---|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for key, label in (("mixed_number", "混合编号GT"),
                       ("no_evaluable_ground_truth", "无可评测GT")):
        if result[key]["image_count"]:
            lines.insert(lines.index("## 分图片结果") - 1, row(label, result[key]))
    for item in result["images"]:
        m = item["metrics"]
        lines.append(
            f"| {item['image']} | {item['ground_truth_count']} | "
            f"{item['prediction_count']} | {m['tp']} | {m['fp']} | {m['fn']} | "
            f"{pct(m['f1'])} | {'是' if item['all_correct'] else '否'} |"
        )

    errors = [x for x in result["images"]
              if x["unmatched_ground_truth"] or x["extra_predictions"]]
    if errors:
        lines.extend(["", "## 错误明细", ""])
        for item in errors:
            lines.append(f"### {item['image']}")
            for gt in item["unmatched_ground_truth"]:
                mark = "，0通配" if gt["wildcard"] else ""
                lines.append(f"- 漏匹配：pin_no={gt['pin_no']}，pin_name={gt['pin_name']}{mark}")
            for pred in item["extra_predictions"]:
                lines.append(f"- 多余或错误预测：pin_no={pred['pin_no']}，pin_name={pred['pin_name']}")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="评测引脚编号与引脚名称匹配效果")
    parser.add_argument("--gt-root", required=True, type=Path)
    parser.add_argument("--prediction-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()

    if not args.gt_root.is_dir():
        raise SystemExit(f"GT目录不存在：{args.gt_root}")
    if not args.prediction_root.is_dir():
        raise SystemExit(f"预测目录不存在：{args.prediction_root}")

    result = evaluate(args.gt_root, args.prediction_root)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "pin_matching_evaluation.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (args.output_dir / "pin_matching_evaluation.md").write_text(
        markdown(result), encoding="utf-8"
    )
    print(markdown(result))


if __name__ == "__main__":
    main()

