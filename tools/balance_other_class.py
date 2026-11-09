#!/usr/bin/env python3
"""Reduce the '其他' class with deterministic quality filtering and sampling."""
from __future__ import annotations

import csv
import hashlib
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "FastText" / "dataset"
TARGETS = {"train": 300, "val": 50, "test": 50}
FIELDS = ["text", "label", "label_id"]


def norm_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip().casefold())


def is_low_quality(text: str) -> bool:
    t = str(text or "").strip()
    if not t or len(t) <= 1 or "\ufffd" in t:
        return True
    if not re.search(r"[A-Za-z0-9\u4e00-\u9fff]", t):
        return True
    return len(set(t.replace(" ", ""))) == 1


def bucket(text: str) -> str:
    t = text.strip()
    if any(ch in t for ch in "_+-=&~/\\#[]{}()"):
        return "network_or_mixed"
    if re.search(r"[\u4e00-\u9fff]", t):
        return "mixed_language"
    if re.fullmatch(r"[A-Za-z]{1,4}\d{1,4}", t):
        return "short_designator"
    return "other"


def stable_key(row: dict) -> str:
    return hashlib.sha256(norm_text(row["text"]).encode("utf-8")).hexdigest()


def choose_stratified(rows: list[dict], target: int) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        groups[bucket(row["text"])].append(row)
    total = len(rows)
    quotas = {k: (target * len(v)) // total for k, v in groups.items()}
    remaining = target - sum(quotas.values())
    ranked = sorted(
        groups,
        key=lambda k: (-(target * len(groups[k]) / total - quotas[k]), k),
    )
    for k in ranked[:remaining]:
        quotas[k] += 1
    selected = []
    for k, items in groups.items():
        selected.extend(sorted(items, key=stable_key)[: quotas[k]])
    return selected


def rewrite_split(split: str, audit: list[dict]) -> tuple[int, int, Counter]:
    path = DATA_DIR / f"{split}_data.csv"
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for index, row in enumerate(rows):
        row["_original_index"] = index
    other = [r for r in rows if r.get("label_id", "").strip() == "9"]
    kept_non_other = [r for r in rows if r.get("label_id", "").strip() != "9"]
    cleaned = []
    seen = set()
    for row in other:
        text = row.get("text", "")
        key = norm_text(text)
        if is_low_quality(text):
            audit.append({"split": split, "text": text, "reason": "low_quality"})
            continue
        if key in seen:
            audit.append({"split": split, "text": text, "reason": "duplicate"})
            continue
        seen.add(key)
        cleaned.append(row)
    selected = choose_stratified(cleaned, TARGETS[split])
    selected_ids = {id(row) for row in selected}
    for row in cleaned:
        if id(row) not in selected_ids:
            audit.append({"split": split, "text": row.get("text", ""), "reason": "downsampled"})
    final_rows = sorted(kept_non_other + selected, key=lambda r: r["_original_index"])
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows({k: row[k] for k in FIELDS} for row in final_rows)
    out = ROOT / "FastText" / f"fasttext_{split}.txt"
    with out.open("w", encoding="utf-8") as f:
        for row in final_rows:
            text = str(row.get("text", "")).strip().lower()
            if text:
                f.write(f"__label__{row['label']} {text}\n")
    return len(other), len(selected), Counter(bucket(r["text"]) for r in selected)


def main() -> None:
    audit = []
    for split in TARGETS:
        old, new, buckets = rewrite_split(split, audit)
        print(f"{split}: other_before={old}, other_after={new}, buckets={dict(buckets)}")
    audit_path = ROOT / "FastText" / "fasttext_other_reduction_audit.csv"
    with audit_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["split", "text", "reason"])
        writer.writeheader()
        writer.writerows(audit)
    print("removed_total", len(audit))
    print("audit", audit_path)


if __name__ == "__main__":
    main()
