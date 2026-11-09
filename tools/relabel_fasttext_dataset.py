#!/usr/bin/env python3
"""Relabel FastText text-attribute data for chip models, pin names and other text."""
from __future__ import annotations

import csv
import re
from collections import Counter
from pathlib import Path
from typing import Dict, Tuple

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "FastText" / "dataset"
SPLITS = ("train", "val", "test")
LABEL_IDS = {
    "二极管": "0",
    "压敏电阻": "1",
    "接地": "2",
    "电容": "3",
    "电感": "4",
    "电机": "5",
    "电阻": "6",
    "芯片型号": "7",
    "引脚名称": "8",
    "其他": "9",
}

PIN_EXACT = {
    value.upper()
    for value in (
        "GND VCC VDD VSS VIN VOUT EN RST CLK SDA SCL MOSI MISO TX RX NC GPIO "
        "SDI SDO SCK CS CSB PWDN VDDIO VDD_IO AUX SA0 SAO OUT EPAD NIC SEL "
        "FLAG1 FLAG2 FLAG3 RESET NRST INT WP WPB HOLD TRST TCK TDI TDO TMS "
        "SWDIO SWCLK VPP"
    ).split()
}
PIN_PATTERN = re.compile(
    r"^(?:N)?(?:VDD|VCC|VSS|GND|SDA|SCL|SDI|SDO|SCK|MOSI|MISO|RESET|NRST|"
    r"GPIO|CLK|CS|EN|RST|INT|TX|RX|VPP|OUT|IN|NC|HOLD|WP|TDI|TDO|TCK|"
    r"TMS|TRST|SWDIO|SWCLK|FLAG|SAO|SA0)\d{0,2}$",
    re.IGNORECASE,
)
MODEL_PATTERN = re.compile(
    r"(?:stm\d|esp\d|atmega\d|arduino(?:\s+uno)?|pic\d|nrf\d|msp\d|"
    r"lpc\d|cc\d|adpd\d|mpu[-]?\d|tps\d|sht\d|ens\d|bmp\d|vcnl\d|"
    r"isl\d|mcp\d|drv\d|lm\d|mic\d|fxls\d|lsm\d|asm\d|hs\d|vl\d|"
    r"zxct\d|ap\d|tc\d|ds\d|ncv\d|raspberry\s+pi|max\d|ina\d|ads\d|"
    r"bq\d|mlx\d)",
    re.IGNORECASE,
)
DESIGNATOR_PATTERN = re.compile(
    r"(?<![A-Za-z0-9])(?:RV|IC|LED|FU|R|C|L|D|Q|U|M|F|J|TP)\s*\d+",
    re.IGNORECASE,
)


def classify_chip_text(text: str) -> Tuple[str, str]:
    raw = str(text or "").strip()
    upper = raw.upper()
    if upper in PIN_EXACT or PIN_PATTERN.fullmatch(upper):
        return "引脚名称", "known_pin_name"

    # Two designators or explicit joining symbols indicate mixed text.
    if len(DESIGNATOR_PATTERN.findall(raw)) >= 2:
        return "其他", "mixed_multiple_designators"
    if any(char in raw for char in "+&=~|<>*"):
        return "其他", "mixed_text_separator"

    if MODEL_PATTERN.search(raw):
        return "芯片型号", "known_model_family"

    compact = re.sub(r"[^A-Za-z0-9]", "", raw)
    if (
        re.fullmatch(r"[A-Za-z]{2,8}\d[A-Za-z0-9]{2,}", compact)
        and "_" not in raw
        and len(compact) >= 6
    ):
        return "芯片型号", "model_like_alphanumeric"

    return "其他", "network_or_unclassified_text"


def rewrite_split(split: str, audit_rows: list[dict]) -> Counter:
    source = DATA_DIR / f"{split}_data.csv"
    rows = list(csv.DictReader(source.open("r", encoding="utf-8-sig", newline="")))
    counts = Counter()
    for row in rows:
        old = row.get("label", "")
        new = old
        reason = "existing_label"
        if old == "芯片":
            new, reason = classify_chip_text(row.get("text", ""))
        row["label"] = new
        row["label_id"] = LABEL_IDS[new]
        counts[new] += 1
        if old == "芯片":
            audit_rows.append({
                "split": split,
                "text": row.get("text", ""),
                "old_label": old,
                "new_label": new,
                "reason": reason,
            })
    with source.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["text", "label", "label_id"])
        writer.writeheader()
        writer.writerows(rows)

    fasttext_path = ROOT / "FastText" / f"fasttext_{split}.txt"
    with fasttext_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            text = str(row.get("text", "")).strip().lower()
            if text:
                handle.write(f"__label__{row['label']} {text}\n")
    return counts


def main() -> None:
    audit_rows: list[dict] = []
    for split in SPLITS:
        counts = rewrite_split(split, audit_rows)
        print(split, dict(counts))
    audit_path = ROOT / "FastText" / "fasttext_relabel_audit.csv"
    with audit_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["split", "text", "old_label", "new_label", "reason"],
        )
        writer.writeheader()
        writer.writerows(audit_rows)
    print("relabelled_chip_rows", len(audit_rows))
    print("audit", audit_path)


if __name__ == "__main__":
    main()
