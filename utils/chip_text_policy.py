"""保留芯片说明文本的归属及展示信息，但禁止它们作为下游处理证据。"""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
import unicodedata


def chip_collection_only_reason(text):
    """按完整文本保守识别说明文字，不做子串匹配，也不按属性类别一刀切。

    A、1、NC、GPIO1 及 'Pin 1: VDD' 属于有效候选，不视为说明或符号噪声。
    单字符过滤只针对 Unicode 标点/符号类别；数字和字母不在此列。
    先做字符规范化并去掉空白，因此大小写、全角及空白差异不影响说明匹配。
    """
    normalized = unicodedata.normalize("NFKC", str(text or "")).strip()
    compact = re.sub(r"\s+", "", normalized)
    if len(compact) == 1 and unicodedata.category(compact).startswith(("P", "S")):
        return "single_symbol"
    phrase = compact.casefold().strip("()（）.!！?？")
    if phrase in {"topview", "bottomview", "sideview", "padnotvisible", "padsnotvisible",
                  "device", "indicator"} or re.fullmatch(r"pin\d+(?:indicator)?", phrase):
        return "chip_annotation"
    return None


def is_collection_only(record):
    """任一仅收纳标记生效即禁止处理；布尔字段必须为真正的 True。"""
    return (record.get("exclude_from_downstream") is True or
            record.get("processing_status") == "collection_only")


def mark_chip_collected_text(record):
    """在副本上增加状态与原因，不修改原始 OCR 文本记录。"""
    result = dict(record)
    reason = chip_collection_only_reason(record.get("text", ""))
    if reason:
        result.update(processing_status="collection_only", exclude_from_downstream=True,
                      exclusion_reason=reason)
    return result


def _bbox_key(record):
    value = record.get("coord", record.get("bbox_coords", record.get("bbox")))
    try:
        box = tuple(float(v) for v in value)
    except (TypeError, ValueError):
        return None
    if len(box) != 4 or not all(math.isfinite(v) for v in box):
        return None
    # 通过来源坐标关联原始 OCR，不按文本内容删除，避免误伤其它位置的同名文本。
    # 保留 6 位小数用于消除微小浮点表示差异；这里不是像素级坐标取整。
    return tuple(round(v, 6) for v in box)


def filter_processing_texts(records, excluded_boxes=()):
    """返回可处理记录；同时排除显式标记和来源坐标命中的记录。"""
    excluded = set(excluded_boxes)
    return [record for record in records if not is_collection_only(record) and
            (_bbox_key(record) is None or _bbox_key(record) not in excluded)]


def prepare_downstream_text_inputs(text_results, matches):
    """生成下游过滤视图，不修改原始 OCR 或供保存、展示的芯片归属记录。"""
    excluded = {_bbox_key(text) for match in matches
                for text in match.get("matched_texts", []) if is_collection_only(text)}
    excluded.discard(None)
    semantic_matches = [dict(match, matched_texts=filter_processing_texts(
        match.get("matched_texts", []), excluded)) for match in matches]
    return filter_processing_texts(text_results, excluded), semantic_matches


def write_chip_collected_texts(matches, output_path):
    """保存仅收纳文本的原文、真实来源坐标、芯片框及过滤原因；无记录时写空列表。"""
    records = [dict(text, chip_bbox=match["component"].get("bbox"))
               for match in matches if match.get("component", {}).get("category") == "chip"
               for text in match.get("matched_texts", []) if is_collection_only(text)]
    folder = Path(output_path) / "match"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "chip_collected_texts.json"
    path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
