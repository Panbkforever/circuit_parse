"""FastText 分类后处理，以及未接入当前主流程的历史距离兼容接口。

当前主流程只调用 apply_post_fasttext_tackle，再使用 chip_text_resolver 联合解析。
其它距离规则仅为兼容保留，不能把它们的阈值误认为当前引脚匹配算法的门槛。
"""
from pathlib import Path
import re
from typing import Any, Iterable, Mapping


# 仅对 FastText 输出的这三类改为“其它”；规则判定的器件类别不会被此步骤改动。
_FASTTEXT_COMPONENT_LABELS = {"电阻", "电容", "电感"}


def apply_post_fasttext_tackle(
    classification_results: Iterable[Mapping[str, Any] | None],
    record_path: str | Path | None = None,
) -> list[dict[str, Any] | None]:
    """复制类别记录，并纠正规则未确认的 FastText 三类结果；不生成日志文件。

    record_path 仅为旧调用方保留，当前不使用；None 记录按原顺序保留。
    """
    processed: list[dict[str, Any] | None] = []
    changes: list[str] = []
    for result in classification_results:
        if result is None:
            processed.append(None)
            continue
        item = dict(result)
        source = item.get("classification_source")
        label = item.get("predicted_label")
        if source == "fasttext" and label in _FASTTEXT_COMPONENT_LABELS:
            changes.append(f"fasttext{label}-->其它")
            item["predicted_label"] = "其它"
        processed.append(item)

    # 后处理日志文件已取消生成；changes 仅保留在内存中，供后处理流程完成分类更新。
    return processed


_PIN_NAME = "引脚名称"
_GROUND = "接地"
_PIN_DISTANCE_THRESHOLD = 0.45  # 历史接口：中心距离 / 芯片对角线，超限外部名称转为接地。


def _bbox_values(box: Any):
    if isinstance(box, Mapping):
        box = box.get("bbox_coords", box.get("bbox"))
    if box is None or len(box) != 4:
        return None
    return tuple(float(v) for v in box)


def apply_pin_name_distance_filter(
    classification_results: Iterable[Mapping[str, Any] | None],
    successful_text_results: Iterable[Mapping[str, Any]],
    chip_boxes: Iterable[Any] | None,
) -> list[dict[str, Any] | None]:
    """历史兼容接口：按归一化距离筛选引脚名称；当前主流程未调用。"""
    classification_list = list(classification_results)
    text_result_list = list(successful_text_results)
    boxes = [_bbox_values(box) for box in (chip_boxes or ())]
    boxes = [box for box in boxes if box is not None]
    processed: list[dict[str, Any] | None] = []
    for result, text_result in zip(classification_list, text_result_list):
        if result is None:
            processed.append(None)
            continue
        item = dict(result)
        if item.get("predicted_label") == _PIN_NAME and boxes:
            text_box = _bbox_values(text_result.get('bbox_coords'))
            if text_box is not None:
                tx = (text_box[0] + text_box[2]) / 2.0
                ty = (text_box[1] + text_box[3]) / 2.0
                inside = False
                nearest_ratio = float("inf")
                for chip in boxes:
                    x1, y1, x2, y2 = chip
                    # 即使中心位于芯片内部，也计算并保存距离，供分类输出查看。
                    if min(x1, x2) <= tx <= max(x1, x2) and min(y1, y2) <= ty <= max(y1, y2):
                        inside = True
                    cx = (x1 + x2) / 2.0
                    cy = (y1 + y2) / 2.0
                    diagonal = ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5
                    if diagonal > 0:
                        distance = ((tx - cx) ** 2 + (ty - cy) ** 2) ** 0.5
                        nearest_ratio = min(nearest_ratio, distance / diagonal)
                # 保存参与筛选的归一化距离；芯片框退化时不输出无穷值。
                item["pin_filter_distance"] = nearest_ratio if nearest_ratio != float("inf") else None
                if not inside and nearest_ratio > _PIN_DISTANCE_THRESHOLD:
                    item["predicted_label"] = _GROUND
                    item["text_role"] = _GROUND
        processed.append(item)
    # 保留输入中未参与当前筛选的分类结果
    processed.extend(
        dict(item) if item is not None else None
        for item in classification_list[len(processed):]
    )
    return processed


_OTHER_LABELS = {"其它", "其他"}
_OTHER_MODEL_MAX_DISTANCE = 0.1  # 历史接口：内部文本归一化中心距离小于 0.1 可竞争型号。
_OTHER_PIN_MIN_DISTANCE = 0.12  # 历史接口：内部“其它”文本转名称的严格距离下界。
_OTHER_PIN_MAX_DISTANCE = 0.45  # 历史接口：内部“其它”文本转名称的严格距离上界。


def _primary_chip_geometry(text_result, chip):
    """返回文本中心是否在主芯片内部，以及相对芯片对角线的归一化距离。"""
    text_box = _bbox_values(text_result.get('bbox_coords'))
    if text_box is None:
        return None
    tx = (text_box[0] + text_box[2]) / 2.0
    ty = (text_box[1] + text_box[3]) / 2.0
    x1, y1, x2, y2 = chip
    diagonal = ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5
    if diagonal <= 0:
        return None
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    distance = ((tx - cx) ** 2 + (ty - cy) ** 2) ** 0.5 / diagonal
    inside = min(x1, x2) <= tx <= max(x1, x2) and min(y1, y2) <= ty <= max(y1, y2)
    return inside, distance




# 只排除语义上明确不是型号的文本，避免距离规则误收引脚和图纸说明。
_MODEL_ANNOTATION_PATTERNS = (
    r"^top$", r"^top\s*view$", r"^bottom(?:\s*view)?$", r"^view$",
    r"^\(?pads?\s+not\s+visible\)?$", r"^port\s+hole$",
    r"^thermal(?:\s+pad)?$", r"^pad$", r"^device$",
    r"^flag\s*\d+$", r"^to\s+mcu$", r"^\d+\s+push$",
    r"^alert\s*\(\s*\d+\s*\)$", r"^op[- ]?amp\+?$",
)
_PIN_ANNOTATION_WORD_PATTERN = re.compile(
    r"\b(?:top|bottom|view|pad|pads|thermal|device|port|hole|push|alert|op[- ]?amp)\b",
    re.IGNORECASE,
)

_MODEL_PIN_PATTERN = re.compile(
    r"^(?:[AN]?V(?:CC|DD|SS|IN|OUT)\w*|P?GND\w*|"
    r"(?:SCL|SDA|SCLK|SDI|SDO|SCK|MOSI|MISO|CS|CSB|"
    r"EN|INT|TX|RX|GPIO|VCC|VDD|VSS|VOUT|VIN|RST|RESET|"
    r"PWDN|I2C|RLD|RF|IN|OUT|PH|FLAG|NC|NIC)"
    r"(?:[_/+-]?[A-Z0-9]+)*$)",
    re.IGNORECASE,
)
_MODEL_PACKAGE_PATTERN = re.compile(
    r"^(?:SOT|SOIC|TSSOP|QFN|DFN|BGA|LGA|WLCSP|MSOP)[-_]?\d",
    re.IGNORECASE,
)
_MODEL_MARKING_PATTERN = re.compile(r"^[A-Za-z]{1,3}[- ]\d{4,}$", re.IGNORECASE)


def _is_chip_model_candidate_text(text: Any) -> bool:
    """判断文本是否具备型号候选的基本语义特征。"""
    value = " ".join(str(text or "").strip().split())
    if not value:
        return False
    lower = value.lower().replace("µ", "u").replace("μ", "u")
    compact = re.sub(r"[^a-z0-9]", "", lower)
    if not compact or not any(ch.isalpha() for ch in compact):
        return False
    if any(re.fullmatch(pattern, lower, re.IGNORECASE) for pattern in _MODEL_ANNOTATION_PATTERNS):
        return False
    if _MODEL_PACKAGE_PATTERN.search(value) or _MODEL_MARKING_PATTERN.fullmatch(value):
        return False
    if re.fullmatch(r"\d{3,4}\s*[,x].*", lower):
        return False
    if _MODEL_PIN_PATTERN.fullmatch(compact):
        return False
    # 型号候选可以是数字字母组合，也可以是较短的纯字母型号；过短文本不参与候选。
    # 数字型和纯字母型型号都保留，短文本仍然不作为候选。
    if not any(ch.isdigit() for ch in compact) and len(compact) < 3:
        return False
    return len(compact) >= 3

def apply_chip_text_postprocessing(
    classification_results: Iterable[Mapping[str, Any] | None],
    successful_text_results: Iterable[Mapping[str, Any]],
    chip_boxes: Iterable[Any] | None,
    record_path: str | Path,
) -> list[dict[str, Any] | None]:
    """历史兼容接口：处理芯片内部文本，并保留经过语义保护的芯片型号候选。

    当前主流程已由 chip_text_resolver 接管，不执行本函数的中心距离分类逻辑。

    先对原始“芯片型号”执行最近距离保留；再把芯片内部、距离小于 0.1
    且不像引脚或说明文字的“其它”文本提升为型号候选。新增候选不再
    参与单一型号筛选，避免多个合法候选互相覆盖。
    """
    processed = [dict(item) if item is not None else None for item in classification_results]
    texts = list(successful_text_results)
    boxes = list(chip_boxes or ())
    chip = _bbox_values(boxes[0]) if boxes else None
    if chip is None:
        return processed

    changes: list[str] = []
    original_models: list[tuple[float, int]] = []
    valid_original_models: list[tuple[float, int]] = []

    # 第一阶段：原始芯片型号只保留最近的一条；明显的说明文本不参与竞争。
    for index, (item, text_result) in enumerate(zip(processed, texts)):
        if item is None or item.get("predicted_label") != "芯片型号":
            continue
        geometry = _primary_chip_geometry(text_result, chip)
        if geometry is None:
            continue
        _, distance = geometry
        text = text_result.get("extracted_content", str(text_result.get("data", "")))
        item["chip_model_distance"] = distance
        original_models.append((distance, index))
        if _is_chip_model_candidate_text(text):
            valid_original_models.append((distance, index))

    # 只有至少存在一个语义有效候选时才排除无效候选，避免把整张图的型号全部删掉。
    selection_pool = valid_original_models or original_models
    if selection_pool:
        _, keep_index = min(selection_pool)
        for distance, index in original_models:
            item = processed[index]
            text_result = texts[index]
            text = text_result.get("extracted_content", str(text_result.get("data", "")))
            if index == keep_index:
                item["chip_model_candidate"] = True
                continue
            item["predicted_label"] = "其它"
            item["text_role"] = "其它"
            item["chip_model_candidate"] = False
            changes.append(
                f"芯片型号-->其它, 文本: {text}, 文本框: "
                f"{text_result.get('bbox_coords')}, 距离: {distance:.6f}"
            )

    # 第二阶段：处理当前仍为“其它”的文本。
    for index, (item, text_result) in enumerate(zip(processed, texts)):
        if item is None or item.get("predicted_label") not in _OTHER_LABELS:
            continue
        geometry = _primary_chip_geometry(text_result, chip)
        if geometry is None:
            continue
        inside, distance = geometry
        if not inside:
            continue

        item["chip_model_distance"] = distance
        item["pin_filter_distance"] = distance
        text = text_result.get("extracted_content", str(text_result.get("data", "")))

        if distance < _OTHER_MODEL_MAX_DISTANCE and _is_chip_model_candidate_text(text):
            item["predicted_label"] = "芯片型号"
            item["text_role"] = "芯片型号"
            item["chip_model_candidate"] = True
            changes.append(
                f"其它-->芯片型号(候选), 文本: {text}, 文本框: "
                f"{text_result.get('bbox_coords')}, 距离: {distance:.6f}"
            )
        elif _OTHER_PIN_MIN_DISTANCE < distance < _OTHER_PIN_MAX_DISTANCE:
            item["predicted_label"] = _PIN_NAME
            item["text_role"] = _PIN_NAME
            changes.append(
                f"其它-->引脚名称, 文本: {text}, 文本框: "
                f"{text_result.get('bbox_coords')}, 距离: {distance:.6f}"
            )

    # 最后执行说明文字过滤，防止说明文本被前面的距离规则重新提升为型号或引脚名称。
    for item, text_result in zip(processed, texts):
        if item is None:
            continue
        text = text_result.get("extracted_content", str(text_result.get("data", "")))
        normalized = " ".join(str(text or "").strip().split())
        is_annotation = (
            any(re.fullmatch(pattern, normalized, re.IGNORECASE) for pattern in _MODEL_ANNOTATION_PATTERNS)
            or _PIN_ANNOTATION_WORD_PATTERN.search(normalized)
        )
        if is_annotation and item.get("predicted_label") in {_PIN_NAME, "芯片型号"}:
            old_label = item.get("predicted_label")
            item["predicted_label"] = "其它"
            item["text_role"] = "其它"
            item["chip_model_candidate"] = False
            changes.append(
                f"{old_label}-->其它(说明文本), 文本: {text}, 文本框: {text_result.get('bbox_coords')}"
            )

    if changes:
        path = Path(record_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as record:
            record.write("\n".join(changes) + "\n")
    return processed
