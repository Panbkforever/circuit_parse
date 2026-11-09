"""芯片文本绑定与兼容接口；几何判定和语义解析由 chip_text_resolver 负责。"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Mapping

from .chip_text_resolver import _box as _bbox, resolve_chip_texts


def _write(path: str | Path, lines: list[str]):
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("".join(lines), encoding="utf-8")


def match_chip_pins(successful_text_results, classification_results, chip_boxes, output_path):
    """兼容旧接口，只返回引脚关系；若还需要更新后的类别，请使用 resolve_chip_texts。"""
    return resolve_chip_texts(successful_text_results, classification_results,
                              chip_boxes, output_path)["pairs"]


def _chip_box(chip_boxes):
    """只选置信度最高的主芯片；纯坐标输入沿用调用方已确定的顺序。"""
    boxes = [b for b in (chip_boxes or []) if _bbox(b)]
    if boxes and isinstance(boxes[0], dict):
        boxes.sort(key=lambda b: float(b.get("confidence", b.get("conf", 0))), reverse=True)
    return _bbox(boxes[0]) if boxes else None


def _same_bbox(left: Any, right: Any) -> bool:
    """比较同一来源框；每个坐标差小于 1e-6 即视为浮点表示一致，而非近邻框。"""
    left_box = _bbox(left)
    right_box = _bbox(right)
    if left_box is None or right_box is None:
        return False
    return all(abs(a - b) < 1e-6 for a, b in zip(left_box, right_box))


def build_chip_pin_bindings(
    pin_matches: Iterable[Mapping[str, Any]],
    text_data: Iterable[Mapping[str, Any]],
    chip_boxes: Iterable[Any] | None,
    model_info: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """构建芯片型号和引脚文本与主芯片的绑定记录。"""
    texts = list(text_data)
    chip_box = _chip_box(chip_boxes)
    if chip_box is None:
        return []

    model_texts = [item for item in texts if item.get("category") == "芯片型号"]
    if model_info is not None:
        source_boxes = model_info.get("source_bboxes", [])
        # 型号来源可能包含只读数字片段，例如 LM + 3880。
        # 绑定全部被确认的真实来源，不能只保留类别为“芯片型号”的文本。
        model_texts = [item for item in texts
                       if any(_same_bbox(item.get("coord"), box) for box in source_boxes)]
    bindings: list[dict[str, Any]] = []
    for model in model_texts:
        bindings.append({
            "binding_type": "chip_model",
            "component_category": "chip",
            "chip_bbox": tuple(int(round(v)) for v in chip_box),
            "text": model.get("text", ""),
            "text_bbox": model.get("coord"),
            "confirmed_model": model_info.get("primary_model") if model_info else model.get("text", ""),
        })

    for pair in pin_matches:
        bindings.append({
            "binding_type": "chip_pin",
            "component_category": "chip",
            "chip_bbox": tuple(int(round(v)) for v in chip_box),
            "pin_no": pair.get("pin_no"),
            "pin_name": pair.get("pin_name"),
            "pin_no_bbox": pair.get("pin_no_bbox"),
            "pin_name_bbox": pair.get("pin_name_bbox"),
            "pin_name_source_bboxes": pair.get("pin_name_source_bboxes", []),
            "pin_name_source_ids": pair.get("pin_name_source_ids", []),
            "distance": pair.get("distance"),
            "method": pair.get("method"),
            "score": pair.get("score"),
            "coordinate_scope": pair.get("coordinate_scope"),
            "declared_pin_numbers": pair.get("declared_pin_numbers", []),
        })
    return bindings


def attach_chip_pin_bindings_to_matches(
    matches: list[dict[str, Any]],
    text_data: Iterable[Mapping[str, Any]],
    bindings: Iterable[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """把芯片型号和引脚文本追加到主芯片的匹配记录中。"""
    chip_match = next(
        (item for item in matches if item.get("component", {}).get("category") == "chip"),
        None,
    )
    if chip_match is None:
        return matches

    texts = list(text_data)
    attached_keys = {
        (tuple(item.get("coord", ())), item.get("text"))
        for item in chip_match.setdefault("matched_texts", [])
    }

    def add_text(box, text, extra):
        if box is None:
            return
        source = next(
            (item for item in texts if _same_bbox(item.get("coord"), box)),
            None,
        )
        if source is None:
            return
        item = dict(source)
        item.update(extra)
        key = (tuple(item.get("coord", ())), item.get("text"))
        if key not in attached_keys:
            if extra.get("binding_type") == "chip_pin":
                item["bound_pin_relations"] = [{"pin_no":extra["pin_no"],"pin_name":extra["pin_name"]}]
            chip_match["matched_texts"].append(item)
            attached_keys.add(key)
        elif extra.get("binding_type") == "chip_pin":
            existing = next(item for item in chip_match["matched_texts"]
                            if (tuple(item.get("coord",())),item.get("text")) == key)
            relation = {"pin_no":extra["pin_no"],"pin_name":extra["pin_name"]}
            relations = existing.setdefault("bound_pin_relations",[])
            if relation not in relations:
                relations.append(relation)
            if extra.get("coordinate_scope"):
                existing["coordinate_scope"] = extra["coordinate_scope"]

    for binding in bindings:
        if binding.get("binding_type") == "chip_model":
            add_text(
                binding.get("text_bbox"),
                binding.get("text"),
                {"binding_type": "chip_model", "bound_component": "chip",
                 "confirmed_model": binding.get("confirmed_model")},
            )
        elif binding.get("binding_type") == "chip_pin":
            pin_info = {
                "binding_type": "chip_pin",
                "bound_component": "chip",
                "pin_no": binding.get("pin_no"),
                "pin_name": binding.get("pin_name"),
                "pin_match_distance": binding.get("distance"),
                "pin_match_method": binding.get("method"),
                "coordinate_scope": binding.get("coordinate_scope"),
            }
            add_text(binding.get("pin_no_bbox"), str(binding.get("pin_no", "")), pin_info)
            source_boxes = binding.get("pin_name_source_bboxes") or [binding.get("pin_name_bbox")]
            for source_box in source_boxes:
                add_text(source_box, str(binding.get("pin_name", "")), pin_info)
    return matches


def write_chip_pin_bindings(bindings: Iterable[Mapping[str, Any]], output_path: str | Path) -> None:
    """把芯片型号和引脚绑定结果写入人工查看文件。"""
    lines = []
    for binding in bindings:
        if binding.get("binding_type") == "chip_model":
            lines.append(
                f"component: chip, chip_model: {binding.get('confirmed_model') or binding.get('text')}, "
                f"text_bbox: {binding.get('text_bbox')}\n"
            )
        else:
            lines.append(
                f"component: chip, pin_no: {binding.get('pin_no')}, "
                f"pin_name: {binding.get('pin_name')}, "
                f"pin_no_bbox: {binding.get('pin_no_bbox')}, "
                f"pin_name_bbox: {binding.get('pin_name_bbox')}, "
                f"distance: {binding.get('distance')}\n"
            )
    _write(Path(output_path) / "match" / "chip_pin_binding.txt", lines)


def exclude_chip_bound_texts(
    text_data: Iterable[Mapping[str, Any]],
    bindings: Iterable[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """从通用器件匹配输入中排除已经绑定到芯片的文本。"""
    reserved_boxes = []
    for binding in bindings:
        if binding.get("binding_type") == "chip_model":
            reserved_boxes.append(binding.get("text_bbox"))
        elif binding.get("binding_type") == "chip_pin":
            reserved_boxes.extend([
                binding.get("pin_no_bbox"),
                binding.get("pin_name_bbox"),
            ])
            reserved_boxes.extend(binding.get("pin_name_source_bboxes", []))
    result = []
    for item in text_data:
        if any(_same_bbox(item.get("coord"), box) for box in reserved_boxes):
            continue
        result.append(dict(item))
    return result
