"""原图单路分割结果转换与下游图像重建。"""

import cv2
import numpy as np
from .wire_preserving_masks import build_wire_preserving_masks


def extract_segmentation_results(results, class_names, source, class_conf_thresholds=None):
    """函数extract_segmentation_results：执行对应的数据处理逻辑。"""
    from .component_categories import base_category
    instances = []
    for result in results or []:
        if result.masks is None or result.boxes is None:
            continue
        boxes = result.boxes.xyxy.cpu().tolist()
        confidences = result.boxes.conf.cpu().tolist()
        classes = result.boxes.cls.cpu().tolist()
        for polygon, box, confidence, class_id in zip(
            result.masks.xy, boxes, confidences, classes
        ):
            class_id = int(class_id)
            if len(polygon) < 3:
                continue
            threshold = float((class_conf_thresholds or {}).get(class_id, 0.0))
            if float(confidence) < threshold:
                continue
            instances.append({
                "class_id": class_id,
                "class_name": base_category(class_names.get(class_id, f"class_{class_id}")),
                "source_class_id": class_id,
                "source_class_name": class_names.get(class_id, f"class_{class_id}"),
                "bbox_coords": tuple(int(value) for value in box),
                "mask_coords": np.asarray(polygon, dtype=np.int32).tolist(),
                "confidence": float(confidence),
                "segmentation_source": source,
            })
    return instances


def _instance_mask(instance, shape):
    mask = np.zeros(shape[:2], dtype=np.uint8)
    points = np.asarray(instance.get("mask_coords", []), dtype=np.int32)
    if points.ndim == 2 and len(points) >= 3:
        cv2.fillPoly(mask, [points], 255)
    return mask


def _text_mask(item, shape):
    mask = np.zeros(shape[:2], dtype=np.uint8)
    points = np.asarray(
        item.get("mask_polygon", item.get("polygon", [])), dtype=np.int32
    )
    if points.ndim == 2 and len(points) >= 3:
        cv2.fillPoly(mask, [points], 255)
    return mask


def rebuild_analysis_image(
    original_image,
    ocr_results,
    endpoint_mask,
    components,
    background_image,
    endpoint_components=None,
    diagnostics=None,
):
    """函数rebuild_analysis_image：执行对应的数据处理逻辑。"""
    remove_mask = endpoint_mask.copy()
    for item in ocr_results:
        if item.get("defer_mask") or item.get("mask_enabled") is False:
            continue
        remove_mask = cv2.bitwise_or(remove_mask, _text_mask(item, original_image.shape))
    for component in components or []:
        if component.get("class_name", component.get("category")) == "line":
            continue
        remove_mask = cv2.bitwise_or(remove_mask, _instance_mask(component, original_image.shape))
    body, _, leads, audit = build_wire_preserving_masks(
        original_image, [*(components or []), *(endpoint_components or [])])
    # Retain the detector's original ellipse/polygon geometry. The shared body
    # mask authorizes openings but does not expand the initial erasure region.
    remove_mask[(leads > 0) & (body == 0)] = 0
    if diagnostics is not None:
        diagnostics.update(audit)
    output = original_image.copy()
    output[remove_mask > 0] = background_image[remove_mask > 0]
    return output


def draw_final_components(original_image, components):
    """把最终融合后的实例统一绘制在原图上。"""
    canvas = original_image.copy()
    overlay = canvas.copy()
    palette = [
        (46, 204, 113), (52, 152, 219), (155, 89, 182),
        (241, 196, 15), (230, 126, 34), (231, 76, 60),
    ]
    for index, component in enumerate(components, start=1):
        class_id = int(component.get("class_id", 0))
        color = palette[class_id % len(palette)]
        points = np.asarray(component.get("mask_coords", []), dtype=np.int32)
        if points.ndim == 2 and len(points) >= 3:
            cv2.fillPoly(overlay, [points], color)
            cv2.polylines(canvas, [points], True, color, 2, cv2.LINE_AA)
        bbox = component.get("bbox_coords")
        if bbox and len(bbox) == 4:
            x1, y1, x2, y2 = map(int, bbox)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 1)
            label = f"{index}:{component.get('class_name', class_id)}"
            cv2.putText(
                canvas, label, (x1, max(12, y1 - 3)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1, cv2.LINE_AA,
            )
    return cv2.addWeighted(overlay, 0.22, canvas, 0.78, 0)
