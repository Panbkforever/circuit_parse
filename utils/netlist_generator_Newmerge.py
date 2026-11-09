"""模块说明：netlist_generator_Newmerge相关处理逻辑。"""

from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np


Direction = str
Point = Tuple[int, int]


def _bbox_direction(bbox: Sequence[float]) -> Direction:
    """函数_bbox_direction：执行对应的数据处理逻辑。"""
    if not bbox or len(bbox) < 4:
        return "NULL"
    width = abs(float(bbox[2]) - float(bbox[0]))
    height = abs(float(bbox[3]) - float(bbox[1]))
    if width > height:
        return "H"
    if height > width:
        return "V"
    return "NULL"


def _safe_capacitor_direction(
    bbox: Sequence[float],
    original_image,
    *,
    ambiguity_ratio: float = 1.35,
    evidence_margin: float = 0.20,
) -> Optional[Direction]:
    """函数_safe_capacitor_direction：执行对应的数据处理逻辑。"""
    if original_image is None or not hasattr(original_image, "shape"):
        return None
    if len(original_image.shape) < 2 or not bbox or len(bbox) < 4:
        return None

    image_h, image_w = original_image.shape[:2]
    x1, y1, x2, y2 = (int(round(value)) for value in bbox[:4])
    x1, x2 = sorted((max(0, min(x1, image_w)), max(0, min(x2, image_w))))
    y1, y2 = sorted((max(0, min(y1, image_h)), max(0, min(y2, image_h))))
    if x2 - x1 < 5 or y2 - y1 < 5:
        return None

    width = x2 - x1
    height = y2 - y1
    ratio = max(width, height) / max(1.0, min(width, height))
    if ratio > ambiguity_ratio:
        return None

    roi = original_image[y1:y2, x1:x2]
    if roi.size == 0:
        return None

    try:
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.ndim == 3 else roi
        _, foreground = cv2.threshold(
            gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )
    except (cv2.error, TypeError, ValueError):
        return None

    occupancy = float(np.count_nonzero(foreground)) / float(foreground.size)
    if occupancy < 0.01 or occupancy > 0.70:
        return None

    roi_h, roi_w = foreground.shape
    center_y, center_x = roi_h // 2, roi_w // 2

    def empty_run(dx: int, dy: int) -> int:
        distance = 0
        x, y = center_x + dx, center_y + dy
        while 0 <= x < roi_w and 0 <= y < roi_h:
            if foreground[y, x] != 0:
                break
            distance += 1
            x += dx
            y += dy
        return distance

    horizontal_gap = empty_run(-1, 0) + empty_run(1, 0)
    vertical_gap = empty_run(0, -1) + empty_run(0, 1)
    scale = max(horizontal_gap, vertical_gap)
    if scale <= 0:
        return None

    margin = abs(horizontal_gap - vertical_gap) / float(scale)
    if margin < evidence_margin:
        return None

    # 返回当前处理结果
    # 返回当前处理结果
    return "V" if horizontal_gap > vertical_gap else "H"


def infer_component_direction(
    category: str,
    bbox: Sequence[float],
    original_image=None,
) -> Direction:
    """函数infer_component_direction：执行对应的数据处理逻辑。"""
    if category == "ground":
        return "V"
    if category in {"chip", "line_connector"}:
        return "NULL"

    bbox_direction = _bbox_direction(bbox)
    if category != "capacitor":
        return bbox_direction

    image_direction = _safe_capacitor_direction(bbox, original_image)
    return image_direction if image_direction in {"H", "V"} else bbox_direction


def _point_key(point) -> Optional[Point]:
    if point is None or len(point) < 2:
        return None
    try:
        return int(round(float(point[0]))), int(round(float(point[1])))
    except (TypeError, ValueError):
        return None


def optimize_path_safely(
    path: List[Tuple],
    start_point: Tuple,
    end_point: Tuple,
) -> List[Tuple]:
    """函数optimize_path_safely：执行对应的数据处理逻辑。"""
    if not path:
        return path

    deduplicated = []
    previous_key = None
    for point in path:
        key = _point_key(point)
        if key is None:
            return path
        if not deduplicated or key != previous_key:
            deduplicated.append(point)
            previous_key = key

    if len(deduplicated) < 2:
        return deduplicated

    start_key = _point_key(start_point)
    end_key = _point_key(end_point)
    if start_key is None or end_key is None:
        return deduplicated

    path_keys = [_point_key(point) for point in deduplicated]
    try:
        start_index = path_keys.index(start_key)
        end_index = path_keys.index(end_key)
    except ValueError:
        return deduplicated

    if start_index <= end_index:
        trimmed = deduplicated[start_index:end_index + 1]
    else:
        trimmed = list(reversed(deduplicated[end_index:start_index + 1]))

    return trimmed if len(trimmed) >= 2 else deduplicated
