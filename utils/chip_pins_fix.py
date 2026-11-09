"""模块说明：chip_pins_fix相关处理逻辑。"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Sequence, Tuple

import cv2
import numpy as np


BBox = Tuple[int, int, int, int]


class ChipPinsFixer:
    """类ChipPinsFixer：负责实现相关处理逻辑。"""

    def __init__(self, confidence_threshold: float = 0.45):
        self.confidence_threshold = float(confidence_threshold)

    @staticmethod
    def select_primary_chip(segmentation_items) -> Dict[str, Any] | None:
        """函数select_primary_chip：执行对应的数据处理逻辑。"""
        chips = [
            item
            for item in (segmentation_items or [])
            if item.get("class_name") == "chip" and item.get("bbox_coords")
        ]
        if not chips:
            return None
        return max(chips, key=lambda item: float(item.get("confidence", 0.0)))

    @classmethod
    def select_primary_chip_box(cls, segmentation_items) -> List[BBox]:
        """函数select_primary_chip_box：执行对应的数据处理逻辑。"""
        best = cls.select_primary_chip(segmentation_items)
        if best is None:
            return []
        box = best.get("bbox_coords")
        return [tuple(int(round(float(value))) for value in box)]

    @classmethod
    def keep_primary_chip_instance(cls, segmentation_items) -> List[Dict[str, Any]]:
        """函数keep_primary_chip_instance：执行对应的数据处理逻辑。"""
        items = list(segmentation_items or [])
        best = cls.select_primary_chip(items)
        if best is None:
            return items
        return [
            item
            for item in items
            if item.get("class_name") != "chip" or item is best
        ]

    @staticmethod
    def _normalize_box(box: Sequence[float], image_shape) -> BBox | None:
        if box is None or len(box) != 4:
            return None
        height, width = image_shape[:2]
        x1, y1, x2, y2 = (int(round(float(value))) for value in box)
        x1, x2 = sorted((max(0, x1), min(width, x2)))
        y1, y2 = sorted((max(0, y1), min(height, y2)))
        if x2 - x1 < 8 or y2 - y1 < 8:
            return None
        return x1, y1, x2, y2

    @staticmethod
    def _center(box: Sequence[float]) -> Tuple[float, float]:
        return (float(box[0] + box[2]) / 2.0, float(box[1] + box[3]) / 2.0)

    @classmethod
    def _result_belongs_to_pad(cls, result: Dict[str, Any], pad_box: BBox) -> bool:
        box = result.get("bbox_coords")
        if box is None or len(box) != 4:
            return False
        center_x, center_y = cls._center(box)
        x1, y1, x2, y2 = pad_box
        margin_x = max(2.0, 0.08 * (x2 - x1))
        margin_y = max(2.0, 0.08 * (y2 - y1))
        return (
            x1 - margin_x <= center_x <= x2 + margin_x
            and y1 - margin_y <= center_y <= y2 + margin_y
        )

    @classmethod
    def _result_intersects_pad(cls, result: Dict[str, Any], pad_box: BBox) -> bool:
        """函数_result_intersects_pad：执行对应的数据处理逻辑。"""
        box = result.get("bbox_coords")
        if box is None or len(box) != 4:
            return False
        result_box = tuple(int(round(float(value))) for value in box)
        if cls._result_belongs_to_pad(result, pad_box):
            return True
        pad_center_x, pad_center_y = cls._center(pad_box)
        if (
            result_box[0] <= pad_center_x <= result_box[2]
            and result_box[1] <= pad_center_y <= result_box[3]
        ):
            return True
        x1 = max(result_box[0], pad_box[0])
        y1 = max(result_box[1], pad_box[1])
        x2 = min(result_box[2], pad_box[2])
        y2 = min(result_box[3], pad_box[3])
        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        if intersection <= 0:
            return False
        result_area = max(
            1, (result_box[2] - result_box[0]) * (result_box[3] - result_box[1])
        )
        pad_area = max(1, (pad_box[2] - pad_box[0]) * (pad_box[3] - pad_box[1]))
        return intersection / float(min(result_area, pad_area)) >= 0.10

    @staticmethod
    def _numeric_text(text: Any) -> int | None:
        value = str(text or "").strip()
        if not re.fullmatch(r"\d{1,2}", value):
            return None
        number = int(value)
        return number if 1 <= number <= 64 else None

    @staticmethod
    def _decoded_numeric_text(text: Any) -> int | None:
        """函数_decoded_numeric_text：执行对应的数据处理逻辑。"""
        value = str(text or "").strip()
        if not value or any(character.isalpha() for character in value):
            return None
        allowed_punctuation = set(" \t\r\n.,:;()[]{}|/_-+\\'\"`")
        if any(
            not character.isdigit() and character not in allowed_punctuation
            for character in value
        ):
            return None
        digit_groups = re.findall(r"\d+", value)
        if len(digit_groups) != 1 or len(digit_groups[0]) > 2:
            return None
        number = int(digit_groups[0])
        return number if 1 <= number <= 64 else None

    @staticmethod
    def _deduplicate_boxes(boxes: Iterable[BBox]) -> List[BBox]:
        kept: List[BBox] = []
        for box in sorted(boxes, key=lambda item: (item[1], item[0])):
            center_x, center_y = ChipPinsFixer._center(box)
            duplicate = False
            for other in kept:
                other_x, other_y = ChipPinsFixer._center(other)
                tolerance_x = 0.25 * min(box[2] - box[0], other[2] - other[0])
                tolerance_y = 0.25 * min(box[3] - box[1], other[3] - other[1])
                if abs(center_x - other_x) <= tolerance_x and abs(center_y - other_y) <= tolerance_y:
                    duplicate = True
                    break
            if not duplicate:
                kept.append(box)
        return kept

    def detect_pad_boxes(self, image: np.ndarray, chip_box: Sequence[float]) -> List[Dict[str, Any]]:
        """函数detect_pad_boxes：执行对应的数据处理逻辑。"""
        normalized = self._normalize_box(chip_box, image.shape)
        if normalized is None:
            return []
        chip_x1, chip_y1, chip_x2, chip_y2 = normalized
        gray = cv2.cvtColor(
            image[chip_y1:chip_y2, chip_x1:chip_x2], cv2.COLOR_BGR2GRAY
        )
        chip_height, chip_width = gray.shape
        center = gray[
            chip_height // 4 : 3 * chip_height // 4,
            chip_width // 4 : 3 * chip_width // 4,
        ]
        background = float(np.median(center))

        # 处理芯片、引脚或端点信息
        # 处理芯片、引脚或端点信息
        if background < 120.0 or background > 225.0:
            return []

        threshold = min(245, max(170, int(round(background + 22.0))))
        mask = np.where(gray >= threshold, 255, 0).astype(np.uint8)
        mask = cv2.morphologyEx(
            mask, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8)
        )
        count, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        chip_area = float(chip_width * chip_height)
        horizontal: List[BBox] = []
        vertical: List[BBox] = []

        for component_index in range(1, count):
            x, y, width, height, area = (
                int(value) for value in stats[component_index]
            )
            if width <= 0 or height <= 0:
                continue
            fill_ratio = area / float(width * height)
            if not (0.003 * chip_area <= area <= 0.08 * chip_area):
                continue
            if fill_ratio < 0.55:
                continue
            aspect = width / float(height)
            center_x = x + width / 2.0
            center_y = y + height / 2.0
            absolute_box = (
                chip_x1 + x,
                chip_y1 + y,
                chip_x1 + x + width,
                chip_y1 + y + height,
            )
            if (
                1.35 <= aspect <= 3.2
                and 0.10 * chip_width <= width <= 0.28 * chip_width
                and 0.06 * chip_height <= height <= 0.18 * chip_height
                and (center_x <= 0.40 * chip_width or center_x >= 0.60 * chip_width)
            ):
                horizontal.append(absolute_box)
            elif (
                1.35 <= 1.0 / max(aspect, 1e-6) <= 3.2
                and 0.05 * chip_width <= width <= 0.16 * chip_width
                and 0.15 * chip_height <= height <= 0.32 * chip_height
                and (center_y <= 0.40 * chip_height or center_y >= 0.60 * chip_height)
            ):
                vertical.append(absolute_box)

        horizontal = self._deduplicate_boxes(horizontal)
        vertical = self._deduplicate_boxes(vertical)
        chip_center_x = (chip_x1 + chip_x2) / 2.0
        chip_center_y = (chip_y1 + chip_y2) / 2.0
        left = [box for box in horizontal if self._center(box)[0] < chip_center_x]
        right = [box for box in horizontal if self._center(box)[0] >= chip_center_x]
        top = [box for box in vertical if self._center(box)[1] < chip_center_y]
        bottom = [box for box in vertical if self._center(box)[1] >= chip_center_y]

        left.sort(key=lambda box: self._center(box)[1])
        right.sort(key=lambda box: self._center(box)[1])
        top.sort(key=lambda box: self._center(box)[0])
        bottom.sort(key=lambda box: self._center(box)[0])

        # 根据条件进行判断
        # 根据条件进行判断
        # 根据条件进行判断
        if len(left) == 3 and len(right) == 4 and len(top) == 3 and len(bottom) == 3:
            centers_y = [self._center(box)[1] for box in left]
            spacings = np.diff(centers_y)
            if len(spacings) == 2 and max(spacings) <= 1.35 * min(spacings):
                spacing = float(np.median(spacings))
                widths = [box[2] - box[0] for box in left + right]
                heights = [box[3] - box[1] for box in left + right]
                inferred_width = int(round(float(np.median(widths))))
                inferred_height = int(round(float(np.median(heights))))
                inferred_center_x = float(np.median([self._center(box)[0] for box in left]))
                # 处理检测框坐标和空间位置
                # 处理检测框坐标和空间位置
                # 处理检测框坐标和空间位置
                inferred_center_y = self._center(right[0])[1]
                inferred = (
                    int(round(inferred_center_x - inferred_width / 2.0)),
                    int(round(inferred_center_y - inferred_height / 2.0)),
                    int(round(inferred_center_x + inferred_width / 2.0)),
                    int(round(inferred_center_y + inferred_height / 2.0)),
                )
                if (
                    chip_y1 <= inferred[1] < inferred[3] <= chip_y2
                    and chip_x1 <= inferred[0] < inferred[2] <= chip_x2
                ):
                    left.insert(0, inferred)

        if not (len(left) == 4 and len(right) == 4 and len(top) == 3 and len(bottom) == 3):
            return []

        ordered: List[Tuple[int, str, BBox]] = []
        ordered.extend((index, "left", box) for index, box in enumerate(left, start=1))
        ordered.extend((index, "bottom", box) for index, box in enumerate(bottom, start=5))
        ordered.extend(
            (index, "right", box)
            for index, box in enumerate(reversed(right), start=8)
        )
        ordered.extend(
            (index, "top", box)
            for index, box in enumerate(reversed(top), start=12)
        )
        return [
            {
                "expected_pin": pin_number,
                "side": side,
                "bbox": box,
                "family": "gray-14",
            }
            for pin_number, side, box in ordered
        ]

    def detect_dashed_pin_boxes(
        self, image: np.ndarray, chip_box: Sequence[float]
    ) -> List[Dict[str, Any]]:
        """函数detect_dashed_pin_boxes：执行对应的数据处理逻辑。"""
        normalized = self._normalize_box(chip_box, image.shape)
        if normalized is None:
            return []
        chip_x1, chip_y1, chip_x2, chip_y2 = normalized
        gray = cv2.cvtColor(
            image[chip_y1:chip_y2, chip_x1:chip_x2], cv2.COLOR_BGR2GRAY
        )
        chip_height, chip_width = gray.shape
        center = gray[
            chip_height // 4 : 3 * chip_height // 4,
            chip_width // 4 : 3 * chip_width // 4,
        ]
        # 处理检测框坐标和空间位置
        # 处理检测框坐标和空间位置
        # 处理检测框坐标和空间位置
        if float(np.median(center)) < 230.0:
            return []
        dark = np.where(gray < 180, 255, 0).astype(np.uint8)
        kernel_size = max(3, int(round(min(chip_width, chip_height) * 0.018)))
        if kernel_size % 2 == 0:
            kernel_size += 1
        closed = cv2.morphologyEx(
            dark,
            cv2.MORPH_CLOSE,
            np.ones((kernel_size, kernel_size), dtype=np.uint8),
        )
        cavities = cv2.bitwise_not(closed)
        count, _, stats, _ = cv2.connectedComponentsWithStats(cavities, 8)
        cavity_boxes: List[BBox] = []
        for component_index in range(1, count):
            x, y, width, height, area = (
                int(value) for value in stats[component_index]
            )
            if not (
                0.055 * chip_width <= width <= 0.13 * chip_width
                and 0.055 * chip_height <= height <= 0.13 * chip_height
            ):
                continue
            aspect = width / float(height)
            fill_ratio = area / float(width * height)
            if not (0.72 <= aspect <= 1.38 and fill_ratio >= 0.55):
                continue
            cavity_boxes.append(
                (
                    chip_x1 + x,
                    chip_y1 + y,
                    chip_x1 + x + width,
                    chip_y1 + y + height,
                )
            )

        cavity_boxes = self._deduplicate_boxes(cavity_boxes)
        chip_center_x = (chip_x1 + chip_x2) / 2.0
        left = [
            box
            for box in cavity_boxes
            if self._center(box)[0] < chip_x1 + 0.35 * chip_width
        ]
        right = [
            box
            for box in cavity_boxes
            if self._center(box)[0] > chip_x1 + 0.65 * chip_width
        ]
        top_center = [
            box
            for box in cavity_boxes
            if abs(self._center(box)[0] - chip_center_x) <= 0.15 * chip_width
            and self._center(box)[1] <= chip_y1 + 0.30 * chip_height
        ]
        left.sort(key=lambda box: self._center(box)[1])
        right.sort(key=lambda box: self._center(box)[1])
        top_center.sort(key=lambda box: self._center(box)[1])
        if not (len(left) == 4 and len(right) == 4 and len(top_center) == 1):
            return []

        # 处理检测框坐标和空间位置
        # 处理检测框坐标和空间位置
        left_y = np.array([self._center(box)[1] for box in left])
        right_y = np.array([self._center(box)[1] for box in right])
        left_gaps = np.diff(left_y)
        right_gaps = np.diff(right_y)
        if (
            np.min(left_gaps) < 0.12 * chip_height
            or np.max(left_gaps) > 0.30 * chip_height
            or np.min(right_gaps) < 0.12 * chip_height
            or np.max(right_gaps) > 0.30 * chip_height
            or np.max(np.abs(left_y - right_y)) > 0.06 * chip_height
        ):
            return []

        ordered: List[Tuple[int, str, BBox]] = []
        ordered.extend(
            (index, "dashed-right", box)
            for index, box in enumerate(right, start=1)
        )
        ordered.extend(
            (index, "dashed-left", box)
            for index, box in enumerate(reversed(left), start=5)
        )
        ordered.append((9, "dashed-top", top_center[0]))

        frame_padding = max(3, int(round(min(chip_width, chip_height) * 0.02)))
        pads = []
        for pin_number, side, cavity_box in ordered:
            x1, y1, x2, y2 = cavity_box
            outer_box = (
                max(chip_x1, x1 - frame_padding),
                max(chip_y1, y1 - frame_padding),
                min(chip_x2, x2 + frame_padding),
                min(chip_y2, y2 + frame_padding),
            )
            pads.append(
                {
                    "expected_pin": pin_number,
                    "side": side,
                    "bbox": outer_box,
                    "crop_bbox": cavity_box,
                    "family": "dashed-9",
                }
            )
        return pads

    @staticmethod
    def _box_iou(first: BBox, second: BBox) -> float:
        x1 = max(first[0], second[0])
        y1 = max(first[1], second[1])
        x2 = min(first[2], second[2])
        y2 = min(first[3], second[3])
        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        if intersection <= 0:
            return 0.0
        first_area = max(1, (first[2] - first[0]) * (first[3] - first[1]))
        second_area = max(1, (second[2] - second[0]) * (second[3] - second[1]))
        return intersection / float(first_area + second_area - intersection)

    def _merge_generic_candidates(self, candidates):
        kept = []
        for candidate in sorted(
            candidates, key=lambda item: float(item.get("frame_score", 0.0)), reverse=True
        ):
            box = candidate["bbox"]
            center_x, center_y = self._center(box)
            duplicate = False
            for other in kept:
                other_box = other["bbox"]
                other_x, other_y = self._center(other_box)
                tolerance_x = 0.35 * min(box[2] - box[0], other_box[2] - other_box[0])
                tolerance_y = 0.35 * min(box[3] - box[1], other_box[3] - other_box[1])
                if (
                    self._box_iou(box, other_box) >= 0.05
                    or (
                        abs(center_x - other_x) <= tolerance_x
                        and abs(center_y - other_y) <= tolerance_y
                    )
                ):
                    other["bbox"] = (
                        min(box[0], other_box[0]),
                        min(box[1], other_box[1]),
                        max(box[2], other_box[2]),
                        max(box[3], other_box[3]),
                    )
                    crop_box = candidate.get("crop_bbox", box)
                    other_crop = other.get("crop_bbox", other_box)
                    other["crop_bbox"] = (
                        min(crop_box[0], other_crop[0]),
                        min(crop_box[1], other_crop[1]),
                        max(crop_box[2], other_crop[2]),
                        max(crop_box[3], other_crop[3]),
                    )
                    other["frame_score"] = max(
                        float(candidate.get("frame_score", 0.0)),
                        float(other.get("frame_score", 0.0)),
                    )
                    duplicate = True
                    break
            if not duplicate:
                kept.append(candidate)
        return kept

    @staticmethod
    def _frame_evidence(gray: np.ndarray, local_box: BBox) -> float:
        x1, y1, x2, y2 = local_box
        crop = gray[y1:y2, x1:x2]
        if crop.size == 0 or min(crop.shape[:2]) < 6:
            return 0.0
        edges = cv2.Canny(crop, 45, 135)
        band = max(1, int(round(min(crop.shape[:2]) * 0.20)))
        border = np.zeros_like(edges, dtype=np.uint8)
        border[:band, :] = 1
        border[-band:, :] = 1
        border[:, :band] = 1
        border[:, -band:] = 1
        return float(np.count_nonzero(edges[border > 0])) / float(np.count_nonzero(border))

    def _infer_missing_side_slots(
        self,
        gray: np.ndarray,
        candidates: List[Dict[str, Any]],
        side: str,
        chip_box: BBox,
    ) -> List[Dict[str, Any]]:
        if len(candidates) < 3:
            return candidates
        horizontal_axis = side in {"top", "bottom"}
        candidates = sorted(
            candidates,
            key=lambda item: self._center(item["bbox"])[0 if horizontal_axis else 1],
        )
        coordinates = np.array(
            [self._center(item["bbox"])[0 if horizontal_axis else 1] for item in candidates],
            dtype=np.float32,
        )
        gaps = np.diff(coordinates)
        if len(gaps) < 2 or float(np.min(gaps)) <= 1.0:
            return candidates
        base_pool = np.sort(gaps)[: max(1, int(np.ceil(len(gaps) * 0.60)))]
        spacing = float(np.median(base_pool))
        if spacing <= 1.0:
            return candidates
        widths = [item["bbox"][2] - item["bbox"][0] for item in candidates]
        heights = [item["bbox"][3] - item["bbox"][1] for item in candidates]
        median_width = int(round(float(np.median(widths))))
        median_height = int(round(float(np.median(heights))))
        chip_x1, chip_y1, _, _ = chip_box
        inferred = []
        for index, gap in enumerate(gaps):
            missing_count = int(round(float(gap) / spacing)) - 1
            if missing_count <= 0 or missing_count > 3:
                continue
            if abs(float(gap) - spacing * (missing_count + 1)) > 0.28 * spacing:
                continue
            first_x, first_y = self._center(candidates[index]["bbox"])
            second_x, second_y = self._center(candidates[index + 1]["bbox"])
            for offset in range(1, missing_count + 1):
                fraction = offset / float(missing_count + 1)
                center_x = first_x + fraction * (second_x - first_x)
                center_y = first_y + fraction * (second_y - first_y)
                box = (
                    int(round(center_x - median_width / 2.0)),
                    int(round(center_y - median_height / 2.0)),
                    int(round(center_x + median_width / 2.0)),
                    int(round(center_y + median_height / 2.0)),
                )
                local_box = (
                    box[0] - chip_x1,
                    box[1] - chip_y1,
                    box[2] - chip_x1,
                    box[3] - chip_y1,
                )
                evidence = self._frame_evidence(gray, local_box)
                if evidence < 0.035:
                    continue
                inset_x = max(1, int(round(median_width * 0.12)))
                inset_y = max(1, int(round(median_height * 0.12)))
                inferred.append(
                    {
                        "bbox": box,
                        "crop_bbox": (
                            box[0] + inset_x,
                            box[1] + inset_y,
                            box[2] - inset_x,
                            box[3] - inset_y,
                        ),
                        "side": f"generic-{side}",
                        "family": "generic-cpsat",
                        "chip_bbox": chip_box,
                        "coordinate_source": "inferred",
                        "frame_score": evidence,
                    }
                )
        return candidates + inferred

    def detect_generic_pin_boxes(
        self, image: np.ndarray, chip_box: Sequence[float]
    ) -> List[Dict[str, Any]]:
        """函数detect_generic_pin_boxes：执行对应的数据处理逻辑。"""
        normalized = self._normalize_box(chip_box, image.shape)
        if normalized is None:
            return []
        chip_x1, chip_y1, chip_x2, chip_y2 = normalized
        gray = cv2.cvtColor(
            image[chip_y1:chip_y2, chip_x1:chip_x2], cv2.COLOR_BGR2GRAY
        )
        chip_height, chip_width = gray.shape
        short_side = min(chip_width, chip_height)
        min_width = max(7, int(round(chip_width * 0.018)))
        min_height = max(7, int(round(chip_height * 0.018)))
        max_width = max(min_width + 1, int(round(chip_width * 0.28)))
        max_height = max(min_height + 1, int(round(chip_height * 0.28)))
        padding = max(2, int(round(short_side * 0.015)))
        candidates: List[Dict[str, Any]] = []

        def add_candidate(local_inner: BBox, detector: str):
            x1, y1, x2, y2 = local_inner
            width = x2 - x1
            height = y2 - y1
            if not (min_width <= width <= max_width and min_height <= height <= max_height):
                return
            aspect = width / float(max(1, height))
            if not 0.35 <= aspect <= 2.85:
                return
            center_x = (x1 + x2) / 2.0
            center_y = (y1 + y2) / 2.0
            edge_distance = min(
                center_x / chip_width,
                (chip_width - center_x) / chip_width,
                center_y / chip_height,
                (chip_height - center_y) / chip_height,
            )
            if edge_distance > 0.38:
                return
            outer = (
                max(0, x1 - padding),
                max(0, y1 - padding),
                min(chip_width, x2 + padding),
                min(chip_height, y2 + padding),
            )
            evidence = self._frame_evidence(gray, outer)
            if evidence < 0.025:
                return
            candidates.append(
                {
                    "bbox": (
                        chip_x1 + outer[0],
                        chip_y1 + outer[1],
                        chip_x1 + outer[2],
                        chip_y1 + outer[3],
                    ),
                    "crop_bbox": (
                        chip_x1 + x1,
                        chip_y1 + y1,
                        chip_x1 + x2,
                        chip_y1 + y2,
                    ),
                    "family": "generic-cpsat",
                    "chip_bbox": normalized,
                    "coordinate_source": "detected",
                    "frame_detector": detector,
                    "frame_score": evidence,
                }
            )

        thresholds = sorted(
            {
                120,
                170,
                215,
                int(np.clip(np.median(gray) - 18, 80, 230)),
            }
        )
        kernel_sizes = sorted(
            {
                3,
                max(3, int(round(short_side * 0.012)) | 1),
                max(3, int(round(short_side * 0.020)) | 1),
            }
        )
        for threshold in thresholds:
            dark = np.where(gray < threshold, 255, 0).astype(np.uint8)
            for kernel_size in kernel_sizes:
                closed = cv2.morphologyEx(
                    dark,
                    cv2.MORPH_CLOSE,
                    np.ones((kernel_size, kernel_size), dtype=np.uint8),
                )
                cavities = cv2.bitwise_not(closed)
                count, _, stats, _ = cv2.connectedComponentsWithStats(cavities, 8)
                for component_index in range(1, count):
                    x, y, width, height, area = (
                        int(value) for value in stats[component_index]
                    )
                    fill_ratio = area / float(max(1, width * height))
                    if fill_ratio < 0.42:
                        continue
                    add_candidate(
                        (x, y, x + width, y + height),
                        f"closed-cavity-{threshold}-{kernel_size}",
                    )

        adaptive = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            31,
            9,
        )
        adaptive = cv2.morphologyEx(
            adaptive, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8)
        )
        contours, _ = cv2.findContours(
            adaptive, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
        )
        for contour in contours:
            x, y, width, height = cv2.boundingRect(contour)
            if not (min_width <= width <= max_width and min_height <= height <= max_height):
                continue
            perimeter = cv2.arcLength(contour, True)
            if perimeter <= 0:
                continue
            approximation = cv2.approxPolyDP(contour, 0.04 * perimeter, True)
            if not 4 <= len(approximation) <= 12:
                continue
            inset_x = max(1, int(round(width * 0.12)))
            inset_y = max(1, int(round(height * 0.12)))
            if width - 2 * inset_x < 6 or height - 2 * inset_y < 6:
                continue
            add_candidate(
                (x + inset_x, y + inset_y, x + width - inset_x, y + height - inset_y),
                "adaptive-contour",
            )

        candidates = self._merge_generic_candidates(candidates)
        if len(candidates) < 4 or len(candidates) > 64:
            return []
        groups = {"top": [], "right": [], "bottom": [], "left": []}
        for candidate in candidates:
            center_x, center_y = self._center(candidate["bbox"])
            distances = {
                "left": (center_x - chip_x1) / chip_width,
                "right": (chip_x2 - center_x) / chip_width,
                "top": (center_y - chip_y1) / chip_height,
                "bottom": (chip_y2 - center_y) / chip_height,
            }
            side = min(distances, key=distances.get)
            if distances[side] > 0.38:
                continue
            candidate["side"] = f"generic-{side}"
            groups[side].append(candidate)

        nonempty_sides = sum(bool(items) for items in groups.values())
        if nonempty_sides < 2:
            return []
        for side in groups:
            if len(groups[side]) >= 3:
                widths = np.array(
                    [item["bbox"][2] - item["bbox"][0] for item in groups[side]],
                    dtype=np.float32,
                )
                heights = np.array(
                    [item["bbox"][3] - item["bbox"][1] for item in groups[side]],
                    dtype=np.float32,
                )
                median_width = float(np.median(widths))
                median_height = float(np.median(heights))
                groups[side] = [
                    item
                    for item in groups[side]
                    if 0.72 * median_width
                    <= item["bbox"][2] - item["bbox"][0]
                    <= 1.40 * median_width
                    and 0.72 * median_height
                    <= item["bbox"][3] - item["bbox"][1]
                    <= 1.40 * median_height
                ]
            groups[side] = self._infer_missing_side_slots(
                gray, groups[side], side, normalized
            )
        ordered = []
        ordered.extend(sorted(groups["top"], key=lambda item: self._center(item["bbox"])[0]))
        ordered.extend(sorted(groups["right"], key=lambda item: self._center(item["bbox"])[1]))
        ordered.extend(
            sorted(groups["bottom"], key=lambda item: self._center(item["bbox"])[0], reverse=True)
        )
        ordered.extend(
            sorted(groups["left"], key=lambda item: self._center(item["bbox"])[1], reverse=True)
        )
        if not 4 <= len(ordered) <= 64:
            return []
        for slot_index, candidate in enumerate(ordered):
            candidate["slot_index"] = slot_index
        return ordered

    def detect_supported_layout(
        self, image: np.ndarray, chip_boxes: Sequence[Sequence[float]]
    ) -> Tuple[List[Dict[str, Any]], str | None]:
        """函数detect_supported_layout：执行对应的数据处理逻辑。"""
        if not chip_boxes:
            return [], None
        chip_box = chip_boxes[0]
        pads = self.detect_pad_boxes(image, chip_box)
        if pads:
            return pads, "gray-14"
        pads = self.detect_dashed_pin_boxes(image, chip_box)
        if pads:
            return pads, "dashed-9"
        pads = self.detect_generic_pin_boxes(image, chip_box)
        return (pads, "generic-cpsat") if pads else ([], None)

    @staticmethod
    def _crop_variants(image: np.ndarray, pad: Dict[str, Any]):
        x1, y1, x2, y2 = pad.get("crop_bbox", pad["bbox"])
        if pad.get("expected_pin") == 1 and pad.get("side") == "left":
            # 设置当前处理参数
            # 设置当前处理参数
            x2 = max(x1 + 8, int(round(x1 + 0.65 * (x2 - x1))))
        elif pad.get("side") == "dashed-left":
            # 设置当前处理参数
            # 设置当前处理参数
            # 设置当前处理参数
            x1 = min(x2 - 8, int(round(x1 + 0.25 * (x2 - x1))))
        elif pad.get("side") == "dashed-right":
            x2 = max(x1 + 8, int(round(x1 + 0.82 * (x2 - x1))))
        elif pad.get("side") == "generic-left":
            x1 = min(x2 - 8, int(round(x1 + 0.15 * (x2 - x1))))
        elif pad.get("side") == "generic-right":
            x2 = max(x1 + 8, int(round(x1 + 0.85 * (x2 - x1))))
        elif pad.get("side") == "generic-top":
            y1 = min(y2 - 8, int(round(y1 + 0.15 * (y2 - y1))))
        elif pad.get("side") == "generic-bottom":
            y2 = max(y1 + 8, int(round(y1 + 0.85 * (y2 - y1))))
        crop = image[y1:y2, x1:x2]
        if crop.size == 0:
            return []
        side = pad["side"]
        if side.startswith("generic-"):
            rotations = (
                ("none", None),
                ("cw", cv2.ROTATE_90_CLOCKWISE),
                ("180", cv2.ROTATE_180),
                ("ccw", cv2.ROTATE_90_COUNTERCLOCKWISE),
            )
        elif side.startswith("dashed-"):
            rotations = (("none", None),)
        elif side in {"top", "bottom"}:
            rotations = (
                ("cw", cv2.ROTATE_90_CLOCKWISE),
                ("ccw", cv2.ROTATE_90_COUNTERCLOCKWISE),
            )
        else:
            rotations = (("none", None), ("180", cv2.ROTATE_180))
        variants = []
        for rotation_name, rotation in rotations:
            oriented = cv2.rotate(crop, rotation) if rotation is not None else crop.copy()
            # 设置当前处理参数
            border = max(1, int(round(min(oriented.shape[:2]) * 0.06)))
            cleaned = oriented.copy()
            cleaned[:border, :] = 255
            cleaned[-border:, :] = 255
            cleaned[:, :border] = 255
            cleaned[:, -border:] = 255
            gray = cv2.cvtColor(cleaned, cv2.COLOR_BGR2GRAY)
            _, binary = cv2.threshold(
                gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )
            binary_bgr = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
            for preprocessing, source in (("color", cleaned), ("binary", binary_bgr)):
                for scale in (2, 3, 4):
                    scaled = cv2.resize(
                        source,
                        None,
                        fx=scale,
                        fy=scale,
                        interpolation=cv2.INTER_CUBIC,
                    )
                    padding = max(4, int(round(4 * scale)))
                    scaled = cv2.copyMakeBorder(
                        scaled,
                        padding,
                        padding,
                        padding,
                        padding,
                        cv2.BORDER_CONSTANT,
                        value=(255, 255, 255),
                    )
                    variants.append(
                        (
                            scaled,
                            {
                                "rotation": rotation_name,
                                "preprocessing": preprocessing,
                                "scale": scale,
                            },
                        )
                    )
        return variants

    @staticmethod
    def _predict_batch(recognizer: Any, images: List[np.ndarray]):
        if not images:
            return []
        try:
            return list(recognizer.predict(input=images))
        except Exception:
            results = []
            for image in images:
                try:
                    predicted = list(recognizer.predict(input=image))
                    results.append(predicted[0] if predicted else None)
                except Exception:
                    results.append(None)
            return results

    @staticmethod
    def _result_score(result: Dict[str, Any]) -> float:
        return float(
            result.get(
                "ocr_confidence",
                result.get("confidence", result.get("score", 0.0)),
            )
            or 0.0
        )

    def _pad_overlaps(self, existing_results, pad):
        return [
            (index, result)
            for index, result in enumerate(existing_results)
            if self._result_belongs_to_pad(result, pad["bbox"])
        ]

    def _pad_intersections(self, existing_results, pad):
        return [
            (index, result)
            for index, result in enumerate(existing_results)
            if self._result_intersects_pad(result, pad["bbox"])
        ]

    def _recover_expected_layout(
        self,
        image,
        pads,
        existing_results,
        recognizer,
        parse_result,
        family,
    ):
        candidates = []
        remove_indices = set()
        pin_records = []
        missing = []
        pending = []
        for pad in pads:
            expected = int(pad["expected_pin"])
            overlaps = self._pad_overlaps(existing_results, pad)
            correct = next(
                (
                    result
                    for _, result in overlaps
                    if self._numeric_text(
                        result.get("extracted_content", result.get("data", ""))
                    ) == expected
                ),
                None,
            )
            if correct is not None:
                for result_index, result in overlaps:
                    value = self._numeric_text(
                        result.get("extracted_content", result.get("data", ""))
                    )
                    if value != expected:
                        remove_indices.add(result_index)
                pin_records.append(
                    {
                        "pin_no": expected,
                        "text": str(expected),
                        "bbox": tuple(int(value) for value in correct["bbox_coords"]),
                        "stage": "initial",
                    }
                )
                continue
            missing.append((pad, overlaps))
            for variant_image, metadata in self._crop_variants(image, pad):
                pending.append((pad, overlaps, variant_image, metadata))

        results = self._predict_batch(recognizer, [item[2] for item in pending])
        best_by_pin: Dict[int, Dict[str, Any]] = {}
        for item, recognition_result in zip(pending, results):
            pad, overlaps, _, metadata = item
            if recognition_result is None:
                continue
            raw_text, score = parse_result(recognition_result)
            expected = int(pad["expected_pin"])
            if (
                self._decoded_numeric_text(raw_text) != expected
                or score < self.confidence_threshold
            ):
                continue
            current = best_by_pin.get(expected)
            if current is None or score > current["score"]:
                best_by_pin[expected] = {
                    "raw_text": raw_text,
                    "score": float(score),
                    **metadata,
                }

        for pad, overlaps in missing:
            expected = int(pad["expected_pin"])
            recognized = best_by_pin.get(expected)
            # 设置当前处理参数
            # 设置当前处理参数
            # 设置当前处理参数
            candidate = {
                "text": str(expected),
                "raw_text": recognized["raw_text"] if recognized else "",
                "score": (
                    float(recognized["score"])
                    if recognized
                    else self.confidence_threshold
                ),
                "bbox": pad["bbox"],
                "side": pad["side"],
                "family": family,
                "coordinate_source": pad.get("coordinate_source", "detected"),
                "chip_index": 0,
                "rotation": recognized["rotation"] if recognized else "constraint",
                "preprocessing": (
                    recognized["preprocessing"] if recognized else "constraint"
                ),
                "scale": recognized["scale"] if recognized else 1,
                "inference_only": recognized is None,
            }
            for result_index, _ in overlaps:
                remove_indices.add(result_index)
            candidates.append(candidate)
            pin_records.append(
                {
                    "pin_no": expected,
                    "text": str(expected),
                    "bbox": tuple(int(value) for value in pad["bbox"]),
                    "stage": "completion",
                }
            )
        return candidates, remove_indices, pin_records, {"solver": "precise-layout"}

    def _generic_layout_preflight(self, pads, existing_results):
        """函数_generic_layout_preflight：执行对应的数据处理逻辑。"""
        pin_count = len(pads)
        if pin_count < 4:
            return False, {
                "solver": "preflight-rejected",
                "reason": "too-few-candidate-slots",
            }

        sides = {pad.get("side") for pad in pads if pad.get("side")}
        if len(sides) < 2:
            return False, {
                "solver": "preflight-rejected",
                "reason": "insufficient-layout-sides",
            }

        inferred_count = sum(
            pad.get("coordinate_source") == "inferred" for pad in pads
        )
        max_inferred = max(1, int(np.floor(pin_count * 0.20)))
        if inferred_count > max_inferred:
            return False, {
                "solver": "preflight-rejected",
                "reason": "too-many-inferred-boxes",
                "inferred_count": inferred_count,
                "max_inferred": max_inferred,
            }

        chip_box = pads[0].get("chip_bbox")
        if chip_box is None:
            return False, {
                "solver": "preflight-rejected",
                "reason": "missing-chip-bounds",
            }
        chip_x1, chip_y1, chip_x2, chip_y2 = chip_box
        non_numeric_inside = []
        for result_index, result in enumerate(existing_results):
            bbox = result.get("bbox_coords")
            if bbox is None or len(bbox) != 4:
                continue
            center_x, center_y = self._center(bbox)
            if not (
                chip_x1 <= center_x <= chip_x2
                and chip_y1 <= center_y <= chip_y2
            ):
                continue
            text = str(
                result.get("extracted_content", result.get("data", "")) or ""
            ).strip()
            if not text or not any(character.isalnum() for character in text):
                continue
            if self._decoded_numeric_text(text) is None:
                non_numeric_inside.append(
                    {
                        "result_index": result_index,
                        "text": text,
                        "bbox": bbox,
                    }
                )

        max_non_numeric_inside = 2
        if len(non_numeric_inside) > max_non_numeric_inside:
            return False, {
                "solver": "preflight-rejected",
                "reason": "too-many-non-numeric-text-boxes",
                "non_numeric_inside_count": len(non_numeric_inside),
                "max_non_numeric_inside_count": max_non_numeric_inside,
                "non_numeric_inside": non_numeric_inside,
            }

        initial_numeric_slots = set()
        for slot_index, pad in enumerate(pads):
            for _, result in self._pad_intersections(existing_results, pad):
                text = str(
                    result.get("extracted_content", result.get("data", "")) or ""
                ).strip()
                if not text or not any(character.isalnum() for character in text):
                    continue
                number = self._decoded_numeric_text(text)
                if (
                    number is not None
                    and number <= pin_count
                    and self._result_belongs_to_pad(result, pad["bbox"])
                ):
                    initial_numeric_slots.add(slot_index)

        required_initial = max(3, int(np.ceil(pin_count * 0.25)))
        if len(initial_numeric_slots) < required_initial:
            return False, {
                "solver": "preflight-rejected",
                "reason": "insufficient-initial-numeric-anchors",
                "initial_anchor_count": len(initial_numeric_slots),
                "required_initial_anchor_count": required_initial,
            }

        return True, {
            "preflight": "passed",
            "initial_anchor_count": len(initial_numeric_slots),
            "required_initial_anchor_count": required_initial,
            "inferred_count": inferred_count,
            "non_numeric_inside_count": len(non_numeric_inside),
            "max_non_numeric_inside_count": max_non_numeric_inside,
        }

    def _generic_ocr_options(
        self,
        image,
        pads,
        existing_results,
        recognizer,
        parse_result,
    ):
        pin_count = len(pads)
        options: List[Dict[int, Dict[str, Any]]] = [dict() for _ in pads]
        overlaps_by_slot = []
        pending = []
        for slot_index, pad in enumerate(pads):
            overlaps = self._pad_overlaps(existing_results, pad)
            overlaps_by_slot.append(overlaps)
            for _, result in overlaps:
                number = self._decoded_numeric_text(
                    result.get("extracted_content", result.get("data", ""))
                )
                if number is None or number > pin_count:
                    continue
                score = self._result_score(result)
                current = options[slot_index].get(number)
                if current is None or score > current["score"]:
                    options[slot_index][number] = {
                        "score": score,
                        "raw_text": str(number),
                        "source": "initial",
                        "rotation": "initial",
                        "preprocessing": "initial",
                        "scale": 1,
                    }
            for variant_image, metadata in self._crop_variants(image, pad):
                pending.append((slot_index, variant_image, metadata))

        results = self._predict_batch(recognizer, [item[1] for item in pending])
        for item, recognition_result in zip(pending, results):
            slot_index, _, metadata = item
            if recognition_result is None:
                continue
            raw_text, score = parse_result(recognition_result)
            number = self._decoded_numeric_text(raw_text)
            if number is None or number > pin_count or score < self.confidence_threshold:
                continue
            current = options[slot_index].get(number)
            if current is None or score > current["score"]:
                options[slot_index][number] = {
                    "score": float(score),
                    "raw_text": raw_text,
                    "source": "local",
                    **metadata,
                }
        return options, overlaps_by_slot

    def _solve_generic_numbering(self, options):
        pin_count = len(options)
        hypotheses = []
        for direction in (1, -1):
            for start_pin in range(1, pin_count + 1):
                labels = [
                    ((start_pin - 1 + direction * index) % pin_count) + 1
                    for index in range(pin_count)
                ]
                score = 0
                anchor_count = 0
                for slot_index, expected in enumerate(labels):
                    slot_options = options[slot_index]
                    matched = slot_options.get(expected)
                    if matched is not None:
                        weight = int(round(float(matched["score"]) * 1000))
                        if matched.get("source") == "initial":
                            weight += 150
                        score += weight
                        anchor_count += 1
                    if slot_options:
                        strongest_number, strongest = max(
                            slot_options.items(), key=lambda item: item[1]["score"]
                        )
                        if strongest_number != expected and strongest["score"] >= 0.8:
                            score -= int(round(float(strongest["score"]) * 300))
                hypotheses.append(
                    {
                        "labels": labels,
                        "direction": direction,
                        "start_pin": start_pin,
                        "score": score,
                        "anchor_count": anchor_count,
                    }
                )
        if not hypotheses:
            return None

        solver_name = "enumeration-fallback"
        chosen_index = None
        try:
            from ortools.sat.python import cp_model

            model = cp_model.CpModel()
            choices = [
                model.NewBoolVar(f"numbering_hypothesis_{index}")
                for index in range(len(hypotheses))
            ]
            model.AddExactlyOne(choices)
            model.Maximize(
                sum(item["score"] * choices[index] for index, item in enumerate(hypotheses))
            )
            solver = cp_model.CpSolver()
            solver.parameters.num_search_workers = 1
            solver.parameters.max_time_in_seconds = 2.0
            status = solver.Solve(model)
            if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
                chosen_index = next(
                    index for index, choice in enumerate(choices) if solver.Value(choice)
                )
                solver_name = "cp-sat"
        except (ImportError, ModuleNotFoundError):
            pass

        ranked = sorted(
            enumerate(hypotheses),
            key=lambda item: (item[1]["score"], item[1]["anchor_count"]),
            reverse=True,
        )
        if chosen_index is None:
            chosen_index = ranked[0][0]
        best = hypotheses[chosen_index]
        alternatives = [item for index, item in enumerate(hypotheses) if index != chosen_index]
        second_score = max((item["score"] for item in alternatives), default=-10**9)
        margin = int(best["score"] - second_score)
        required_anchor_count = max(4, int(np.ceil(pin_count * 0.60)))
        required_margin = max(750, pin_count * 100)
        if (
            best["anchor_count"] < required_anchor_count
            or margin < required_margin
        ):
            return None
        confidence = min(
            0.99,
            max(
                self.confidence_threshold,
                0.45 + 0.35 * min(1.0, margin / 1000.0)
                + 0.15 * min(1.0, best["anchor_count"] / 4.0),
            ),
        )
        return {
            **best,
            "margin": margin,
            "confidence": confidence,
            "solver": solver_name,
            "required_anchor_count": required_anchor_count,
            "required_margin": required_margin,
        }

    def _recover_generic_layout(
        self,
        image,
        pads,
        existing_results,
        recognizer,
        parse_result,
    ):
        preflight_passed, preflight_info = self._generic_layout_preflight(
            pads, existing_results
        )
        if not preflight_passed:
            return [], set(), [], preflight_info

        options, overlaps_by_slot = self._generic_ocr_options(
            image, pads, existing_results, recognizer, parse_result
        )
        solution = self._solve_generic_numbering(options)
        if solution is None:
            return [], set(), [], {
                "solver": "evidence-rejected",
                "reason": "insufficient-anchor-coverage-or-margin",
                **preflight_info,
            }

        matched_slots = [
            slot_index
            for slot_index, expected in enumerate(solution["labels"])
            if expected in options[slot_index]
        ]
        matched_sides = {pads[index].get("side") for index in matched_slots}
        if len(matched_sides) < 2:
            return [], set(), [], {
                "solver": "evidence-rejected",
                "reason": "numeric-anchors-concentrated-on-one-side",
                "matched_sides": sorted(side for side in matched_sides if side),
                **preflight_info,
            }

        inference_only_count = len(pads) - len(matched_slots)
        max_inference_only = max(1, int(np.floor(len(pads) * 0.25)))
        if inference_only_count > max_inference_only:
            return [], set(), [], {
                "solver": "evidence-rejected",
                "reason": "too-many-constraint-only-pins",
                "inference_only_count": inference_only_count,
                "max_inference_only": max_inference_only,
                **preflight_info,
            }

        solution.update(preflight_info)
        solution["inference_only_count"] = inference_only_count
        solution["max_inference_only"] = max_inference_only
        candidates = []
        remove_indices = set()
        pin_records = []
        for slot_index, (pad, expected) in enumerate(zip(pads, solution["labels"])):
            overlaps = overlaps_by_slot[slot_index]
            correct = next(
                (
                    result
                    for _, result in overlaps
                    if self._numeric_text(
                        result.get("extracted_content", result.get("data", ""))
                    ) == expected
                ),
                None,
            )
            if correct is not None:
                for result_index, result in overlaps:
                    value = self._decoded_numeric_text(
                        result.get("extracted_content", result.get("data", ""))
                    )
                    if value is not None and value != expected:
                        remove_indices.add(result_index)
                pin_records.append(
                    {
                        "pin_no": expected,
                        "text": str(expected),
                        "bbox": tuple(int(value) for value in correct["bbox_coords"]),
                        "stage": "initial",
                    }
                )
                continue

            evidence = options[slot_index].get(expected)
            for result_index, result in overlaps:
                value = self._decoded_numeric_text(
                    result.get("extracted_content", result.get("data", ""))
                )
                if value is not None:
                    remove_indices.add(result_index)
            candidates.append(
                {
                    "text": str(expected),
                    "raw_text": evidence["raw_text"] if evidence else "",
                    "score": (
                        float(evidence["score"])
                        if evidence
                        else float(solution["confidence"])
                    ),
                    "bbox": pad["bbox"],
                    "side": pad["side"],
                    "family": "generic-cpsat",
                    "coordinate_source": pad.get("coordinate_source", "detected"),
                    "chip_index": 0,
                    "rotation": evidence["rotation"] if evidence else "constraint",
                    "preprocessing": (
                        evidence["preprocessing"] if evidence else "constraint"
                    ),
                    "scale": evidence["scale"] if evidence else 1,
                    "inference_only": evidence is None,
                    "solver": solution["solver"],
                    "solver_margin": solution["margin"],
                }
            )
            pin_records.append(
                {
                    "pin_no": expected,
                    "text": str(expected),
                    "bbox": tuple(int(value) for value in pad["bbox"]),
                    "stage": "completion",
                }
            )
        return candidates, remove_indices, pin_records, solution

    @staticmethod
    def write_pin_no_file(output_dir, pin_records) -> Path:
        """函数write_pin_no_file：执行对应的数据处理逻辑。"""
        output_path = Path(output_dir) / "pin_no.txt"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        best_by_pin = {}
        for record in pin_records or []:
            pin_no = int(record.get("pin_no", 0) or 0)
            if pin_no <= 0:
                continue
            current = best_by_pin.get(pin_no)
            if current is None or (
                current.get("stage") == "completion"
                and record.get("stage") == "initial"
            ):
                best_by_pin[pin_no] = record
        numbers = sorted(best_by_pin)
        if not numbers or numbers != list(range(1, max(numbers) + 1)):
            output_path.write_text("null\n", encoding="utf-8")
            return output_path
        lines = []
        for pin_no in numbers:
            record = best_by_pin[pin_no]
            bbox = [int(value) for value in record["bbox"]]
            lines.append(
                f"pin_no={pin_no}\ttext={record.get('text', pin_no)}\t"
                f"bbox={bbox}\tstage={record['stage']}"
            )
        output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return output_path

    def existing_continuous_pin_records(
        self, image: np.ndarray, chip_boxes, existing_results
    ) -> List[Dict[str, Any]]:
        """函数existing_continuous_pin_records：执行对应的数据处理逻辑。"""
        if not chip_boxes:
            return []
        chip_box = self._normalize_box(chip_boxes[0], image.shape)
        if chip_box is None:
            return []
        chip_x1, chip_y1, chip_x2, chip_y2 = chip_box
        best_by_pin = {}
        duplicate_numbers = set()
        for result in existing_results:
            number = self._numeric_text(
                result.get("extracted_content", result.get("data", ""))
            )
            bbox = result.get("bbox_coords")
            if number is None or bbox is None or len(bbox) != 4:
                continue
            center_x, center_y = self._center(bbox)
            if not (
                chip_x1 <= center_x <= chip_x2
                and chip_y1 <= center_y <= chip_y2
            ):
                continue
            if number in best_by_pin:
                duplicate_numbers.add(number)
            current = best_by_pin.get(number)
            if current is None or self._result_score(result) > self._result_score(current):
                best_by_pin[number] = result
        numbers = sorted(best_by_pin)
        if (
            len(numbers) < 4
            or numbers != list(range(1, max(numbers) + 1))
            or duplicate_numbers
        ):
            return []
        return [
            {
                "pin_no": number,
                "text": str(number),
                "bbox": tuple(int(value) for value in best_by_pin[number]["bbox_coords"]),
                "stage": "initial",
            }
            for number in numbers
        ]

    def recover(
        self,
        image: np.ndarray,
        chip_boxes: Sequence[Sequence[float]],
        existing_results: List[Dict[str, Any]],
        recognizer: Any,
        parse_result: Callable[[Any], Tuple[str, float]],
    ) -> Dict[str, Any]:
        """函数recover：执行对应的数据处理逻辑。"""
        initial_sequence = self.existing_continuous_pin_records(
            image, chip_boxes, existing_results
        )
        if initial_sequence:
            return {
                "candidates": [],
                "remove_result_indices": [],
                "supported_chip_count": 1,
                "pad_count": len(initial_sequence),
                "pin_records": initial_sequence,
                "family": "initial-continuous",
                "solver": "not-required",
                "solver_info": {"solver": "not-required"},
            }
        pads, family = self.detect_supported_layout(image, chip_boxes)
        if not pads or family is None:
            return {
                "candidates": [],
                "remove_result_indices": [],
                "supported_chip_count": 0,
                "pad_count": 0,
                "pin_records": [],
                "family": None,
                "solver": None,
            }
        if family == "generic-cpsat":
            candidates, remove_indices, pin_records, solver_info = (
                self._recover_generic_layout(
                    image,
                    pads,
                    existing_results,
                    recognizer,
                    parse_result,
                )
            )
        else:
            candidates, remove_indices, pin_records, solver_info = (
                self._recover_expected_layout(
                    image,
                    pads,
                    existing_results,
                    recognizer,
                    parse_result,
                    family,
                )
            )
        return {
            "candidates": candidates,
            "remove_result_indices": sorted(remove_indices),
            "supported_chip_count": 1,
            "pad_count": len(pads),
            "pin_records": sorted(pin_records, key=lambda item: item["pin_no"]),
            "family": family,
            "solver": solver_info.get("solver"),
            "solver_info": solver_info,
        }
