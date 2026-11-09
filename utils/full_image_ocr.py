#!/usr/bin/env python3
"""模块说明：full_image_ocr相关处理逻辑。"""

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

os.environ.setdefault("DISABLE_MODEL_SOURCE_CHECK", "True")

from paddleocr import PaddleOCR

from .ocr_text_normalizer import (
    OCR_CANDIDATE_LEXICON,
    apply_context_text_filters,
    normalize_ocr_text,
)


class FullImageOCRProcessor:
    """类FullImageOCRProcessor：负责实现相关处理逻辑。"""

    _HIGH_RES_CONFIDENCE_THRESHOLD = 0.45
    _IGNORED_DECISIONS = frozenset(
        {"invalid_bbox", "empty_text", "no_alphanumeric_character"}
    )
    _KNOWN_PIN_NAMES = frozenset(
        {name.upper() for name in OCR_CANDIDATE_LEXICON["common_pin_names"]}
        | {
            "SDI", "SDO", "SCK", "CS", "CSB", "PWDN", "VPP", "VDDIO",
            "VDD_IO", "AUX", "SA0", "SAO", "OUT", "EPAD", "NIC", "SEL",
            "FLAG1", "FLAG2", "FLAG3",
        }
    )

    def __init__(
        self,
        score_threshold: float = 0.5,
        high_conf_threshold: float = 0.8,
        image_scale: float = 1.0,
        keep_all_candidates: bool = False,
    ):
        self.score_threshold = float(score_threshold)
        self.high_conf_threshold = float(high_conf_threshold)
        self.image_scale = float(image_scale)
        self.keep_all_candidates = bool(keep_all_candidates)
        if self.image_scale <= 0:
            raise ValueError("FULL_IMAGE_OCR_SCALE 必须大于0")
        if self.high_conf_threshold < self.score_threshold:
            raise ValueError("高置信度阈值不能低于最低置信度阈值")
        from .ocr_decode import load_calibration
        self.ocr_calibration = load_calibration(
            os.environ.get("FULL_IMAGE_OCR_CALIBRATION_PATH")
        )
        self._text_recognizer = None

        self.pipeline = PaddleOCR(
            lang="en",
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=True,
            return_word_box=True,
        )

    @staticmethod
    def _result_to_dict(result: Any) -> Dict[str, Any]:
        """函数_result_to_dict：执行对应的数据处理逻辑。"""
        payload = getattr(result, "json", None)
        if callable(payload):
            payload = payload()
        if payload is None:
            payload = dict(result)
        if isinstance(payload, str):
            payload = json.loads(payload)
        if isinstance(payload, dict) and isinstance(payload.get("res"), dict):
            payload = payload["res"]
        return payload

    def _get_text_recognizer(self):
        """懒加载纯识别模型；该模型只接收裁剪图，不执行文字检测。"""
        if self._text_recognizer is None:
            from paddleocr import TextRecognition

            self._text_recognizer = TextRecognition(
                model_name="en_PP-OCRv5_mobile_rec"
            )
        return self._text_recognizer

    @staticmethod
    def _recognizer_result_to_text(result: Any) -> Tuple[str, float]:
        """函数_recognizer_result_to_text：执行对应的数据处理逻辑。"""
        payload = getattr(result, "json", None)
        if callable(payload):
            payload = payload()
        if isinstance(payload, str):
            payload = json.loads(payload)
        if isinstance(payload, dict) and isinstance(payload.get("res"), dict):
            payload = payload["res"]
        if not isinstance(payload, dict):
            return "", 0.0
        text = str(payload.get("rec_text", "") or "").strip()
        try:
            score = float(payload.get("rec_score", 0.0) or 0.0)
        except (TypeError, ValueError):
            score = 0.0
        return text, score

    @staticmethod
    def _bbox_inside_chip(bbox, chip_boxes) -> bool:
        """函数_bbox_inside_chip：执行对应的数据处理逻辑。"""
        if bbox is None:
            return False
        x1, y1, x2, y2 = map(float, bbox)
        center_x = (x1 + x2) / 2.0
        center_y = (y1 + y2) / 2.0
        for chip_box in chip_boxes or []:
            if chip_box is None or len(chip_box) != 4:
                continue
            cx1, cy1, cx2, cy2 = map(float, chip_box)
            if min(cx1, cx2) <= center_x <= max(cx1, cx2) and min(cy1, cy2) <= center_y <= max(cy1, cy2):
                return True
        return False

    def _recover_gray_chip_text(
        self,
        image: np.ndarray,
        image_path: str,
        raw_records: List[Dict[str, Any]],
        accepted_results: List[Dict[str, Any]],
        chip_boxes,
    ) -> int:
        """函数_recover_gray_chip_text：执行对应的数据处理逻辑。"""
        recovery_count = 0
        candidate_records = [
            record for record in raw_records
            if not record.get("accepted")
            and self._bbox_inside_chip(record.get("bbox"), chip_boxes)
        ]
        if not candidate_records:
            return 0

        recognizer = self._get_text_recognizer()
        image_height, image_width = image.shape[:2]
        for record in candidate_records:
            bbox = record.get("bbox")
            if bbox is None:
                continue
            x1, y1, x2, y2 = (int(value) for value in bbox)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(image_width, x2), min(image_height, y2)
            if x2 <= x1 or y2 <= y1:
                continue
            crop = image[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            best_text = ""
            best_score = -1.0
            best_scale = None
            for scale in (2, 3, 4):
                scaled_crop = cv2.resize(
                    crop,
                    None,
                    fx=scale,
                    fy=scale,
                    interpolation=cv2.INTER_CUBIC,
                )
                try:
                    results = recognizer.predict(input=scaled_crop)
                    for result in results:
                        text, score = self._recognizer_result_to_text(result)
                        if text and score > best_score:
                            best_text = text
                            best_score = score
                            best_scale = scale
                except Exception as exc:
                    print(
                        f"  芯片内部高分辨率OCR失败: box={record.get('index')} "
                        f"scale={scale}x error={exc}"
                    )

            if not best_text:
                continue
            record["highres_best_score"] = best_score
            record["highres_scale_used"] = f"{best_scale}x"
            if best_score < self._HIGH_RES_CONFIDENCE_THRESHOLD:
                record["highres_decision"] = "below_highres_confidence"
                continue
            replacement = self._build_result(
                image_path=image_path,
                result_index=record["index"],
                text=best_text,
                score=best_score,
                polygon=record.get("polygon", []),
                mask_polygon=record.get("polygon", []),
                image_shape=image.shape,
                chip_boxes=chip_boxes,
            )
            if replacement is None:
                continue

            # 严格沿用初始灰色框，只替换文本和置信度。
            replacement["bbox_coords"] = tuple(record["bbox"])
            replacement["polygon"] = record.get("polygon", [])
            replacement["mask_polygon"] = record.get("polygon", [])
            replacement["ocr_source"] = "highres_chip_recognizer"
            replacement["state"] = "high-resolution"
            replacement["scale_used"] = f"{best_scale}x"
            replacement["source_ref"] = f"full_{record['index']:04d}"
            record["highres_decision"] = "accepted"
            accepted_results.append(replacement)
            recovery_count += 1
        return recovery_count

    def _recover_missing_chip_pins(
        self,
        image: np.ndarray,
        image_path: str,
        accepted_results: List[Dict[str, Any]],
        chip_boxes,
        output_dir: Path,
    ) -> Dict[str, Any]:
        """函数_recover_missing_chip_pins：执行对应的数据处理逻辑。"""
        from .chip_pins_fix import ChipPinsFixer

        fixer = ChipPinsFixer(
            confidence_threshold=self._HIGH_RES_CONFIDENCE_THRESHOLD
        )
        initial_records = fixer.existing_continuous_pin_records(
            image, chip_boxes or [], accepted_results
        )
        if initial_records:
            fixer.write_pin_no_file(output_dir, initial_records)
            return {
                "recovered": 0,
                "replaced": 0,
                "supported_chips": 1,
                "family": "initial-continuous",
                "solver": "not-required",
            }
        pads, family = fixer.detect_supported_layout(image, chip_boxes or [])
        if not pads:
            fixer.write_pin_no_file(output_dir, [])
            return {
                "recovered": 0,
                "replaced": 0,
                "supported_chips": 0,
                "family": None,
                "solver": None,
            }

        recovery = fixer.recover(
            image=image,
            chip_boxes=chip_boxes,
            existing_results=accepted_results,
            recognizer=self._get_text_recognizer(),
            parse_result=self._recognizer_result_to_text,
        )
        remove_indices = set(recovery["remove_result_indices"])
        if remove_indices:
            accepted_results[:] = [
                result
                for index, result in enumerate(accepted_results)
                if index not in remove_indices
            ]

        start_index = len(accepted_results) + 1
        recovered_count = 0
        for offset, candidate in enumerate(recovery["candidates"]):
            bbox = tuple(int(value) for value in candidate["bbox"])
            polygon = self._box_to_polygon(bbox)
            result = self._build_result(
                image_path=image_path,
                result_index=start_index + offset,
                text=candidate["text"],
                score=candidate["score"],
                polygon=polygon,
                mask_polygon=polygon,
                image_shape=image.shape,
                chip_boxes=chip_boxes,
            )
            if result is None:
                continue
            result["bbox_coords"] = bbox
            result["polygon"] = polygon
            result["mask_polygon"] = polygon
            result["ocr_source"] = "chip_pins_fix"
            result["state"] = "high-resolution"
            result["scale_used"] = f"{candidate['scale']}x"
            result["source_ref"] = (
                f"chip_{candidate['chip_index']}_pin_{candidate['text']}"
            )
            result["pin_fix_expected"] = int(candidate["text"])
            result["pin_fix_side"] = candidate["side"]
            result["pin_fix_family"] = candidate.get("family")
            result["pin_fix_coordinate_source"] = candidate.get(
                "coordinate_source", "detected"
            )
            result["pin_fix_inference_only"] = bool(
                candidate.get("inference_only", False)
            )
            result["pin_fix_solver"] = candidate.get("solver")
            result["pin_fix_solver_margin"] = candidate.get("solver_margin")
            result["pin_fix_rotation"] = candidate["rotation"]
            result["pin_fix_preprocessing"] = candidate["preprocessing"]
            result["pin_fix_raw_text"] = candidate["raw_text"]
            accepted_results.append(result)
            recovered_count += 1

        fixer.write_pin_no_file(output_dir, recovery.get("pin_records", []))

        return {
            "recovered": recovered_count,
            "replaced": len(remove_indices),
            "supported_chips": int(recovery["supported_chip_count"]),
            "family": recovery.get("family", family),
            "solver": recovery.get("solver"),
        }

    @staticmethod
    def _pick_array(data: Dict[str, Any], *keys: str):
        """按优先顺序取得第一个非空数组字段。"""
        for key in keys:
            value = data.get(key)
            if value is not None and len(value) > 0:
                return value
        return []

    def _map_points_to_original(self, points) -> np.ndarray:
        """把缩放图坐标映射回原图坐标。"""
        array = np.asarray(points, dtype=np.float32)
        if self.image_scale != 1.0:
            array = array / self.image_scale
        return array

    @staticmethod
    def _polygon_to_bbox(polygon, image_shape) -> Optional[Tuple[int, int, int, int]]:
        """把四边形文本框转换为下游兼容的矩形坐标。"""
        points = np.asarray(polygon, dtype=np.float32)
        if points.ndim != 2 or points.shape[0] < 4:
            return None
        height, width = image_shape[:2]
        x1 = max(0, min(int(np.floor(points[:, 0].min())), width))
        y1 = max(0, min(int(np.floor(points[:, 1].min())), height))
        x2 = max(0, min(int(np.ceil(points[:, 0].max())), width))
        y2 = max(0, min(int(np.ceil(points[:, 1].max())), height))
        if x2 <= x1 or y2 <= y1:
            return None
        return x1, y1, x2, y2

    @staticmethod
    def _box_to_polygon(box) -> List[List[float]]:
        """把词级矩形框转换成四边形。"""
        values = np.asarray(box, dtype=np.float32).reshape(-1)
        if len(values) != 4:
            return []
        x1, y1, x2, y2 = values.tolist()
        return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]

    def _evaluate_candidate(self, text: str, score: float, bbox) -> Tuple[bool, str]:
        """先剔除无效文本，再按高、中、低置信度分级。"""
        stripped = text.strip()
        if bbox is None:
            return False, "invalid_bbox"
        if not stripped:
            return False, "empty_text"
        if not any(character.isalnum() for character in stripped):
            return False, "no_alphanumeric_character"
        if self.keep_all_candidates:
            return True, "accepted_full_image_candidate"
        if score < self.score_threshold:
            return False, "low_confidence"
        if score >= self.high_conf_threshold:
            return True, "high_confidence"
        return True, "medium_confidence"

    @staticmethod
    def _validated_word_polygons(word_boxes, parent_polygon):
        """函数_validated_word_polygons：执行对应的数据处理逻辑。"""
        parent = np.asarray(parent_polygon or [], dtype=np.float32)
        if parent.ndim != 2 or len(parent) < 4:
            return []
        px1, py1 = parent[:, 0].min(), parent[:, 1].min()
        px2, py2 = parent[:, 0].max(), parent[:, 1].max()
        parent_width, parent_height = px2 - px1, py2 - py1
        if parent_width <= 0 or parent_height <= 0:
            return []

        polygons = []
        bounds = []
        for box in word_boxes or []:
            values = np.asarray(box, dtype=np.float32).reshape(-1)
            if len(values) != 4 or not np.isfinite(values).all():
                return []
            x1, y1, x2, y2 = values.tolist()
            if x2 <= x1 or y2 <= y1:
                return []
            intersection = max(0.0, min(x2, px2) - max(x1, px1)) * max(
                0.0, min(y2, py2) - max(y1, py1)
            )
            if intersection / max(1.0, (x2 - x1) * (y2 - y1)) < 0.80:
                return []
            bounds.append((x1, y1, x2, y2))
            polygons.append(FullImageOCRProcessor._box_to_polygon(values))

        if not polygons:
            return []
        horizontal = parent_width >= parent_height
        centers = [
            ((box[0] + box[2]) / 2.0) if horizontal else ((box[1] + box[3]) / 2.0)
            for box in bounds
        ]
        if any(current <= previous for previous, current in zip(centers, centers[1:])):
            return []
        spans = [
            (box[2] - box[0]) if horizontal else (box[3] - box[1])
            for box in bounds
        ]
        parent_span = parent_width if horizontal else parent_height
        if sum(spans) / max(1.0, parent_span) < 0.35:
            return []
        for first, second in zip(bounds, bounds[1:]):
            overlap = (
                max(0.0, min(first[2], second[2]) - max(first[0], second[0]))
                if horizontal else
                max(0.0, min(first[3], second[3]) - max(first[1], second[1]))
            )
            first_span = (first[2] - first[0]) if horizontal else (first[3] - first[1])
            second_span = (second[2] - second[0]) if horizontal else (second[3] - second[1])
            if overlap > 0.25 * min(first_span, second_span):
                return []
        return polygons

    @classmethod
    def _mask_polygon_from_word_boxes(
        cls, word_tokens, word_boxes, parent_polygon
    ):
        """只收紧擦除区域；识别、匹配和可视化坐标保持父框不变。"""
        tokens = [str(token).strip() for token in (word_tokens or [])]
        polygons = cls._validated_word_polygons(word_boxes, parent_polygon)
        if not polygons or len(tokens) != len(polygons):
            return parent_polygon

        # 设置当前处理参数
        # 设置当前处理参数
        selected = [
            polygon
            for token, polygon in zip(tokens, polygons)
            if any(character.isalnum() for character in token)
            or any(unit in token for unit in ("Ω", "μ", "µ"))
        ]
        if not selected:
            return parent_polygon

        points = np.vstack(
            [np.asarray(polygon, dtype=np.float32) for polygon in selected]
        )
        hull = cv2.convexHull(points).reshape(-1, 2)
        if len(hull) < 3 or abs(float(cv2.contourArea(hull))) < 1.0:
            return parent_polygon
        return hull.astype(float).tolist()


    @staticmethod
    def _draw_results(image, records):
        """绘制候选框：高置信度红色，中置信度绿色，高分辨率蓝色，低置信度灰色。"""
        canvas = image.copy()
        for record in records:
            points = np.asarray(record["polygon"], dtype=np.int32)
            if points.ndim != 2 or len(points) < 4:
                continue
            if record.get("state") == "high-resolution":
                color = (255, 0, 0)
            elif record.get("state") == "medium confidence":
                color = (0, 255, 0)
            else:
                color = (0, 0, 255) if record["accepted"] else (160, 160, 160)
            cv2.polylines(canvas, [points], True, color, 2, cv2.LINE_AA)
            x = int(points[:, 0].min())
            y = max(14, int(points[:, 1].min()) - 4)
            cv2.putText(
                canvas,
                str(record["index"]),
                (x, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA,
            )
        return canvas

    def _build_result(
        self,
        image_path,
        result_index,
        text,
        score,
        polygon,
        mask_polygon,
        image_shape,
        chip_boxes=None,
    ):
        """构造与现有分类和匹配流程兼容的文本结果。"""
        bbox = self._polygon_to_bbox(polygon, image_shape)
        if bbox is None:
            return None
        normalization = normalize_ocr_text(
            text,
            apply_external_leading_dash=not self._bbox_inside_chip(
                bbox, chip_boxes
            ),
        )
        from .ocr_decode import decode_ocr_text, calibrated_score
        decoded_text, decode_corrections = decode_ocr_text(
            normalization["normalized_text"], self._KNOWN_PIN_NAMES
        )
        normalization["normalized_text"] = decoded_text
        normalization["corrections"].extend(
            item for item in decode_corrections
            if item not in normalization["corrections"]
        )
        calibrated, calibration_status = calibrated_score(
            score, getattr(self, "ocr_calibration", None)
        )
        if "graphic_noise:trailing_dollar" in normalization["corrections"]:
            raw_compact = str(normalization["raw_text"]).strip().replace(" ", "")
            normalized_compact = str(normalization["normalized_text"]).replace(" ", "")
            if raw_compact and len(normalized_compact) < len(raw_compact):
                x1, y1, x2, y2 = bbox
                retained_ratio = len(normalized_compact) / float(len(raw_compact))
                x2 = max(x1 + 1, int(round(x1 + (x2 - x1) * retained_ratio)))
                bbox = (x1, y1, x2, y2)
                polygon = self._box_to_polygon(bbox)
                mask_polygon = polygon
        suspicious_numeric_list = bool(
            score < self.high_conf_threshold
            and re.fullmatch(r"\d+(?:\s*[/,]\s*\d+)+", str(text).strip())
        )
        return {
            "success": True,
            "data": text,
            "image_name": f"{Path(image_path).stem}_ocr_{result_index}",
            "image_path": str(image_path),
            "bbox_coords": bbox,
            "polygon": polygon,
            "mask_polygon": mask_polygon,
            "confidence": calibrated,
            "ocr_confidence": calibrated,
            "raw_ocr_confidence": score,
            "confidence_calibration": calibration_status,
            "raw_extracted_content": normalization["raw_text"],
            "extracted_content": normalization["normalized_text"],
            "text_corrections": normalization["corrections"],
            # 这类结果可能是接地/线条图形。先不要用它擦除分割输入，
            # 处理分割掩膜和分割结果
            "defer_mask": suspicious_numeric_list,
        }

    def _apply_context_filters(self, results, chip_boxes):
        """函数_apply_context_filters：执行对应的数据处理逻辑。"""
        kept = []
        deleted = []
        for item in results:
            bbox = item.get("bbox_coords")
            inside_chip = self._bbox_inside_chip(bbox, chip_boxes)
            before_text = str(
                item.get("extracted_content", item.get("data", ""))
            )
            filtered = apply_context_text_filters(
                before_text,
                inside_chip=inside_chip,
                state=str(item.get("state", "")),
                ocr_source=str(item.get("ocr_source", "")),
            )
            item.setdefault("text_corrections", [])
            for correction in filtered["corrections"]:
                if correction not in item["text_corrections"]:
                    item["text_corrections"].append(correction)
            item["extracted_content"] = filtered["text"]
            item["normalization_inside_chip"] = inside_chip
            if filtered["deleted"]:
                deleted.append({
                    "bbox": list(bbox) if bbox is not None else None,
                    "text": before_text,
                    "raw_text": item.get("raw_extracted_content", item.get("data", "")),
                    "state": item.get("state", ""),
                    "ocr_source": item.get("ocr_source", ""),
                    "reason": filtered["reason"],
                })
                continue
            kept.append(item)
        return kept, deleted

    def save_final_results(self, image_path, output_dir, results, *, preserve_raw_text=False):
        """保存最终字段；默认沿用原有首尾空白清理，原始 OCR 消融可要求逐字保留。"""
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"无法加载图像: {image_path}")
        # 处理OCR文本结果
        # 处理OCR文本结果
        output_dir = Path(output_dir) / "ocr"
        output_dir.mkdir(parents=True, exist_ok=True)

        draw_records = []
        final_records = []
        for index, item in enumerate(results, start=1):
            polygon = item.get("polygon")
            if not polygon:
                polygon = self._box_to_polygon(item.get("bbox_coords", ()))
            points = np.asarray(polygon, dtype=np.float32)
            if points.ndim != 2 or len(points) < 4:
                continue
            text = str(item.get("extracted_content", item.get("data", "")))
            if not preserve_raw_text:
                text = text.strip()
            source = item.get("ocr_source", "full_image_ocr")
            bbox = tuple(map(int, item.get("bbox_coords", ())))
            draw_records.append({
                "index": index,
                "polygon": points.tolist(),
                "accepted": True,
                "state": item.get("state", "full_image_ocr"),
            })
            final_records.append({
                "index": index,
                "text": text,
                "raw_text": item.get("raw_extracted_content", text),
                "score": float(item.get("ocr_confidence", item.get("confidence", 0.0))),
                "raw_score": float(item.get("raw_ocr_confidence", item.get("ocr_confidence", item.get("confidence", 0.0)))),
                "confidence_calibration": item.get("confidence_calibration", "uncalibrated_identity"),
                "bbox": list(bbox),
                "polygon": points.tolist(),
                "ocr_source": source,
                "box_id": item.get("box_id", f"full_{index:04d}"),
                "state": item.get("state", "full_image_ocr"),
                "scale_used": item.get("scale_used", ""),
                "source_ref": item.get("source_ref", ""),
                "corrections": list(item.get("text_corrections", [])),
                "ocr_status": item.get("ocr_status", "accepted"),
                "observed_pin_pad_bbox": item.get("observed_pin_pad_bbox"),
                "observed_pin_pad_role": item.get("observed_pin_pad_role"),
                "observed_pin_pad_side": item.get("observed_pin_pad_side"),
                "observed_pin_pad_chip_bbox": item.get("observed_pin_pad_chip_bbox"),
                "observed_pin_pad_evidence": item.get("observed_pin_pad_evidence"),
                "observed_numeric_lane_side": item.get("observed_numeric_lane_side"),
                "observed_numeric_lane_peers": item.get("observed_numeric_lane_peers"),
                "observed_numeric_lane_recognition": item.get("observed_numeric_lane_recognition"),
                "pin_fix_expected": item.get("pin_fix_expected"),
                "pin_fix_side": item.get("pin_fix_side", ""),
                "pin_fix_family": item.get("pin_fix_family"),
                "pin_fix_coordinate_source": item.get(
                    "pin_fix_coordinate_source", ""
                ),
                "pin_fix_inference_only": bool(
                    item.get("pin_fix_inference_only", False)
                ),
                "pin_fix_solver": item.get("pin_fix_solver"),
                "pin_fix_solver_margin": item.get("pin_fix_solver_margin"),
                "pin_fix_rotation": item.get("pin_fix_rotation", ""),
                "pin_fix_preprocessing": item.get("pin_fix_preprocessing", ""),
                "pin_fix_raw_text": item.get("pin_fix_raw_text", ""),
            })

        visualization = self._draw_results(image, draw_records)
        cv2.imwrite(str(output_dir / "ocr_final_visualization.png"), visualization)

        report_path = output_dir / "ocr_results.json"
        report = {}
        if report_path.exists():
            try:
                report = json.loads(report_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                report = {}
        report["final_output_count"] = len(final_records)
        report["final_results"] = final_records
        report_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        with (output_dir / "ocr_final_text.txt").open("w", encoding="utf-8") as handle:
            for record in final_records:
                state = record.get("state", "")
                state_suffix = (
                    f"\tstate={state}"
                    if state in {"high-resolution", "medium confidence"}
                    else ""
                )
                handle.write(
                    f"{record['index']:03d}\tbbox={record['bbox']}\t"
                    f"text={record['text']}\tconfidence={record['score']:.4f}"
                    f"{state_suffix}\n"
                )
        with (output_dir / "ocr_results.txt").open("w", encoding="utf-8") as handle:
            for record in final_records:
                handle.write(
                    f"{record['index']:03d}\t{record['score']:.4f}\t"
                    f"{record['ocr_source']}\t{record['text']}\t{record['bbox']}\n"
                )
        return len(final_records)

    def recognize(
        self,
        image_path: str,
        output_dir: Path,
        recognition_image=None,
        chip_boxes=None,
    ) -> List[Dict[str, Any]]:
        """识别整图文字，并转换成原流程使用的文本结果结构。"""
        original_image = cv2.imread(str(image_path))
        if original_image is None:
            raise ValueError(f"无法加载图像: {image_path}")

        input_image = recognition_image
        if input_image is None:
            input_image = original_image
        elif input_image.shape[:2] != original_image.shape[:2]:
            raise ValueError("OCR清理图与原图尺寸不一致")
        else:
            input_image = input_image.copy()
        if self.image_scale != 1.0:
            input_image = cv2.resize(
                input_image,
                None,
                fx=self.image_scale,
                fy=self.image_scale,
                interpolation=cv2.INTER_CUBIC,
            )

        # 处理OCR文本结果
        # 处理OCR文本结果
        output_dir = Path(output_dir) / "ocr"
        output_dir.mkdir(parents=True, exist_ok=True)
        raw_records = []
        accepted_results = []
        result_index = 0

        for result in self.pipeline.predict(input=input_image):
            data = self._result_to_dict(result)
            texts = list(data.get("rec_texts") or [])
            scores = list(data.get("rec_scores") or [])
            polygons = self._pick_array(data, "rec_polys", "dt_polys")
            all_word_tokens = list(data.get("text_word") or [])
            word_box_payload = data.get("text_word_boxes")
            if word_box_payload is None:
                word_box_payload = data.get("text_word_region")
            all_word_boxes = (
                list(word_box_payload) if word_box_payload is not None else []
            )

            for index, raw_text in enumerate(texts):
                score = float(scores[index]) if index < len(scores) else 0.0
                scaled_polygon = polygons[index] if index < len(polygons) else []
                polygon = self._map_points_to_original(scaled_polygon).astype(float).tolist()
                bbox = self._polygon_to_bbox(polygon, original_image.shape)
                raw_text = "" if raw_text is None else str(raw_text)
                accepted, decision_reason = self._evaluate_candidate(raw_text, score, bbox)
                if decision_reason in self._IGNORED_DECISIONS:
                    continue
                result_index += 1
                state = decision_reason.replace("_", " ")

                word_tokens = all_word_tokens[index] if index < len(all_word_tokens) else []
                scaled_word_boxes = all_word_boxes[index] if index < len(all_word_boxes) else []
                word_boxes = []
                for box in scaled_word_boxes:
                    values = np.asarray(box, dtype=np.float32).reshape(-1)
                    if len(values) != 4 or not np.isfinite(values).all():
                        word_boxes = []
                        break
                    mapped_box = self._map_points_to_original(
                        values.reshape(2, 2)
                    ).reshape(-1)
                    word_boxes.append(mapped_box.tolist())

                mask_polygon = self._mask_polygon_from_word_boxes(
                    word_tokens, word_boxes, polygon
                )

                record = {
                    "index": result_index,
                    "text": raw_text,
                    "score": score,
                    "polygon": polygon,
                    "bbox": list(bbox) if bbox else None,
                    "accepted": bool(accepted),
                    "decision_reason": decision_reason,
                    "state": state,
                    "ocr_status": "accepted" if accepted else "rejected",
                }
                raw_records.append(record)

                if not accepted:
                    continue

                text_result = self._build_result(
                    image_path=image_path,
                    result_index=result_index,
                    text=raw_text,
                    score=score,
                    polygon=polygon,
                    mask_polygon=mask_polygon,
                    image_shape=original_image.shape,
                    chip_boxes=chip_boxes,
                )
                if text_result:
                    text_result["state"] = state
                    accepted_results.append(text_result)

        visualization = self._draw_results(original_image, raw_records)
        cv2.imwrite(str(output_dir / "ocr_input.png"), input_image)
        cv2.imwrite(str(output_dir / "ocr_initial_visualization.png"), visualization)

        report = {
            "image": str(Path(image_path).resolve()),
            "image_scale": self.image_scale,
            "low_confidence_threshold": self.score_threshold,
            "high_confidence_threshold": self.high_conf_threshold,
            "high_resolution_confidence_threshold": self._HIGH_RES_CONFIDENCE_THRESHOLD,
            "total_count": len(raw_records),
            "accepted_parent_count": sum(item["accepted"] for item in raw_records),
            "filtered_count": sum(not item["accepted"] for item in raw_records),
            "output_text_count": len(accepted_results),
            "detections": raw_records,
        }
        with (output_dir / "ocr_results.json").open("w", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2)
        with (output_dir / "ocr_initial_text.txt").open("w", encoding="utf-8") as handle:
            for record in raw_records:
                handle.write(
                    f"{record['index']:03d}\tbbox={record['bbox']}\t"
                    f"text={record['text']}\tconfidence={record['score']:.4f}\t"
                    f"state={record['state']}\n"
                )
        with (output_dir / "ocr_results.txt").open("w", encoding="utf-8") as handle:
            for record in raw_records:
                status = "采用" if record["accepted"] else "过滤"
                handle.write(
                    f"{record['index']:03d}\t{record['score']:.4f}\t"
                    f"{status}\t{record['decision_reason']}\t"
                    f"{record['text']}\n"
                )

        highres_recovery_count = self._recover_gray_chip_text(
            image=original_image,
            image_path=image_path,
            raw_records=raw_records,
            accepted_results=accepted_results,
            chip_boxes=chip_boxes,
        )
        pin_fix_stats = self._recover_missing_chip_pins(
            image=original_image,
            image_path=image_path,
            accepted_results=accepted_results,
            chip_boxes=chip_boxes,
            output_dir=output_dir,
        )
        from .observed_pin_pads import recover_observed_pin_blocks
        observed_pads = recover_observed_pin_blocks(self, original_image, image_path, chip_boxes, accepted_results)
        report['observed_pin_blocks'] = observed_pads
        from .observed_numeric_lanes import recover_observed_numeric_lanes
        report['observed_numeric_lane_recovery'] = recover_observed_numeric_lanes(
            self,original_image,image_path,chip_boxes,accepted_results)
        accepted_results, normalization_deleted = self._apply_context_filters(
            accepted_results, chip_boxes
        )
        report["high_resolution_recovery_count"] = highres_recovery_count
        report["chip_pin_fix_recovery_count"] = pin_fix_stats["recovered"]
        report["chip_pin_fix_replaced_count"] = pin_fix_stats["replaced"]
        report["chip_pin_fix_family"] = pin_fix_stats.get("family")
        report["chip_pin_fix_solver"] = pin_fix_stats.get("solver")
        report["normalization_deleted_count"] = len(normalization_deleted)
        report["normalization_deleted_records"] = normalization_deleted
        report["output_text_count"] = len(accepted_results)
        with (output_dir / "ocr_results.json").open("w", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2)

        print(
            f"  整图OCR完成: 候选 {len(raw_records)} 个，"
            f"采用父框 {report['accepted_parent_count']} 个，"
            f"过滤 {report['filtered_count']} 个，"
            f"芯片内部高分辨率恢复 {highres_recovery_count} 个，"
            f"焊盘引脚补回 {pin_fix_stats['recovered']} 个，"
            f"替换误识别 {pin_fix_stats['replaced']} 个，"
            f"输出文本 {len(accepted_results)} 条"
        )
        return accepted_results
