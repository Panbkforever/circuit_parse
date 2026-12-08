"""先按文本规则分类，再用 FastText 处理规则未覆盖的文本。"""
from __future__ import annotations
import math
import os
import re
from typing import Any, Dict, Iterable, Sequence
import fasttext


class FastTextComponentClassifier:
    """提供初始属性类别与来源标记；芯片内的最终语义仍由联合解析器确定。"""
    # 接地文本中心到主芯片中心的距离 / 芯片对角线，属于无量纲比值。
    # 小于等于 0.45 或中心位于芯片内时，将 GND 等文本视为引脚名称；
    # 否则视为接地标签。它不是 OCR 置信度阈值，也不是最终匹配阈值。
    GROUND_PIN_DISTANCE_THRESHOLD = 0.45
    REFERENCE_CATEGORY_MAP = {
        "R": "电阻", "C": "电容", "L": "电感", "D": "二极管",
        "F": "保险丝", "FU": "保险丝", "FUSE": "保险丝", "LED": "二极管",
        "U": "芯片型号", "IC": "芯片型号", "M": "电机", "RV": "压敏电阻",
    }
    GROUND_NAMES = {"GND", "GNDA", "GNDD", "AGND", "DGND", "VSS"}
    PIN_NAMES = {
        "VCC", "VDD", "VIN", "VOUT", "EN", "RST", "CLK", "SDA", "SCL",
        "MOSI", "MISO", "TX", "RX", "NC", "GPIO", "SDI", "SDO", "SCK",
        "CS", "CSB", "PWDN", "VDDIO", "VDD_IO", "AUX", "SA0", "SAO",
        "OUT", "EPAD", "NIC", "SEL", "FLAG1", "FLAG2", "FLAG3", "RESET",
        "NRST", "INT", "WP", "WPB", "HOLD", "TRST", "TCK", "TDI", "TDO",
        "TMS", "SWDIO", "SWCLK", "VPP",
    }
    _PIN_SUFFIX = re.compile(r"(?:N)?(?:GPIO|FLAG|SDA|SCL|SDI|SDO|SCK|CS|EN|INT|TX|RX|VDD|VCC)\d{1,2}", re.I)
    _ENDPOINT = re.compile(r"[+-]?\s*\d+(?:[.,]\d+)?\s*(?:[mkμµu]?v)(?:dc)?", re.I)
    _RESISTOR = re.compile(r"[+-]?\s*\d+(?:[.,]\d+)?\s*(?:(?:[kKmM]?\s*[ΩΩ])|(?:[kKmM]?\s*ohm)|k)", re.I)
    _CAPACITOR = re.compile(r"\d+(?:[.,]\d+)?\s*(?:μ|µ|u)?(?:F|nF|pF)", re.I)
    _INDUCTOR = re.compile(r"\d+(?:[.,]\d+)?\s*(?:μ|µ|u)?(?:H|mH)", re.I)
    _REFERENCE = re.compile(r"(?:FUSE|LED|IC|RV|FU|R|C|L|D|F|U|M)\s*\d+", re.I)
    _DESIGNATOR = re.compile(r"(?<![A-Za-z0-9])(?:FUSE|LED|IC|RV|FU|R|C|L|D|F|U|M)\s*\d+", re.I)

    def __init__(self, model_path: str = "FastText/component_fasttext.bin"):
        self.model_path = model_path
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"FastText模型文件不存在: {model_path}")
        self.model = fasttext.load_model(model_path)

    @staticmethod
    def _center(box: Sequence[float] | None):
        if not box or len(box) != 4:
            return None
        return ((float(box[0]) + float(box[2])) / 2, (float(box[1]) + float(box[3])) / 2)

    @classmethod
    def _inside_chip(cls, text_bbox, chip_boxes: Iterable[Sequence[float]] | None):
        p = cls._center(text_bbox)
        if p is None:
            return False
        for b in chip_boxes or ():
            if len(b) == 4 and min(b[0], b[2]) <= p[0] <= max(b[0], b[2]) and min(b[1], b[3]) <= p[1] <= max(b[1], b[3]):
                return True
        return False

    @classmethod
    def _near_chip(cls, text_bbox, chip_boxes: Iterable[Sequence[float]] | None):
        p = cls._center(text_bbox); boxes = list(chip_boxes or ())
        if p is None or not boxes:
            return False
        b = boxes[0]; c = cls._center(b)
        if c is None:
            return False
        diagonal = math.hypot(float(b[2]) - float(b[0]), float(b[3]) - float(b[1]))
        return diagonal > 0 and math.hypot(p[0] - c[0], p[1] - c[1]) / diagonal <= cls.GROUND_PIN_DISTANCE_THRESHOLD

    @staticmethod
    def _rule(label: str, role: str):
        """标记规则命中的确定类别；1.0 仅表示规则来源，不是 OCR 的识别置信度。"""
        return {"predicted_label": label, "confidence": 1.0, "text_role": role, "classification_source": "rule"}

    @classmethod
    def classify_by_rule(cls, text: str, *, text_bbox=None, chip_boxes=None):
        """优先识别编号、常见引脚、接地、器件参数及说明文字；无规则命中返回 None。"""
        value = str(text or "").strip(); normalized = re.sub(r"\s+", " ", value); upper = normalized.upper()
        if re.fullmatch(r"\d+", value):
            return cls._rule("引脚编号", "引脚编号")
        if upper in cls.GROUND_NAMES:
            return cls._rule("引脚名称", "引脚名称") if cls._inside_chip(text_bbox, chip_boxes) or cls._near_chip(text_bbox, chip_boxes) else cls._rule("接地", "接地标签")
        if upper in cls.PIN_NAMES or cls._PIN_SUFFIX.fullmatch(upper):
            return cls._rule("引脚名称", "引脚名称")
        # 判断文本是否符合端点或器件属性规则
        if upper in {"ROUT", "RP"}:
            return cls._rule("电阻", "器件类型")
        # 判断文本是否符合端点或器件属性规则
        if re.fullmatch(
            r".+\bto\s*[+-]?\s*\d+(?:[.,]\d+)?\s*(?:[mkμµu]?v)(?:dc)?",
            normalized,
            re.I,
        ):
            return cls._rule("端点", "端点")
        if cls._ENDPOINT.fullmatch(normalized):
            return cls._rule("端点", "端点")
        if cls._RESISTOR.fullmatch(normalized):
            return cls._rule("电阻", "电阻参数")
        if cls._CAPACITOR.fullmatch(normalized):
            return cls._rule("电容", "电容参数")
        if cls._INDUCTOR.fullmatch(normalized):
            return cls._rule("电感", "电感参数")
        if upper == "LED" or re.fullmatch(r"D\d+", upper) or re.fullmatch(r"LED\d+", upper):
            return cls._rule("二极管", "二极管")
        if upper in cls.REFERENCE_CATEGORY_MAP:
            return cls._rule(cls.REFERENCE_CATEGORY_MAP[upper], "器件类型")
        reference = cls._REFERENCE.fullmatch(value)
        if reference:
            prefix = re.match(r"[A-Za-z]+", reference.group()).group().upper()
            return cls._rule(cls.REFERENCE_CATEGORY_MAP[prefix], "器件编号")
        if re.fullmatch(r"[+-]?\s*\d+(?:[.,]\d+)?\s*(?:Hz|kHz|MHz|GHz)", normalized, re.I):
            return cls._rule("其他", "频率参数")
        if re.fullmatch(r"(?:THERMAL(?:\s+PAD)?|PAD)", normalized, re.I):
            return cls._rule("其他", "芯片内部功能文本")
        if (re.fullmatch(r"FROM(?:\s+DECODER)?", normalized, re.I) or re.match(r"^IEC[\s-]*\d", normalized, re.I) or re.search(r"\bDUTY\s*CYCLE\b", normalized, re.I)):
            return cls._rule("其他", "图纸或网络说明")
        if re.fullmatch(r"(?:fuse|保险丝)", value, re.I):
            return cls._rule("保险丝", "元件类型标签")
        if len(cls._DESIGNATOR.findall(value)) >= 2 or any(s in value for s in "+&=~|<>*"):
            return cls._rule("其他", "网络或混合文本")
        return None

    def predict(self, text: str, *, text_bbox=None, chip_boxes=None) -> Dict[str, Any]:
        """先执行语义规则，未命中才调用 FastText，返回类别、分类置信度及分类来源。"""
        result = self.classify_by_rule(text, text_bbox=text_bbox, chip_boxes=chip_boxes)
        if result is not None:
            return {"text": text, **result}
        processed_text = str(text or "").lower().strip()
        try:
            try:
                # 只取最高分的一个类别；这里的分数属于文本分类模型，不属于 OCR。
                pred = self.model.predict(processed_text, k=1)
                label = pred[0][0].replace("__label__", "")
                confidence = pred[1][0]
            except ValueError as exc:
                if "Unable to avoid copy" not in str(exc):
                    raise
                # 兼容数组复制限制引起的接口异常：仍取 1 个候选，最低输出分数为 0.0。
                confidence, raw_label = self.model.f.predict(processed_text + "\n", 1, 0.0, "strict")[0]
                label = raw_label.replace("__label__", "")
            return {"text": text, "predicted_label": label, "confidence": round(float(confidence), 4), "text_role": "待分类文本", "classification_source": "fasttext"}
        except Exception as exc:
            print(f"FastText预测失败: {exc}")
            return {"text": text, "predicted_label": "unknown", "confidence": 0.0}

    def predict_batch(self, texts: list) -> list:
        return [self.predict(text) for text in texts]
