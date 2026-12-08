"""模块说明：ocr_decode相关处理逻辑。"""
import json
from pathlib import Path
import re


# 设置当前处理参数
# 设置当前处理参数
# 设置当前处理参数
_UNIT_PATTERNS = (
    (re.compile(r"(?<=\d)\s*(?:muF|mUF|muf|uF|UF|uf)"), "μF"),
    (re.compile(r"(?<=\d)\s*(?:muH|mUH|muh|uH|UH|uh)"), "μH"),
)

# 设置当前处理参数
# 设置当前处理参数
_OHM_REPLACEMENTS = {"mOhm": "mΩ", "kOhm": "kΩ", "MOhm": "MΩ"}


def decode_ocr_text(text, pin_names=()):
    """函数decode_ocr_text：执行对应的数据处理逻辑。"""
    value = "" if text is None else str(text).strip()
    corrections = []
    for pattern, target in _UNIT_PATTERNS:
        def replace_unit(match):
            corrections.append(f"unit:{match.group(0)}->{target}")
            return target
        value = pattern.sub(replace_unit, value)
    for source, target in _OHM_REPLACEMENTS.items():
        if source in value:
            value = value.replace(source, target)
            corrections.append(f"unit:{source}->{target}")
    value = re.sub(r"(?<=\d)\s+(?=[μµu](?:F|H)\b)", "", value)
    if value.upper() in {str(x).upper() for x in pin_names}:
        canonical = next(str(x) for x in pin_names if str(x).upper() == value.upper())
        if canonical != value:
            corrections.append(f"pin_case:{value}->{canonical}")
            value = canonical
    return value, corrections


def load_calibration(path):
    """函数load_calibration：执行对应的数据处理逻辑。"""
    if not path:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if data.get("method") not in {"temperature", "isotonic"}:
            return None
        return data
    except (OSError, ValueError, TypeError):
        return None


def calibrated_score(raw_score, calibration=None):
    """函数calibrated_score：执行对应的数据处理逻辑。"""
    score = max(0.0, min(1.0, float(raw_score)))
    if not calibration:
        return score, "uncalibrated_identity"
    if calibration.get("method") == "temperature":
        temperature = max(1e-6, float(calibration.get("temperature", 1.0)))
        import math
        logit = math.log(max(1e-6, score) / max(1e-6, 1.0 - score))
        value = 1.0 / (1.0 + math.exp(-logit / temperature))
        return value, "temperature"
    return score, "unsupported_calibration_fallback"
