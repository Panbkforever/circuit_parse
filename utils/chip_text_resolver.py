"""在固定 OCR 输入上联合解析芯片型号与引脚编号—名称关系，不重写 OCR。

主芯片内部允许所有属性类别提供证据；芯片外部仍保护六类器件文本。
已有“引脚编号”类别保持只读；其它类别的内部正整数可作为观测编号候选。
组合名称保留每个真实来源框，不改原文、不生成虚构 OCR 坐标。
各类评分只表示证据排序强度，不是经过校准的正确概率。
"""
from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import median
if __package__:
    from .chip_text_policy import chip_collection_only_reason, is_collection_only
else:
    from chip_text_policy import chip_collection_only_reason, is_collection_only

PIN = "引脚名称"
NUMBER = "引脚编号"
MODEL = "芯片型号"
MUTABLE = {"其它", "其他", PIN, MODEL}
# 六类器件文本仅在芯片外受保护；芯片内部若被确认是型号/引脚，可纠正类别。
PROTECTED = {"电阻", "电容", "电机", "保险丝", "电感", "压敏电阻"}
# 解析实现版本，写入诊断结果，用于区分不同逻辑的实验输出。
VERSION = "source_graph_v5"


def _eligible(label, box=None, chip=None):
    """判断能否竞争型号/名称角色；已有编号只读，保护类别必须位于芯片内。"""
    return label != NUMBER and (label not in PROTECTED or
                               (box is not None and chip is not None and _inside(_center(box), chip)))


def classification_is_frozen(label, box, chip):
    """主流程与回放共同遵守的类别保护规则，包含无效坐标或无芯片的情况。"""
    return label == NUMBER or (label in PROTECTED and
                              (box is None or chip is None or not _inside(_center(box), chip)))


def _norm(text):
    return re.sub(r"\s+", "", text).casefold()
SIDES = ("left", "right", "up", "down")
# 分别识别说明文字、常见引脚语法、物理单位与封装名称，防止它们混入型号候选。
ANNOTATION = re.compile(
    r"^(?:top(?:\s*view)?|bottom(?:\s*view)?|view|side\s*view|"
    r"\(?pads?\s+not\s+visible[!.]?\)?|thermal(?:\s+pad)?|pad|die(?:\s+pad)?|"
    r"device|optional|pin\s*\d+|indicator|pin\s*\d+\s*indicator|"
    r"port\s+hole|to\s+mcu|op[- ]?amp)$", re.I)
PIN_SHAPE = re.compile(
    r"^(?:[ADNP]?V(?:DD|CC|SS|IN|OUT|REF|BAT|BUS|CP|M)\w*|[ADPL]?GND\w*|"
    r"[+-]?VS|VSENSE[+-]?|VDDIO|V_BCKP|VC|N\.C\.|NC(?:\d+)?|DNC(?:\d+)?|NIC(?:\d+)?|RES(?:ERVED|V)?\w*|"
    r"nCS|AC(?:\d+|\([LN]\))|(?:LEFT|RIGHT)IN[MP]|HP(?:LEFT|RIGHT)|CP(?:N|P|VSS)|"
    r"(?:SCL|SDA|SCLK|SPC|SDI|SDO|SCK|MOSI|MISO|CS|SENSE|"
    r"EN|INT|TX|RX|GPIO|RST|RESET|NRESET|PWDN|I2C|RLD|RF|"
    r"IN|OUT|PH|FLAG|ALERT|PUSH|SEL|AUX|SA[0O]|WP|HOLD|"
    r"TRST|TCK|TDI|TDO|TMS|SWDIO|SWCLK|CLK|ADDR|ANODE|CATHODE|MR|MFP|MAIN|TEST|ANT|LDO|GPO|"
    r"PMODE|IMODE|IPROPI|NFAULT|NSLEEP|XSHUT|LED|PD|CE|CHG|PROG|EXT|BT[_ ]?MODE|OCS|SPI|OPAMP|"
    r"PGA|CAP|VCAP|FCLK|CPL|CPH|STATUS|PPS|DOUT|DIN|FAULT|ENABLE|INPUT|OUTPUT|RESETOUTPUT)(?:[A-Z0-9_/+(). #!-]*)|"
    r"(?:FROM|TO)\s+[A-Z][A-Z0-9_ /+-]{1,30}|"
    r"[IUVWXYZAB](?:\d+)?|\d+(?:K|M)?HZ)$", re.I)
UNIT = re.compile(r"^[-+]?\d+(?:\.\d+)?\s*(?:[pnumkMGμµ]?[FVHAΩ]|[kMG]?Hz|ohm|%)$", re.I)
PACKAGE = re.compile(r"^(?:SOT|SOIC|TSSOP|QFN|DFN|BGA|LGA|WLCSP|MSOP)[-_ ]?\d", re.I)


def _box(value):
    """读取像素坐标；不接受非有限值或宽、高不大于零的框。"""
    if isinstance(value, dict):
        value = value.get("bbox_coords", value.get("bbox"))
    try:
        a, b, c, d = map(float, value)
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(x) for x in (a, b, c, d)) or c <= a or d <= b:
        return None
    return (a, b, c, d)


def _center(box):
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def _inside(point, chip):
    return chip[0] <= point[0] <= chip[2] and chip[1] <= point[1] <= chip[3]


def _outside_distance(point, chip):
    return math.hypot(max(chip[0]-point[0], 0, point[0]-chip[2]),
                      max(chip[1]-point[1], 0, point[1]-chip[3]))


def _depth(point, chip):
    return min(point[0]-chip[0], chip[2]-point[0],
               point[1]-chip[1], chip[3]-point[1])


def _glyph(box):
    """用框的短边估计字形尺度，至少为 3 像素，避免小框导致归一化失稳。"""
    return max(3., min(box[2]-box[0], box[3]-box[1]))


def _sides(point, chip, glyph):
    """保留距最近边不超过 0.9 倍字形尺度的候选边，让拐角保留归边歧义。"""
    x, y = point
    distances = {"left": abs(x-chip[0]), "right": abs(x-chip[2]),
                 "up": abs(y-chip[1]), "down": abs(y-chip[3])}
    best = min(distances.values())
    return [s for s in SIDES if distances[s] <= best + .9*glyph]


def _text_sides(box, chip, glyph):
    distances = dict(left=abs(box[0]-chip[0]), right=abs(box[2]-chip[2]),
                     up=abs(box[1]-chip[1]), down=abs(box[3]-chip[3]))
    best = min(distances.values())
    return [side for side in SIDES if distances[side] <= best+.9*glyph]


def _pin_shape(text):
    # 角色判断时忽略 OCR 插入的空白，但不据此重写原始识别文本。
    cleaned = text.strip().lstrip(",;，；").strip()
    return bool(PIN_SHAPE.fullmatch(cleaned) or PIN_SHAPE.fullmatch(re.sub(r"\s+", "", cleaned)))


def _embedded(text):
    """只拆有明确空白或括号分隔的编号—名称，不拆 GPIO1、VDD5V 等语义后缀。

    编号最多识别 4 位且必须大于 0；该限制属于解析语法，不负责推断缺失编号。
    """
    patterns = (
        r"^\s*(\d{1,4})\s+([A-Za-z][A-Za-z0-9_ /+().-]*)\s*$",
        r"^\s*([A-Za-z][A-Za-z0-9_ /+.-]*?)\s*\(\s*(\d{1,4})\s*\)\s*$",
        r"^\s*([A-Za-z][A-Za-z0-9_ /+().-]*?)\s+(\d{1,4})\s*$",
    )
    for i, pattern in enumerate(patterns):
        m = re.fullmatch(pattern, text)
        if m:
            number, name = (m[1], m[2]) if i == 0 else (m[2], m[1])
            if int(number) > 0 and not ANNOTATION.fullmatch(name) and not UNIT.fullmatch(name):
                return int(number), name.strip()
    return None


def _declared_pins(text):
    """解析显式 Pin N[,N...]: NAME 声明，其编号来自原文而不是插值。

    多编号声明共享同一个真实 OCR 框，不猜测每个数字在框内的裁剪位置。
    不展开数字范围；声明最多包含 64 个不重复的正整数，每个编号不超过 4096。
    这些上限用于防止异常/长列表被当作引脚声明，并非芯片的真实引脚数估计。
    """
    match = re.fullmatch(r"\s*Pins?\s+(\d+(?:\s*,\s*\d+)*)\s*:\s*([A-Za-z][A-Za-z0-9_/+(). -]*)\s*",text,re.I)
    if not match:
        return None
    numbers = [int(n) for n in re.findall(r"\d+",match[1])]
    name = match[2].strip()
    if (len(numbers) > 64 or len(set(numbers)) != len(numbers) or
            any(n <= 0 or n > 4096 for n in numbers) or not _pin_shape(name) or ANNOTATION.fullmatch(name)):
        return None
    return numbers,name


def _pin_display(text):
    """只规范引脚角色的书写形式，同时保留原文与真实坐标。

    不纠正字母或数字、不补缺失的语义斜杠，也不拼接任意词语。
    仅处理已列出的常规功能短语及 NC/DNC 脚注写法。
    """
    cleaned = text.strip()
    # N.C. 是 NC 的标点书写形式；只去掉这一完整缩写的点，不修复其它字母或缺失斜杠。
    if re.fullmatch(r"N\s*\.\s*C\s*\.", cleaned, re.I):
        cleaned = re.sub(r"[.\s]", "", cleaned)
    if _pin_shape(cleaned):
        cleaned = cleaned.lstrip(",;，；").strip()
    cleaned = re.sub(r"^(NC|DNC)\s*\(\s*(?:\d+|[\"'’*]+)\s*\)$",r"\1",cleaned,flags=re.I)
    phrases = (r"SPI\s+(?:MOSI|MISO|DATA|CS(?:\s+B)?)",r"EXT\s+TRIG",r"BOOT\s+OUT",
               r"WAKE\s+UP",r"MOT\s+DET",r"INTF\s+SEL",r"BT\s+MODE",r"(?:SPC|SDI|SDO|OCS)\s+AUX")
    for phrase in phrases:
        cleaned = re.sub(r"\b(?:"+phrase+r")\b",lambda m:re.sub(r"\s+","_",m[0]),cleaned,flags=re.I)
    return cleaned


def _records(texts, classes):
    result = []
    for i, (t, cls) in enumerate(zip(texts, classes)):
        if cls is None or is_collection_only(t):
            continue
        box = _box(t.get("bbox_coords", t.get("coord")))
        if box is None:
            continue
        text = str(t.get("extracted_content", t.get("text", t.get("data", "")))).strip()
        result.append(dict(id=i, text=text, bbox=box, center=_center(box),
                           glyph=_glyph(box), label=cls.get("predicted_label"),
                           prior=float(cls.get("confidence", 0)), embedded=None))
    return result


def _members(record):
    return record.get("members", [record["id"]])


def _source_boxes(record):
    return record.get("source_bboxes", [record["bbox"]])


def _envelope(boxes):
    return (min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes))


def _name_groups(names, numbers, chip, pitches, directions=None, offsets=None):
    """构建保留来源的组合名称候选，不提前合并或修改原始文本记录。

    两个片段须有相近字号、紧密排布和有效组合语义；
    若各自已有独立编号槽位支持，则不得合并。SDA/GND 等独立完整名称不能拼接。
    字号比例至少 0.65；同排中心差最多 0.25 倍字号，水平间隔不超过 0.85 倍。
    叠排间隔不超过 0.80 倍字号，边缘/中心对齐误差不超过 0.55 倍字号。
    距离均由真实来源框估计的字形尺度归一化，不使用固定图像分辨率。
    """
    groups = []
    for a in names:
        for b in names:
            if a["id"] == b["id"]:
                continue
            ga, gb = a["glyph"], b["glyph"]
            glyph = max(ga, gb)
            if min(ga, gb)/glyph < .65:
                continue
            horizontal = (a["bbox"][0] < b["bbox"][0] and
                          abs(a["center"][1]-b["center"][1]) <= .25*glyph and
                          -.10*glyph <= b["bbox"][0]-a["bbox"][2] <= .85*glyph)
            vertical = (a["bbox"][1] < b["bbox"][1] and
                        -.10*glyph <= b["bbox"][1]-a["bbox"][3] <= .80*glyph and
                        min(abs(a["bbox"][0]-b["bbox"][0]),
                            abs(a["bbox"][2]-b["bbox"][2]),
                            abs(a["center"][0]-b["center"][0])) <= .55*glyph)
            if not (horizontal or vertical):
                continue
            text = a["text"]+" "+b["text"]
            natural_phrase = bool(re.match(r"^(?:FROM|TO|RESET|RESETOUTPUT|INPUT|OUTPUT)\s", text, re.I))
            complete = lambda r: _pin_shape(r["text"]) or (r["label"] == PIN and
                bool(re.fullmatch(r"[A-Za-z][A-Za-z0-9_/+.-]{1,30}", r["text"])))
            if (not _pin_shape(text) or ANNOTATION.fullmatch(text) or
                    (complete(a) and complete(b) and not natural_phrase)):
                continue
            # 若两个片段之间存在其它 OCR 文本，不跨过它拼接名称。
            if any(r["id"] not in (a["id"], b["id"]) and
                   (a["center"][0] < r["center"][0] < b["center"][0] and
                    abs(r["center"][1]-a["center"][1]) <= .5*glyph if horizontal else
                    a["center"][1] < r["center"][1] < b["center"][1] and
                    abs(r["center"][0]-a["center"][0]) <= .5*glyph)
                   for r in names):
                continue
            independent = []
            for fragment in (a, b):
                fits = [(n["no"], _pair_geometry(n, fragment, chip, pitches, directions, offsets)) for n in numbers]
                independent.append({no for no, fit in fits if fit and fit["score"] >= .75 and
                                    fit["tangent"] <= .35*max(fragment["glyph"], glyph)})
            if independent[0] and independent[1] and independent[0].isdisjoint(independent[1]):
                continue
            boxes = [a["bbox"], b["bbox"]]
            box = _envelope(boxes)
            groups.append(dict(id=a["id"], text=text, bbox=box, center=_center(box),
                               glyph=min(ga, gb), label=PIN if PIN in (a["label"], b["label"]) else "其它",
                               members=[a["id"], b["id"]], source_bboxes=boxes,
                               fragments=[a, b], relation="same_line" if horizontal else "stacked_phrase"))
    return groups


def _group_geometry(number, name, chip, pitches, directions, offsets):
    if "fragments" not in name:
        return _pair_geometry(number, name, chip, pitches, directions, offsets)
    # 组合名称通过真实片段取得匹配位置，不能以虚构的字符子框作锚点。
    options = []
    for fragment in name["fragments"]:
        fit = _pair_geometry(number, {**fragment, "text": name["text"], "label": name["label"]},
                             chip, pitches, directions, offsets)
        if not fit:
            continue
        axis = 1 if fit["side"] in ("left", "right") else 0
        pitch = pitches.get(fit["side"], 2.5*name["glyph"])
        if any(abs(f["center"][axis]-number["center"][axis]) > max(2.6*name["glyph"], .85*pitch)
               for f in name["fragments"]):
            continue
        # 组合须靠真实几何/语义证据胜出，不能用无依据加分制造反事实分差。
        # 只有符合指定语法且处于同一基线的短语额外加 0.06，最终分数最多 0.98。
        # 仅仅上下排列不提供加分依据，例如 RST 位于 ADC 上方。
        serialized = (name["relation"] == "same_line" and
                      bool(re.match(r"^(?:FROM|TO|RESET|RESETOUTPUT|INPUT|OUTPUT)\s",name["text"],re.I)) and
                      all(abs(f["center"][axis]-number["center"][axis]-offsets.get(fit["side"],0.)) <= .30*name["glyph"]
                          for f in name["fragments"]))
        fit = dict(fit, score=round(min(.98,fit["score"]+(.06 if serialized else 0.)),4),
                   serialization_evidence="grammar_and_shared_baseline" if serialized else None,
                   relation=name["relation"], geometry_source_id=fragment["id"])
        options.append(fit)
    return max(options, key=lambda f:f["score"]) if options else None


def _remote_label_geometry(number, name, numbers, names, chip, pitches, directions, offsets):
    """有证据支持时，保守扩展芯片向外的名称匹配通道。

    标签必须已存在、完整且至少含 4 个规范化字符；切向偏差不超过
    min(0.35 倍字号, 0.20 倍间距)，且至少有两个不同编号及不同名称来源作局部支持。
    普通名称支持分数至少 0.60；不能存在更近的中间编号锚点。
    不追踪导线、不纠正 OCR，也不推断缺失编号。
    """
    if (not _pin_shape(name["text"]) or len(_norm(name["text"])) < 4 or
            "fragments" in name or _inside(name["center"], chip)):
        return None
    w, h = chip[2]-chip[0], chip[3]-chip[1]
    for side in number["sides"]:
        if directions.get(side) == "inward":
            continue
        outward_directions = dict(directions, **{side:"outward"})
        axis = 1 if side in ("left", "right") else 0
        glyph = max(number["glyph"], name["glyph"])
        pitch = pitches.get(side, 2.5*glyph)
        tangent = abs(name["center"][axis]-number["center"][axis]-offsets.get(side, 0.))
        if tangent > min(.35*glyph, .20*pitch):
            continue
        extent = w if axis == 1 else h
        normal = max(name["bbox"][1-axis]-number["center"][1-axis],
                     number["center"][1-axis]-name["bbox"][3-axis], 0.)
        if normal > .90*extent or _outside_distance(name["center"], chip) > .65*min(w, h):
            continue
        peers = [n for n in numbers if n["id"] != number["id"] and n["sides"] == [side]]
        supporting = []
        for n in peers:
            fits = [(r, _pair_geometry(n,r,chip,pitches,outward_directions,offsets))
                    for r in names if _pin_shape(r["text"]) and
                    _outside_distance(r["center"],chip) <= 2*r["glyph"]]
            fits = [(r,f) for r,f in fits if f and f["score"] >= .60]
            if fits:
                r,_ = max(fits,key=lambda item:item[1]["score"])
                supporting.append((n["no"],r["id"]))
        supported = {no for no,_ in supporting}
        if (len(supported) < 2 or len({i for _,i in supporting}) < 2 or
                any(abs(n["center"][axis]-name["center"][axis]) <= tangent for n in peers)):
            continue
        # 复用原有半平面/方向门控，将法向限额放宽到芯片法向尺寸的 0.90。
        # 此处只改变候选通道的距离上限，不移动任何 OCR 坐标。
        expanded = _pair_geometry(number,name,chip,pitches,outward_directions,offsets,normal_scale=.90)
        if expanded:
            return dict(expanded, score=round(min(.70, expanded["score"]-.12),4),
                        relation="corroborated_remote_label", supporting_pin_nos=sorted(supported))
    return None


def _make_model_candidates(records, chip, embedded_ids, number_ids):
    """生成真实来源支持的型号候选，用语法、初始类别与芯片相对位置评分。

    含数字的基础分 0.52，否则 0.18；型号类别先验加 0.12；
    中心位置最多加 0.20，内部深度最多加 0.14，支持叠排后缀再加 0.06。
    分数只用于排序；外部标题须额外通过位置及分类先验门控。
    """
    short = min(chip[2]-chip[0], chip[3]-chip[1])
    candidates = []
    pool = [r for r in records if _eligible(r["label"], r["bbox"], chip) and r["id"] not in embedded_ids]
    for r in pool:
        candidates.append(dict(text=r["text"], members=[r["id"]], bbox=r["bbox"],
                               source_bboxes=[r["bbox"]], prior=r["label"] == MODEL, pin_prior=r["label"] == PIN))
    # 只组合短小、处于同一基线的字母—数字片段，不拼接不同行的任意词语。
    fragments = pool + [r for r in records if r["label"] == NUMBER and r["id"] not in number_ids]
    for a in fragments:
        for b in fragments:
            if a["id"] == b["id"] or a["bbox"][0] >= b["bbox"][0]:
                continue
            gap = b["bbox"][0]-a["bbox"][2]
            if not (-.2*min(a["glyph"], b["glyph"]) <= gap <= 1.3*max(a["glyph"], b["glyph"])):
                continue
            if abs(a["center"][1]-b["center"][1]) > .35*max(a["glyph"], b["glyph"]):
                continue
            parts = [a["text"], b["text"]]
            if not any(p.isdigit() for p in parts) or not any(re.fullmatch(r"[A-Za-z-]{2,5}", p) for p in parts):
                continue
            if any(_pin_shape(p) for p in parts):
                continue
            box = (a["bbox"][0], min(a["bbox"][1], b["bbox"][1]),
                   max(a["bbox"][2], b["bbox"][2]), max(a["bbox"][3], b["bbox"][3]))
            candidates.append(dict(text="".join(parts), members=[a["id"], b["id"]], bbox=box,
                                   source_bboxes=[a["bbox"], b["bbox"]], prior=a["label"] == MODEL or b["label"] == MODEL))
    # 叠排组合必须是型号主干与订货后缀，不能凭两个完整型号或厂商标志就拼接。
    # 两片段字号比例至少 0.65；水平中心差最多 0.45 倍字号，垂直间隔最多 0.80 倍。
    for a in pool:
        stem = re.sub(r"\s+", "", a["text"])
        if not re.fullmatch(r"[A-Za-z]{2,6}\d{3,}[A-Za-z0-9]*", stem) or _pin_shape(stem):
            continue
        for b in pool:
            suffix = re.sub(r"\s+", "", b["text"])
            glyph = max(a["glyph"], b["glyph"])
            if (a["id"] == b["id"] or
                    not re.fullmatch(r"[A-Za-z]{1,6}\d{1,2}[A-Za-z0-9+-]{1,8}", suffix) or
                    re.fullmatch(r"[A-Za-z]{2,6}\d{3,}[A-Za-z0-9]*", suffix) or
                    _pin_shape(suffix) or PACKAGE.match(suffix) or
                    not all(_inside(r["center"],chip) and _depth(r["center"],chip) >= .08*short for r in (a,b)) or
                    not a["bbox"][1] < b["bbox"][1] or
                    not -.15*glyph <= b["bbox"][1]-a["bbox"][3] <= .80*glyph or
                    abs(a["center"][0]-b["center"][0]) > .45*glyph or
                    min(a["glyph"],b["glyph"])/glyph < .65):
                continue
            box = _envelope([a["bbox"],b["bbox"]])
            candidates.append(dict(text=stem+suffix,members=[a["id"],b["id"]],bbox=box,
                                   source_bboxes=[a["bbox"],b["bbox"]],prior=a["label"] == MODEL,
                                   composition="stacked_model_suffix"))
    for c in candidates:
        text = c["text"]
        compact = re.sub(r"\s+", "", text)
        alpha = bool(re.search(r"[A-Za-z]", compact))
        digit = bool(re.search(r"\d", compact))
        reasons = []
        if (not alpha or len(compact) < 4 or ANNOTATION.fullmatch(text) or
                UNIT.fullmatch(text) or PACKAGE.match(text) or _pin_shape(text) or
                not re.fullmatch(r"[A-Za-z0-9_.+()/-]+", compact)):
            c.update(score=0., reasons=["not_model_shape"])
            continue
        p = _center(c["bbox"])
        depth = _depth(p, chip)/short
        center_distance = math.hypot((p[0]-(chip[0]+chip[2])/2)/(chip[2]-chip[0]),
                                     (p[1]-(chip[1]+chip[3])/2)/(chip[3]-chip[1]))
        score = (.52 if digit else .18) + (.12 if c["prior"] else 0.)
        score += .20*max(0., 1.-1.7*center_distance)
        score += .14*max(0., min(1., depth/.20))
        if not _inside(p, chip):
            heading = (c["prior"] and re.fullmatch(r"[A-Z]{2,6}\d+[A-Z0-9]*(?:[-+][A-Z0-9]+)+", compact) and
                       abs(p[0]-(chip[0]+chip[2])/2) <= .20*(chip[2]-chip[0]) and
                       _outside_distance(p, chip) <= .60*(chip[3]-chip[1]))
            # 实际标题可能左对齐、以数字开头，或在数字前有连字符。
            # 须位于芯片水平跨度内且紧邻上/下边缘，同时有至少 0.60 的型号分类先验。
            # 相邻距离上限为 max(1.5 倍字号, 0.10 倍芯片短边)；通过后给 0.76 分。
            # 不依据文件名或器件目录猜测型号。
            b=c["bbox"]
            glyph=_glyph(b)
            compact_heading = (len(c["members"]) == 1 and c["prior"] and
                any(r["id"] == c["members"][0] and r["prior"] >= .60 for r in pool) and
                re.fullmatch(r"(?:[A-Za-z]{1,6}\d{3,}[A-Za-z0-9]*(?:[-+][A-Za-z0-9]+)*|"
                             r"[A-Za-z]{2,6}-\d{2,}[A-Za-z0-9]+(?:[-+][A-Za-z0-9]+)*|"
                             r"\d{3,}[A-Za-z][A-Za-z0-9]*(?:[-+][A-Za-z0-9]+)+)",compact) and
                chip[0]-.15*glyph <= b[0] and b[2] <= chip[2]+.15*glyph and
                (b[3] <= chip[1]+.5*glyph or b[1] >= chip[3]-.5*glyph) and
                _outside_distance(p,chip) <= max(1.5*glyph,.10*short))
            if heading:
                score = .76
                reasons.append("aligned_external_model_heading")
            elif compact_heading:
                score = .76
                reasons.append("adjacent_printed_model_heading")
            else:
                score -= .30 + .45*min(1., _outside_distance(p, chip)/short)
                reasons.append("outside_requires_stronger_evidence")
        if re.fullmatch(r"[A-Za-z]{1,4}\d{1,2}", compact) and depth < .18:
            score -= .30
            reasons.append("short_edge_pin_like")
        if c.get("pin_prior") and len(compact) <= 7:
            score -= .20
            reasons.append("short_without_model_prior")
        if c.get("composition"):
            score += .06
            reasons.append(c["composition"])
        c.update(score=round(max(0., min(1., score)), 4), reasons=reasons)
    return sorted(candidates, key=lambda c: c["score"], reverse=True)


def _pair_geometry(number, name, chip, pitches, directions=None, offsets=None, normal_scale=.65):
    """按芯片边缘的法向/切向通道匹配，而非按到芯片中心的圆形半径匹配。

    切向偏差先扣除已证实的基线偏移，再除以允许误差。
    有真实间距时，上限为 max(1.35 倍字号, 0.48 倍间距)，否则为 2.3 倍字号。
    法向距离为编号中心到名称框投影区间的距离，上限为 max(4 倍字号, 法向尺寸乘比例)。
    默认比例 normal_scale=0.65；仅经支持验证的远端标签可用 0.90。
    """
    w, h = chip[2]-chip[0], chip[3]-chip[1]
    cx, cy = _center(chip)
    nx, ny = number["center"]
    tx, ty = name["center"]
    best = None
    for side in number["sides"]:
        vertical = side in ("left", "right")
        b = name["bbox"]
        if ((side == "left" and b[0] > cx) or (side == "right" and b[2] < cx) or
                (side == "up" and b[1] > cy) or (side == "down" and b[3] < cy)):
            continue
        direction = (directions or {}).get(side)
        outward = (tx < chip[0] if side == "left" else tx > chip[2] if side == "right"
                   else ty < chip[1] if side == "up" else ty > chip[3])
        if direction and outward != (direction == "outward"):
            continue
        offset = (offsets or {}).get(side, 0.)
        tangent = abs((ty-ny if vertical else tx-nx)-offset)
        # 取编号中心到名称框投影区间的距离，避免长名称的远端拉大匹配距离。
        normal = max(b[0]-nx, nx-b[2], 0.) if vertical else max(b[1]-ny, ny-b[3], 0.)
        glyph = max(number["glyph"], name["glyph"])
        pitch = pitches.get(side, glyph*2.5)
        tolerance = max(glyph*1.35, pitch*.48) if side in pitches else glyph*2.3
        normal_limit = max(glyph*4., normal_scale*(w if vertical else h))
        if tangent > tolerance or normal > normal_limit:
            continue
        # 基础评分不预设编号/名称一定在芯片内或外；已学到的方向由前面的门控约束。
        # 切向误差权重 0.50，法向距离权重 0.22，均作用于归一化后的比值。
        # 缺少名称先验、缺少语法、单字符及不符合所属边缘的位置会分别扣分。
        score = 1. - .50*tangent/tolerance - .22*normal/normal_limit
        if name["label"] != PIN:
            score -= .06 if _pin_shape(name["text"]) else .18
        if not _pin_shape(name["text"]):
            score -= .08
        if re.fullmatch(r"[A-Za-z]", name["text"].strip()):
            # 单字母常来自接线符号；扣 0.26 排序分（不是概率），抑制它抢占完整名称。
            # 不适用于 D+/V+ 等带语义符号的完整名称；单字母仍可凭明确邻接证据通过。
            score -= .26
            if _depth(name["center"], chip) > .22*min(w, h):
                score -= .16
        if (b[2]-b[0] <= 2.5*name["glyph"] and b[3]-b[1] <= 2.5*name["glyph"] and
                _inside(name["center"], chip) and side not in _text_sides(b, chip, name["glyph"])):
            score -= .24
        info = dict(score=round(score, 4), side=side, tangent=round(tangent, 3),
                    normal=round(normal, 3), offset=round(offset, 3))
        if best is None or score > best["score"]:
            best = info
    return best


def _refine_number_sides(numbers, chip):
    """用对齐的编号行/列纠正检测框截断造成的拐角归边歧义。

    连续编号且间距规则的至少 3 个真实锚点优先于偶然拐角排布；
    规则间距要求最大间距偏差不超过中位间距的 0.35。
    """
    short = min(chip[2]-chip[0], chip[3]-chip[1])
    cx, cy = _center(chip)
    for n in numbers:
        evidence = []
        original_sides = n["sides"]
        for axis in (0, 1):
            group = [r for r in numbers if abs(r["center"][axis]-n["center"][axis]) <= .75*max(r["glyph"], n["glyph"])]
            span = max((r["center"][1-axis] for r in group), default=0)-min((r["center"][1-axis] for r in group), default=0)
            if (len(group) >= 3 and span >= .20*short) or (len(group) >= 2 and span >= .45*short):
                side = ("left" if n["center"][0] < cx else "right") if axis == 0 else ("up" if n["center"][1] < cy else "down")
                outside_side = (n["center"][0] < chip[0] if side == "left" else
                                n["center"][0] > chip[2] if side == "right" else
                                n["center"][1] < chip[1] if side == "up" else n["center"][1] > chip[3])
                if side in original_sides or (outside_side and len(group) >= 3):
                    distance = (abs(n["center"][0]-chip[0]) if side == "left" else
                                abs(n["center"][0]-chip[2]) if side == "right" else
                                abs(n["center"][1]-chip[1]) if side == "up" else abs(n["center"][1]-chip[3]))
                    # 连续且间距规则的编号排列，比包含跳号的偶然拐角行更可信。
                    ordered = sorted(group, key=lambda r:r["center"][1-axis])
                    sequence = [r.get("no", int(r.get("text", "0"))) for r in ordered]
                    contiguous = all(abs(b-a) == 1 for a,b in zip(sequence,sequence[1:]))
                    gaps = [b["center"][1-axis]-a["center"][1-axis] for a,b in zip(ordered,ordered[1:])]
                    step = median(gaps) if gaps else 0.
                    regular = step > 0 and max(abs(g-step) for g in gaps) <= .35*step
                    evidence.append((contiguous and regular and len(group) >= 3, len(group), -distance, span, side))
        if evidence:
            n["sides"] = [max(evidence)[4]]


def _inline_geometry(number, name):
    """同排紧邻关系的支持评分，不单独绕过基础布局候选。

    横排：竖直重叠至少 55%，水平间隔不超过 0.8 倍字号，中心距离不超过 4 倍字号。
    上/下边竖排：横向重叠至少 55%，纵向端点间隔不超过 0.8 倍字号。
    初始排序分 0.94，再扣除 0.08 倍归一化间隔；不表示识别正确的概率。
    """
    if not _pin_shape(name["text"]):
        return None
    a, b = number["bbox"], name["bbox"]
    overlap = max(0., min(a[3], b[3])-max(a[1], b[1]))
    height = min(a[3]-a[1], b[3]-b[1])
    gap = max(a[0]-b[2], b[0]-a[2], 0.)
    glyph = max(number["glyph"], name["glyph"])
    if overlap >= .55*height and gap <= .8*glyph and math.dist(number["center"], name["center"]) <= 4*glyph:
        return dict(score=.94-.08*gap/glyph, side=number["sides"][0], tangent=0., normal=round(gap, 3))
    # 上/下边竖排文字使用真实框的横向投影和相邻端点，而不是长文本中心距离。
    # 重叠至少短框宽度的 55%，间隔最多 0.8 倍字号；仍须通过基础边缘方向门控。
    overlap_x = max(0., min(a[2], b[2])-max(a[0], b[0]))
    width = min(a[2]-a[0], b[2]-b[0])
    gap_y = max(a[1]-b[3], b[1]-a[3], 0.)
    if (number["sides"][0] in ("up", "down") and overlap_x >= .55*width and
            gap_y <= .8*glyph):
        return dict(score=.94-.08*gap_y/glyph, side=number["sides"][0], tangent=0., normal=round(gap_y,3))
    return None


def _layout_directions(numbers, names, chip, pitches):
    """由多个独立锚点学习某条芯片边上的名称位于内部还是外部。

    至少 3 个不同名称来源才能投票；外侧占比至少 0.75 才确认向外，
    不超过 0.25 才确认向内。其它情况不强加方向约束。
    """
    votes = defaultdict(list)
    for number in numbers:
        choices = []
        for name in names:
            if not _pin_shape(name["text"]):
                continue
            fit = _pair_geometry(number, name, chip, pitches)
            if fit and fit["score"] >= .40:
                choices.append((fit["score"], fit["side"], name))
        if choices:
            _, side, name = max(choices, key=lambda x: x[0])
            x, y = name["center"]
            outward = x < chip[0] if side == "left" else x > chip[2] if side == "right" else y < chip[1] if side == "up" else y > chip[3]
            votes[side].append((name["id"], outward))
    result = {}
    for side, items in votes.items():
        unique = dict(items)
        if len(unique) >= 3:
            ratio = sum(unique.values())/len(unique)
            if ratio >= .75 or ratio <= .25:
                result[side] = "outward" if ratio >= .75 else "inward"
    return result


def _lane_supported(record, names):
    for axis in (0, 1):
        aligned = [r for r in names if r["id"] != record["id"] and r["label"] == PIN and
                   abs(r["center"][axis]-record["center"][axis]) <= 1.5*max(record["glyph"], r["glyph"])]
        if len(aligned) >= 2:
            return True
    return False


def _layout_offsets(numbers, names, chip, pitches, directions):
    """依据真实行列顺序校准基线偏移，不逐点选择最近邻。

    窗口至少包含 3 对，且覆盖该边不少于 80% 的可用编号；
    偏移绝对值不超过 0.80 倍间距，残差绝对偏差中位数不超过 0.25 倍字号，
    最大残差不超过 0.60 倍字号。支持相近但偏移相差较大的方案视为相位歧义，不接受。
    缺失行或多余行通过选择真实窗口避开，不补行、不生成坐标；校准只影响评分。
    """
    offsets, evidence = {}, {}
    for side in SIDES:
        axis = 1 if side in ("left", "right") else 0
        ns = sorted([n for n in numbers if n["sides"] == [side]], key=lambda r:r["center"][axis])
        if len(ns) < 3 or len({n["no"] for n in ns}) != len(ns):
            continue
        pool = [r for r in names if _pin_shape(r["text"]) and len(_norm(r["text"])) > 1 and
                _outside_distance(r["center"], chip) <= max(r["glyph"], .12*min(chip[2]-chip[0],chip[3]-chip[1])) and
                any((_pair_geometry(n, r, chip, pitches, directions) or {}).get("side") == side for n in ns)]
        # 按朝向芯片的文本端点聚类，相邻端点距离超过 1.2 倍字号则另起一组。
        # 避免把远端重复网络标签和靠近芯片的名称混成同一列。
        endpoint = {"left":0,"right":2,"up":1,"down":3}[side]
        groups = []
        for r in sorted(pool, key=lambda r:r["bbox"][endpoint]):
            if not groups or abs(r["bbox"][endpoint]-median(t["bbox"][endpoint] for t in groups[-1])) > 1.2*r["glyph"]:
                groups.append([r])
            else:
                groups[-1].append(r)
        proposals = []
        for group in groups:
            ts = sorted(group, key=lambda r:r["center"][axis])
            glyph = median(t["glyph"] for t in ts)
            pitch = pitches.get(side, 2.5*glyph)
            # 搜索真实、有序窗口，允许避开异常端点或缺失 OCR 行，
            # 不把两列所有记录强行逐项配对，以免整体错位。
            minimum = max(3, math.ceil(.8*len(ns)))
            for count in range(min(len(ns),len(ts)), minimum-1, -1):
                for start_n in range(len(ns)-count+1):
                    for start_t in range(len(ts)-count+1):
                        nwin, twin = ns[start_n:start_n+count], ts[start_t:start_t+count]
                        delta = [t["center"][axis]-n["center"][axis] for n,t in zip(nwin,twin)]
                        off = median(delta)
                        mad = median(abs(d-off) for d in delta)
                        if abs(off) > .8*pitch or mad > .25*glyph or max(abs(d-off) for d in delta) > .6*glyph:
                            continue
                        proposals.append(dict(count=count,mad=mad,offset=off,glyph=glyph,
                                              number_ids=[r["id"] for r in nwin],name_ids=[r["id"] for r in twin]))
        if proposals:
            best = min(proposals,key=lambda p:(-p["count"],p["mad"],abs(p["offset"])))
            competing = [p for p in proposals if abs(p["offset"]-best["offset"]) > .6*best["glyph"] and
                         p["count"] == best["count"] and abs(p["mad"]-best["mad"]) <= .10*best["glyph"]]
            if not competing:
                offsets[side] = best["offset"]
                evidence[side] = dict(offset=best["offset"],residual_mad=best["mad"],
                                     number_ids=best["number_ids"],name_ids=best["name_ids"],
                                     registration="observed_ordered_window")
    # 对边缺行排列可借用已证实的偏移，但须有 3 个不同真实锚点及名称重新佐证，
    # 且两边方向相同；匹配分数至少 0.70，切向残差最多 0.30 倍字号。
    # 不虚构缺失行或坐标。
    for side, opposite in (("left","right"),("right","left"),("up","down"),("down","up")):
        if side in offsets or opposite not in offsets or not directions.get(side) or directions.get(side) != directions.get(opposite):
            continue
        off = offsets[opposite]
        ns = [n for n in numbers if n["sides"] == [side]]
        fitted = []
        for n in ns:
            options = []
            for r in names:
                if not _pin_shape(r["text"]) or len(_norm(r["text"])) <= 1:
                    continue
                f = _pair_geometry(n,r,chip,pitches,directions,{side:off})
                if f and f["score"] >= .70 and f["tangent"] <= .30*max(n["glyph"],r["glyph"]):
                    options.append((f["score"],r))
            if options:
                _,r = max(options,key=lambda item:item[0])
                fitted.append((n,r))
        if len(fitted) >= 3 and len({r["id"] for _,r in fitted}) == len(fitted):
            offsets[side] = off
            evidence[side] = dict(offset=off,transferred_from=opposite,
                                 number_ids=[n["id"] for n,_ in fitted], name_ids=[r["id"] for _,r in fitted])
    return offsets, evidence


def _compact_suffix(record, embedded, seen, chip):
    """只有已有嵌入编号惯例时才拆名称末尾数字。

    至少有两个明确的编号—名称混合标签和三个已见编号才能提供惯例支持。
    不剥离 GPIO1、INT2、GND2、LED3、TXD1 等语义通道后缀。
    编号须来自实际字符串；端点数字最多接受已见最大编号的下一位，不外推。
    """
    m = re.fullmatch(r"([A-Za-z][A-Za-z_/+-]*?)(\d{1,3})", record["text"])
    if not m or len(embedded) < 2 or len(seen) < 3:
        return None
    name, no = m[1], int(m[2])
    if not _pin_shape(name) or re.match(r"^(?:GPIO|INT|GND|[ADPL]GND|LED|PD|TX|RX|FLAG|VDD\d*V)$", name, re.I):
        return None
    if no in seen or no <= 0 or no > max(seen)+1 or max(seen) > len(seen)+3:
        return None
    short = min(chip[2]-chip[0],chip[3]-chip[1])
    if _outside_distance(record["center"], chip) > max(2*record["glyph"], .12*short) or _depth(record["center"],chip) > .32*short:
        return None
    # 在同一法向轴上须有两个明确混合标签对齐佐证，误差最多 1.5 倍字号。
    for axis in (0,1):
        corroborating = [r for r in embedded if abs(r["center"][axis]-record["center"][axis]) <=
                         1.5*max(record["glyph"],r["glyph"])]
        if len(corroborating) >= 2:
            return no, name
    return None


def _solve_edges(edges, models):
    """联合求解稀疏型号—引脚候选；允许不匹配，不强行覆盖全部文本。

    每个物理编号最多一条关系，每个真实来源最多占一个解释角色，最多选择一个型号，
    同一边上的逆序连线互斥。显式多编号声明在此之前单独固定，不受单关系来源约束误删。
    引脚目标项为 score-0.32；型号目标项为 2*(score-0.62)，均衡两个角色的竞争。
    """
    if not edges and not models:
        return [], None, "empty"
    try:
        from ortools.sat.python import cp_model
    except ImportError:
        # 若没有 CP-SAT，使用同一约束模型的混合整数线性规划回退，不改用贪心。
        from scipy.optimize import milp, Bounds, LinearConstraint
        import numpy as np
        count = len(edges)+len(models)
        groups = defaultdict(set)
        for i, edge in enumerate(edges):
            groups[("number", edge["no"])].add(i)
            for member in edge["members"]:
                groups[("member", member)].add(i)
        for j, model in enumerate(models, len(edges)):
            groups[("model", 0)].add(j)
            for member in model["members"]:
                groups[("member", member)].add(j)
        for i, edge in enumerate(edges):
            for j, other in enumerate(edges[:i]):
                if _crosses(edge, other):
                    groups[("cross", i, j)].update((i, j))
        rows = np.zeros((len(groups), count))
        for row, group in zip(rows, groups.values()):
            row[list(group)] = 1
        # 0.32/0.62 是选择收益的基线，不是 OCR 置信度；型号收益还乘 2。
        weights = [e["score"]-.32 for e in edges] + [2*(m["score"]-.62) for m in models]
        result = milp(-np.array(weights), integrality=np.ones(count), bounds=Bounds(0, 1),
                      constraints=LinearConstraint(rows, -np.inf, 1),
                      # 单次求解最多 0.5 秒；反事实重求解分别计时，不是整图总时限。
                      options={"time_limit": .5})
        values = result.x if result.x is not None else np.zeros(count)
        return [i for i in range(len(edges)) if values[i] > .5], next((j for j in range(len(models)) if values[len(edges)+j] > .5), None), "scipy_milp" if result.status == 0 else "scipy_milp_feasible"
    problem = cp_model.CpModel()
    ev = [problem.NewBoolVar(f"pair_{i}") for i in range(len(edges))]
    mv = [problem.NewBoolVar(f"model_{i}") for i in range(len(models))]
    groups = defaultdict(list)
    for var, edge in zip(ev, edges):
        groups[("number", edge["no"])].append(var)
        for member in edge["members"]:
            groups[("member", member)].append(var)
    for var, model in zip(mv, models):
        groups[("model", 0)].append(var)
        for member in model["members"]:
            groups[("member", member)].append(var)
    for variables in groups.values():
        problem.Add(sum(variables) <= 1)
    for i, edge in enumerate(edges):
        for j, other in enumerate(edges[:i]):
            if _crosses(edge, other):
                problem.Add(ev[i]+ev[j] <= 1)
    # CP-SAT 使用整数目标：引脚项放大 10000 倍，型号项放大 20000 倍保留双倍权重。
    problem.Maximize(sum(int(round(10000*(e["score"]-.32)))*v for e, v in zip(edges, ev)) +
                     sum(int(round(20000*(m["score"]-.62)))*v for m, v in zip(models, mv)))
    solver = cp_model.CpSolver()
    # 单次时限 0.5 秒；单线程、固定随机种子 0，用于提高回放一致性。
    # 可行解不等于证明最优；反事实关系会进一步要求两次求解均证明最优。
    solver.parameters.max_time_in_seconds = .5
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = 0
    status = solver.Solve(problem)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return [], None, "cp_sat_no_solution"
    return [i for i, v in enumerate(ev) if solver.Value(v)], next((j for j, v in enumerate(mv) if solver.Value(v)), None), "cp_sat" if status == cp_model.OPTIMAL else "cp_sat_feasible"


def _assignment_value(edges, models, selected, model_index):
    return (sum(round(10000*(edges[i]["score"]-.32)) for i in selected) +
            (round(20000*(models[model_index]["score"]-.62)) if model_index is not None else 0))/10000


def _new_relation_stability(edges, models, chosen, model_index, solver):
    """对新增的片段组合/远端标签关系执行反事实全局分差检验。

    禁止当前关系后重新求解整个候选图，检查是否存在几乎等价的全局解释。
    原问题和反事实问题都须证明最优，且目标分差至少 0.045 才接受；
    分差属于排序目标，不是正确概率。本检验不对所有普通空间关系逐条执行。
    """
    evidence = {}
    current = _assignment_value(edges,models,chosen,model_index)
    for i in chosen:
        if not edges[i].get("relation"):
            continue
        alt_edges = edges[:i]+edges[i+1:]
        alt_chosen, alt_model, alt_solver = _solve_edges(alt_edges,models)
        gap = round(current-_assignment_value(alt_edges,models,alt_chosen,alt_model),4)
        proven = solver in ("cp_sat","scipy_milp") and alt_solver in ("cp_sat","scipy_milp","empty")
        evidence[i] = dict(global_margin=gap, alternative_solver=alt_solver,
                           accepted=proven and gap >= .045)
    return evidence


def _crosses(a, b):
    """检测同一边上的编号/名称顺序是否相反；嵌入标签及共来源关系不作交叉判定。"""
    if (a["side"] != b["side"] or a["embedded"] or b["embedded"] or
            a["no"] == b["no"] or set(a["members"]) & set(b["members"])):
        return False
    axis = 1 if a["side"] in ("left", "right") else 0
    return ((a["number_center"][axis]-b["number_center"][axis]) *
            (a["name_center"][axis]-b["name_center"][axis]) < 0)


def _sort_names(names):
    """无显式编号时按行从上到下、行内从左到右排列。

    同行容差为 max(5 像素, 0.75 倍字形尺度中位数)，不是物理引脚编号规则。
    """
    if not names:
        return []
    tolerance = max(5., .75*median(r["glyph"] for r in names))
    rows = []
    for r in sorted(names, key=lambda r: (r["center"][1], r["center"][0])):
        if not rows or abs(r["center"][1]-median(x["center"][1] for x in rows[-1])) > tolerance:
            rows.append([r])
        else:
            rows[-1].append(r)
    return [r for row in rows for r in sorted(row, key=lambda x: x["center"][0])]


def _number_evidence(numbers, names, chip):
    """拒绝孤立图形数字触发编号模式；不修正数字，也不填补缺失编号。

    三个及以上观测保留原布局判定；只有一两个时须存在多字符真实名称的紧邻证据。
    仅当至少四个名称（其中三个内部完整语法名称）、分属至少两侧且没有可靠数字时，
    才允许名称模式。这些数量是保守回退的证据下限，不是实际引脚总数的估计。
    """
    if len(numbers) >= 3 or not numbers:
        return numbers, []
    credible = [r for r in names if _pin_shape(r["text"]) and len(_norm(r["text"])) > 1 and
                _inside(r["center"],chip)]
    # 不用一个错误数字自动掩盖真实、稀疏的编号图；缺少名称布局证据时保持原行为。
    if len(credible) < 3 or len(names) < 4 or len({s for r in credible for s in _text_sides(r["bbox"],chip,r["glyph"])}) < 2:
        return numbers, []
    supported = [n for n in numbers if any(_inline_geometry(n,r) for r in names
                  if _pin_shape(r["text"]) and len(_norm(r["text"])) > 1)]
    if supported:
        return numbers, []
    return [], numbers


def _auto_non_pin(record, chip, names):
    """名称模式中区分说明/系列标识与引脚，返回拒绝原因或 None。

    中心说明要求距最近边至少短边的 18%，避免边缘同名引脚被全局禁用。
    字符列对齐容差为较大字号的 60%；重复至少三次且有四条完整名称支持才排除。
    未识别语法的短器件/型号标识须两条同侧名称佐证；普通未知引脚不按长度过滤。
    只用于主芯片候选，不改变芯片外普通器件分类规则。
    """
    text = record["text"].strip()
    short = min(chip[2]-chip[0],chip[3]-chip[1])
    if (_inside(record["center"],chip) and _depth(record["center"],chip) >= .18*short and
            re.fullmatch(r"(?:AC[- ]DC|CLOCK\s*/\s*CALENDAR|ALS)",text,re.I)):
        return "interior_function_description"
    if re.fullmatch(r"[A-Za-z]{1,6}\d{2,}[A-Za-z0-9]*[xX]{1,2}",text) and not _pin_shape(text):
        return "printed_model_family"
    if len(text) == 1 and _inside(record["center"],chip):
        # 同一内部列重复三个以上的单字符且无完整名称同列，常为隔离虚线的 OCR 碎片。
        # 至少四个完整引脚名称提供独立布局证据；单个真实 I/V/W 名称不据此删除。
        repeated = [r for r in names if r["text"] == text and _inside(r["center"],chip) and
                    abs(r["center"][0]-record["center"][0]) <= .6*max(r["glyph"],record["glyph"])]
        complete = [r for r in names if len(_norm(r["text"])) > 1 and _pin_shape(r["text"])]
        if len(repeated) >= 3 and len(complete) >= 4 and not any(
                abs(r["center"][0]-record["center"][0]) <= .6*max(r["glyph"],record["glyph"]) for r in complete):
            return "repeated_interior_single_glyph"
    if len(_norm(text)) <= 3 and not _pin_shape(text) and record["label"] in PROTECTED | {MODEL}:
        # 短标识必须有同侧、同端点列的两条独立名称支持，不能只凭附近任意两行放行。
        support = set()
        for side in _text_sides(record["bbox"],chip,record["glyph"]):
            endpoint = {"left":2,"right":0,"up":3,"down":1}[side]
            for other in names:
                if (other["id"] != record["id"] and _pin_shape(other["text"]) and
                        side in _text_sides(other["bbox"],chip,other["glyph"]) and
                        abs(other["bbox"][endpoint]-record["bbox"][endpoint]) <= .6*max(other["glyph"],record["glyph"])):
                    support.add(other["id"])
        if len(support) < 2:
            return "short_unconfirmed_identifier"
    return None


def _split_auto_names(record, chip):
    """仅拆明确空白分隔的完整电源/地名称；不拆 SPI MISO、RESET OUTPUT 等功能短语。

    输出多个语义关系，共享真实 OCR 框；不伪造每个词的独立坐标。
    只允许位于边缘的单行框（长宽比至少 2）含 2～4 个完整语法名称；
    框深度最多为短边的 0.18，独立词至少两字符。电源/地缩写白名单避免拆功能短语；
    不按字典补不存在的词，也不用于显式编号模式的数量猜测。
    """
    parts = record["text"].split()
    b = record["bbox"]
    short = min(chip[2]-chip[0],chip[3]-chip[1])
    if (not 2 <= len(parts) <= 4 or (b[2]-b[0]) < 2*(b[3]-b[1]) or
            _depth(record["center"],chip) > .18*short or
            any(len(p) < 2 or not re.fullmatch(r"(?:[ADNP]?V(?:DD|CC|SS|IN|OUT|REF)\w*|[ADPL]?GND\w*)",p,re.I) for p in parts) or
            re.search(r"(?:\b(?:FROM|TO|SPI|SPC|SDI|SDO|OCS|EXT|BT|MOT)\s|[()/])",record["text"],re.I)):
        return [record["text"]]
    return parts


def _observed_pad_pairs(texts, classes, chip):
    """Reuse a printed number and name observed inside the same measured block."""
    if chip is None:return []
    groups=defaultdict(dict)
    for index,t in enumerate(texts):
        box=t.get('observed_pin_pad_bbox');role=t.get('observed_pin_pad_role')
        owner=t.get('observed_pin_pad_chip_bbox')
        if t.get('ocr_source')!='observed_pin_block' or not box or role not in {'number','name'}:continue
        if not owner or any(abs(a-b)>1 for a,b in zip(owner,chip)):continue
        key=tuple(box)
        if role in groups[key]:groups[key][role]=None
        else:groups[key][role]=(index,t)
    pairs=[]
    for box,g in groups.items():
        if not g.get('number') or not g.get('name'):continue
        ni,n=g['number'];ti,t=g['name']
        number=str(n.get('extracted_content',n.get('text',''))).strip()
        name=str(t.get('extracted_content',t.get('text',''))).strip()
        if not re.fullmatch(r'[1-9][0-9]{0,3}',number) or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_/.+()-]{1,30}',name):continue
        nb=_box(n.get('bbox_coords',n.get('bbox')));tb=_box(t.get('bbox_coords',t.get('bbox')))
        evidence=t.get('observed_pin_pad_evidence',{})
        if (not nb or not tb or evidence.get('number_score',0)<.9 or evidence.get('name_score',0)<.7
                or not _inside(_center(nb),box) or not _inside(_center(tb),box)
                or not _inside(_center(box),chip) or nb[1]>=tb[1]):continue
        if classes[ni] is None or classes[ti] is None or classes[ti].get('predicted_label')==NUMBER:continue
        pairs.append(dict(pin_no=int(number),pin_name=name,pin_no_bbox=nb,pin_name_bbox=tb,
            distance=round(math.dist(_center(nb),_center(tb)),2),side=t.get('observed_pin_pad_side'),method='observed_pad',score=min(evidence['number_score'],evidence['name_score']),
            source_ids=[ni,ti],pin_name_source_ids=[ti],pin_name_source_bboxes=[tb],
            coordinate_scope='separate_observed_rows_in_same_pin_block',observed_pin_pad_bbox=list(box)))
    counts=defaultdict(int)
    for p in pairs:counts[p['pin_no']]+=1
    return [p for p in pairs if counts[p['pin_no']]==1]


def _unpaired_observed_numbers(texts, original, chip, pairs):
    """A clear printed pin number remains useful even without a printed name."""
    if not chip:return []
    explicit=[p for p in pairs if p.get('method')!='auto' and p.get('pin_no_bbox')]
    if len(explicit)<3:return []
    used={i for p in pairs for i in p.get('source_ids',[])}
    numbers={p['pin_no'] for p in explicit}
    options=[]
    for index,(text,classification) in enumerate(zip(texts,original)):
        if index in used or not classification or classification.get('predicted_label')!=NUMBER:continue
        content=str(text.get('extracted_content',text.get('text',''))).strip()
        box=_box(text.get('bbox_coords',text.get('coord')))
        if not box or not re.fullmatch(r'[1-9][0-9]{0,2}',content):continue
        no=int(content);center=_center(box)
        if (no in numbers or no>max(numbers)+2
                or float(classification.get('confidence',0))<.9):continue
        distances=dict(left=abs(center[0]-chip[0]),right=abs(chip[2]-center[0]),up=abs(center[1]-chip[1]),down=abs(chip[3]-center[1]))
        side=min(distances,key=distances.get)
        lane_gap_limit=0.
        if not _inside(center,chip):
            # An exterior number needs an already observed same-face lane.
            # This does not infer the number from its neighbors.
            exterior=[]
            if center[0]<chip[0]:exterior.append('left')
            if center[0]>chip[2]:exterior.append('right')
            if center[1]<chip[1]:exterior.append('up')
            if center[1]>chip[3]:exterior.append('down')
            if len(exterior)!=1:continue
            side=exterior[0]
            peers=[p for p in explicit if p.get('side')==side]
            if len(peers)<3:continue
            normal=0 if side in ('left','right') else 1
            positions=[_center(p['pin_no_bbox'])[normal] for p in peers]
            scale=median(p['pin_no_bbox'][3]-p['pin_no_bbox'][1] for p in peers)
            tangent=1-normal
            if (max(positions)-min(positions)>max(6.,scale)
                    or abs(center[normal]-median(positions))>max(4.,scale*.6)
                    or not chip[tangent]<center[tangent]<chip[tangent+2]):continue
            edge={'left':chip[0],'right':chip[2],'up':chip[1],'down':chip[3]}[side]
            peer_gaps=[max(p['pin_no_bbox'][normal]-edge,edge-p['pin_no_bbox'][normal+2],0.) for p in peers]
            lane_gap_limit=median(peer_gaps)+max(4.,scale*.3)
        axis=0 if side in ('left','right') else 1
        edge={'left':chip[0],'right':chip[2],'up':chip[1],'down':chip[3]}[side]
        normal_gap=max(box[axis]-edge,edge-box[axis+2],0.)
        if normal_gap>max(8.,box[3]-box[1],lane_gap_limit):continue
        ordered=sorted(distances.values())
        if not lane_gap_limit and ordered[1]-ordered[0]<max(4.,(box[3]-box[1])*.5):continue
        options.append(dict(pin_no=no,pin_name='',pin_no_bbox=box,pin_name_bbox=None,
            distance=None,method='observed_number',side=side,score=float(classification['confidence']),
            source_ids=[index],pin_name_source_ids=[],pin_name_source_bboxes=[],
            coordinate_scope='observed_number_without_name'))
    counts=defaultdict(int)
    for p in options:counts[p['pin_no']]+=1
    return [p for p in options if counts[p['pin_no']]==1]


def resolve_chip_texts(successful_text_results, classification_results, chip_boxes, output_path=None):
    """主入口：检查 OCR/类别一一对应，选择主芯片，构建候选并联合解析。

    返回类别更新、引脚关系、型号状态及诊断证据；所有编号和坐标均注明真实来源。
    只有完全缺少可用编号证据时才进入名称顺序编号模式，不用自动编号掩盖部分漏识别。
    """
    texts = list(successful_text_results)
    original = list(classification_results)
    if len(texts) != len(original):
        raise ValueError("OCR and classification lengths differ")
    classes = [dict(c) if c is not None else None for c in original]
    records = _records(texts, classes)
    boxes = [b for b in (chip_boxes or []) if _box(b)]
    if boxes and isinstance(boxes[0], dict):
        boxes.sort(key=lambda b: float(b.get("confidence", b.get("conf", 0))), reverse=True)
    chip = _box(boxes[0]) if boxes else None
    model_info = dict(primary_model="", model_status="unknown", model_candidates=[],
                      model_score=0., source_bboxes=[], source_ids=[])
    debug = dict(version=VERSION, chip_bbox=chip, input_count=len(texts),
                 protected_ids=[r["id"] for r in records if classification_is_frozen(r["label"],r["bbox"],chip)],
                 rejections=[], changes=[], candidate_models=[], candidate_edges=[])
    pairs = []
    observed_pairs = _observed_pad_pairs(texts, classes, chip)
    observed_ids = {i for p in observed_pairs for i in p['source_ids']}
    records = [r for r in records if r['id'] not in observed_ids]
    # 在组词、型号和引脚推断之前排除完整说明文本。
    # 原始 OCR 及类别仍保留，后续按芯片归属收纳并标记“仅收纳”。
    if chip is not None:
        ignored = [r for r in records if _inside(r["center"], chip) and
                   chip_collection_only_reason(r["text"])]
        ignored_ids = {r["id"] for r in ignored}
        records = [r for r in records if r["id"] not in ignored_ids]
        debug["rejections"].extend(dict(id=r["id"], text=r["text"],
                                        reason="collection_only_annotation") for r in ignored)
    if chip is None:
        debug.update(mode="no_chip", solver="empty")
    else:
        short = min(chip[2]-chip[0], chip[3]-chip[1])
        numbers, embedded, names = [], [], []
        declarations = []
        for r in records:
            parsed = _declared_pins(r["text"])
            if (parsed and _eligible(r["label"],r["bbox"],chip) and
                    _outside_distance(r["center"],chip) <= max(2*r["glyph"],.35*short)):
                declarations.append((r,parsed))
        # 相互矛盾的声明不能作为权威编号；其来源仍保留，
        # 不再把冲突声明改当普通名称，以免通过自动编号绕过拒绝。
        declared_sources = {r["id"] for r,_ in declarations}
        declared_numbers = set()
        for r,(nos,name) in declarations:
            if any(set(nos)&set(other_nos) for other,(other_nos,_) in declarations if other["id"] != r["id"]):
                debug["rejections"].append(dict(id=r["id"],text=r["text"],reason="conflicting_explicit_declarations"))
                continue
            for no in nos:
                pairs.append(dict(pin_no=no,pin_name=_pin_display(name),pin_name_raw=r["text"],
                                  pin_no_bbox=tuple(round(v) for v in r["bbox"]),
                                  pin_name_bbox=tuple(round(v) for v in r["bbox"]),distance=0.,method="declared",
                                  coordinate_scope="full_observed_declaration",score=.99,source_ids=[r["id"]],
                                  pin_name_source_ids=[r["id"]],pin_name_source_bboxes=[tuple(round(v) for v in r["bbox"])],
                                  declared_pin_numbers=nos))
            declared_numbers.update(nos)
        for r in records:
            if r["id"] in declared_sources:
                continue
            near = _outside_distance(r["center"], chip) <= max(2*r["glyph"], .30*short)
            edge = _depth(r["center"], chip) <= .32*short
            # 编号默认须位于芯片短边深度的 0.32 以内；框偏大时可放宽到 0.40，
            # 但必须已有同排有效名称佐证：竖直重叠至少 55%，水平间隔最多 1.5 倍字号。
            # 中央孤立的型号数字不能据此成为编号锚点。
            if not edge and r["label"] == NUMBER and _depth(r["center"],chip) <= .40*short:
                edge = any(_eligible(t["label"],t["bbox"],chip) and _pin_shape(t["text"]) and
                           max(0.,min(r["bbox"][3],t["bbox"][3])-max(r["bbox"][1],t["bbox"][1])) >=
                           .55*min(r["bbox"][3]-r["bbox"][1],t["bbox"][3]-t["bbox"][1]) and
                           max(r["bbox"][0]-t["bbox"][2],t["bbox"][0]-r["bbox"][2],0.) <= 1.5*max(r["glyph"],t["glyph"])
                           for t in records if t["id"] != r["id"])
            if ((r["label"] == NUMBER or _inside(r["center"],chip)) and
                    re.fullmatch(r"\d+", r["text"]) and int(r["text"]) > 0 and near and edge):
                numbers.append({**r, "no": int(r["text"]), "sides": _sides(r["center"], chip, r["glyph"])})
            elif _eligible(r["label"],r["bbox"],chip):
                parsed = _embedded(r["text"])
                # 明确的编号—名称混合标签可以稍微位于芯片外；
                # 器件参考编号或远处说明文字仍不能据此放行。
                # 明确标签用真实框到芯片的最近距离，避免长框中心远离边缘被误拒。
                b = r["bbox"]
                box_gap = math.hypot(max(chip[0]-b[2], b[0]-chip[2], 0.),
                                     max(chip[1]-b[3], b[1]-chip[3], 0.))
                embedded_near = box_gap <= max(2*r["glyph"], .18*short)
                footnote = parsed and re.fullmatch(r"NC\s*\(\s*\d+\s*\)", r["text"], re.I) and any(
                    x["label"] == NUMBER and x["text"].isdigit() for x in records)
                if parsed and embedded_near and edge and not footnote:
                    r["embedded"] = parsed
                    embedded.append(r)
                elif (not ANNOTATION.fullmatch(r["text"]) and (not UNIT.fullmatch(r["text"]) or _pin_shape(r["text"]) or
                      (_inside(r["center"],chip) and re.fullmatch(r"\d+(?:\.\d+)?\s*V",r["text"],re.I))) and
                      (len(r["text"]) != 1 or _pin_shape(r["text"])) and
                      re.search(r"[A-Za-z]", r["text"])):
                    names.append(r)
                else:
                    debug["rejections"].append(dict(id=r["id"], text=r["text"], reason="annotation_or_non_name"))
            elif r["label"] == NUMBER:
                debug["rejections"].append(dict(id=r["id"],text=r["text"],reason="numeric_anchor_outside_supported_edge"))
        # 已观测编号布局用于佐证嵌入编号解释，避免把日期或普通文字当作引脚。
        seen = {r["no"] for r in numbers} | {r["embedded"][0] for r in embedded}
        # 紧凑前缀数字须位于已见编号范围内且该编号尚未出现，才能尝试拆分。
        # 若编号 1 已存在，1PPS 不能被重复解释为另一条编号 1。
        for r in list(names):
            match = re.fullmatch(r"(\d{1,3})([A-Za-z][A-Za-z0-9_/+-]*)", r["text"])
            if (match and len(seen) >= 2 and int(match[1]) not in seen and
                    min(seen) < int(match[1]) < max(seen) and _pin_shape(match[2]) and
                    _outside_distance(r["center"], chip) <= max(.12*short, 2*r["glyph"])):
                r["embedded"] = (int(match[1]), match[2])
                embedded.append(r)
                names.remove(r)
                seen.add(int(match[1]))
        # 固定明确混合标签的快照，避免两个紧凑写法彼此循环佐证、形成假惯例。
        explicit_embedded = list(embedded)
        for r in list(names):
            parsed = _compact_suffix(r, explicit_embedded, seen, chip)
            if parsed:
                r["embedded"] = parsed
                embedded.append(r)
                names.remove(r)
                seen.add(parsed[0])
        approved = []
        for r in embedded:
            number, name = r["embedded"]
            suspicious_jump = number > max(8,2*len(seen)) and not any(abs(n["no"]-number) <= 2 for n in numbers)
            if suspicious_jump:
                debug["rejections"].append(dict(id=r["id"],text=r["text"],reason="unsupported_embedded_number_jump"))
            elif _pin_shape(name) or (len(seen) >= 3 and number <= max(seen) and max(seen) <= len(seen)+3):
                approved.append(r)
            else:
                debug["rejections"].append(dict(id=r["id"], text=r["text"], reason="unconfirmed_embedded_number"))
        embedded = approved
        if not embedded and not declarations:
            numbers, rejected_numbers = _number_evidence(numbers,names,chip)
            debug["rejections"].extend(dict(id=n["id"],text=n["text"],reason="unsupported_sparse_numeric_layout")
                                        for n in rejected_numbers)
        model_candidates = _make_model_candidates(records, chip, {r["id"] for r in embedded} | declared_sources, {r["id"] for r in numbers})
        _refine_number_sides(numbers, chip)
        # 同一物理编号不能重复分配；仅当相同数字的另一个观测在连续排列中顺序正确，
        # 才舍弃可证实的错序重复观测。不把错误数字改成猜测值。
        duplicates = defaultdict(list)
        for n in numbers:
            duplicates[n["no"]].append(n)
        discarded = set()
        for no, observations in duplicates.items():
            if len(observations) < 2:
                continue
            statuses = []
            for n in observations:
                if len(n["sides"]) != 1:
                    continue
                side = n["sides"][0]
                axis = 1 if side in ("left","right") else 0
                lane = sorted([t for t in numbers if t["sides"] == [side]],key=lambda t:t["center"][axis])
                index = next(i for i,t in enumerate(lane) if t["id"] == n["id"])
                if 0 < index < len(lane)-1:
                    before,after = lane[index-1]["no"],lane[index+1]["no"]
                    if abs(before-after) == 2:
                        statuses.append((n,before < no < after or after < no < before))
            if sum(valid for _,valid in statuses) == 1:
                for n,valid in statuses:
                    if not valid:
                        discarded.add(n["id"])
                        debug["rejections"].append(dict(id=n["id"],text=n["text"],reason="duplicate_number_out_of_order"))
        # 即使数字值被否定，它的位置仍是实际观测行；
        # 可保留给间距/基线校准，但不参与编号关系分配。
        debug["numeric_anchors"] = [dict(id=n["id"],no=n["no"],bbox=n["bbox"],sides=n["sides"]) for n in numbers]
        pitches = {}
        for side in SIDES:
            axis = 1 if side in ("left", "right") else 0
            positions = sorted({r["center"][axis] for r in numbers if side in r["sides"]})
            gaps = [b-a for a, b in zip(positions, positions[1:]) if b-a > 2]
            if gaps:
                pitches[side] = median(gaps)
        edges = []
        for r in embedded:
            no, name = r["embedded"]
            if no in declared_numbers:
                continue
            edges.append(dict(no=no, name=name, members=[r["id"]], number_id=r["id"], name_id=r["id"],
                              number_center=r["center"], name_center=r["center"], number_bbox=r["bbox"],
                              name_bbox=r["bbox"], embedded=True, side=_sides(r["center"], chip, r["glyph"])[0], score=.99))
        directions = _layout_directions(numbers, names, chip, pitches)
        offsets, offset_evidence = _layout_offsets(numbers, names, chip, pitches, directions)
        name_groups = _name_groups(names, numbers, chip, pitches, directions, offsets)
        candidate_names = names+name_groups
        model_prior = defaultdict(float)
        for model in model_candidates:
            for member in model["members"]:
                model_prior[member] = max(model_prior[member], model["score"])
        for n in numbers:
            if n["no"] in declared_numbers or n["id"] in discarded:
                continue
            for name in candidate_names:
                if (not _inside(name["center"],chip) and len(name["text"].split()) >= 2 and
                        not _pin_shape(name["text"])):
                    if not any(x.get("id") == name["id"] and x["reason"] == "unconfirmed_external_phrase" for x in debug["rejections"]):
                        debug["rejections"].append(dict(id=name["id"],text=name["text"],reason="unconfirmed_external_phrase"))
                    continue
                fit = _group_geometry(n, name, chip, pitches, directions, offsets)
                if not fit:
                    fit = _remote_label_geometry(n,name,numbers,names,chip,pitches,directions,offsets)
                inline = _inline_geometry(n, name) if "fragments" not in name else None
                # 同排紧邻关系只提供支持，不能绕过已证实的行列偏移校准。
                if inline and fit and inline["side"] not in offsets and inline["score"] > fit["score"]:
                    fit = inline
                if fit:
                    model_evidence = max(model_prior[i] for i in _members(name))
                    # 来源型号证据至少 0.80 且不符合名称语法时，再扣 0.42 倍型号支持，
                    # 防止把可靠型号文本抢占为引脚名称。
                    if model_evidence >= .80 and not _pin_shape(name["text"]):
                        fit["score"] -= .42*model_evidence
                    # 名称语法明确的候选至少 0.40；有名称类别和同列支持的候选至少 0.50；
                    # 其它文本须达到 0.56，证据更弱时不能仅靠距离进入候选图。
                    minimum = .40 if _pin_shape(name["text"]) else .50 if name["label"] == PIN and _lane_supported(name, names) else .56
                    if fit["score"] >= minimum:
                        display = _pin_display(name["text"])
                        edges.append(dict(no=n["no"], name=display, raw_name=name["text"],
                                          members=[n["id"]]+_members(name),
                                          number_id=n["id"], name_id=name["id"], number_center=n["center"],
                                          name_center=name["center"], number_bbox=n["bbox"], name_bbox=name["bbox"],
                                          name_source_ids=_members(name), name_source_bboxes=_source_boxes(name),
                                          embedded=False, **fit))
        # 用真实槽位匹配证据竞争型号/名称角色，不用已经猜出的名称反过来佐证。
        # 当同来源名称支持至少 0.65 时，型号分数扣除 0.42 倍该支持。
        best_pin = defaultdict(float)
        for edge in edges:
            for i in edge.get("name_source_ids",[edge["name_id"]]):
                best_pin[i] = max(best_pin[i], edge["score"])
        for candidate in model_candidates:
            support = max((best_pin[i] for i in candidate["members"]), default=0.)
            if support >= .65:
                candidate["score"] = round(max(0., candidate["score"]-.42*support), 4)
                candidate["reasons"].append("competing_pin_slot")
        model_candidates.sort(key=lambda c:c["score"], reverse=True)
        # 唯一且语法可靠的内部型号，若得分在 [0.60, 0.66) 且领先其它文本至少 0.12，
        # 可提升到 0.66 的准入线，避免微小评分偏差把孤立强候选排除。
        if model_candidates:
            top = model_candidates[0]
            runner = next((c["score"] for c in model_candidates[1:] if _norm(c["text"]) != _norm(top["text"])), 0.)
            if (.60 <= top["score"] < .66 and top["score"]-runner >= .12 and
                    _inside(_center(top["bbox"]), chip) and
                    re.fullmatch(r"[A-Za-z]{2,6}\d{3,}[A-Za-z0-9]*(?:[-+][A-Za-z0-9]+)*", _norm(top["text"]))):
                top["score"] = .66
                top["reasons"].append("unique_interior_model_consensus")
        # 型号准入评分至少 0.66，最多保留前 4 个候选；不是模型识别的概率阈值。
        viable_models = [c for c in model_candidates if c["score"] >= .66][:4]
        chosen, model_index, solver = _solve_edges(edges, viable_models)
        stability = _new_relation_stability(edges,viable_models,chosen,model_index,solver)
        chosen_model = viable_models[model_index] if model_index is not None else None
        model_ids = set()
        if chosen_model:
            # 与被选型号不同的有效候选若分差小于 0.10，则输出“歧义”而非唯一型号。
            competitors = [m for m in viable_models if m["text"].casefold() != chosen_model["text"].casefold() and
                           not (set(m["members"]) < set(chosen_model["members"]) and
                                _norm(m["text"]) in _norm(chosen_model["text"])) and
                           chosen_model["score"]-m["score"] < .10]
            model_info.update(primary_model=chosen_model["text"], model_score=chosen_model["score"],
                              model_status="ambiguous" if competitors else "unique",
                              model_candidates=[chosen_model["text"]]+[m["text"] for m in competitors],
                              source_bboxes=chosen_model["source_bboxes"], source_ids=chosen_model["members"])
            if re.search(r"\d[xX]$",chosen_model["text"]):
                model_info["model_specificity"] = "printed_family_not_exact_variant"
            model_ids = set(chosen_model["members"])
        if numbers or embedded or declarations:
            mode = "numbered"
            selected = [edges[i] for i in chosen]
            for edge in selected:
                edge_index = next(i for i in chosen if edges[i] is edge)
                if edge_index in stability and not stability[edge_index]["accepted"]:
                    debug["rejections"].append(dict(no=edge["no"],text=edge["name"],
                                                     reason="unstable_global_relation",**stability[edge_index]))
                    continue
                # 普通关系同样检查局部近似同分歧义；分差不足 0.045 则拒绝，
                # 不强行选择，候选及拒绝原因保留在诊断结果中。
                alternatives = [e for e in edges if e is not edge and not (set(e["members"]) & model_ids) and
                                (e["no"] == edge["no"] or set(e.get("name_source_ids",[e["name_id"]])) &
                                 set(edge.get("name_source_ids",[edge["name_id"]]))) and
                                not (e["no"] == edge["no"] and _norm(e["name"]) == _norm(edge["name"])) and
                                not e["embedded"] and not edge["embedded"]]
                # 仅比较不抢占其它已选锚点的可兼容替代关系。
                conflicts = [e for e in alternatives if not any(
                    o is not edge and (o["no"] == e["no"] or set(o["members"]) & set(e["members"]))
                    for o in selected)]
                if conflicts and edge["score"]-max(e["score"] for e in conflicts) < .045:
                    debug["rejections"].append(dict(no=edge["no"], text=edge["name"], reason="ambiguous_pair"))
                    continue
                method = "embedded" if edge["embedded"] else "spatial_group" if len(edge.get("name_source_ids",[])) > 1 else "spatial"
                pairs.append(_export_pair(edge, method))
        else:
            mode = "auto"
            auto_names = []
            # 无编号模式中，评分达到 0.55 的型号来源先保留，避免被自动当作名称编号。
            reserved_models = {i for m in model_candidates if m["score"] >= .55 for i in m["members"]}
            for r in names:
                if r["id"] in model_ids | reserved_models or _outside_distance(r["center"], chip) > max(.12*short, r["glyph"]):
                    continue
                lane = _lane_supported(r, names)
                non_pin = _auto_non_pin(r,chip,names)
                if non_pin:
                    debug["rejections"].append(dict(id=r["id"],text=r["text"],reason=non_pin))
                    continue
                if r["label"] == MODEL and not _pin_shape(r["text"]) and not (len(r["text"]) <= 2 and lane):
                    continue
                if r["label"] != PIN and not _pin_shape(r["text"]) and not lane:
                    continue
                # 外部未知文本不能仅凭 FastText 的引脚类别先验就自动确认。
                if not _inside(r["center"], chip) and not _pin_shape(r["text"]):
                    debug["rejections"].append(dict(id=r["id"],text=r["text"],reason="unconfirmed_external_auto_name"))
                    continue
                if (not _pin_shape(r["text"]) and re.fullmatch(r"([A-Za-z])\1{1,2}",r["text"],re.I)):
                    debug["rejections"].append(dict(id=r["id"],text=r["text"],reason="unconfirmed_repeated_glyph_auto_name"))
                    continue
                if _inside(r["center"], chip) or _pin_shape(r["text"]) or (r["label"] == PIN and lane):
                    auto_names.append(r)
            no = 0
            for r in _sort_names(auto_names):
                parts = _split_auto_names(r,chip)
                for part in parts:
                    no += 1
                    pairs.append(dict(pin_no=no, pin_name=_pin_display(part), pin_no_bbox=None,
                                  pin_name_bbox=tuple(round(v) for v in r["bbox"]), distance=None,
                                  method="auto", score=None, source_ids=[r["id"]],
                                  pin_name_raw=r["text"], pin_name_source_ids=[r["id"]],
                                  pin_name_source_bboxes=[tuple(round(v) for v in r["bbox"])],
                                  coordinate_scope="shared_observed_ocr_box" if len(parts)>1 else "observed_ocr_box",
                                  relation="observed_multi_name" if len(parts)>1 else None))
        name_ids = {i for p in pairs for i in p.get("pin_name_source_ids",p["source_ids"][-1:])}
        selected_number_ids = {p["source_ids"][0] for p in pairs if p["pin_no_bbox"] is not None and p["method"] not in ("embedded","declared")}
        for r in records:
            if not _eligible(r["label"],r["bbox"],chip):
                continue
            if r["label"] not in MUTABLE and r["id"] not in model_ids | name_ids | selected_number_ids:
                continue
            label = MODEL if r["id"] in model_ids else NUMBER if r["id"] in selected_number_ids else PIN if r["id"] in name_ids else "其它"
            classes[r["id"]].update(predicted_label=label, text_role=label,
                                    chip_text_resolver=VERSION, chip_model_candidate=r["id"] in model_ids,
                                    original_predicted_label=r["label"])
            if label != r["label"]:
                debug["changes"].append(dict(id=r["id"], text=r["text"], before=r["label"], after=label))
        debug.update(mode=mode, solver=solver, pitches=pitches, directions=directions, offsets=offset_evidence,
                     name_groups=[{k:v for k,v in r.items() if k != "fragments"} for r in name_groups], candidate_models=model_candidates,
                     candidate_edges=edges, relation_stability=stability)
    if observed_pairs:
        observed_numbers={p['pin_no'] for p in observed_pairs}
        pairs=[p for p in pairs if p['method']!='auto' and p['pin_no'] not in observed_numbers]
        pairs.extend(observed_pairs)
        for p in observed_pairs:
            ni,ti=p['source_ids']
            if classes[ni].get('predicted_label')!=NUMBER:
                classes[ni].update(predicted_label=NUMBER,text_role=NUMBER,classification_source='observed_pin_block')
            classes[ti].update(predicted_label=PIN,text_role=PIN,classification_source='observed_pin_block')
        debug['observed_pin_block_pairs']=observed_pairs
    numeric_only=_unpaired_observed_numbers(texts,original,chip,pairs)
    pairs.extend(numeric_only)
    if numeric_only:debug['observed_numbers_without_names']=numeric_only
    pairs.sort(key=lambda p: p["pin_no"])
    # 结构性校验：不修改 OCR，也不修改受保护的已有类别记录。
    for text, before, after in zip(texts,original,classes):
        if before is not None and classification_is_frozen(before.get("predicted_label"),_box(text.get("bbox_coords",text.get("coord"))),chip):
            assert before == after, "protected classification changed"
    result = dict(classifications=classes, pairs=pairs, model=model_info, debug=debug)
    if output_path is not None:
        write_resolution(result, output_path)
    return result


def _export_pair(edge, method):
    result = dict(pin_no=edge["no"], pin_name=edge["name"],
                pin_no_bbox=tuple(round(v) for v in edge["number_bbox"]),
                pin_name_bbox=tuple(round(v) for v in edge["name_bbox"]),
                distance=round(math.dist(edge["number_center"], edge["name_center"]), 2),
                method=method, score=edge["score"], source_ids=edge["members"], side=edge["side"])
    if "name_source_ids" in edge:
        result.update(pin_name_source_ids=edge["name_source_ids"],
                      pin_name_source_bboxes=[tuple(round(v) for v in b) for b in edge["name_source_bboxes"]])
    if edge.get("raw_name",edge["name"]) != edge["name"]:
        result.update(pin_name_raw=edge["raw_name"], name_normalization="role_notation_only")
    if edge.get("relation"):
        result["relation"] = edge["relation"]
    return result


def write_resolution(result, output_path):
    folder = Path(output_path)/"match"
    folder.mkdir(parents=True, exist_ok=True)
    lines = []
    for pair in result["pairs"]:
        distance = "None" if pair["distance"] is None else f"{pair['distance']:.2f}"
        lines.append(f"pin_no: {pair['pin_no']}, pin_name: {pair['pin_name']}, "
                     f"pin_no_bbox: {pair['pin_no_bbox']}, pin_name_bbox: {pair['pin_name_bbox']}, distance: {distance}\n")
    (folder/"pin_match.txt").write_text("".join(lines), encoding="utf-8")
    (folder/"chip_model.json").write_text(json.dumps(result["model"], ensure_ascii=False, indent=2), encoding="utf-8")
    (folder/"chip_text_resolution.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
