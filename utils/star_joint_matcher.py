"""STARFlow-J：器件条件文本组、角色与空归属的稀疏联合匹配。

输入为固定 OCR 与分割结果，输出接口兼容 STARFlow 的三元组。
组只是一种解释候选；每条文本恰好选择一个归属或空归属，器件允许无文本。
普通器件数值文本最多一条，arrow 最多一条端点名称。求解超时保留
满足容量约束的可行解，说明性文本不会为了完整度被强绑。
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, fields
from itertools import combinations, product
import json
import math
from pathlib import Path
import time

import numpy as np
from ortools.sat.python import cp_model
from scipy.spatial import cKDTree

from .star_flow_matcher import (COMPONENT_DIMENSIONS, ENDPOINT_CATEGORIES,
                                MaskBoundaryPotential, STARAssignment, TEXT_TO_COMPONENT,
                                _box_center, _box_diag, _ordered_box, _sigmoid)
from .star_joint_semantics import (ROLE_NAMES, TextFeatures, parse_text_features,
                                   arrow_terminal_support, primary_value_key, resolved_text_parts, consumes_value_slot)


@dataclass(frozen=True)
class JointConfig:
    """关键参数的初始工程取值，均需独立验证集校准，不能视为最优参数。

    candidate_k/max：基础近邻数量/候选上限；方向与语义补入也受上限约束。
    text_neighbors/group_max/bundle_budget：局部邻域/单组选项大小/每器件
    多文本组选项预算，后者已经包含角色组合。单文本不占组预算。
    null_base/null_note：无归属基本证据/说明语义的额外证据，分数为 0～1。
    group_weight/reference_penalty：结构项上界/不同高可信位号软冲突强度。
    block_seconds/image_seconds：局部求解及整图决策时间预算，单位为秒。
    整图预算包含评分与建模，限制后续求解/扩展；不能中断已经开始的 Python
    评分，因此不是严格运行时间上限；替代诊断有独立的 probe_seconds 预算。
    expand_rounds：最多候选扩展次数；probe_budget/probe_seconds：替代关系
    求解数量及总时限。score_scale：整数目标缩放，筛选使用同一整数目标。
    """
    candidate_k: int = 4
    candidate_max: int = 12
    text_neighbors: int = 6
    roles_per_text: int = 2
    group_max: int = 4
    bundle_budget: int = 24
    null_base: float = 0.60
    null_note: float = 0.30
    group_weight: float = 0.26
    reference_penalty: float = 0.28
    # 同一 R/C/L 上不同 SI 主参数的软冲突强度，0～1；容差/额定电压不冲突。
    value_penalty: float = 0.28
    # 高可信位号/主参数领先替代对象超过此无量纲差值时，组奖励不得迁移归属。
    # 0.02 为保守初值；组仍可帮助近乎同分的歧义位号，需独立集校准。
    group_anchor_margin: float = 0.02
    # R/C/L主参数的组锚点差值，0.005约为整数目标5分；只限制组迁移，
    # 不固定最终单项归属，参数冲突仍可选择替代对象。降低弱属性组搬走阻值的风险。
    # 主参数冲突仍可选择其他单项候选；跨相邻器件的同排标签另作一致性检查。
    group_value_anchor_margin: float = 0.005
    # 重复同列被动器件的标注侧一致性软势，0～1；0.08只用于已有至少3个
    # 同列器件和至少2个无歧义同类参数提供多数侧证据的近距离候选，
    # 不能给所有文字统一指定方向。
    label_side_weight: float = 0.08
    # 弱属性与可信主参数处于同一标注行，且自身有明确最近同类器件时的软势。
    # 0.12只补局部属性归属，不从邻居复制数值或改角色，避免组拆开后已有归属丢失。
    local_attribute_weight: float = 0.12
    # 重复横向箭头布局的上方文字行支持/下方错行扣分，均为无量纲软势。
    arrow_caption_weight: float = 0.22
    arrow_below_penalty: float = 0.28
    # 行支持允许的横向距离尺度，单位为本条文字高度；不读取导线或图像像素。
    arrow_caption_reach: float = 20.0
    reference_threshold: float = 0.85
    block_seconds: float = 0.20
    image_seconds: float = 1.0
    expand_rounds: int = 2
    probe_budget: int = 8
    probe_seconds: float = 0.15
    ambiguity_margin: float = 0.06
    score_scale: int = 1000
    enable_groups: bool = True
    enable_screening: bool = True
    enable_expansion: bool = True
    # 旧流解作为可选热启动；默认关闭以避免再次计算密集几何矩阵。
    legacy_hint: bool = False

    def __post_init__(self):
        integers = {"candidate_k", "candidate_max", "text_neighbors", "roles_per_text",
                    "group_max", "bundle_budget", "expand_rounds", "probe_budget", "score_scale"}
        switches = {"enable_groups", "enable_screening", "enable_expansion", "legacy_hint"}
        for item in fields(self):
            value = getattr(self, item.name)
            if item.name in switches:
                if type(value) is not bool:
                    raise ValueError(f"{item.name} 必须是布尔值")
            elif item.name in integers:
                if type(value) is not int or value < (0 if item.name in {"expand_rounds", "probe_budget", "bundle_budget"} else 1):
                    raise ValueError(f"{item.name} 必须是有效的非负/正整数")
            elif isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{item.name} 必须是有限非负数")
        if self.candidate_k > self.candidate_max or self.group_max > 8 or self.roles_per_text > len(ROLE_NAMES):
            raise ValueError("候选数、组大小或角色数量配置不合理")
        if self.null_base + self.null_note > 1 or self.reference_threshold > 1:
            raise ValueError("空归属分数与位号支持阈值必须在 0～1 内")
        if any(value > 1 for value in (self.group_weight, self.reference_penalty, self.value_penalty,
                                       self.group_anchor_margin, self.group_value_anchor_margin,
                                       self.arrow_caption_weight, self.arrow_below_penalty,
                                       self.label_side_weight, self.local_attribute_weight)):
            raise ValueError("结构与位号惩罚强度必须在 0～1 内")
        if self.arrow_caption_reach <= 0:
            raise ValueError("箭头文字行距离尺度必须为正数")

    @classmethod
    def from_json(cls, path=None):
        if not path:
            return cls()
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("STARFlow-J 配置必须为 JSON 对象")
        unknown = set(payload) - {item.name for item in fields(cls)}
        if unknown:
            raise ValueError(f"未知 STARFlow-J 参数：{sorted(unknown)}")
        return cls(**payload)


@dataclass(frozen=True)
class Choice:
    text: int
    component: int
    role: str
    affinity: float
    gain: int

    @property
    def label(self):
        return self.component, self.role


@dataclass(frozen=True)
class Bundle:
    """每个候选固定成员、目标、角色与分数；不在求解后反向修改评分。"""
    choices: tuple
    bonus: int = 0

    @property
    def members(self):
        return tuple(choice.text for choice in self.choices)

    @property
    def score(self):
        return sum(choice.gain for choice in self.choices) + self.bonus


def _projection_overlap(first, second, axis):
    a, b = _ordered_box(first), _ordered_box(second)
    start, end = axis, axis + 2
    overlap = max(0.0, min(a[end], b[end]) - max(a[start], b[start]))
    return overlap / max(1.0, min(a[end] - a[start], b[end] - b[start]))


def _rect_distance(first, second):
    a, b = _ordered_box(first), _ordered_box(second)
    return math.hypot(max(a[0] - b[2], b[0] - a[2], 0),
                      max(a[1] - b[3], b[1] - a[3], 0))


class STARJointMatcher:
    """采用有界组候选与稀疏 CP-SAT；不需要额外 GPU 推理或训练依赖。"""

    def __init__(self, config=None):
        self.config = config or JointConfig()
        self.geometry = MaskBoundaryPotential()

    @staticmethod
    def _validate_inputs(texts, components):
        # 不悄悄删除非法输入，否则会造成文本/器件索引错位；显式报告数据错误。
        for kind, records, key in (("文本", texts, "coord"), ("器件", components, "bbox")):
            for index, record in enumerate(records):
                box = record.get(key)
                try:
                    valid = len(box) == 4 and all(math.isfinite(float(v)) for v in box)
                except (TypeError, ValueError):
                    valid = False
                if not valid:
                    raise ValueError(f"{kind} {index} 的 {key} 必须是四个有限坐标")

    def _candidate_graph(self, texts, components, features, k):
        """空间索引检索后联合近邻、方向与语义候选，避免完整 N×M 几何计算。"""
        if not components:
            return [[] for _ in texts]
        centers = np.asarray([_box_center(c["bbox"]) for c in components])
        tree = cKDTree(centers)
        sizes = np.asarray([_box_diag(c["bbox"]) for c in components])
        # 少数很长的框中心可能很远；始终补入这些框，随后仍作框距离排序。
        large = set(np.flatnonzero(sizes > 5 * max(1.0, float(np.median(sizes)))).tolist())
        type_trees = {}
        for category in {c.get("category") for c in components}:
            indices = [j for j, c in enumerate(components) if c.get("category") == category]
            type_trees[category] = (indices, cKDTree(centers[indices]))
        result = []
        for i, text in enumerate(texts):
            center = _box_center(text["coord"])
            _, near = tree.query(center, k=min(len(components), max(16, 4 * k)))
            pool = set(np.atleast_1d(near).astype(int).tolist()) | large
            semantic = set()
            desired = features[i].reference_type
            desired = desired or features[i].attributes.get("functional_type")
            if desired is None:
                desired = {"capacitance": "capacitor", "resistance": "resistor", "inductance": "inductor", "ground": "ground"}.get(features[i].dimension)
            categories = [desired] if desired in type_trees else []
            if features[i].dimension == "tolerance":
                categories += [c for c in ("resistor", "capacitor", "inductor") if c in type_trees]
            if features[i].terminal or desired == "endpoint":
                categories += [category for category in ENDPOINT_CATEGORIES if category in type_trees]
            for category in categories:
                indices, sub_tree = type_trees[category]
                _, local = sub_tree.query(center, k=min(2, len(indices)))
                semantic.update(indices[int(j)] for j in np.atleast_1d(local))
            pool |= semantic
            # arrow 只对端点名称证据开放，避免无支持候选挤占普通器件候选预算。
            arrow_support = arrow_terminal_support(features[i])
            if arrow_support and "arrow" in type_trees:
                indices, sub_tree = type_trees["arrow"]
                _, local = sub_tree.query(center, k=min(2, len(indices)))
                semantic.update(indices[int(j)] for j in np.atleast_1d(local))
                pool |= semantic
            pool = {j for j in pool if components[j].get("category") != "arrow" or arrow_support}
            specific = features[i].attributes.get('specific_component_type')
            if specific:
                # FUSE/MOV只能考虑对应类型，防止缺少真实对象时绑定到Circle等图形。
                pool = {j for j in pool if components[j].get('category') == specific}
            semantic &= pool
            order = sorted(pool, key=lambda j: (_rect_distance(text["coord"], components[j]["bbox"]), j))
            selected = set(order[:k]) | semantic
            # 每个象限补一个候选；选择结果仍受 candidate_max 限制，裁剪情况写入诊断。
            sectors = {}
            for j in order:
                vector = centers[j] - center
                sector = int(abs(vector[1]) > abs(vector[0])) * 2 + int(vector[int(abs(vector[1]) > abs(vector[0]))] >= 0)
                sectors.setdefault(sector, j)
            selected |= set(sectors.values())
            # 先保留语义补入，再按距离填充；错误类型不会成为硬删边门槛。
            priority = sorted(selected, key=lambda j: (j not in semantic, order.index(j)))
            chosen = priority[:self.config.candidate_max]
            result.append(sorted(chosen, key=lambda j: order.index(j)))
        # 文本邻域补候选只补目标，不依据初始预测传播归属；补入数也受上限约束。
        neighbors = self._text_neighbors(texts)
        original = [list(row) for row in result]
        for i, nearby in enumerate(neighbors):
            for t in nearby:
                if features[i].reference and features[t].value or features[t].reference and features[i].value:
                    for j in original[t]:
                        if components[j].get("category") == "arrow" and not arrow_terminal_support(features[i]):
                            continue
                        specific = features[i].attributes.get('specific_component_type')
                        if specific and components[j].get('category') != specific:
                            continue
                        if j not in result[i] and len(result[i]) < self.config.candidate_max:
                            result[i].append(j)
        return result

    def _label_side_priors(self, texts, components, features):
        """从同列、无歧义主参数学习标注位于器件哪一侧，不读取GT或导线。

        每列至少3个同类器件、2条最近对象明确的参数且多数比例>=0.75才建立侧向软势。
        列宽容差为1个文本高度，近邻距离限制为2个高度，均随图像缩放。
        歧义文本不参与投票，防止自身的错误归属反过来建立先验。
        """
        votes = defaultdict(list)
        for text, f in zip(texts, features):
            desired = {'capacitance': 'capacitor', 'resistance': 'resistor', 'inductance': 'inductor'}.get(f.dimension)
            if not desired or not primary_value_key(f) or f.reference:
                continue
            t = _ordered_box(text['coord'])
            height = max(1., t[3]-t[1])
            if t[2]-t[0] < height:
                continue
            ranked = sorted((_rect_distance(t, c['bbox']), j) for j, c in enumerate(components)
                            if c.get('category') == desired)
            if len(ranked) < 2 or ranked[0][0] > 2*height or ranked[1][0]-ranked[0][0] < .25*height:
                continue
            j = ranked[0][1]
            c = _ordered_box(components[j]['bbox'])
            # 横向标签也可存在，此处只从水平重合的上下标注建立列先验。
            if _projection_overlap(t, c, 0) < .5:
                continue
            sign = 1 if _box_center(t)[1] > _box_center(c)[1] else -1
            votes[desired].append((_box_center(c)[0], height, sign, j))
        priors = {}
        for j, c in enumerate(components):
            local = [v for v in votes[c.get('category')] if abs(v[0]-_box_center(c['bbox'])[0]) <= v[1]]
            if len(local) < 2 or len({v[3] for v in local}) < 2:
                continue
            height = float(np.median([v[1] for v in local]))
            column = [q for q in components if q.get('category') == c.get('category')
                      and abs(_box_center(q['bbox'])[0]-_box_center(c['bbox'])[0]) <= height]
            if len(column) < 3:
                continue
            signs = Counter(v[2] for v in local)
            side, count = signs.most_common(1)[0]
            if count / len(local) >= .75:
                priors[j] = side
        return priors

    def _text_neighbors(self, texts):
        if not texts:
            return []
        tree = cKDTree(np.asarray([_box_center(t["coord"]) for t in texts]))
        result = []
        for i, text in enumerate(texts):
            _, indices = tree.query(_box_center(text["coord"]), k=min(len(texts), self.config.text_neighbors + 1))
            result.append([int(j) for j in np.atleast_1d(indices) if int(j) != i])
        return result

    @staticmethod
    def _has_arrow_rows(components, height):
        """只从对象框检测重复竖排的小箭头布局，作为文字行软势的适用证据。

        至少三枚小箭头在同一列且跨度超过两条文字高度才启用；零散对象或长框
        不推断排版。只读取箭头框，不生成导线对象，不修改分割输入。
        """
        heads = [_ordered_box(c['bbox']) for c in components if c.get('category') == 'arrow'
                 and _box_diag(c['bbox']) < 4 * height]
        for a in heads:
            cx = (a[0] + a[2]) / 2
            column = [b for b in heads if abs((b[0] + b[2]) / 2 - cx) <= .75 * height]
            if len(column) >= 3 and max(b[3] for b in column) - min(b[1] for b in column) > 2 * height:
                return True
        return False

    def _arrow_caption_score(self, text_box, component):
        """重复箭头图中，以文字底边下方的阅读行比较候选，允许同排较远对象。

        默认基线为底边下方 0.35 个文字高度，行宽容差 0.70 个高度；文字在
        箭头下方超过 0.20 个高度时逐渐扣分。参数是排版初值，均非硬删边。
        只有重复布局证据成立才调用，竖排文字仍沿用原来的边界势。
        """
        t, c = _ordered_box(text_box), _ordered_box(component['bbox'])
        height = max(1., t[3] - t[1])
        if t[2] - t[0] < 1.1 * height:
            return 0.0
        row_gap = ((c[1] + c[3]) / 2 - t[3] - .35 * height) / (.70 * height)
        along_gap = max(c[0] - t[2], t[0] - c[2], 0)
        support = math.exp(-.5 * row_gap ** 2 - .5 * (along_gap / (self.config.arrow_caption_reach * height)) ** 2)
        # 行延伸只支持文字在箭头上方的排版；同高度侧向标签沿用局部边界势，
        # 避免把 VDD 从旁边的 T-shape 拉到另一个箭头。此门槛只关闭额外奖励。
        if (c[1] + c[3]) / 2 < t[3] - .05 * height:
            support = 0.0
        below = max(0., (t[1] - (c[1] + c[3]) / 2) / height - .20)
        wrong_row = 1 - math.exp(-.5 * (below / .20) ** 2)
        # 下方扣分也受横向距离约束，避免跨区域对象影响本条文本。
        wrong_row *= math.exp(-.5 * (along_gap / (self.config.arrow_caption_reach * height)) ** 2)
        return self.config.arrow_caption_weight * support - self.config.arrow_below_penalty * wrong_row

    def _unary_scores(self, texts, components, features, candidates):
        """所有势在一次求解内保持固定；评分解释缓存供输出和歧义诊断复用。"""
        choices, evidence = [], {}
        heights = [max(1.0, abs(float(t["coord"][3]) - float(t["coord"][1]))) for t in texts]
        typical_height = float(np.median(heights)) if heights else 1.0
        null = [min(1.0, self.config.null_base + self.config.null_note * f.note_strength) for f in features]
        arrow_rows = self._has_arrow_rows(components, typical_height)
        label_sides = self._label_side_priors(texts, components, features)
        # 箭头增加候选后，一次评分轮只解析一次对象轮廓，避免挤占联合求解预算。
        prepared = []
        for comp in components:
            polygon = self.geometry.polygon(comp)
            prepared.append((_ordered_box(comp["bbox"]), polygon.reshape(-1, 1, 2) if polygon is not None else None))
        for i, (text, f) in enumerate(zip(texts, features)):
            row = []
            gaps = {j: self.geometry.boundary_distance(text["coord"], components[j]) for j in candidates[i]}
            for j in candidates[i]:
                comp = components[j]
                category = comp.get("category", "")
                scale = max(1.3 * typical_height, 0.60 * _box_diag(comp["bbox"]), 1.0)
                distance = gaps[j]
                boundary = math.exp(-0.5 * (distance / scale) ** 2)
                others = [gaps[q] for q in candidates[i] if q != j and components[q].get("category") == category]
                competition = _sigmoid(((min(others) if others else distance + scale) - distance) / scale)
                # 多方向对齐替代 PCA 法向；相邻上/下/左/右标注均有合理支持。
                direction = 0.60 + 0.40 * max(_projection_overlap(text["coord"], comp["bbox"], 0), _projection_overlap(text["coord"], comp["bbox"], 1))
                # 只检查候选局部的图形可见性，避免每条候选再次扫描整图。
                local_components = [components[q] for q in candidates[i]]
                occlusion = self.geometry.visibility_occlusion(text["coord"], candidates[i].index(j), local_components,
                                                               prepared_components=[prepared[q] for q in candidates[i]])
                typed = (f.reference_type or f.attributes.get("functional_type")
                         or {"capacitance": "capacitor", "resistance": "resistor", "inductance": "inductor"}.get(f.dimension)
                         or TEXT_TO_COMPONENT.get(text.get("category")))
                type_score = 1.0 if typed == category else (0.0 if typed is None else -0.55)
                if f.dimension == "tolerance":
                    type_score = .60 if category in {"resistor", "capacitor", "inductor"} else -.55
                if f.dimension == "component_code" and category in {"capacitor", "resistor"}:
                    dimension = 0.75
                elif f.dimension == "tolerance":
                    dimension = .75 if category in {"resistor", "capacitor", "inductor"} else -1.0
                elif f.dimension == "temperature" and category not in ENDPOINT_CATEGORIES:
                    dimension = 0.45
                elif f.dimension is None:
                    dimension = 0.0
                elif category in ENDPOINT_CATEGORIES:
                    dimension = 0.55
                else:
                    dimension = COMPONENT_DIMENSIONS.get(category, {}).get(f.dimension, -1.0)
                if f.dimension == "component_code" and typed in {None, "chip"} and category in {"capacitor", "resistor"}:
                    type_score = 0.60
                scored = []
                local_attribute_score = 0.0
                if (category in {'resistor', 'capacitor', 'inductor'} and not f.reference and not f.value
                        and .45 <= f.roles['attribute'] < .85 and not f.note_strength):
                    # 邻接已解析参数提供类型语境，自身框距提供归属；两者都成立才加分。
                    # 最近对象优势至少0.5个文字高度，同行投影至少0.5，间隔至多0.5个高度。
                    tbox = _ordered_box(text['coord'])
                    height = max(1., tbox[3]-tbox[1])
                    same = sorted(_rect_distance(tbox, c['bbox']) for c in components if c.get('category') == category)
                    own = _rect_distance(tbox, comp['bbox'])
                    desired_dimension = {'resistor': 'resistance', 'capacitor': 'capacitance', 'inductor': 'inductance'}[category]
                    local_type = any(q != i and pf.dimension == desired_dimension and primary_value_key(pf)
                                     and _projection_overlap(tbox, texts[q]['coord'], 1) >= .5
                                     and _rect_distance(tbox, texts[q]['coord']) <= .5*height
                                     for q, pf in enumerate(features))
                    if (local_type and same and own == same[0] and own <= .25*height
                            and (len(same) == 1 or same[1]-same[0] >= .5*height)):
                        local_attribute_score = self.config.local_attribute_weight
                label_side_score = 0.0
                if j in label_sides and primary_value_key(f) and not f.reference:
                    tbox, cbox = _ordered_box(text['coord']), _ordered_box(comp['bbox'])
                    height = max(1., tbox[3]-tbox[1])
                    if (_projection_overlap(tbox, cbox, 0) >= .5
                            and _rect_distance(tbox, cbox) <= height):
                        offset = (_box_center(tbox)[1]-_box_center(cbox)[1]) / height
                        label_side_score = self.config.label_side_weight * math.tanh(label_sides[j]*offset)
                # arrow 只有一个合法角色；其他对象的四角色评分保持原样。
                for role in (("terminal_name",) if category == "arrow" else ROLE_NAMES):
                    role_support = f.roles[role]
                    role_type = type_score
                    note_relief = 0.0
                    if category == "arrow":
                        role_support = arrow_terminal_support(f)
                        if not role_support:
                            continue
                        role_type = 0.0 if f.dimension in {"voltage", "current", "ground"} else 1.0
                        # TO/FROM 是箭头的端点名称候选；抵消说明语义增量，
                        # 仍与空归属比较且受距离、遮挡和容量约束。
                        note_relief = self.config.null_note * f.note_strength
                    elif role == "terminal_name":
                        compatible = ((category in ENDPOINT_CATEGORIES and f.reference_type in {None, "endpoint"}
                                       and not f.attributes.get("functional_type"))
                                      or category == "ground" and f.dimension == "ground")
                        role_support *= 1.0 if compatible else 0.12
                        if compatible and f.terminal:
                            role_type = 1.0 if f.roles[role] >= 0.90 else 0.60
                    if role == "reference" and f.reference_type == "endpoint" and category in ENDPOINT_CATEGORIES:
                        role_type = 1.0
                    # 单项权重为初始工程取值：边界距离 0.30、方向对齐 0.04、
                    # 同类竞争 0.08、角色 0.22、类型 0.20、物理量 0.16，
                    # 遮挡扣 0.12，端点角色另补 0.04；均为无量纲、非概率。
                    # 这些项须与 null 分数一起在独立标注集校准，不能单调加权求多绑。
                    affinity = float(np.clip(0.30 * boundary + 0.04 * direction + 0.08 * competition
                                            + 0.22 * role_support + 0.20 * role_type + 0.16 * dimension
                                            - 0.12 * occlusion + note_relief
                                            + (0.04 if category in ENDPOINT_CATEGORIES and (f.terminal or category == "arrow") else 0)
                                            + (self._arrow_caption_score(text['coord'], comp)
                                               if category == 'arrow' and arrow_rows else 0)
                                            + label_side_score
                                            + (local_attribute_score if role == 'attribute' else 0), 0, 1))
                    gain = round((affinity - null[i]) * self.config.score_scale)
                    scored.append(Choice(i, j, role, affinity, gain))
                scored.sort(key=lambda choice: (-choice.gain, ROLE_NAMES.index(choice.role)))
                keep = scored[:self.config.roles_per_text]
                # 高可信解析角色不能被低几何评分挤出角色候选。
                keep += [choice for choice in scored[self.config.roles_per_text:] if f.roles[choice.role] >= 0.85]
                row.extend(keep)
                evidence[(i, j)] = dict(distance=distance, scale=scale, boundary=boundary,
                                        direction=direction, competition=competition, occlusion=occlusion,
                                        type_score=type_score, dimension_score=dimension,
                                        label_side_score=label_side_score,
                                        local_attribute_score=local_attribute_score,
                                        arrow_caption_score=self._arrow_caption_score(text['coord'], comp)
                                        if category == 'arrow' and arrow_rows else 0.0)
            choices.append(row)
        return choices, null, evidence

    def _group_bonus(self, selected, texts, component, features):
        """角色互补与目标条件布局均需成立；成对项取平均，防止大组自然占优。"""
        roles = {choice.role for choice in selected}
        # 两条各自已经含位号+属性的完整标注不能靠主角色互补制造组奖励，
        # 如并排R NOTE1。纯属性可作为单项共存，含数值的文本另受容量1约束。
        complete_labels = sum(bool(features[c.text].reference) and
                              len({p['role'] for p in features[c.text].text_parts}) > 1
                              for c in selected)
        if complete_labels > 1:
            return 0
        refs = {features[choice.text].reference for choice in selected if choice.role == "reference" and features[choice.text].reference}
        if len(refs) > 1 or len(roles) < 2:
            return 0
        if not ("reference" in roles and roles & {"value", "attribute"} or "terminal_name" in roles and "value" in roles or roles == {"value", "attribute"}):
            return 0
        boxes = [texts[choice.text]["coord"] for choice in selected]
        height = float(np.median([max(1.0, abs(b[3] - b[1])) for b in boxes]))
        pair_support = []
        for a, b in combinations(boxes, 2):
            gap = _rect_distance(a, b) / height
            if gap > 2.8:
                return 0
            pair_support.append(max(_projection_overlap(a, b, 0), _projection_overlap(a, b, 1)) * math.exp(-0.5 * (gap / 1.4) ** 2))
        aligned = float(np.mean(pair_support))
        if aligned < 0.35:
            return 0
        envelope = (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))
        owner_layout = max(_projection_overlap(envelope, component["bbox"], 0), _projection_overlap(envelope, component["bbox"], 1))
        owner_layout *= math.exp(-0.5 * (_rect_distance(envelope, component["bbox"]) / max(height * 2, _box_diag(component["bbox"]))) ** 2)
        support = min(features[choice.text].roles[choice.role] for choice in selected)
        compactness = math.exp(-0.15 * max(0, len(selected) - 2))
        strength = support * (0.45 * aligned + 0.35 * owner_layout + 0.20 * compactness)
        return max(0, round(self.config.score_scale * self.config.group_weight * strength))

    def _make_bundles(self, texts, components, features, choices, null):
        bundles = [Bundle((choice,)) for row in choices for choice in row]
        if not self.config.enable_groups or not self.config.bundle_budget:
            return bundles
        nearby = self._text_neighbors(texts)
        by_component = defaultdict(lambda: defaultdict(list))
        # 可信位号/主参数的明确单项优势是组锚点；组不能仅凭奖励迁移归属。
        anchors = {}
        preferred = {}
        for i, row in enumerate(choices):
            f = features[i]
            if f.reference_strength >= self.config.reference_threshold:
                role, desired = 'reference', f.reference_type
                margin = self.config.group_anchor_margin
            elif primary_value_key(f) and f.roles['value'] >= self.config.reference_threshold:
                role = 'value'
                margin = self.config.group_value_anchor_margin
                desired = {'capacitance': 'capacitor', 'resistance': 'resistor', 'inductance': 'inductor'}[f.dimension]
            else:
                continue
            refs = sorted((c for c in row if c.role == role and components[c.component].get('category') == desired),
                          key=lambda c: (-c.gain, c.component))
            if refs and refs[0].gain > 0:
                preferred[i] = refs[0].component
                other = max([0, *[c.gain for c in refs if c.component != refs[0].component]])
                if refs[0].gain - other > margin * self.config.score_scale:
                    anchors[i] = refs[0].component
        for row in choices:
            for choice in row:
                if choice.affinity >= null[choice.text] - 0.15 and features[choice.text].roles[choice.role] >= 0.45:
                    by_component[choice.component][choice.text].append(choice)
        for component_index, rows in by_component.items():
            # 容量为一的箭头不产生多文本组选项；普通对象组预算保持原值。
            if components[component_index].get("category") == "arrow":
                continue
            # 每个锚点只扩展有限邻域，使用 beam 而非枚举整张图的全部文字子集。
            beam = {}
            for anchor in sorted(rows):
                local = [j for j in nearby[anchor] if j in rows]
                candidates = [(anchor, j) for j in local if anchor < j]
                seen = set()
                for size in range(2, self.config.group_max + 1):
                    next_sets = []
                    for members in candidates:
                        members = tuple(sorted(members))
                        if members in seen:
                            continue
                        seen.add(members)
                        for roles in product(*(rows[i] for i in members)):
                            if sum(self._uses_value(c, features, components) for c in roles) > 1:
                                continue
                            if any(c.text in anchors and c.component != anchors[c.text] for c in roles):
                                continue
                            # 同一排、左右分开的位号/数值若各自更支持不同对象，
                            # 说明它们很可能来自两个相邻器件的标注列，不能跨列组奖励。
                            # 上下叠排位号/数值仍可帮助近似同分参数（如并排三个 100k）。
                            # 0.50 要求至少半条文字的纵向重合；0.15 允许少量横向边缘
                            # 重合仍视为不同标注列。两阈值为无量纲排版初值，不是像素修正。
                            crossing_columns = any(
                                {a.role, b.role} == {'reference', 'value'}
                                and a.text in preferred and b.text in preferred
                                and preferred[a.text] != preferred[b.text]
                                and _projection_overlap(texts[a.text]['coord'], texts[b.text]['coord'], 1) >= .50
                                and _projection_overlap(texts[a.text]['coord'], texts[b.text]['coord'], 0) < .15
                                for a, b in combinations(roles, 2))
                            if crossing_columns:
                                continue
                            bonus = self._group_bonus(roles, texts, components[component_index], features)
                            if bonus:
                                bundle = Bundle(tuple(roles), bonus)
                                key = tuple((c.text, c.role) for c in roles)
                                beam[key] = bundle
                        if size < self.config.group_max:
                            next_sets.extend(tuple(sorted((*members, j))) for j in local if j not in members)
                    # 限制下一层成员集合；最终预算还会包含角色组合。
                    candidates = sorted(set(next_sets))[:self.config.bundle_budget]
            ranked = sorted(beam.values(), key=lambda b: (-b.bonus, -b.score / len(b.choices), b.members))
            bundles.extend(ranked[:self.config.bundle_budget])
        return bundles

    @staticmethod
    def _uses_value(choice, features, components):
        return consumes_value_slot(features[choice.text], components[choice.component].get("category"), choice.role)

    def _ref(self, choice, features, components):
        f = features[choice.text]
        if f.reference_strength >= self.config.reference_threshold and f.reference_type == components[choice.component].get("category"):
            return f.reference
        return ""

    def _conflict_keys(self, choice, features, components):
        """返回（对象、冲突族、语义值）键；不同属性族独立计数。

        位号保留软冲突；主参数旧评分键继续用于诊断，数值数量另受硬容量约束。
        等值单位共享评分键，但同值的两条原始文本仍分别占用数值槽。
        """
        keys = []
        reference = self._ref(choice, features, components)
        if reference:
            keys.append((choice.component, 'reference', reference))
        f = features[choice.text]
        primary = primary_value_key(f)
        desired = {'capacitance': 'capacitor', 'resistance': 'resistor', 'inductance': 'inductor'}.get(f.dimension)
        # 主参数冲突依据文本内在物理量，不能改选 attribute 角色绕过代价。
        if primary and desired == components[choice.component].get('category'):
            keys.append((choice.component, 'value', primary))
        return keys

    def _conflict_weight(self, kind):
        return round((self.config.reference_penalty if kind == 'reference' else self.config.value_penalty)
                     * self.config.score_scale)

    def _penalty(self, bundles, selected, features, components):
        refs = defaultdict(set)
        for index in selected:
            for choice in bundles[index].choices:
                for c, kind, value in self._conflict_keys(choice, features, components):
                    refs[(c, kind)].add(value)
        return sum(self._conflict_weight(kind) * max(0, len(values) - 1)
                   for (_, kind), values in refs.items())

    def _objective(self, bundles, selected, features, components):
        return sum(bundles[index].score for index in selected) - self._penalty(bundles, selected, features, components)

    def _screen(self, choices, bundles, features, components=None):
        if not self.config.enable_screening:
            return {}, {}
        upper = defaultdict(int)
        for bundle in bundles:
            for i in bundle.members:
                upper[i] = max(upper[i], bundle.bonus)
        fixed, certificates = {}, {}
        penalty = round(self.config.reference_penalty * self.config.score_scale)
        for i, row in enumerate(choices):
            # 单项优势证书未计入共享容量竞争，数值/箭头候选交给联合求解。
            if components is not None and any(self._uses_value(c, features, components) for c in row):
                continue
            if components is not None and any(components[c.component].get("category") == "arrow" for c in row):
                continue
            ordered = sorted([(choice.gain, choice.label) for choice in row] + [(0, None)], key=lambda item: (-item[0], str(item[1])))
            margin = ordered[0][0] - (ordered[1][0] if len(ordered) > 1 else -10**9)
            conflict_bound = 2 * penalty if features[i].reference_strength >= self.config.reference_threshold else 0
            if primary_value_key(features[i]):
                # 替换一个标签最多分别改变原、新对象各一次主参数冲突。
                conflict_bound += 2 * self._conflict_weight('value')
            bound = upper[i] + conflict_bound
            if margin > bound:
                fixed[i] = ordered[0][1]
                certificates[i] = dict(label=ordered[0][1], margin=margin, structure_bound=upper[i], conflict_bound=conflict_bound)
        return fixed, certificates

    def _blocks(self, n, bundles, active, features, components):
        """共享组选项、硬容量及位号惩罚必须在同一区；独立null不连接不同区域。"""
        parent = list(range(n))
        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i
        def unite(a, b):
            parent[find(a)] = find(b)
        refs = defaultdict(set)
        arrow_texts = defaultdict(set)
        value_texts = defaultdict(set)
        for index in active:
            bundle = bundles[index]
            for i in bundle.members[1:]:
                unite(bundle.members[0], i)
            for choice in bundle.choices:
                if self._uses_value(choice, features, components):
                    value_texts[choice.component].add(choice.text)
                if components[choice.component].get("category") == "arrow":
                    arrow_texts[choice.component].add(choice.text)
                for c, kind, value in self._conflict_keys(choice, features, components):
                    if self._conflict_weight(kind):
                        refs[(c, kind)].add(choice.text)
        # 竞争同一箭头或器件数值槽的文本必须同块，包含同值文本和零软惩罚配置。
        for members in [*arrow_texts.values(), *value_texts.values()]:
            members = sorted(members)
            for i in members[1:]:
                unite(members[0], i)
        for members in refs.values():
            members = sorted(members)
            for i in members[1:]:
                unite(members[0], i)
        groups = defaultdict(list)
        for i in range(n):
            groups[find(i)].append(i)
        indices = defaultdict(list)
        for index in active:
            indices[find(bundles[index].members[0])].append(index)
        return [(members, indices[root]) for root, members in sorted(groups.items())]

    def _incumbent(self, members, indices, bundles, fixed, features, components, forbidden=None):
        """构造并改进单文本可行解；位号计数增量缓存避免每次重算整区目标。"""
        singles = defaultdict(list)
        for index in indices:
            if len(bundles[index].choices) == 1:
                singles[bundles[index].members[0]].append(index)
        selection = {}
        counts = Counter()
        distinct = Counter()
        arrow_counts = Counter()
        value_counts = Counter()

        def label(index):
            return bundles[index].choices[0].label if index is not None else None
        def refkeys(index):
            if index is None:
                return []
            choice = bundles[index].choices[0]
            return self._conflict_keys(choice, features, components)
        def gain(index):
            return bundles[index].score if index is not None else 0
        def allowed(i, index):
            if not ((i not in fixed or label(index) == fixed[i]) and (forbidden is None or (i, label(index)) != forbidden)):
                return False
            target = arrowkey(index)
            # 坐标改进时扣除自身原占用，既允许保留自己，也禁止挤占已占用的容量。
            value_target = valuekey(index)
            return ((target is None or arrow_counts[target] - int(arrowkey(selection.get(i)) == target) < 1)
                    and (value_target is None or value_counts[value_target] - int(valuekey(selection.get(i)) == value_target) < 1))
        def valuekey(index):
            if index is None:
                return None
            choice = bundles[index].choices[0]
            return choice.component if self._uses_value(choice, features, components) else None
        def arrowkey(index):
            if index is None:
                return None
            c = bundles[index].choices[0].component
            return c if components[c].get("category") == "arrow" else None
        def update(index, sign):
            value_target = valuekey(index)
            if value_target is not None:
                value_counts[value_target] += sign
            target = arrowkey(index)
            if target is not None:
                arrow_counts[target] += sign
            for key in refkeys(index):
                before = counts[key]
                counts[key] += sign
                distinct[key[:2]] += int(counts[key] > 0) - int(before > 0)
        order = members
        if any(arrowkey(index) is not None or valuekey(index) is not None for indices_i in singles.values() for index in indices_i):
            # 先放置固定/替代审计中必须非空的文本，再按单项收益排序构造可行下界。
            order = sorted(members, key=lambda i: (i not in fixed and not (forbidden == (i, None)),
                           -max([0, *[gain(index) for index in singles[i]]]), i))
        for i in order:
            options = [idx for idx in singles[i] + [None] if allowed(i, idx)]
            if not options:
                return None
            best = max(options, key=lambda idx: (gain(idx), -(idx if idx is not None else -1)))
            selection[i] = best
            update(best, 1)
        # 两次坐标改进只产生初始下界，不宣称代替联合最优解。
        for _ in range(2):
            for i in members:
                old = selection[i]
                best, best_delta = old, 0
                for index in singles[i] + [None]:
                    if not allowed(i, index):
                        continue
                    changes = Counter()
                    for key in refkeys(old):
                        changes[key] -= 1
                    for key in refkeys(index):
                        changes[key] += 1
                    delta_distinct = Counter()
                    for key, delta in changes.items():
                        delta_distinct[key[:2]] += int(counts[key] + delta > 0) - int(counts[key] > 0)
                    delta_penalty = sum(self._conflict_weight(kind) * (max(0, distinct[(c, kind)] + delta - 1)
                                       - max(0, distinct[(c, kind)] - 1))
                                        for (c, kind), delta in delta_distinct.items())
                    delta = gain(index) - gain(old) - delta_penalty
                    if delta > best_delta:
                        best, best_delta = index, delta
                if best != old:
                    update(old, -1)
                    update(best, 1)
                    selection[i] = best
        selected = {index for index in selection.values() if index is not None}
        return selected, {i for i, index in selection.items() if index is None}

    def _solve_block(self, members, indices, bundles, fixed, features, components,
                     seconds, forbidden=None, hint=None):
        started = time.perf_counter()
        seed = self._incumbent(members, indices, bundles, fixed, features, components, forbidden)
        if seed is None:
            return dict(selected=[], rejected=[], objective=None, bound=None, status="INFEASIBLE", seconds=0.0)
        selected, rejected = seed
        best_value = self._objective(bundles, selected, features, components)
        if hint is not None:
            candidate = set(hint) & set(indices)
            covered = [i for index in candidate for i in bundles[index].members]
            candidate_null = set(members) - set(covered)
            labels = {choice.text: choice.label for index in candidate for choice in bundles[index].choices}
            valid = len(covered) == len(set(covered)) and all(labels.get(i) == l for i, l in fixed.items() if i in members)
            valid = valid and (forbidden is None or labels.get(forbidden[0]) != forbidden[1])
            arrow_owners = Counter(c.component for index in candidate for c in bundles[index].choices
                                   if components[c.component].get("category") == "arrow")
            value_owners = Counter(c.component for index in candidate for c in bundles[index].choices
                                   if self._uses_value(c, features, components))
            valid = valid and all(count <= 1 for count in [*arrow_owners.values(), *value_owners.values()])
            value = self._objective(bundles, candidate, features, components)
            if valid and value > best_value:
                selected, rejected, best_value = candidate, candidate_null, value
        # 求解前的保守上界：单项最大值加全部正结构项，不扣非负冲突惩罚。
        best_single = {i: 0 for i in members}
        for index in indices:
            for choice in bundles[index].choices:
                best_single[choice.text] = max(best_single[choice.text], choice.gain)
        upper = sum(best_single.values())
        upper += sum(max(0, bundles[index].bonus) for index in indices)
        multi = any(len(bundles[index].choices) > 1 for index in indices)
        refs = defaultdict(set)
        arrow_texts = defaultdict(set)
        value_texts = defaultdict(set)
        for index in indices:
            for choice in bundles[index].choices:
                if self._uses_value(choice, features, components):
                    value_texts[choice.component].add(choice.text)
                if components[choice.component].get("category") == "arrow":
                    arrow_texts[choice.component].add(choice.text)
                for c, kind, value in self._conflict_keys(choice, features, components):
                    if self._conflict_weight(kind):
                        refs[(c, kind)].add(value)
        interacting = (multi or any(len(row) > 1 for row in refs.values())
                       or any(len(row) > 1 for row in [*arrow_texts.values(), *value_texts.values()]))
        if not interacting:
            return dict(selected=sorted(selected), rejected=sorted(rejected), objective=best_value, bound=best_value,
                        status="DIRECT_OPTIMAL", seconds=time.perf_counter() - started)
        if seconds <= 0:
            return dict(selected=sorted(selected), rejected=sorted(rejected), objective=best_value, bound=upper,
                        status="BUDGET_FALLBACK", seconds=time.perf_counter() - started)

        model = cp_model.CpModel()
        variables = {index: model.new_bool_var(f"group_{index}") for index in indices}
        nulls = {i: model.new_bool_var(f"null_{i}") for i in members}
        by_text = defaultdict(list)
        by_label = defaultdict(list)
        by_ref = defaultdict(list)
        by_arrow = defaultdict(list)
        by_value = defaultdict(list)
        for index, var in variables.items():
            for choice in bundles[index].choices:
                if self._uses_value(choice, features, components):
                    by_value[choice.component].append(var)
                if components[choice.component].get("category") == "arrow":
                    by_arrow[choice.component].append(var)
                by_text[choice.text].append(var)
                by_label[(choice.text, choice.label)].append(var)
                for key in self._conflict_keys(choice, features, components):
                    by_ref[key].append(var)
        for i in members:
            model.add_exactly_one([nulls[i], *by_text[i]])
            if i in fixed:
                model.add(nulls[i] == 1) if fixed[i] is None else model.add(sum(by_label[(i, fixed[i])]) == 1)
        # 同值文本也分别计数；复合文本及替代角色共享同一个器件数值槽。
        for variables_for_value in by_value.values():
            model.add(sum(variables_for_value) <= 1)
        # 每个箭头总容量为1；空绑定合法，不做事后删文本。
        for variables_for_arrow in by_arrow.values():
            model.add(sum(variables_for_arrow) <= 1)
        if forbidden is not None:
            i, l = forbidden
            model.add(nulls[i] == 0) if l is None else model.add(sum(by_label[(i, l)]) == 0)
        objective = [bundles[index].score * var for index, var in variables.items()]
        component_refs = defaultdict(list)
        for (c, kind, value), sources in by_ref.items():
            family = c, kind
            used = model.new_bool_var(f"{kind}_{c}_{len(component_refs[family])}")
            model.add_max_equality(used, list(set(sources)))
            component_refs[family].append(used)
        for (c, kind), sources in component_refs.items():
            weight = self._conflict_weight(kind)
            if len(sources) > 1 and weight:
                excess = model.new_int_var(0, len(sources) - 1, f"excess_{kind}_{c}")
                model.add_max_equality(excess, [0, sum(sources) - 1])
                objective.append(-weight * excess)
        model.maximize(sum(objective))
        for index, var in variables.items():
            model.add_hint(var, int(index in selected))
        for i, var in nulls.items():
            model.add_hint(var, int(i in rejected))
        solver = cp_model.CpSolver()
        # 单线程与固定种子降低多次验证的波动；预算只约束求解，不隐藏建模开销。
        solver.parameters.num_search_workers = 1
        solver.parameters.random_seed = 0
        solver.parameters.max_time_in_seconds = max(1e-6, seconds - (time.perf_counter() - started))
        status = solver.solve(model)
        name = solver.status_name(status)
        if status == cp_model.MODEL_INVALID:
            raise RuntimeError("STARFlow-J 约束模型无效：" + solver.response_stats())
        if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            found = {index for index, var in variables.items() if solver.value(var)}
            value = self._objective(bundles, found, features, components)
            if value >= best_value:
                selected = found
                rejected = {i for i, var in nulls.items() if solver.value(var)}
                best_value = value
            upper = best_value if status == cp_model.OPTIMAL else max(best_value, math.ceil(solver.best_objective_bound))
        elif status == cp_model.INFEASIBLE:
            # 已知可行初始解与无解状态不能同时成立，说明模型或映射有错误。
            raise RuntimeError("STARFlow-J 求解器报告无解，但已有可行初始解")
        return dict(selected=sorted(selected), rejected=sorted(rejected), objective=best_value, bound=upper,
                    status=name, seconds=time.perf_counter() - started)

    def _solve(self, texts, components, features, candidates, deadline):
        t0 = time.perf_counter()
        choices, null, evidence = self._unary_scores(texts, components, features, candidates)
        t1 = time.perf_counter()
        bundles = self._make_bundles(texts, components, features, choices, null)
        t2 = time.perf_counter()
        fixed, certificates = self._screen(choices, bundles, features, components)
        active = [index for index, bundle in enumerate(bundles) if all(choice.text not in fixed or fixed[choice.text] == choice.label for choice in bundle.choices)]
        blocks = self._blocks(len(texts), bundles, active, features, components)
        selected, rejected, summaries = [], [], []
        hint = None
        if self.config.legacy_hint and texts and components:
            from .star_flow_matcher import STARFlowMatcher
            old, _, _ = STARFlowMatcher().match(texts, components)
            lookup = {(b.choices[0].text, b.choices[0].label): index for index, b in enumerate(bundles) if len(b.choices) == 1}
            hint = [lookup[(a.text_index, (a.component_index, "attribute" if a.role == "auxiliary" else a.role))] for a in old if (a.text_index, (a.component_index, "attribute" if a.role == "auxiliary" else a.role)) in lookup]
        for members, indices in blocks:
            remaining = max(0.0, deadline - time.perf_counter())
            result = self._solve_block(members, indices, bundles, fixed, features, components,
                                       min(self.config.block_seconds, remaining), hint=hint)
            selected.extend(result["selected"])
            rejected.extend(result["rejected"])
            summaries.append(dict(text_indices=members, option_count=len(indices), **result))
        t3 = time.perf_counter()
        return dict(choices=choices, null=null, evidence=evidence, bundles=bundles, fixed=fixed,
                    certificates=certificates, selected=selected, rejected=sorted(rejected), blocks=summaries,
                    objective=sum(b["objective"] for b in summaries), bound=sum(b["bound"] for b in summaries),
                    timing=dict(unary=t1-t0, groups=t2-t1, screening_and_solve=t3-t2))

    def _expansion_needed(self, state, components, features, candidates, k):
        if k >= min(self.config.candidate_max, len(components)):
            return []
        assigned = {choice.text: choice for index in state["selected"] for choice in state["bundles"][index].choices}
        result = []
        for i, row in enumerate(state["choices"]):
            values = sorted([0, *[choice.gain for choice in row]], reverse=True)
            close = len(values) > 1 and values[0] - values[1] < self.config.ambiguity_margin * self.config.score_scale
            boundary = i in assigned and len(candidates[i]) >= k and assigned[i].component == candidates[i][-1]
            structured_null = i not in assigned and max(features[i].roles["reference"], features[i].roles["value"]) >= 0.75
            if close or boundary or structured_null:
                result.append(i)
        return result

    def _audit_alternatives(self, state, texts, components, features):
        """替代问题使用完整候选模型、不沿用固定约束，避免夸大归属置信度。"""
        chosen = {choice.text: choice for index in state["selected"] for choice in state["bundles"][index].choices}
        targets = []
        for i, row in enumerate(state["choices"]):
            if i in state["fixed"]:
                continue
            values = sorted([0, *[choice.gain for choice in row]], reverse=True)
            gap = values[0] - values[1] if len(values) > 1 else 10**9
            if gap <= self.config.ambiguity_margin * self.config.score_scale or i in state["rejected"] and max(features[i].roles.values()) >= 0.75:
                targets.append((gap, i))
        audits = {}
        deadline = time.perf_counter() + self.config.probe_seconds
        targets.sort()
        for pos, (_, i) in enumerate(targets[:self.config.probe_budget]):
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                break
            current = chosen[i].label if i in chosen else None
            budget = min(self.config.block_seconds, remaining / max(1, min(len(targets), self.config.probe_budget) - pos))
            alternate = self._solve_block(list(range(len(texts))), list(range(len(state["bundles"]))),
                                          state["bundles"], {}, features, components, budget, forbidden=(i, current))
            if alternate["objective"] is None:
                audits[i] = dict(status=alternate["status"], alternate_label=None, gap_lower=None, gap_upper=None)
            else:
                other = next((c for index in alternate["selected"] for c in state["bundles"][index].choices if c.text == i), None)
                audits[i] = dict(status=alternate["status"], alternate_label=other.label if other else None,
                                 gap_lower=max(0, state["objective"]-alternate["bound"]),
                                 gap_upper=max(0, state["bound"]-alternate["objective"]))
        return audits

    def match(self, texts, components):
        """返回绑定、空归属原始索引与 JSON 可保存的诊断；不修改输入记录。"""
        started = time.perf_counter()
        self._validate_inputs(texts, components)
        features = [parse_text_features(text) for text in texts]
        k = self.config.candidate_k
        candidates = self._candidate_graph(texts, components, features, k)
        # 统一时限包括本轮/扩展轮的评分和建模；替代诊断另外受 probe_seconds 限制。
        deadline = started + self.config.image_seconds
        rounds, requested_expansions = [], []
        for iteration in range(self.config.expand_rounds + 1):
            state = self._solve(texts, components, features, candidates, deadline)
            rounds.append(dict(round=iteration, objective=state["objective"], candidate_edges=sum(map(len, candidates)), timing=state["timing"]))
            requested_expansions = self._expansion_needed(state, components, features, candidates, k)
            if not self.config.enable_expansion or not requested_expansions or iteration == self.config.expand_rounds or time.perf_counter() >= deadline:
                break
            k = min(self.config.candidate_max, 2*k)
            expanded = self._candidate_graph(texts, components, features, k)
            changed = False
            for i in requested_expansions:
                merged = list(dict.fromkeys(candidates[i] + expanded[i]))[:self.config.candidate_max]
                if merged != candidates[i]:
                    candidates[i] = merged
                    changed = True
            if not changed:
                break
            # 下一轮重新构造结构项、固定证书及分区，不继承上一轮的证明。
        audit = self._audit_alternatives(state, texts, components, features)
        assignments, details, selected_groups = [], {}, []
        for index in state["selected"]:
            bundle = state["bundles"][index]
            if len(bundle.choices) > 1:
                selected_groups.append(dict(group_id=index, text_indices=bundle.members, component_index=bundle.choices[0].component, bonus=bundle.bonus / self.config.score_scale))
            for choice in bundle.choices:
                assignments.append(STARAssignment(choice.text, choice.component, choice.role, choice.affinity, -choice.gain))
                output_roles, text_parts = resolved_text_parts(texts[choice.text], features[choice.text],
                                                              components[choice.component].get('category'), choice.role)
                details[choice.text] = dict(parsed_attributes=features[choice.text].attributes, group_id=index if len(bundle.choices) > 1 else None,
                                           roles=output_roles, text_parts=text_parts,
                                           # 复用已经计算的解析视图供网表追溯，不重新识别或影响求解目标。
                                           semantic_features=features[choice.text].as_dict(),
                                           group_bonus=bundle.bonus / self.config.score_scale,
                                           evidence=state["evidence"][(choice.text, choice.component)],
                                           decision_audit=audit.get(choice.text), certified=choice.text in state["fixed"])
        rows = []
        rejected_set = set(state["rejected"])
        for i, row in enumerate(state["choices"]):
            ranked = sorted(row, key=lambda choice: (-choice.gain, choice.component, choice.role))
            top = [dict(component_index=c.component, role=c.role, affinity=c.affinity, gain=c.gain,
                        component_bbox=components[c.component]["bbox"]) for c in ranked[:4]]
            audit_record = audit.get(i)
            certified = i in state["fixed"]
            stable = certified or audit_record is not None and audit_record.get("gap_lower") is not None and audit_record["gap_lower"] > self.config.ambiguity_margin*self.config.score_scale
            if not row:
                stable = True
            # 缺少特定器件单列为lack component，不把它解释为说明性文本。
            specific = features[i].attributes.get('specific_component_type')
            missing_type = specific and not any(c.get('category') == specific for c in components)
            decision = ('lack component' if missing_type else 'explanatory') if i in rejected_set else 'bound'
            rows.append(dict(text_index=i, text=texts[i].get("text", ""), coord=texts[i]["coord"],
                             semantic=features[i].as_dict(), null_score=state["null"][i], candidates=top,
                             decision=decision, expected_component_type=specific, ambiguous=not stable,
                             certified=certified, audit=audit_record,
                             candidate_truncated=len(candidates[i]) < len(components)))
        # 每个文本恰好输出一次；违反覆盖是实现错误，不用兜底偷偷改变归属。
        covered = [a.text_index for a in assignments] + state["rejected"]
        if sorted(covered) != list(range(len(texts))):
            raise RuntimeError("STARFlow-J 输出未完整且唯一覆盖输入文本")
        arrow_assignments = [a for a in assignments if components[a.component_index].get("category") == "arrow"]
        if any(a.role != "terminal_name" for a in arrow_assignments) or any(
                count > 1 for count in Counter(a.component_index for a in arrow_assignments).values()):
            raise RuntimeError("STARFlow-J 箭头角色或容量约束被违反")
        value_owners = Counter(a.component_index for a in assignments
                               if consumes_value_slot(features[a.text_index], components[a.component_index].get("category"), a.role))
        if any(count > 1 for count in value_owners.values()):
            raise RuntimeError("STARFlow-J 器件数值文本容量约束被违反")
        diagnostics = dict(solver="star_joint_cp_sat", config=asdict(self.config), objective=state["objective"],
                           objective_bound=state["bound"], rows=rows, assignment_details=details,
                           selected_groups=selected_groups, certificates=state["certificates"], blocks=state["blocks"],
                           expansion_rounds=rounds, expansion_requested_indices=requested_expansions,
                           rejected_text_indices=state["rejected"], text_count=len(texts), component_count=len(components),
                           choice_count=sum(map(len, state["choices"])), group_option_count=sum(len(b.choices)>1 for b in state["bundles"]),
                           candidate_edge_count=sum(map(len, candidates)), certified_count=len(state["fixed"]),
                           seconds=time.perf_counter()-started)
        return sorted(assignments, key=lambda a:a.text_index), state["rejected"], diagnostics
