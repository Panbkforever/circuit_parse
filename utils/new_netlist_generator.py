"""组装前置权威结果，正式网表只保留业务字段，完整证据另存调试文件。"""
from __future__ import annotations

from copy import deepcopy
import json
import logging
from math import hypot
import os
from pathlib import Path
import tempfile
from .schematic_annotations import strip_asterisks


def _without_asterisk_texts(texts):
    result = []
    for source in texts or []:
        text = deepcopy(source)
        if 'text' in text:
            text['text'] = strip_asterisks(text['text'])
            if not text['text']:
                continue
        for part in text.get('text_parts', []):
            part['text'] = strip_asterisks(part.get('text'))
        if text.get('text_parts'):
            text['text_parts'] = [p for p in text['text_parts'] if p['text']]
        result.append(text)
    return result


def _box(value):
    if isinstance(value, (list, tuple)) and len(value) == 4:
        return tuple(round(float(x), 6) for x in value)
    return None


def _component_key(component):
    return component.get('category'), _box(component.get('bbox'))


def _plain(value):
    """移除运行时图对象，把 NumPy 数值和整数键转换为可追溯的 JSON。"""
    if hasattr(value, 'tolist'):
        return _plain(value.tolist())
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items() if k != 'logical_graph'}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


class NewNetlistGenerator:
    """输入绑定、芯片关系、PEGT 网络及端点归属；输出完整成员网表。

    器件型号、位号、参数和引脚编号/名称均只复用上游语义。新生成的
    C/P/T/N 标识只是组织 ID，不是图中印出的位号或物理脚号。
    接触点只使用 PEGT 的 point/anchor_point，不把文字框投影成虚构脚位。
    已约束端口直接继承前置关系；历史接触点做同侧一对一关联。
    不确定时保留未解析接触点，不以几何重新推断编号或名称。
    """

    def __init__(self, text_extent_factor=1.25, minimum_tolerance_px=8.0,
                 pitch_fraction=0.45, ambiguity_margin=0.15):
        # 容差单位为原图像素：默认文字高度/宽度的 1.25 倍且至少 8px。
        # 密集引脚按相邻语义行间距的 45% 上限裁剪，避免跨行抢占。
        # 0.15 是归一化代价差下限；两候选过近时留作待解析而非强绑。
        self.text_extent_factor = text_extent_factor
        self.minimum_tolerance_px = minimum_tolerance_px
        self.pitch_fraction = pitch_fraction
        self.ambiguity_margin = ambiguity_margin

    @staticmethod
    def _attributes(texts):
        """只读取已绑定语义子项，不重新分类或按字符串猜器件类型。"""
        result = []
        for text_index, text in enumerate(texts):
            if (text.get('chip_collection_only') or text.get('exclude_from_downstream')
                    or text.get('processing_status') == 'collection_only' or text.get('binding_type')):
                continue
            parts = text.get('text_parts') or []
            if parts:
                for part_index, part in enumerate(parts):
                    result.append({'role': part.get('role'), 'content': part.get('text'),
                                   'span': deepcopy(part.get('span')),
                                   'source_text_index': text_index, 'source_part_index': part_index,
                                   'parsed_attributes': deepcopy(text.get('parsed_attributes', {}))})
            else:
                role = text.get('star_role')
                if role:
                    result.append({'role': role, 'content': text.get('text'),
                                   'span': [0, len(text.get('text', ''))],
                                   'source_text_index': text_index, 'source_part_index': None,
                                   'parsed_attributes': deepcopy(text.get('parsed_attributes', {}))})
        return result

    @staticmethod
    def _apply_terminal_text_bindings(result, supplements):
        """把几何确认的电压说明绑定到已有端点器件，并从未归属列表移除。"""
        components = {c['id']: c for c in result.get('components', [])}
        terminals = {t['id']: t for t in result.get('terminals', [])}
        bound_keys = set()
        for item in supplements:
            component = components.get(item['component_id'])
            terminal = terminals.get(item['terminal_id'])
            if not component or not terminal or terminal.get('component_id') != component['id']:
                raise ValueError('端点补充文本引用的器件与端点不一致')
            text = deepcopy(item['text_record'])
            content = str(text.get('text', '')).strip()
            coord = text.get('coord', text.get('bbox'))
            if not content or not isinstance(coord, (list, tuple)) or len(coord) != 4:
                raise ValueError('端点补充文本缺少原文或坐标')
            key = (tuple(map(float, coord)), content)
            if key in bound_keys:
                continue
            bound_keys.add(key)
            # 已选中归属后移除空归属状态；原文、原框和原始文本索引继续保留。
            for field in ('owner_id', 'processing_status', 'exclude_from_semantic_binding',
                          'decision_reason', 'ambiguous', 'candidates', 'null_score', 'decision_audit'):
                text.pop(field, None)
            text.update(star_role='attribute', star_roles=['attribute'],
                        text_parts=[{'text': content, 'role': 'attribute', 'span': [0, len(content)]}],
                        binding_rule='terminal_voltage_supplement', bound_terminal_id=item['terminal_id'])
            start = len(component.get('matched_texts', []))
            component.setdefault('matched_texts', []).append(text)
            attrs = NewNetlistGenerator._attributes([text])
            for attr in attrs:
                attr['source_text_index'] = start
            component.setdefault('text_attributes', []).extend(attrs)
        def source_key(text):
            coord = text.get('coord', text.get('bbox'))
            if not isinstance(coord, (list, tuple)) or len(coord) != 4:
                return None
            return tuple(map(float, coord)), str(text.get('text', '')).strip()
        result['explanatory_texts'] = [t for t in result.get('explanatory_texts', [])
                                       if source_key(t) not in bound_keys]

    def _link_chip_contacts(self, component, pins, contacts, issues):
        """按上游侧别及文字行位置匹配真实接触点，不使用旧几何编号。

        上游 pairs.side 是首选依据；缺侧别时仅由已有框与器件边界形成
        候选侧别并记录来源，不修改原始关系。匹配允许拒绝。
        仅为文字行与接触点建立关系；不会由文字坐标生成物理接触点。
        """
        if not pins or not contacts:
            return {}
        import numpy as np
        from scipy.optimize import linear_sum_assignment

        # 新拓扑已使用前置关系约束端口；直接继承关系索引，不再次通过
        # 距离把接触点分给另一个名称/编号。旧结果无此字段时仍走保守
        # 几何关联。索引无效或重复占用只记录异常，不伪造引脚信息。
        links={}
        by_relation={p['source_relation_index']:p for p in pins}
        fallback=[]
        for contact in contacts:
            index=contact['assignment'].get('upstream_relation_index')
            if index is None:
                fallback.append(contact)
                continue
            pin=by_relation.get(index)
            if pin is None or pin['contacts']:
                issues.append(dict(type='upstream_pin_port_reference_invalid',
                                   component_id=component['id'],terminal_id=contact['id'],
                                   upstream_relation_index=index))
                continue
            links[contact['id']]=pin['id']
            pin['contacts'].append(dict(terminal_id=contact['id'],point=contact['point'],
                anchor_point=contact['assignment'].get('anchor_point'),
                assignment=deepcopy(contact['assignment']),
                semantic_link=dict(source='upstream_pin_port',upstream_relation_index=index)))
            pin['status']='located'
        if not fallback:
            return links
        # 已占用的权威端口不能被旧格式接触点再次抢占。
        contacts=fallback
        all_pins=pins
        pins=[p for p in pins if not p['contacts']]
        if not pins:
            return links
        candidates = {}
        for side in ('left', 'right', 'up', 'down'):
            axis = 1 if side in ('left', 'right') else 0
            side_pins = []
            for pin in pins:
                source = pin['source_relation']
                name_box = _box(source.get('pin_name_bbox'))
                number_box = _box(source.get('pin_no_bbox'))
                chip_box = component['bbox']
                name_inside = bool(name_box and chip_box[0] <= (name_box[0]+name_box[2])/2 <= chip_box[2]
                                   and chip_box[1] <= (name_box[1]+name_box[3])/2 <= chip_box[3])
                # 编号仍来自原关系；行定位优先使用器件内名称，兼容数字标在线上方。
                same_name_count = sum(_box(p['source_relation'].get('pin_name_bbox')) == name_box
                                      for p in all_pins) if name_box else 0
                bbox = name_box if (name_inside and same_name_count == 1) or source.get('method') == 'auto' else number_box
                bbox = bbox or name_box or number_box
                if bbox is None:
                    continue
                explicit_side = {'top': 'up', 'bottom': 'down'}.get(source.get('side'), source.get('side'))
                normal_cost = 0.0
                if explicit_side:
                    if explicit_side != side:
                        # 仅当原侧别没有可用接触、替代侧有独立原图线证据时纠偏。
                        # 普通纠偏要求归一化法向代价<=0.6；角落邻侧的特殊
                        # 候选另受下方强原图证据及严格同行检查约束。
                        original_axis=1 if explicit_side in ('left','right') else 0
                        original_center=(bbox[original_axis]+bbox[original_axis+2])/2
                        original_tol=max(self.minimum_tolerance_px,
                                         abs(bbox[original_axis+2]-bbox[original_axis])*self.text_extent_factor)
                        original_exists=any(c['assignment'].get('boundary_side')==explicit_side
                                            and c['assignment'].get('anchor_point')
                                            and abs(c['assignment']['anchor_point'][original_axis]-original_center)<=original_tol
                                            for c in contacts)
                        if original_exists:
                            continue
                        axis_normal=0 if side in ('left','right') else 1
                        edge={'left':chip_box[0],'right':chip_box[2],'up':chip_box[1],'down':chip_box[3]}[side]
                        lo,hi=bbox[axis_normal],bbox[axis_normal+2]
                        normal_cost=max(lo-edge,edge-hi,0)/max(4.0,hi-lo)
                        if normal_cost>0.6:
                            # Embedded "number name" labels near a corner can
                            # be declared top/bottom although their real wire
                            # enters left/right. Admit only that adjacent side,
                            # with a tightly aligned row and a verified source
                            # wire below; never swap opposite chip sides.
                            adjacent = (side in ('left','right')) != (explicit_side in ('left','right'))
                            if not adjacent or normal_cost>2.0:
                                continue
                            side_source='verified_contact_corner_override'
                        else:
                            side_source='verified_contact_side_override'
                    else:
                        side_source = 'upstream_side'
                else:
                    x1, y1, x2, y2 = component['bbox']
                    bx1, by1, bx2, by2 = bbox
                    outside = {'left': bx2 <= x1, 'right': bx1 >= x2,
                               'up': by2 <= y1, 'down': by1 >= y2}
                    # 框完全位于器件外部时使用其相对方位；内部框以边缘距离
                    # 除文字法向尺寸衡量候选侧。共享宽框仍保留一对多歧义。
                    def interval_distance(value, lower, upper):
                        return max(lower - value, value - upper, 0.0)
                    costs = {'left': interval_distance(x1, bx1, bx2) / max(4.0, bx2 - bx1),
                             'right': interval_distance(x2, bx1, bx2) / max(4.0, bx2 - bx1),
                             'up': interval_distance(y1, by1, by2) / max(4.0, by2 - by1),
                             'down': interval_distance(y2, by1, by2) / max(4.0, by2 - by1)}
                    if any(outside.values()):
                        costs = {k: v for k, v in costs.items() if outside[k]}
                    best = min(costs.values())
                    if side not in costs or costs[side] > min(2.0, best + 0.2):
                        # Corner labels can be closest to the adjacent edge.
                        # Admit the other nearby edge only when no ordinary
                        # edge has an aligned contact and the real wire proves
                        # this contact's normal direction. Text creates no port.
                        primary=[edge for edge,value in costs.items() if value<=min(2.0,best+0.2)]
                        def aligned_contact(edge):
                            tangent=1 if edge in ('left','right') else 0
                            middle=(bbox[tangent]+bbox[tangent+2])/2
                            tolerance=max(self.minimum_tolerance_px,abs(bbox[tangent+2]-bbox[tangent])*self.text_extent_factor)
                            return any(c['assignment'].get('boundary_side')==edge
                                       and c['assignment'].get('anchor_point')
                                       and abs(c['assignment']['anchor_point'][tangent]-middle)<=tolerance
                                       for c in contacts)
                        if (side not in costs or costs[side]>0.6
                                or any(aligned_contact(edge) for edge in primary)):
                            continue
                        side_source='verified_contact_side_override'
                    else:
                        side_source = 'upstream_bbox_geometry'
                    normal_cost = costs[side]
                center = (bbox[axis] + bbox[axis + 2]) / 2
                extent = abs(bbox[axis + 2] - bbox[axis])
                side_pins.append((pin, center, extent, normal_cost, side_source))
            for pin, center, extent, normal_cost, side_source in side_pins:
                gaps = [abs(center - other_center) for other, other_center, *_ in side_pins
                        if other['id'] != pin['id'] and abs(center - other_center) > 1e-6]
                tolerance = max(self.minimum_tolerance_px, extent * self.text_extent_factor)
                if gaps:
                    tolerance = min(tolerance, max(2.0, min(gaps) * self.pitch_fraction))
                for contact in contacts:
                    assignment = contact['assignment']
                    if assignment.get('boundary_side') != side:
                        continue
                    if side_source in {'verified_contact_side_override','verified_contact_corner_override'}:
                        witness=assignment.get('wire_witness',{})
                        if not witness.get('verified') or witness.get('normal_alignment',0)<0.8:
                            continue
                    anchor = assignment.get('anchor_point')
                    if not anchor or len(anchor) != 2:
                        continue
                    distance = abs(float(anchor[axis]) - center)
                    if side_source=='verified_contact_corner_override':
                        # Stronger than ordinary fallback: preserve a unique
                        # observed row, not simply the closest available pin.
                        if (distance>0.25*tolerance or witness.get('normal_alignment',0)<0.95
                                or witness.get('ink_support',0)<0.90
                                or witness.get('outside_samples',0)<6):
                            continue
                    if distance <= tolerance:
                        candidates[contact['id'], pin['id']] = {
                            'cost': distance / max(tolerance, 1e-6) + 0.15 * normal_cost
                                    + (0.2 if side_source in {'verified_contact_side_override','verified_contact_corner_override'} else 0),
                            'tangential_distance_px': distance, 'tolerance_px': tolerance,
                            'side': side, 'side_source': side_source, 'row_center': center}
        # 同框多名称先用组内原文顺序和真实接触顺序整体关联；不把共享
        # 中心重复当作每个引脚的位置。其余接触仍保留原有歧义拒绝策略。
        from .chip_pin_ports import shared_name_contact_groups
        groups, group_issues = shared_name_contact_groups(all_pins, contacts, component['bbox'], candidates)
        issues.extend(dict(issue, component_id=component['id']) for issue in group_issues)
        # 整组检查失败时，共享名称中心不能作为单脚位置继续尝试强绑。
        # 有独立编号框的关系仍可按原有编号几何定位；已继承的权威端口不动。
        rejected_ids = {pid for issue in group_issues for pid in issue['pin_ids']}
        rejected_shared_pins = {p['id'] for p in pins if p['id'] in rejected_ids
                                and not _box(p['source_relation'].get('pin_no_bbox'))}
        candidates = {(cid, pid): meta for (cid, pid), meta in candidates.items()
                      if pid not in rejected_shared_pins}
        grouped_contacts, grouped_pins = set(), set()
        for group in groups:
            for order, (pin, contact) in enumerate(group['pairs']):
                links[contact['id']] = pin['id']
                grouped_contacts.add(contact['id'])
                grouped_pins.add(pin['id'])
                pin['contacts'].append(dict(terminal_id=contact['id'], point=contact['point'],
                    anchor_point=contact['assignment'].get('anchor_point'),
                    assignment=deepcopy(contact['assignment']),
                    semantic_link=dict(source='shared_ocr_ordered_contacts', side=group['side'],
                        group_order=order, group_size=len(group['pairs']),
                        shared_bbox=group['bbox'], source_ids=group['source_ids'],
                        order_source='original_text_left_to_right')))
                pin['status'] = 'located'
        contacts = [c for c in contacts if c['id'] not in grouped_contacts]
        pins = [p for p in pins if p['id'] not in grouped_pins]
        candidates = {(cid, pid): meta for (cid, pid), meta in candidates.items()
                      if cid not in grouped_contacts and pid not in grouped_pins}
        if not contacts or not pins:
            return links
        ambiguous = set()
        for contact in contacts:
            choices = sorted((v['cost'], pin_id) for (contact_id, pin_id), v in candidates.items()
                             if contact_id == contact['id'])
            if len(choices) > 1 and choices[1][0] - choices[0][0] < self.ambiguity_margin:
                ambiguous.add(contact['id'])
                issues.append({'type': 'ambiguous_chip_pin_contact', 'component_id': component['id'],
                               'terminal_id': contact['id'], 'candidate_pin_ids': [x[1] for x in choices]})
        # 每个接触点有独立的拒绝列；拒绝代价 1 与最大允许归一化距离一致。
        matrix = np.full((len(contacts), len(pins) + len(contacts)), 1e6)
        for i, contact in enumerate(contacts):
            matrix[i, len(pins) + i] = 1.0
            for j, pin in enumerate(pins):
                meta = candidates.get((contact['id'], pin['id']))
                if meta and contact['id'] not in ambiguous:
                    matrix[i, j] = meta['cost']
        rows, cols = linear_sum_assignment(matrix)
        for i, j in zip(rows, cols):
            if j < len(pins) and matrix[i, j] < 1.0:
                contact, pin = contacts[i], pins[j]
                links[contact['id']] = pin['id']
                pin['contacts'].append({'terminal_id': contact['id'], 'point': contact['point'],
                                        'anchor_point': contact['assignment'].get('anchor_point'),
                                        'assignment': deepcopy(contact['assignment']),
                                        'semantic_link': candidates[contact['id'], pin['id']]})
                pin['status'] = 'located'
        return links

    def generate(self, *, matches, chip_resolution, topology, connections=None,
                 explanatory_texts=None, lack_component_texts=None, provenance=None,
                 output_dir=None, filename='new_netlist.json'):
        """保留上游全部对象、语义关系、网络和浮空端点，不反推或修改上游。"""
        matches = deepcopy(matches or [])
        chip_resolution = deepcopy(chip_resolution or {})
        topology = deepcopy({k: v for k, v in (topology or {}).items() if k != 'logical_graph'})
        issues, components, topology_objects = [], [], []
        index = {}
        star_regions = [r['bbox'] for r in topology.get('input_diagnostics', {}).get('excluded_drawing_annotations', []) if r.get('kind') == 'asterisk']
        for source_index, match in enumerate(matches):
            source = match.get('component', {})
            box = source.get('bbox')
            if box and any(b[0] <= (box[0]+box[2])/2 <= b[2] and b[1] <= (box[1]+box[3])/2 <= b[3]
                           and max(0,min(b[2],box[2])-max(b[0],box[0]))*max(0,min(b[3],box[3])-max(b[1],box[1])) >= .8*max(1,(box[2]-box[0])*(box[3]-box[1])) for b in star_regions):
                continue
            match['matched_texts'] = _without_asterisk_texts(match.get('matched_texts', []))
            key = _component_key(source)
            component = {'id': f'C{source_index + 1:04d}', 'source_index': source_index,
                         'category': source.get('category'), 'bbox': deepcopy(source.get('bbox')),
                         'source_component': deepcopy(source),
                         'matched_texts': deepcopy(match.get('matched_texts', [])),
                         'text_attributes': self._attributes(match.get('matched_texts', [])),
                         'pins': [], 'binding_metadata': {k: v for k, v in match.items()
                                                         if k not in ('component', 'matched_texts')}}
            if key in index:
                issues.append({'type': 'duplicate_upstream_component_key', 'component_ids':
                               [index[key]['id'] if index[key] else None, component['id']]})
                index[key] = None
            else:
                index[key] = component
            if source.get('category') in {'line', 'line_connector', 'line_connection'}:
                topology_objects.append(component)
            else:
                components.append(component)
        chip_box = _box(chip_resolution.get('debug', {}).get('chip_bbox'))
        chips = [c for c in components if c['category'] == 'chip']
        target_chips = [c for c in chips if _box(c['bbox']) == chip_box] if chip_box else []
        if not chip_box and len(chips) == 1:
            target_chips = chips
        if len(target_chips) != 1 and chip_resolution.get('pairs'):
            issues.append({'type': 'chip_resolution_target_unresolved', 'chip_bbox': chip_box})
        for component in target_chips:
            component['chip_model'] = deepcopy(chip_resolution.get('model', {}))
            for relation_index, pair in enumerate(chip_resolution.get('pairs', [])):
                component['pins'].append({'id': f"{component['id']}:P{relation_index + 1:03d}",
                                          'number': pair.get('pin_no'), 'name': pair.get('pin_name'),
                                          'number_kind': 'organization' if pair.get('method') == 'auto'
                                                         else 'upstream',
                                          'source_relation_index': relation_index,
                                          'source_relation': deepcopy(pair),
                                          'status': 'semantic_only', 'contacts': []})
        raw_assignments = topology.get('terminal_assignments', {})
        assignments = {str(k): v for k, v in raw_assignments.items()}
        terminals = {}
        for source_terminal in topology.get('terminals', []):
            key = str(source_terminal['id'])
            assignment = assignments.get(key)
            component = index.get(_component_key(assignment.get('data', {}))) if assignment else None
            terminal = {'id': f'T{int(source_terminal["id"]):05d}',
                        'source_terminal_id': source_terminal['id'],
                        'source_terminal': deepcopy(source_terminal),
                        'point': deepcopy(source_terminal.get('point')),
                        'assignment': deepcopy(assignment),
                        'component_id': component['id'] if component else None,
                        'pin_id': None,
                        'status': 'unassigned' if key in assignments else 'not_assessed'}
            if assignment and component is None:
                terminal['status'] = 'component_reference_unresolved'
                issues.append({'type': terminal['status'], 'terminal_id': terminal['id']})
            elif component:
                terminal['status'] = 'topology_object_contact' if component in topology_objects else 'assigned'
            terminals[key] = terminal
        for component in components:
            contacts = [t for t in terminals.values() if t['component_id'] == component['id']]
            links = self._link_chip_contacts(component, component['pins'], contacts, issues)
            labels = sorted({a['content'] for a in component['text_attributes']
                             if a['role'] == 'terminal_name' and isinstance(a.get('content'), str)})
            for contact in contacts:
                if contact['id'] in links:
                    contact['pin_id'] = links[contact['id']]
                    contact['status'] = 'resolved'
                    continue
                # 未提供物理脚号的普通器件只输出接触点 ID，绝不按类别补 1/2 脚。
                pin_id = f"{component['id']}:CONTACT:{contact['id']}"
                is_chip = component['category'] == 'chip'
                pad = contact['assignment'].get('auxiliary_pad') if is_chip else None
                pin = {'id': pin_id, 'number': None,
                       'name': pad['name'] if pad else labels[0] if len(labels) == 1 and not is_chip else None,
                       'number_kind': 'unnumbered' if pad else 'unknown',
                       'status': 'pad_identified' if pad else 'semantic_unresolved' if is_chip else 'contact_only',
                       'contacts': [{'terminal_id': contact['id'], 'point': contact['point'],
                                     'anchor_point': contact['assignment'].get('anchor_point'),
                                     'assignment': deepcopy(contact['assignment'])}]}
                component['pins'].append(pin)
                if pad:
                    pin['role']=pad['role']
                    pin['identity_evidence']=deepcopy(pad['evidence'])
                contact['pin_id'] = pin_id
                contact['status'] = pin['status']
                if is_chip and not pad:
                    issues.append({'type': 'chip_contact_semantic_unresolved',
                                   'component_id': component['id'], 'terminal_id': contact['id']})
        # 反馈只删除路径却未重建 nets 时，保留其原始成员，但明确标记待审。
        # segment_id 是 PinBoundaryAssigner 对原 net_connections 的一基编号。
        review_by_net = {}
        source_routes = topology.get('net_connections', [])
        for issue in topology.get('consistency_issues', []):
            if issue.get('type') != 'component_contour_self_connection_rejected' or issue.get('structure_corrected'):
                continue
            if issue.get('net_id') is not None:
                review_by_net.setdefault(issue['net_id'], []).append(deepcopy(issue))
                continue
            route_index = int(issue.get('segment_id', 0)) - 1
            if 0 <= route_index < len(source_routes):
                review_by_net.setdefault(source_routes[route_index]['net_id'], []).append(deepcopy(issue))
        nets, membership = [], {}
        for source_net in topology.get('nets', []):
            net_id = f'N{int(source_net["id"]):05d}'
            members = []
            for source_id in source_net.get('terminal_ids', []):
                terminal = terminals.get(str(source_id))
                if terminal is None:
                    issues.append({'type': 'net_terminal_reference_missing', 'net_id': net_id,
                                   'source_terminal_id': source_id})
                    continue
                if terminal['id'] in membership:
                    issues.append({'type': 'terminal_in_multiple_nets', 'terminal_id': terminal['id']})
                membership[terminal['id']] = net_id
                members.append({'terminal_id': terminal['id'], 'component_id': terminal['component_id'],
                                'pin_id': terminal['pin_id'], 'status': terminal['status']})
            nets.append({'id': net_id, 'source_net_id': source_net['id'],
                         'status': 'requires_review' if source_net['id'] in review_by_net else 'upstream_proposed',
                         'upstream_review_issues': review_by_net.get(source_net['id'], []),
                         'source_branch_ids': deepcopy(source_net.get('branch_ids', [])),
                         'members': sorted(members, key=lambda m: m['terminal_id']),
                         'resolved_pin_ids': sorted({m['pin_id'] for m in members if m['pin_id']}),
                         'unassigned_terminal_ids': [m['terminal_id'] for m in members if not m['pin_id']],
                         'source_net': deepcopy(source_net)})
        for terminal in terminals.values():
            terminal['net_id'] = membership.get(terminal['id'])
            if terminal['net_id'] is None and not terminal['source_terminal'].get('no_connect_evidence'):
                issues.append({'type': 'terminal_without_net', 'terminal_id': terminal['id']})
        # 网络成员是权威连通输出，routes 仅保留上游实际提供的几何证据。
        # 不生成不存在的 root 路径，也不因 root 浮空丢弃同网其他成员。
        routes = [{'source_connection': deepcopy(c),
                   'net_id': f'N{int(c["net_id"]):05d}',
                   'start_terminal_id': f'T{int(c["start_terminal_id"]):05d}',
                   'end_terminal_id': f'T{int(c["end_terminal_id"]):05d}'}
                  for c in (connections if connections is not None else topology.get('net_connections', []))]
        result = {'schema_version': 'new_netlist.v1', 'generator': 'authoritative_upstream_assembler',
                  'components': components, 'topology_objects': topology_objects,
                  'nets': nets, 'terminals': sorted(terminals.values(), key=lambda t: t['id']),
                  'routes': routes, 'wire_branches': deepcopy(topology.get('branches', [])),
                  'junction_nodes': deepcopy(topology.get('nodes', [])),
                  'rejected_wire_branches': deepcopy(topology.get('rejected_branches', [])),
                  'topology_input_evidence': deepcopy(topology.get('input_diagnostics', {})),
                  'chip_resolution': chip_resolution,
                  'explanatory_texts': _without_asterisk_texts(explanatory_texts),
                  'lack_component_texts': _without_asterisk_texts(lack_component_texts),
                  'upstream_consistency_issues': deepcopy(topology.get('consistency_issues', [])),
                  'issues': issues, 'provenance': deepcopy(provenance or {}),
                  'parameters': dict(text_extent_factor=self.text_extent_factor,
                                     minimum_tolerance_px=self.minimum_tolerance_px,
                                     pitch_fraction=self.pitch_fraction,
                                     ambiguity_margin=self.ambiguity_margin)}
        result = _plain(result)
        from .netlist_port_aliases import normalize_chip_marker_aliases
        normalize_chip_marker_aliases(result)
        components = result['components']
        topology_objects = result['topology_objects']
        # 前阶段空归属不等于永远禁止显示；在真实导线端点上补充有几何依据的标注。
        # 已绑定名称旁的电压说明补入同一器件；其余标注独立保存，不改变网络成员。
        from .terminal_text_matcher import TerminalTextMatcher
        from .drawing_ports import closed_port_texts
        state_label_boxes={tuple(b) for r in result['topology_input_evidence'].get('excluded_drawing_annotations',[])
                           if r.get('kind')=='state_waveform' for b in r.get('label_bboxes',[])}
        port_texts=[t for t in result['explanatory_texts']
                    if tuple(t.get('coord',t.get('bbox',[]))) not in state_label_boxes]
        result['terminal_annotations'], result['terminal_text_diagnostics'] = TerminalTextMatcher().match(
            result, closed_port_texts(result, port_texts))
        self._apply_terminal_text_bindings(result,
            result['terminal_text_diagnostics'].get('bound_text_supplements', []))
        result['external_ports'] = []
        for port in topology.get('drawing_ports', []):
            tid=f'T{int(port["terminal_id"]):05d}';net_id=f'N{int(port["net_id"]):05d}'
            annotation=next((a for a in result['terminal_annotations']
                             if a['role']=='terminal_label' and tid in a['terminal_ids']),None)
            terminal=next(t for t in result['terminals'] if t['id']==tid)
            component=next((c for c in components if c['id']==terminal['component_id']),None)
            labels=[] if component is None else [a['content'] for a in component['text_attributes'] if a['role']=='terminal_name']
            result['external_ports'].append(dict(id='PORT:'+tid,kind=port['kind'],terminal_id=tid,
                net_id=net_id,point=port['point'],name=port.get('name') or (annotation['text'] if annotation else labels[0] if len(labels)==1 else None),
                evidence=deepcopy(port['evidence'])))
        # 电气图用引脚和网络作顶点；器件只作属性，避免把芯片内部误视为导通。
        result['electrical_graph'] = {
            'vertices': [{'id': p['id'], 'kind': 'pin', 'component_id': c['id']}
                         for c in result['components'] for p in c['pins']]
                        + [{'id': n['id'], 'kind': 'net'} for n in result['nets']],
            'edges': [{'pin_id': p, 'net_id': n['id'], 'relation': 'belongs_to_net', 'status': n['status']}
                      for n in result['nets'] for p in n['resolved_pin_ids']],
        }
        result['summary'] = {'components': len(components), 'topology_objects': len(topology_objects),
                             'nets': len(nets), 'terminals': len(terminals),
                             'semantic_chip_pins': sum('source_relation' in p for c in components for p in c['pins']),
                             'located_chip_pins': sum(p['status'] == 'located' for c in components for p in c['pins']),
                             'unresolved_chip_contacts': sum(p['status'] == 'semantic_unresolved'
                                                             for c in components for p in c['pins']),
                             'floating_terminals': sum(t['status'] == 'unassigned' for t in terminals.values()),
                             'not_assessed_terminals': sum(t['status'] == 'not_assessed' for t in terminals.values())}
        result['summary']['terminal_annotations'] = len(result['terminal_annotations'])
        from .no_connect_evidence import apply_no_connects
        apply_no_connects(result)
        from .netlist_ground_geometry import prepare_ground_and_geometry
        prepare_ground_and_geometry(result)
        self.validate(result)
        if output_dir is not None:
            self.write_outputs(result, output_dir, filename)
        # 进程内仍返回完整记录，兼容现有统计和可视化；磁盘正式文件使用精简视图。
        return result

    @staticmethod
    def compact(result):
        """投影为正式网表，不重新推断或改变任何语义与连接关系。

        保留器件属性、语义引脚、真实接触坐标和网络成员；未知、未解析及
        待复核状态也是业务必需字段，不能当成调试信息删掉。原始文本框、
        字符跨度、匹配评分和路线等完整证据留在调试文件。内部 ID 仅用于
        引用，不能替代图中位号或物理脚号。
        """
        def pick(record, keys):
            return {key: deepcopy(record[key]) for key in keys if key in record}

        components = []
        for source in result.get('components', []):
            component = pick(source, ('id', 'category', 'bbox'))
            component['text_attributes'] = [
                pick(attribute, ('role', 'content', 'parsed_attributes'))
                for attribute in source.get('text_attributes', [])
            ]
            if 'chip_model' in source:
                component['chip_model'] = pick(
                    source['chip_model'], ('primary_model', 'model_status', 'model_candidates'))
            component['pins'] = []
            for source_pin in source.get('pins', []):
                pin = pick(source_pin, ('id', 'number', 'name', 'number_kind', 'status', 'role', 'marker_aliases'))
                pin['contacts'] = [pick(contact, ('terminal_id', 'point', 'anchor_point'))
                                   for contact in source_pin.get('contacts', [])]
                component['pins'].append(pin)
            components.append(component)
        terminals = [pick(terminal, ('id', 'point', 'component_id', 'pin_id', 'status', 'net_id', 'physical_net_id'))
                     for terminal in result.get('terminals', [])]
        # 检测到的连接点是绘图对象，即使没有被端点引用，也必须逐个保留。
        # 其余辅助对象仅保留被正式端点/网络引用的对象。
        referenced_objects = {terminal.get('component_id') for terminal in terminals}
        referenced_objects.update(member.get('component_id')
                                  for net in result.get('nets', []) for member in net.get('members', []))
        topology_objects = []
        for source in result.get('topology_objects', []):
            if (source.get('id') not in referenced_objects and source.get('category') not in {'line_connector', 'line_connection'}
                    and source.get('role')!='chip_pin_alias'):
                continue
            obj = pick(source, ('id', 'category', 'bbox', 'point', 'center', 'role', 'component_id', 'pin_id', 'terminal_ids'))
            # 某些检测器直接给出中心坐标；其余检测结果使用 bbox 中心。
            for key in ('point', 'center'):
                if key not in obj and key in source.get('source_component', {}):
                    obj[key] = deepcopy(source['source_component'][key])
            topology_objects.append(obj)
        nets = []
        for source in result.get('nets', []):
            net = pick(source, ('id', 'status', 'name', 'reference_names', 'physical_net_ids'))
            net['members'] = [pick(member, ('terminal_id', 'component_id', 'pin_id', 'status'))
                              for member in source.get('members', [])]
            nets.append(net)
        compact = {'schema_version': 'new_netlist.v2', 'components': components,
                   'topology_objects': topology_objects, 'nets': nets, 'terminals': terminals}
        for key in ('ground_reference_policy', 'ground_references', 'wire_geometry', 'no_connect_ports'):
            if key in result:
                compact[key] = deepcopy(result[key])
        if result.get('external_ports'):
            compact['external_ports']=[pick(p,('id','kind','terminal_id','net_id','point','name')) for p in result['external_ports']]
        # 新字段可选，兼容既有无端点标注的 v2 消费者；详细几何评分留在调试文件。
        if result.get('terminal_annotations'):
            compact['terminal_annotations'] = [pick(a, ('id', 'text', 'bbox', 'role', 'terminal_id',
                'terminal_ids', 'net_id', 'status', 'method', 'source_original_text_index',
                'source_text_id', 'original_terminal_point', 'source_text_members')) for a in result['terminal_annotations']]
        return compact

    @staticmethod
    def _write_json_atomic(path, value):
        """先写同目录临时文件，再原子替换，避免进程中断留下半份 JSON。"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                             prefix='.' + path.name + '.', suffix='.tmp',
                                             delete=False) as stream:
                temporary = Path(stream.name)
                json.dump(value, stream, ensure_ascii=False, indent=2)
                stream.write('\n')
                stream.flush()
                os.fsync(stream.fileno())
            temporary.replace(path)
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink()

    def write_outputs(self, result, output_dir, filename='new_netlist.json'):
        """先保存完整调试记录，再保存正式文件；也支持拆分既有完整结果。

        默认输出 new_netlist.json 与同目录 new_netlist_debug.json。调试文件
        包含完整原记录，避免丢失被移出的字段；写盘前验证正式引用完整性。
        """
        if result.get('schema_version') != 'new_netlist.v1':
            raise ValueError('拆分需要完整的 new_netlist.v1 记录，不能用精简文件覆盖调试证据')
        self.validate(result)
        compact = self.compact(result)
        self.validate(compact)
        path = Path(output_dir) / filename
        debug_path = path.with_name(path.stem + '_debug.json')
        self._write_json_atomic(debug_path, result)
        self._write_json_atomic(path, compact)
        # 正式网表落盘后只读该文件重绘；不消费完整调试记录、不修改电气关系。
        # 可视化是附加产物，失败不撤销已生成的网表，但必须明确输出警告。
        try:
            from .netlist_visualization import visualize_netlist
            visualize_netlist(path)
        except Exception:
            logging.getLogger(__name__).warning('网表已保存，但白底电路重绘失败: %s', path,
                                                exc_info=True)
        return compact

    @staticmethod
    def validate(result):
        """检查导出引用完整性；结构可解析不等同于真实电气连接正确。"""
        components = {c['id']: c for c in result['components'] + result.get('topology_objects', [])}
        pins = {p['id']: c['id'] for c in result['components'] for p in c['pins']}
        terminals = {t['id']: t for t in result['terminals']}
        for net in result['nets']:
            for member in net['members']:
                if member['terminal_id'] not in terminals:
                    raise ValueError('网络引用了不存在的 terminal')
                if member['component_id'] and member['component_id'] not in components:
                    raise ValueError('网络引用了不存在的器件')
                if member['pin_id'] and pins.get(member['pin_id']) != member['component_id']:
                    raise ValueError('网络引脚引用与器件不一致')
        if len(pins) != sum(len(c['pins']) for c in result['components']):
            raise ValueError('引脚 ID 重复')
        labels = result.get('terminal_annotations', [])
        if len({a['id'] for a in labels}) != len(labels):
            raise ValueError('端点标注 ID 重复')
        net_members = {n['id']: {m['terminal_id'] for m in n['members']} for n in result['nets']}
        ports=result.get('external_ports',[])
        if len({p['id'] for p in ports})!=len(ports):
            raise ValueError('端口 ID 重复')
        for port in ports:
            tid=port['terminal_id']
            if tid not in net_members.get(port['net_id'],set()) or tid not in terminals or terminals[tid].get('net_id')!=port['net_id']:
                raise ValueError('端口引用与网络成员不一致')
        for alias in result.get('topology_objects',[]):
            if alias.get('role')!='chip_pin_alias':
                continue
            if pins.get(alias.get('pin_id'))!=alias.get('component_id'):
                raise ValueError('芯片端口别名引用与器件不一致')
            if any(t not in terminals or terminals[t].get('pin_id')!=alias['pin_id']
                   for t in alias.get('terminal_ids',[])):
                raise ValueError('芯片端口别名与已有接触不一致')
        for reference in result.get('ground_references', []):
            tid = reference['terminal_id']
            if tid not in net_members.get(reference['net_id'], set()) or terminals[tid].get('net_id') != reference['net_id']:
                raise ValueError('地参考与网络成员不一致')
        geometry = result.get('wire_geometry')
        if geometry is not None:
            if geometry.get('coordinate_system') != 'source_image_pixels':
                raise ValueError('导线几何坐标系不支持')
            seen, gids = set(), set()
            for group in geometry.get('physical_nets', []):
                tids = set(group['terminal_ids'])
                if (group['id'] in gids or seen.intersection(tids) or
                        not tids <= net_members.get(group['net_id'], set())):
                    raise ValueError('物理导线区域与网络成员不一致')
                gids.add(group['id']); seen.update(tids)
                if any(terminals[t].get('physical_net_id') != group['id'] for t in tids):
                    raise ValueError('物理导线区域与端点归属不一致')
            if seen != set().union(*net_members.values()):
                raise ValueError('物理导线区域遗漏网络端点')
        for label in labels:
            tids = label.get('terminal_ids') or [label['terminal_id']]
            if label['terminal_id'] not in tids or not set(tids) <= net_members.get(label['net_id'], set()):
                raise ValueError('端点标注引用与已有网络成员不一致')
            if any(t not in terminals or terminals[t].get('net_id') != label['net_id'] for t in tids):
                raise ValueError('端点标注引用了不存在或异网的端点')
