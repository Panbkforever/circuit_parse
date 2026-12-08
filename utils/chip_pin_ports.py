"""用前置引脚关系约束几何端口；不重识别、不修改脚号或名称。"""
from collections import Counter


def shared_name_contact_groups(pins, contacts, chip_bbox, candidates):
    """把明确同框的横排名称组，按原文顺序关联到真实同侧接触点。

    输入为已确认语义引脚、已有接触点及普通几何候选；输出整组关联
    提案和拒绝诊断。不生成 OCR 子框、不生成接触点、不修改脚号或名称。
    仅处理上游明确标记的 observed_multi_name，且原文完整由这些名称
    按空白分隔组成。横排原文只支持上/下边的从左到右顺序；没有文字
    方向证据的竖排框、重复名称和不完整组均保留未解析。
    """
    groups = {}
    for pin in pins:
        source = pin['source_relation']
        box = source.get('pin_name_bbox')
        raw = source.get('pin_name_raw')
        ids = source.get('pin_name_source_ids') or source.get('source_ids')
        if (source.get('relation') != 'observed_multi_name'
                or source.get('coordinate_scope') != 'shared_observed_ocr_box'
                or not box or len(box) != 4 or not isinstance(raw, str) or not ids):
            continue
        key = (tuple(box), raw, tuple(ids))
        groups.setdefault(key, []).append(pin)
    proposals, diagnostics = [], []
    for (box, raw, source_ids), members in groups.items():
        def reject(reason):
            diagnostics.append(dict(type='shared_chip_pin_group_rejected', reason=reason,
                                    pin_ids=[p['id'] for p in members], source_ids=list(source_ids)))

        # 逐词匹配只恢复原文语义顺序，不把字符跨度换算成伪造坐标。
        tokens = raw.split()
        names = [str(p.get('name') or '').casefold() for p in members]
        if (len(members) < 2 or len(tokens) != len(members) or len(set(names)) != len(names)
                or sorted(t.casefold() for t in tokens) != sorted(names)):
            reject('source_order_not_unique')
            continue
        ordered = sorted(members, key=lambda p: [t.casefold() for t in tokens].index(p['name'].casefold()))
        if any(p['source_relation'].get('pin_no_bbox') for p in members):
            # 有独立编号框时由原有编号几何关联负责，组内词序不能覆盖它。
            reject('independent_number_geometry_available')
            continue
        bx1, by1, bx2, by2 = map(float, box)
        x1, y1, x2, y2 = map(float, chip_bbox)
        width, height = bx2-bx1, by2-by1
        # 长宽比至少 2，沿用上游单行名称组的假设；不从横排词序猜竖排顺序。
        if height <= 0 or width < 2*height or not (x1 <= (bx1+bx2)/2 <= x2):
            reject('unsupported_text_orientation')
            continue
        sides = {{'top': 'up', 'bottom': 'down'}.get(p['source_relation'].get('side'),
                                                  p['source_relation'].get('side'))
                 for p in members if p['source_relation'].get('side')}
        if len(sides) > 1 or (sides and not sides <= {'up', 'down'}):
            reject('inconsistent_group_side')
            continue
        # 名称到边界法向容差为至少 8px、文字高度的 1.5 倍，限制在边缘。
        # 两边同时满足时拒绝；小芯片中不能仅凭最近边强猜侧别。
        normal_tolerance = max(8.0, height*1.5)
        near = [side for side, edge in [('up', y1), ('down', y2)]
                if max(by1-edge, edge-by2, 0.0) <= normal_tolerance]
        if len(near) != 1 or (sides and near[0] not in sides):
            reject('group_side_not_unique')
            continue
        side = near[0]
        # 切向只在真实框及半个字高内收集，扩展最多 8px；不使用宽框的
        # 1.25 倍容差去吸附远处引脚。缺接触或多接触都拒绝整个组。
        margin = min(8.0, height*0.5)
        pool = [c for c in contacts if c['assignment'].get('boundary_side') == side
                and c['assignment'].get('anchor_point')
                and bx1-margin <= float(c['assignment']['anchor_point'][0]) <= bx2+margin]
        if len(pool) != len(members) or any(p['contacts'] for p in members):
            reject('contact_count_mismatch_or_port_occupied')
            continue
        # 使用原图独立导线证据，法向一致度至少 0.8、墨迹支持至少 0.7。
        # 无该证据的历史接触点不触发顺序补充，仍走原有保守关联。
        if any(not c['assignment'].get('wire_witness', {}).get('verified')
               or c['assignment']['wire_witness'].get('normal_alignment', 0) < 0.8
               or c['assignment']['wire_witness'].get('ink_support', 0) < 0.7 for c in pool):
            reject('unverified_wire_contacts')
            continue
        pool.sort(key=lambda c: float(c['assignment']['anchor_point'][0]))
        # 接触点间距至少 2px 或四分之一字高，避免重复几何端点冒充两个脚。
        minimum_gap = max(2.0, height*0.25)
        if any(float(b['assignment']['anchor_point'][0])-float(a['assignment']['anchor_point'][0])
               < minimum_gap for a, b in zip(pool, pool[1:])):
            reject('contact_order_not_separable')
            continue
        member_ids = {p['id'] for p in members}
        pool_ids = {c['id'] for c in pool}
        # 其他已定位引脚或普通候选能竞争本组端点时不抢占，保留歧义。
        if any(contact.get('assignment', {}).get('boundary_side') == side
               and contact.get('anchor_point')
               and bx1-margin <= float(contact['anchor_point'][0]) <= bx2+margin
               for p in pins if p['id'] not in member_ids for contact in p['contacts']) or any(
                cid in pool_ids and pid not in member_ids and meta['cost'] < 1.0
                for (cid, pid), meta in candidates.items()):
            reject('competing_pin_relation')
            continue
        proposals.append(dict(pairs=list(zip(ordered, pool)), side=side,
                              bbox=list(box), source_ids=list(source_ids)))
    # 不以遍历先后决定两个组的竞争；端点重叠的组同时拒绝。
    counts = Counter(c['id'] for group in proposals for _, c in group['pairs'])
    accepted = []
    for group in proposals:
        if any(counts[c['id']] > 1 for _, c in group['pairs']):
            diagnostics.append(dict(type='shared_chip_pin_group_rejected', reason='overlapping_groups',
                                    pin_ids=[p['id'] for p, _ in group['pairs']],
                                    source_ids=group['source_ids']))
        else:
            accepted.append(group)
    return accepted, diagnostics


def upstream_pin_ports(relations, chip_bbox, observed_pads=None):
    """输入已确认关系和芯片框，输出侧别、切向行位置及原关系索引。

    框仅提供端口归属的空间先验，不产生物理接触坐标。内部独立名称框
    优先用于行定位；同框多名称不能拆造坐标，退回独立编号框。无明确
    侧别或无可用框时不建立硬端口，仍保留原关系供后续保守关联。
    """
    names = Counter(tuple(p.get('pin_name_bbox') or []) for p in relations)
    ports = []
    measured = {}
    for pad in observed_pads or []:
        index = pad.get('upstream_relation_index')
        if index is not None and tuple(pad.get('component_bbox', [])) == tuple(chip_bbox):
            measured.setdefault(index, []).append(pad)
    for index, pair in enumerate(relations):
        side = {'top': 'up', 'bottom': 'down'}.get(pair.get('side'), pair.get('side'))
        pad = measured.get(index, [])
        pad = pad[0] if len(pad) == 1 else None
        if not side and pad:
            side = pad['side']
        if side not in ('left', 'right', 'up', 'down'):
            continue
        name_box, number_box = pair.get('pin_name_bbox'), pair.get('pin_no_bbox')
        inside = bool(name_box and len(name_box) == 4
                      and chip_bbox[0] <= (name_box[0]+name_box[2])/2 <= chip_bbox[2]
                      and chip_bbox[1] <= (name_box[1]+name_box[3])/2 <= chip_bbox[3])
        box = name_box if ((inside and names[tuple(name_box)] == 1)
                           or pair.get('method') == 'auto') else number_box
        box = box or name_box or number_box
        if not box or len(box) != 4:
            continue
        axis = 1 if side in ('left', 'right') else 0
        ports.append(dict(relation_index=index, side=side, axis=axis,
                          center=float(pad['entry_point'][axis]) if pad else (float(box[axis])+float(box[axis+2]))/2,
                          extent=abs(float(box[axis+2])-float(box[axis]))))
    # 沿用接触—语义关联的容差：至少 8px、文字尺寸的 1.25 倍；
    # 相邻端口间距的 45% 为上限，防止密集引脚跨行归属。
    for port in ports:
        gaps = [abs(port['center']-other['center']) for other in ports
                if other['side'] == port['side'] and other is not port
                and abs(port['center']-other['center']) > 1e-6]
        tolerance = max(8.0, port['extent']*1.25)
        if gaps:
            tolerance = min(tolerance, max(2.0, min(gaps)*0.45))
        port['tolerance_px'] = tolerance
    return ports


def locate_upstream_port(ports, side, anchor):
    """返回唯一可辨识的端口；共享行或代价差小于 0.15 时保持歧义。

    不以距离合并两个已知引脚。返回的索引只指向前置关系，不能作为
    新脚号。None 表示缺少足够空间证据，不表示该导线一定不存在。
    """
    choices = []
    for port in ports:
        if port['side'] != side:
            continue
        distance = abs(float(anchor[port['axis']])-port['center'])
        if distance <= port['tolerance_px']:
            choices.append((distance/port['tolerance_px'], port['relation_index'], port))
    choices.sort(key=lambda item: (item[0], item[1]))
    if not choices or (len(choices)>1 and choices[1][0]-choices[0][0]<0.15):
        return None
    return choices[0][2]
