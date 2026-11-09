"""Keep observed no-connect marks separate from electrical network membership."""
import cv2
import numpy as np
from .segment_tracer import SegmentTracer


def terminal_cross(signal, point, side=None, axis_coordinate=None, allow_tiny=False):
    height,width=signal.shape;px,py=map(lambda q:int(round(q)),point)
    x1,y1=max(0,px-16),max(0,py-16);x2,y2=min(width,px+17),min(height,py+17)
    if x2<=x1 or y2<=y1:return None
    patch=(signal[y1:y2,x1:x2]<205).astype(np.uint8)*255
    skeleton=SegmentTracer().zhang_suen_skeletonize(patch)>0
    near=cv2.dilate(skeleton.astype(np.uint8),np.ones((3,3),np.uint8))>0
    axis=1 if side in {'left','right'} else 0
    choices=[]
    for y,x in np.argwhere(skeleton):
        center=np.array([x+x1,y+y1],float)
        if np.linalg.norm(center-[px,py])>11:continue
        if side and axis_coordinate is not None and abs(center[axis]-axis_coordinate)>2:continue
        for dx,dy in ((1,1),(1,2),(2,1),(1,3),(3,1)):
            unit=np.array([dx,dy],float)/np.hypot(dx,dy)
            for length in (4.,5.,6.,8.):
                if np.any(np.abs(np.rint(unit*length))<2):continue
                # Four distinct diagonal arms must survive thinning. A filled
                # dot or square line cap collapses to one wire, never four arms.
                directions=[]
                for sx,sy in ((1,1),(1,-1),(-1,1),(-1,-1)):
                    offsets=np.rint(np.linspace(2.,length,5)[:,None]*unit*[sx,sy]).astype(int)
                    points=offsets+[x,y]
                    if (points[:,0].min()<0 or points[:,1].min()<0 or points[:,0].max()>=near.shape[1] or points[:,1].max()>=near.shape[0]):
                        directions.append(False);continue
                    hits=near[points[:,1],points[:,0]]
                    directions.append(bool(hits[-1] and np.mean(hits)>=.8))
                if all(directions):
                    choices.append((float(np.linalg.norm(center-[px,py])),dict(center=center.tolist(),
                        source='original_four_diagonal_skeleton_arms',arm_extent_px=length)))
    return min(choices,key=lambda q:q[0])[1] if choices else None


def terminal_fork(signal, point, contact, side):
    """Recognize an open V at the end of a straight existing chip lead."""
    if side not in {'left', 'right', 'up', 'down'}:
        return None
    horizontal = side in {'left', 'right'}
    axis = 0 if horizontal else 1
    outward = 1 if point[axis] > contact[axis] else -1
    px, py = map(lambda v: int(round(v)), point)
    x1, y1 = max(0, px-17), max(0, py-17)
    x2, y2 = min(signal.shape[1], px+18), min(signal.shape[0], py+18)
    if x2 <= x1 or y2 <= y1:
        return None
    skeleton = SegmentTracer().zhang_suen_skeletonize(
        (signal[y1:y2, x1:x2] < 205).astype(np.uint8)*255) > 0
    near = cv2.dilate(skeleton.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    def hit(center, normal, tangent):
        x = int(round(center[0] + (outward*normal if horizontal else tangent)))-x1
        y = int(round(center[1] + (tangent if horizontal else outward*normal)))-y1
        return bool(0 <= y < near.shape[0] and 0 <= x < near.shape[1] and near[y, x])
    choices = []
    for y, x in np.argwhere(skeleton):
        center = np.array([x+x1, y+y1], float)
        distance = np.linalg.norm(center-point)
        if distance > 11 or abs(center[1-axis]-contact[1-axis]) > 2:
            continue
        # A sustained axial stem, two outward arms and a white interior distinguish
        # the open fork from filled arrowheads, dots and ordinary bends.
        if not all(hit(center, -d, 0) for d in (3, 5, 7, 9)):
            continue
        if any(hit(center, d, 0) for d in (5, 7, 9)):
            continue
        for length in (5, 6, 8):
            for slope in (.4, .6, .8):
                if all(hit(center, d, sign*max(2, d*slope))
                       for sign in (-1, 1) for d in (3, length-1, length)):
                    choices.append((distance, dict(center=center.tolist(),
                        source='original_open_fork_and_axial_stem', arm_extent_px=length)))
                    break
    return min(choices, key=lambda item:item[0])[1] if choices else None


def _marker_overlaps_text(marker, texts, relation=None, side=None):
    x, y = marker['center']
    overlaps = [t for t in texts or [] if (b:=t.get('coord',t.get('bbox')))
                and b[0]-1 <= x <= b[2]+1 and b[1]-1 <= y <= b[3]+1]
    if any(str(t.get('text','')).strip().upper() in {'X', '×', '*'} for t in overlaps):
        return False
    label = (relation or {}).get('pin_name_bbox')
    axis = 1 if side in {'left','right'} else 0
    for t in overlaps:
        b = t.get('coord', t.get('bbox'))
        name = str(t.get('text','')).strip().upper()
        if name in {'X','×','*'}:
            continue
        parallel_label = (marker.get('source') == 'original_open_fork_and_axial_stem'
            and label and list(b) == list(label)
            and (b[3-axis]-b[1-axis]) >= 2*(b[axis+2]-b[axis])
            and abs((b[axis]+b[axis+2])/2 - marker['center'][axis]) >= 4)
        if not parallel_label:
            return True
    return False


def _source_stops_at_marker(signal,center,contact,side):
    horizontal=side in {'left','right'}
    axis=0 if horizontal else 1
    direction=1 if center[axis]>contact[axis] else -1
    patch=np.zeros((21,20),np.uint8)
    for tangent in range(-10,11):
        for normal in range(20):
            x=int(round(center[0]+(direction*normal if horizontal else tangent)))
            y=int(round(center[1]+(tangent if horizontal else direction*normal)))
            if 0<=x<signal.shape[1] and 0<=y<signal.shape[0] and signal[y,x]<205:patch[tangent+10,normal]=1
    _,labels=cv2.connectedComponents(patch,8)
    seeds=set(labels[9:12,:3].ravel())-{0}
    return not any(np.any(labels[:,12:]==label) for label in seeds)


def _tip_bulge(signal, tip, contact, side):
    horizontal=side in {'left','right'};axis=1 if horizontal else 0
    coordinate=int(round(contact[axis]));direction=1 if contact[1-axis]>tip[1-axis] else -1
    edge=int(round(tip[1-axis]));widths=[]
    for d in range(-3,11):
        normal=edge+direction*d
        values=[]
        for tangent in range(coordinate-8,coordinate+9):
            x,y=(normal,tangent) if horizontal else (tangent,normal)
            values.append(bool(0<=x<signal.shape[1] and 0<=y<signal.shape[0] and signal[y,x]<180))
        middle=8
        if not values[middle]:widths.append(0);continue
        lo=hi=middle
        while lo>0 and values[lo-1]:lo-=1
        while hi+1<len(values) and values[hi+1]:hi+=1
        widths.append(hi-lo+1)
    stem=float(np.median([w for w in widths[8:] if w])) if any(widths[8:]) else 99.
    bulge=max(widths[:8],default=0)
    return dict(supported=4<=bulge<=9 and bulge>=1.7*stem,tip_width=bulge,stem_width=stem)


def observe_no_connects(topology, source, texts=None, components=None):
    if source is None:return []
    signal=np.min(source,axis=2) if source.ndim==3 else source
    terminals={t['id']:t for t in topology.get('terminals',[])}
    assignments={int(k):v for k,v in topology.get('terminal_assignments',{}).items()}
    ports={p['terminal_id'] for p in topology.get('drawing_ports',[])}
    relations=topology.get('pin_relations',[]);candidates=[];prototypes={}
    for net in topology.get('nets',[]):
        owned=[tid for tid in net['terminal_ids'] if assignments.get(tid)]
        if len(owned)!=1:continue
        tid=owned[0];a=assignments[tid]
        if a['data'].get('category')!='chip':continue
        tips=[terminals[q] for q in net['terminal_ids'] if q!=tid]
        if not tips or any(q['id'] in ports for q in tips):continue
        side=a.get('boundary_side');axis=1 if side in {'left','right'} else 0
        point=terminals[tid]['point'];box=a['data']['bbox'];semantic=[];index=a.get('upstream_relation_index')
        if index is not None and 0<=index<len(relations):
            name=str(relations[index].get('pin_name','')).strip().upper()
            if name in {'NC','N.C.','NIC','DNC'} or '/DNC' in name:semantic.append(name)
        if not semantic:
            for text in texts or []:
                name=str(text.get('text','')).strip().upper();b=text.get('coord',text.get('bbox'))
                if name not in {'NC','N.C.','NIC','DNC'} or not b:continue
                if (box[0]<=(b[0]+b[2])/2<=box[2] and box[1]<=(b[1]+b[3])/2<=box[3]
                        and abs((b[axis]+b[axis+2])/2-point[axis])<=max(4,(b[axis+2]-b[axis])*.55)):
                    semantic.append(name)
        bulges=[_tip_bulge(signal,t['point'],point,side) for t in tips]
        span=max(np.linalg.norm(np.array(t['point'])-point) for t in tips)
        key=tuple(box)
        if semantic and 12<=span<=60 and any(b['supported'] for b in bulges):
            prototypes.setdefault(key,[]).extend([b for b in bulges if b['supported']])
        candidates.append((tid,net,tips,a,semantic,bulges,span))
    confirmed_cross_chips=set()
    for tid,net,tips,a,semantic,bulges,span in candidates:
        point=terminals[tid]['point'];side=a.get('boundary_side');axis=1 if side in {'left','right'} else 0
        for tip in tips:
            marker=terminal_cross(signal,tip['point'],side,point[axis])
            if not marker or not _source_stops_at_marker(signal,marker['center'],point,side):continue
            index=a.get('upstream_relation_index')
            relation=relations[index] if index is not None and 0<=index<len(relations) else None
            if _marker_overlaps_text(marker,texts,relation,side):continue
            x,y=marker['center']
            if any(c.get('category') not in {'chip','line','line_connector','line_connection'} and (b:=c.get('bbox'))
                   and b[0]-1<=x<=b[2]+1 and b[1]-1<=y<=b[3]+1 for c in components or []):continue
            confirmed_cross_chips.add(tuple(a['data']['bbox']))
    records=[]
    for tid,net,tips,a,semantic,bulges,span in candidates:
        point=terminals[tid]['point'];side=a.get('boundary_side');axis=1 if side in {'left','right'} else 0
        crosses=[]
        for tip in tips:
            r=(terminal_fork(signal,tip['point'],point,side) if tuple(a['data']['bbox']) in confirmed_cross_chips or semantic else None) or terminal_cross(signal,tip['point'],side,point[axis])
            if not r or not _source_stops_at_marker(signal,r['center'],point,side):continue
            x,y=r['center']
            index=a.get('upstream_relation_index')
            relation=relations[index] if index is not None and 0<=index<len(relations) else None
            if _marker_overlaps_text(r,texts,relation,side):continue
            if any(c.get('category') not in {'chip','line','line_connector','line_connection'} and (b:=c.get('bbox'))
                   and b[0]-1<=x<=b[2]+1 and b[1]-1<=y<=b[3]+1 for c in components or []):continue
            crosses.append(r)
        repeated=prototypes.get(tuple(a['data']['bbox']),[])
        matched=(len(repeated)>=2 and any(b['supported'] and any(abs(b['tip_width']-q['tip_width'])<=2
                    and abs(b['stem_width']-q['stem_width'])<=1 for q in repeated) for b in bulges))
        tiny_nc=semantic and any(n in {'NC','N.C.'} for n in semantic) and span<5
        if not (crosses or matched or tiny_nc):continue
        if crosses and not (matched or tiny_nc):
            if any(min(np.linalg.norm(np.array(t['point'])-c['center']) for c in crosses)>11 for t in tips):continue
        record=dict(terminal_id=tid,source_net_id=net['id'],kind='explicit_no_connect',
            markers=crosses,semantic_evidence=semantic,repeated_marker_evidence=bulges if matched else [])
        terminals[tid]['no_connect_evidence']=record;records.append(record)
    topology['no_connect_evidence']=records
    return records


def observe_unlocated_open_ports(topology, source, components, texts=None):
    """Locate an existing semantic pin only when its original lead ends in X."""
    if source is None:
        return []
    from .chip_contact_evidence import original_corridor
    signal = np.min(source, axis=2) if source.ndim == 3 else source
    authority = topology.get('input_diagnostics', {}).get('pin_relation_chip_bbox')
    chips = [c for c in components or [] if c.get('category') == 'chip'
             and (not authority or tuple(c['bbox']) == tuple(authority))]
    if len(chips) != 1:
        return []
    chip = chips[0]
    box = chip['bbox']
    assignments = topology.setdefault('terminal_assignments', {})
    occupied = {a.get('upstream_relation_index') for a in assignments.values()
                if a and tuple(a['data'].get('bbox', [])) == tuple(box)}
    records = []
    for index, relation in enumerate(topology.get('pin_relations', [])):
        label = relation.get('pin_name_bbox')
        if index in occupied or not label:
            continue
        cx, cy = (label[0]+label[2])/2, (label[1]+label[3])/2
        if not (box[0] <= cx <= box[2] and box[1] <= cy <= box[3]):
            continue
        side = relation.get('side') or min(
            dict(left=abs(cx-box[0]), right=abs(cx-box[2]),
                 up=abs(cy-box[1]), down=abs(cy-box[3])),
            key=lambda s: dict(left=abs(cx-box[0]), right=abs(cx-box[2]),
                               up=abs(cy-box[1]), down=abs(cy-box[3]))[s])
        side = {'top': 'up', 'bottom': 'down'}.get(side, side)
        if side not in {'left', 'right', 'up', 'down'}:
            continue
        horizontal = side in {'left', 'right'}
        direction = -1 if side in {'left', 'up'} else 1
        edge = dict(left=box[0], right=box[2], up=box[1], down=box[3])[side]
        row = cy if horizontal else cx
        for distance in (8, 20, 32):
            probe = [edge+direction*distance, row] if horizontal else [row, edge+direction*distance]
            cross = terminal_cross(signal, probe, side, row)
            if not cross:
                continue
            center = cross['center']
            x,y=center
            if any((b:=text.get('coord',text.get('bbox'))) and b[0]-1<=x<=b[2]+1 and b[1]-1<=y<=b[3]+1
                   and str(text.get('text','')).strip().upper() not in {'X','×','*'} for text in texts or []):continue
            if any(c.get('category') not in {'chip','line','line_connector','line_connection'} and (b:=c.get('bbox'))
                   and b[0]-1<=x<=b[2]+1 and b[1]-1<=y<=b[3]+1 for c in components or []):continue
            normal = (center[0 if horizontal else 1]-edge)*direction
            if not 3 <= normal <= 40:
                continue
            point = [edge, center[1]] if horizontal else [center[0], edge]
            if not _source_stops_at_marker(signal, center, point, side):
                continue
            witness = original_corridor(signal, center, point, measured_boundary=True)
            if not witness['supported']:
                continue
            tid = max((t['id'] for t in topology['terminals']), default=-1)+1
            record = dict(terminal_id=tid, source_net_id=None,
                          kind='original_unlocated_open_pin', markers=[cross],
                          upstream_relation_index=index,
                          original_stub_path=[point, center], wire_evidence=witness)
            topology['terminals'].append(dict(id=tid, point=point,
                tangent=[direction, 0] if horizontal else [0, direction],
                no_connect_evidence=record))
            assignments[tid] = dict(type='component', data=chip, anchor_point=point,
                boundary_side=side, boundary_source='original_no_connect_lead',
                upstream_relation_index=index, distance=0, assignment_cost=0,
                wire_witness=dict(verified=True, ink_support=witness['support'], outside_samples=normal))
            occupied.add(index)
            records.append(record)
            break
    topology.setdefault('no_connect_evidence', []).extend(records)
    records.extend(_observe_named_nc_stubs(topology,source,components))
    return records

def _observe_named_nc_stubs(topology,source,components):
    """Retain an observed straight NC lead, including its measured open end."""
    from .chip_contact_evidence import original_corridor
    signal=np.min(source,axis=2) if source.ndim==3 else source
    authority=topology.get('input_diagnostics',{}).get('pin_relation_chip_bbox')
    chips=[c for c in components or [] if c.get('category')=='chip'
           and (not authority or tuple(c['bbox'])==tuple(authority))]
    if len(chips)!=1:return []
    chip=chips[0];box=chip['bbox'];relations=topology.get('pin_relations',[])
    assignments=topology.setdefault('terminal_assignments',{})
    owners=[a for a in assignments.values() if a and tuple(a.get('data',{}).get('bbox',[]))==tuple(box)]
    occupied={a.get('upstream_relation_index') for a in owners}
    records=[]
    for index,rel in enumerate(relations):
        if index in occupied or str(rel.get('pin_name','')).strip().upper() not in {'NC','N.C.','DNC','NIC'}:continue
        side={'top':'up','bottom':'down'}.get(rel.get('side'),rel.get('side'))
        label=rel.get('pin_name_bbox');number=rel.get('pin_no_bbox')
        if not label or side not in {'left','right','up','down'}:continue
        axis=1 if side in {'left','right'} else 0;normal=1-axis
        edge=int(round(dict(left=box[0],right=box[2],up=box[1],down=box[3])[side]))
        direction=-1 if side in {'left','up'} else 1
        offsets=[]
        if number:
            for a in owners:
                j=a.get('upstream_relation_index');anchor=a.get('anchor_point')
                if j is None or not 0<=j<len(relations) or a.get('boundary_side')!=side or not anchor:continue
                other=relations[j].get('pin_no_bbox')
                if other:offsets.append(anchor[axis]-(other[axis]+other[axis+2])/2)
        row=(number[axis]+number[axis+2])/2+float(np.median(offsets)) if number and len(offsets)>=2 else (label[axis]+label[axis+2])/2
        choices=[]
        for tangent in range(int(round(row))-3,int(round(row))+4):
            def xy(distance):return [edge+direction*distance,tangent] if axis==1 else [tangent,edge+direction*distance]
            def ink(distance):
                x,y=xy(distance)
                return 1<=x<signal.shape[1]-1 and 1<=y<signal.shape[0]-1 and signal[y,x]<205
            if not all(ink(d) for d in range(1,5)):continue
            length=4
            while length<41 and ink(length+1):length+=1
            if length>40:continue
            # An open tip must end in white space; a tee or crossing is rejected.
            valid=True
            for d in range(2,length+4):
                x,y=xy(d)
                if not 2<=x<signal.shape[1]-2 or not 2<=y<signal.shape[0]-2:valid=False;break
                cross=signal[y-2:y+3,x] if axis==1 else signal[y,x-2:x+3]
                if (d<=length and (cross[0]<205 or cross[-1]<205)) or (d>length and np.any(cross<205)):valid=False;break
            if not valid:continue
            start=xy(0);end=xy(length)
            if any(c.get('category') not in {'chip','line','line_connector','line_connection'} and (b:=c.get('bbox'))
                   and max(min(start[0],end[0]),b[0])<=min(max(start[0],end[0]),b[2])
                   and max(min(start[1],end[1]),b[1])<=min(max(start[1],end[1]),b[3]) for c in components or []):continue
            witness=original_corridor(signal,end,start,measured_boundary=True)
            if witness.get('supported'):choices.append((abs(tangent-row),start,end,witness))
        if not choices:continue
        _,point,end,witness=min(choices,key=lambda q:q[0])
        tid=max((t['id'] for t in topology.get('terminals',[])),default=-1)+1
        record=dict(terminal_id=tid,source_net_id=None,kind='observed_named_nc_stub',
            upstream_relation_index=index,original_stub_path=[point,end],wire_evidence=witness)
        topology.setdefault('terminals',[]).append(dict(id=tid,point=point,
            tangent=[direction,0] if axis==1 else [0,direction],no_connect_evidence=record))
        assignments[tid]=dict(type='component',data=chip,anchor_point=point,boundary_side=side,
            boundary_source='observed_named_nc_stub',upstream_relation_index=index,distance=0,assignment_cost=0,
            wire_witness=dict(verified=True,ink_support=witness['support'],outside_samples=abs(end[normal]-edge)))
        records.append(record);occupied.add(index)
    topology.setdefault('no_connect_evidence',[]).extend(records)
    return records


def apply_no_connects(result):
    """Retain the pin, contact and drawn stub, without an electrical net edge."""
    records = []
    removed = set()
    for terminal in result.get('terminals', []):
        evidence = terminal.get('source_terminal', {}).get('no_connect_evidence')
        if not evidence or not terminal.get('component_id') or not terminal.get('pin_id'):
            continue
        net = next((n for n in result['nets'] if n['id'] == terminal.get('net_id')), None)
        if net is None:
            if evidence.get('kind') in {'original_unlocated_open_pin','observed_named_nc_stub'}:
                records.append(dict(terminal_id=terminal['id'], pin_id=terminal['pin_id'],
                    component_id=terminal['component_id'], point=terminal['point'],
                    wire_stub_net_id=None, evidence=evidence))
                removed.add(terminal['id'])
                terminal['status'] = 'explicit_no_connect'
            continue
        contacts = [m for m in net['members'] if m.get('component_id')]
        if len(contacts) != 1 or contacts[0]['terminal_id'] != terminal['id']:
            continue
        net['members'] = [m for m in net['members'] if m['terminal_id'] != terminal['id']]
        net['resolved_pin_ids'] = []
        net['unassigned_terminal_ids'] = [m['terminal_id'] for m in net['members']]
        net['status'] = 'no_connect_wire_stub'
        records.append(dict(terminal_id=terminal['id'], pin_id=terminal['pin_id'],
                            component_id=terminal['component_id'],
                            point=terminal['point'], wire_stub_net_id=net['id'],
                            evidence=evidence))
        removed.add(terminal['id'])
        terminal['net_id'] = None
        terminal['status'] = 'explicit_no_connect'
    if removed:
        result['no_connect_ports'] = records
        result['no_connect_wire_routes'] = [r for r in result.get('routes', [])
            if r.get('start_terminal_id') in removed or r.get('end_terminal_id') in removed]
        result['routes'] = [r for r in result.get('routes', [])
            if r.get('start_terminal_id') not in removed and r.get('end_terminal_id') not in removed]
        result['terminal_annotations'] = [r for r in result.get('terminal_annotations', [])
            if not removed.intersection(r.get('terminal_ids', [r.get('terminal_id')]))]
