"""Physical drawing ports: through markers, compact loop entries and pad wires.

Each decision needs original geometry. Labels never join separate wire nets,
and unnumbered pads never receive a guessed package pin number.
"""
from math import dist, hypot
import re
import cv2
import numpy as np


def inline_marker(source, component, components=None):
    """An arrow is transparent only with aligned thin stems on both sides."""
    if source is None or component.get('category', component.get('class_name')) != 'arrow':
        return None
    box=component.get('bbox', component.get('bbox_coords'))
    if not box:
        return None
    x1,y1,x2,y2=map(int,box)
    ink=(np.min(source,axis=2) if source.ndim==3 else source)<180
    h,w=ink.shape
    candidates=[]
    for horizontal in (True,False):
        lo,hi=(x1,x2) if horizontal else (y1,y2)
        low,high=(y1,y2) if horizontal else (x1,x2)
        if hi-lo>40 or high-low>35:
            continue
        for row in range(low+1,high):
            def narrow(pos):
                x,y=(pos,row) if horizontal else (row,pos)
                if not 1<=x<w-1 or not 1<=y<h-1 or not ink[y,x]: return False
                a=b=row;limit=h if horizontal else w
                def dark(v): return ink[v,pos] if horizontal else ink[pos,v]
                while a>0 and row-a<6 and dark(a-1): a-=1
                while b<limit-1 and b-row<6 and dark(b+1): b+=1
                return b-a+1<=4
            # Independent stems outside the glyph, not just its arrow wings.
            left=[narrow(v) for v in range(lo-8,lo-1)]
            right=[narrow(v) for v in range(hi+2,hi+9)]
            if not all(left) or not all(right): continue
            line=[(v,row) if horizontal else (row,v) for v in range(lo-8,hi+9)]
            if not all(0<=x<w and 0<=y<h and ink[y,x] for x,y in line): continue
            candidates.append((horizontal,row,line))
    if not candidates:
        return _chip_boundary_marker(source, component, components)
    if len({c[0] for c in candidates})!=1:
        return None
    rows=sorted(c[1] for c in candidates)
    if max(rows)-min(rows)>3: return None
    horizontal,row,line=candidates[len(candidates)//2]
    lo,hi=(x1,x2) if horizontal else (y1,y2)
    def stem_extent(edge, direction):
        length=0
        for delta in range(2,66):
            normal=edge+direction*delta
            x,y=(normal,row) if horizontal else (row,normal)
            if not 0<=x<w or not 0<=y<h or not ink[y,x]:break
            low=high=row;limit=h if horizontal else w
            def dark(q):return ink[q,normal] if horizontal else ink[normal,q]
            while low>0 and row-low<5 and dark(low-1):low-=1
            while high<limit-1 and high-row<5 and dark(high+1):high+=1
            if high-low+1>4:break
            length+=1
        return length
    negative,positive=stem_extent(lo,-1),stem_extent(hi,1)
    contact_side=None
    if max(negative,positive)>=1.5*max(1,min(negative,positive)) and abs(negative-positive)>=4:
        contact_side=('right' if positive>negative else 'left') if horizontal else ('down' if positive>negative else 'up')
    return dict(kind='inline_marker',contact_side=contact_side,stem_extents=[negative,positive],bbox=list(box),point=[(x1+x2)/2,row] if horizontal else [row,(y1+y2)/2],
                horizontal=horizontal,path=[list(p) for p in line],
                evidence='opposed_narrow_stems_and_continuous_original_ink')


def _chip_boundary_marker(source, component, components):
    """A detected arrow touching a chip still has one outward wire contact."""
    box=component.get('bbox',component.get('bbox_coords'))
    if not box or not components:
        return None
    ink=(np.min(source,axis=2) if source.ndim==3 else source)<180
    height,width=ink.shape
    choices=[]
    for chip in components:
        if chip.get('category')!='chip':continue
        b=chip.get('bbox')
        if not b:continue
        for side in ('left','right','up','down'):
            horizontal=side in ('left','right')
            direction=-1 if side in ('left','up') else 1
            edge={'left':b[0],'right':b[2],'up':b[1],'down':b[3]}[side]
            low,high=(box[1],box[3]) if horizontal else (box[0],box[2])
            near=(box[0] if side=='right' else box[2]) if horizontal else (box[1] if side=='down' else box[3])
            far=(box[2] if side=='right' else box[0]) if horizontal else (box[3] if side=='down' else box[1])
            if not -2 <= (near-edge)*direction <= 7 or not 3 <= (far-edge)*direction <= 30:continue
            inside_low,inside_high=(b[1],b[3]) if horizontal else (b[0],b[2])
            if not inside_low+5 < (low+high)/2 < inside_high-5:continue
            for row in range(int(low)+1,int(high)):
                path=[(int(edge)+direction*d,row) if horizontal else (row,int(edge)+direction*d)
                      for d in range(1,int((far-edge)*direction)+10)]
                if not all(0<=x<width and 0<=y<height and ink[y,x] for x,y in path):continue
                narrow=True
                for delta in range(2,10):
                    normal=int(far)+direction*delta
                    x,y=(normal,row) if horizontal else (row,normal)
                    tangent=row;lo=hi=row;limit=height if horizontal else width
                    def dark(q):return ink[q,normal] if horizontal else ink[normal,q]
                    while lo>0 and tangent-lo<5 and dark(lo-1):lo-=1
                    while hi<limit-1 and hi-tangent<5 and dark(hi+1):hi+=1
                    if hi-lo+1>4:narrow=False;break
                if not narrow:continue
                choices.append(dict(kind='inline_marker',bbox=list(box),horizontal=horizontal,
                    point=[float(far),row] if horizontal else [row,float(far)],
                    path=[list(p) for p in path],contact_side=side,component_bbox=list(b),
                    evidence='continuous_original_arrow_wire_at_existing_chip_boundary'))
    if not choices:return None
    if len({(p['contact_side'],tuple(p['component_bbox'])) for p in choices})!=1:return None
    axis=1 if choices[0]['horizontal'] else 0
    if max(p['point'][axis] for p in choices)-min(p['point'][axis] for p in choices)>3:return None
    return choices[len(choices)//2]


def _new_terminal(topology, point, tangent, origin, assignment=None, evidence=None):
    tid=max((t['id'] for t in topology['terminals']),default=-1)+1
    topology['terminals'].append(dict(id=tid,point=list(point),tangent=list(tangent),
        contact_origin=origin,contact_evidence=evidence or {}))
    topology.setdefault('terminal_assignments',{})[tid]=assignment
    return tid


def _record_port(ports, port):
    if not any(p['kind']==port['kind'] and p['terminal_id']==port['terminal_id'] for p in ports):
        ports.append(port)


def _pad_label(chip, texts):
    x1,y1,x2,y2=chip['bbox'];inside=[]
    for t in texts or []:
        b=t.get('coord',t.get('bbox'));s=str(t.get('text','')).strip()
        if b and x1<(b[0]+b[2])/2<x2 and y1<(b[1]+b[3])/2<y2:
            inside.append((s,b))
    pads=[(s,b) for s,b in inside if re.fullmatch(r'(?:die\s+pad|thermal\s+pad|exposed\s+pad|pad)',s,re.I)]
    for s,b in pads:
        if s.lower()!='pad': return dict(name=s,bbox=b,source_texts=[s],kind='explicit_pad_label')
        prefixes=[(a,c) for a,c in inside if a.lower() in {'die','thermal','exposed'}
                  and abs((c[0]+c[2]-b[0]-b[2])/2)<=max(b[2]-b[0],c[2]-c[0])
                  and -5<=b[1]-c[3]<=max(10,b[3]-b[1])]
        if len(prefixes)==1:
            a,c=prefixes[0]
            return dict(name=a+' '+s,bbox=[min(b[0],c[0]),min(b[1],c[1]),max(b[2],c[2]),max(b[3],c[3])],
                        source_texts=[a,s],kind='explicit_pad_label')
    return None


def _internal_ground_wire(source, chip, label):
    """Locate a narrow pad stem ending in three centered shrinking ground bars."""
    ink=(np.min(source,axis=2) if source.ndim==3 else source)<180
    x1,y1,x2,y2=map(int,chip['bbox']);b=label['bbox']
    center=(b[0]+b[2])/2;half=max(12,(b[2]-b[0])*.65)
    choices=[]
    for x in range(max(x1+8,int(center-half)),min(x2-8,int(center+half))+1):
        run=[]
        for y in range(int(b[3])+3,y2-10):
            a=c=x
            if ink[y,x]:
                while a>x1 and x-a<5 and ink[y,a-1]: a-=1
                while c<x2 and c-x<5 and ink[y,c+1]: c+=1
            narrow=bool(ink[y,x] and c-a+1<=4)
            if narrow: run.append(y);continue
            if len(run)>=8 and ink[y,x]:
                bars=[]
                for yy in range(y,min(y+18,y2-8)):
                    if not ink[yy,x]: continue
                    a=c=x
                    while a>x1+2 and ink[yy,a-1]: a-=1
                    while c<x2-2 and ink[yy,c+1]: c+=1
                    width=c-a+1
                    if width<4 or abs((a+c)/2-x)>2: continue
                    if bars and yy-bars[-1]['end_y']<=1:
                        bars[-1]['end_y']=yy;bars[-1]['width']=max(width,bars[-1]['width']);continue
                    bars.append(dict(y=yy,end_y=yy,width=width,left=a,right=c))
                if (len(bars)==3 and bars[0]['width']>=12 and bars[0]['width']>bars[1]['width']>bars[2]['width']
                        and max(q['width'] for q in bars)<(x2-x1)*.25):
                    choices.append(dict(start=[x,run[0]],end=[x,y],bars=bars,length=len(run)))
            run=[]
    if not choices: return None
    longest=max(q['length'] for q in choices)
    choices=[q for q in choices if q['length']==longest]
    if max(q['start'][0] for q in choices)-min(q['start'][0] for q in choices)>4: return None
    return choices[len(choices)//2]


def attach_drawing_ports(topology, components, source, texts):
    """Add physical contacts missing from a free-end-only representation."""
    if source is None: return
    ports=topology.setdefault('drawing_ports',[])
    assignments=topology['terminal_assignments']
    _attach_terminal_bus_contacts(topology,components,source,ports,assignments)
    _attach_measured_chip_contacts(topology,components,source,ports,assignments)
    for c in components:
        witness=inline_marker(source,c,components)
        if not witness: continue
        # A transparent glyph must be supported by exactly one resulting net.
        supported=[]
        for n in topology['nets']:
            paths=[b['path'] for b in topology['branches'] if b['id'] in n['branch_ids']]
            if any(any(dist(p,witness['point'])<=2 for p in path) for path in paths): supported.append(n)
        if len(supported)!=1: continue
        n=supported[0];p=witness['point']
        existing=[tid for tid,a in assignments.items() if a and a['data'].get('category')==c['category']
                  and tuple(a['data']['bbox'])==tuple(c['bbox'])]
        if len(existing)==1 and existing[0] in n['terminal_ids']:
            # A physical glyph has one contact even when it is also represented
            # by an existing wire endpoint. Keep that endpoint and its evidence.
            tid=existing[0]
            if witness.get('contact_side'):
                assignments[tid].update(boundary_side=witness['contact_side'],
                    boundary_source='inline_original_wire',anchor_point=p)
                next(t for t in topology['terminals'] if t['id']==tid)['point']=list(p)
            _record_port(ports,dict(kind='inline_marker',terminal_id=tid,net_id=n['id'],point=p,evidence=witness))
            continue
        if existing:
            topology.setdefault('drawing_port_rejections',[]).append(dict(
                kind='inline_marker',bbox=c['bbox'],reason='conflicting_existing_glyph_contact',terminal_ids=existing))
            continue
        assignment=dict(type='component',data=c,anchor_point=p,boundary_source='inline_original_wire',
                        boundary_side=witness.get('contact_side') or 'interior',distance=0,assignment_cost=0)
        tid=_new_terminal(topology,p,[1,0] if witness['horizontal'] else [0,1],'inline_marker',assignment,witness)
        n['terminal_ids'].append(tid)
        _record_port(ports,dict(kind='inline_marker',terminal_id=tid,net_id=n['id'],point=p,evidence=witness))
    branch_map={b['id']:b for b in topology['branches']}
    for node in topology['nodes']:
        loops={bid for bid in node.get('half_edges',[]) if branch_map[bid]['start_node']==branch_map[bid]['end_node']}
        stems=set(node.get('half_edges',[]))-loops
        if len(loops)!=1 or len(stems)!=1: continue
        if any(p['kind']=='closed_external_port' and p['evidence'].get('loop_branch_id') in loops for p in ports): continue
        loop=branch_map[next(iter(loops))];path=loop['path'];xs,ys=zip(*path)
        width,height=max(xs)-min(xs),max(ys)-min(ys)
        if min(width,height)<3 or max(width,height)>24 or max(width,height)>2*min(width,height): continue
        ink=(np.min(source,axis=2) if source.ndim==3 else source)<180
        support=cv2.dilate(ink.astype(np.uint8),np.ones((3,3),np.uint8))
        if np.mean([bool(support[int(y),int(x)]) for x,y in path])<.85: continue
        if any(c['bbox'][0]-2<=node['center'][0]<=c['bbox'][2]+2 and c['bbox'][1]-2<=node['center'][1]<=c['bbox'][3]+2
               for c in components if c.get('category') not in {'line','line_connector'}): continue
        stem=branch_map[next(iter(stems))]
        sp=stem['path'] if stem['start_node']==node['id'] else stem['path'][::-1]
        if len(sp)<10: continue
        delta=np.asarray(sp[min(8,len(sp)-1)],float)-np.asarray(sp[0],float)
        if np.linalg.norm(delta)<6: continue
        tangent=(delta/np.linalg.norm(delta)).tolist()
        n=next((n for n in topology['nets'] if loop['id'] in n['branch_ids']),None)
        if n is None or not any(assignments.get(t) for t in n['terminal_ids']): continue
        evidence=dict(loop_branch_id=loop['id'],stem_branch_id=stem['id'],bbox=[min(xs),min(ys),max(xs),max(ys)],
                      source='compact_closed_loop_with_single_external_stem')
        tid=_new_terminal(topology,node['center'],tangent,'closed_external_port',evidence=evidence)
        n['terminal_ids'].append(tid)
        _record_port(ports,dict(kind='closed_external_port',terminal_id=tid,net_id=n['id'],point=node['center'],evidence=evidence))
    # Existing boundary contacts can carry pad roles without modifying their net.
    for chip in [c for c in components if c.get('category')=='chip']:
        label=_pad_label(chip,texts)
        for tid,a in list(assignments.items()):
            if not a or a['data'].get('category')!='chip' or tuple(a['data']['bbox'])!=tuple(chip['bbox']): continue
            if a.get('upstream_relation_index') is not None or a.get('boundary_side')!='down': continue
            n=next((n for n in topology['nets'] if tid in n['terminal_ids']),None)
            grounded=bool(n and any(assignments.get(t) and assignments[t]['data'].get('category')=='ground' for t in n['terminal_ids']))
            if not grounded: continue
            px=a['anchor_point'][0];x1,y1,x2,y2=chip['bbox']
            identity=label if label and label['bbox'][0]-10<=px<=label['bbox'][2]+10 else None
            if identity is None and .35<=(px-x1)/(x2-x1)<=.65:
                # A central elongated annotation region supports an unnumbered
                # grounded pad role. Its unread OCR is not renamed to Thermal Pad.
                regions=[t.get('coord',t.get('bbox')) for t in texts or []]
                regions=[b for b in regions if b and x1<b[0]<b[2]<x2 and y1<b[1]<b[3]<y2
                         and b[3]-b[1]>2.5*(b[2]-b[0]) and b[0]-4<=px<=b[2]+4 and b[3]>y1+.75*(y2-y1)]
                if len(regions)==1: identity=dict(name=None,bbox=regions[0],kind='central_vertical_annotation',source_texts=[])
            if identity:
                a['auxiliary_pad']=dict(role='thermal_pad' if identity.get('name','') and 'thermal' in identity['name'].lower()
                    else 'die_pad' if identity.get('name','') and 'die' in identity['name'].lower() else 'unnumbered_ground_pad',
                    name=identity['name'],evidence=identity)
        # Chip masking intentionally suppresses internal drawing. Recover only
        # an explicit pad label followed by a measured stem and ground symbol.
        if not label: continue
        local=_internal_ground_wire(source,chip,label)
        if not local: continue
        if any(a and a.get('auxiliary_pad') and tuple(a['data']['bbox'])==tuple(chip['bbox']) for a in assignments.values()): continue
        role='thermal_pad' if 'thermal' in label['name'].lower() else 'die_pad'
        evidence=dict(source='original_internal_pad_wire',label=label,wire=local)
        aid=dict(type='component',data=chip,anchor_point=local['start'],boundary_source='internal_pad_wire',
                 boundary_side='interior',distance=0,assignment_cost=0,auxiliary_pad=dict(role=role,name=label['name'],evidence=evidence))
        start=_new_terminal(topology,local['start'],[0,1],'internal_pad_wire',aid,evidence)
        ground=next((c for c in components if c.get('category')=='ground' and c['bbox'][0]<=local['end'][0]<=c['bbox'][2]
                     and abs(c['bbox'][1]-local['end'][1])<=3),None)
        ga=None if ground is None else dict(type='component',data=ground,anchor_point=local['end'],
                   boundary_source='internal_pad_wire',boundary_side='up',distance=0,assignment_cost=0)
        end=_new_terminal(topology,local['end'],[0,-1],'internal_ground_reference',ga,evidence)
        bid=max((b['id'] for b in topology['branches']),default=-1)+1
        path=[[local['start'][0],y] for y in range(local['start'][1],local['end'][1]+1)]
        node_id=max((n['id'] for n in topology['nodes']),default=-1)+1
        for offset,(tid,p) in enumerate([(start,local['start']),(end,local['end'])]):
            topology['nodes'].append(dict(id=node_id+offset,center=p,state='terminal',half_edges=[bid],
                partition=[[bid]],confidence=1.0,evidence=evidence))
            next(t for t in topology['terminals'] if t['id']==tid).update(
                node_id=node_id+offset,vertex=(node_id+offset,0),branch_id=bid)
            topology.setdefault('feature_points',[]).append(('endpoint',p))
        topology['branches'].append(dict(id=bid,start_node=node_id,end_node=node_id+1,path=path,
              corners=[],contact_origin='internal_pad_wire',evidence=evidence))
        topology.setdefault('segments',[]).append((local['start'],local['end'],path))
        graph=topology.get('logical_graph')
        if graph is not None:
            a,b=(node_id,0),(node_id+1,0)
            graph.add_node(a,node_id=node_id,state='terminal');graph.add_node(b,node_id=node_id+1,state='terminal')
            graph.add_edge(a,b,key=bid,branch_id=bid,path=path,weight=len(path),start_vertex=a,end_vertex=b)
        nid=max((n['id'] for n in topology['nets']),default=-1)+1
        topology['nets'].append(dict(id=nid,terminal_ids=[start,end],branch_ids=[bid],source='original_internal_pad_wire'))
        _record_port(ports,dict(kind='ground_reference',terminal_id=end,net_id=nid,point=local['end'],name='GND',evidence=evidence))


def _attach_measured_chip_contacts(topology,components,source,ports,assignments):
    """A measured chip entry can touch a bus without a free skeleton end.

    Reuse a unique existing net evidenced in the first six original lead
    pixels. Never join nets or create a contact for an unknown semantic pin.
    """
    pads=topology.get('input_diagnostics',{}).get('removed_pin_pad_rectangles',[])
    relations=topology.get('pin_relations',[])
    ink=(np.min(source,axis=2) if source.ndim==3 else source)<180
    branch_map={b['id']:b for b in topology['branches']}
    normals=dict(left=(-1,0),right=(1,0),up=(0,-1),down=(0,1))
    for pad in pads:
        index=pad.get('upstream_relation_index')
        if (pad.get('origin')!='original_empty_chip_pin_pad' or not pad.get('lead_end')
                or index is None or not 0<=index<len(relations)):
            continue
        chip=next((c for c in components if c.get('category')=='chip'
                   and tuple(c['bbox'])==tuple(pad['component_bbox'])),None)
        if chip is None:continue
        if any(a and a['data'].get('category')=='chip'
               and tuple(a['data']['bbox'])==tuple(chip['bbox'])
               and a.get('upstream_relation_index')==index for a in assignments.values()):continue
        side=pad['side'];nx,ny=normals[side];point=pad['entry_point']
        end=pad['lead_end'];band=pad['arm_center_band'];supported=[]
        for net in topology['nets']:
            hits=[]
            for bid in net['branch_ids']:
                for q in branch_map[bid]['path']:
                    normal=(q[0]-point[0])*nx+(q[1]-point[1])*ny
                    tangent=q[1] if nx else q[0]
                    if not 0<=normal<=6 or not band[0]-1<=tangent<=band[1]+1:continue
                    if (q[0]-end[0])*nx+(q[1]-end[1])*ny>0:continue
                    steps=max(1,int(np.ceil(dist(point,q))))
                    path=np.rint(np.linspace(point,q,steps+1)).astype(int)
                    if all(0<=x<ink.shape[1] and 0<=y<ink.shape[0]
                           and np.any(ink[max(0,y-1):y+2,max(0,x-1):x+2]) for x,y in path):hits.append(q)
            if hits:supported.append((net,hits))
        if len(supported)!=1:
            continue
        net,hits=supported[0]
        anchored=any(assignments.get(tid) for tid in net['terminal_ids'])
        branching=any(len(node.get('half_edges',[]))>=3
                      and any(bid in net['branch_ids'] for bid in node.get('half_edges',[]))
                      for node in topology.get('nodes',[]))
        if not anchored and not branching:
            continue
        evidence=dict(source='original_measured_chip_lead_on_existing_net',
                      pad_bbox=pad['bbox'],matched_path_points=hits,
                      upstream_relation_index=index,joins_separate_nets=False)
        assignment=dict(type='component',data=chip,anchor_point=point,boundary_side=side,
            boundary_source='original_measured_chip_lead',distance=0,assignment_cost=0,
            upstream_relation_index=index,pin_pad_bbox=pad['bbox'],
            wire_witness=dict(verified=True,normal_alignment=1.,ink_support=1.,
                              outside_samples=pad['external_wire_samples']))
        tid=_new_terminal(topology,point,[nx,ny],'measured_chip_port',assignment,evidence)
        net['terminal_ids'].append(tid)
        _record_port(ports,dict(kind='measured_chip_port',terminal_id=tid,net_id=net['id'],
                               point=point,evidence=evidence))


def _attach_terminal_bus_contacts(topology,components,source,ports,assignments):
    """A measured device terminal at a bus junction is still a device contact.

    It need not be a free skeleton end. Admit only mask-preservation evidence
    for an original terminal bus, exactly one supporting physical net and no
    occupied device side. This never joins two nets or guesses a chip pin.
    """
    ink=(np.min(source,axis=2) if source.ndim==3 else source)<180
    entries=topology.get('input_diagnostics',{}).get('terminal_mask_preservation',{}).get('component_leads',[])
    branches={b['id']:b for b in topology['branches']}
    from .wire_preserving_masks import TWO_PIN
    for entry in entries:
        if entry['category'] not in TWO_PIN:continue
        comp=next((c for c in components if c.get('category')==entry['category'] and tuple(c['bbox'])==tuple(entry['bbox'])),None)
        if comp is None:continue
        for lead in entry['leads']:
            evidence=lead.get('terminal_bus_witness')
            if not evidence:continue
            side=lead['side'];point=lead['start']
            if any(a and a['data'].get('category')==comp['category']
                   and tuple(a['data']['bbox'])==tuple(comp['bbox'])
                   and a.get('boundary_side')==side for a in assignments.values()):continue
            supported=[]
            for net in topology['nets']:
                near=[q for bid in net['branch_ids'] for q in branches[bid]['path'] if dist(q,point)<=2]
                # Pixel adjacency is insufficient if the original has a gap.
                safe=[]
                for q in near:
                    steps=max(1,int(np.ceil(dist(q,point))))
                    line=np.rint(np.linspace(point,q,steps+1)).astype(int)
                    if all(0<=x<ink.shape[1] and 0<=y<ink.shape[0] and ink[y,x] for x,y in line):safe.append(q)
                if safe:supported.append(net)
            if len(supported)!=1:continue
            normal={'left':[-1,0],'right':[1,0],'up':[0,-1],'down':[0,1]}[side]
            assignment=dict(type='component',data=comp,anchor_point=list(point),boundary_side=side,
                            boundary_source='original_terminal_bus',distance=0,assignment_cost=0,
                            wire_witness=dict(verified=True,normal_alignment=1.0,ink_support=1.0,
                                              outside_samples=evidence['outside_ink_pixels']))
            tid=_new_terminal(topology,point,normal,'measured_terminal_bus',assignment,evidence)
            net=supported[0];net['terminal_ids'].append(tid)
            _record_port(ports,dict(kind='measured_terminal_bus',terminal_id=tid,net_id=net['id'],point=list(point),evidence=evidence))


def closed_port_texts(document, records):
    """Group stacked text at one port; voltage qualifiers also apply to open ends."""
    from .terminal_text_matcher import TerminalTextMatcher, _box, _text
    matcher=TerminalTextMatcher();records=list(records or []);used=set();combined=[]
    components={c['id']:c for c in document.get('components',[])}
    for t in document.get('terminals',[]):
        closed=t.get('source_terminal',{}).get('contact_origin')=='closed_external_port'
        candidates=[(i,r) for i,r in enumerate(records) if i not in used and not matcher._exclusion(r)
                    and _box(r) and matcher._candidate(r,t,{} if closed else components)]
        candidates.sort(key=lambda q:(_box(q[1])[1],_box(q[1])[0]))
        if len(candidates)!=2: continue
        (i,a),(j,b)=candidates;aa,bb=_box(a),_box(b)
        # Only a name with a voltage qualifier can share a regular free end.
        # Independent signal names retain the one-label capacity constraint.
        if not closed and not (re.search(r'\d\s*V(?:DC)?\b',_text(b),re.I)
                               and not re.search(r'\d\s*V(?:DC)?\b',_text(a),re.I)):
            continue
        if max(aa[0],bb[0])>=min(aa[2],bb[2]) or not -8<=bb[1]-aa[3]<=max(aa[3]-aa[1],bb[3]-bb[1]): continue
        content=_text(a)+' '+_text(b)
        # Reject ordinary component values/notes by the same matching contract.
        merged=dict(a,text=content,coord=[min(aa[0],bb[0]),min(aa[1],bb[1]),max(aa[2],bb[2]),max(aa[3],bb[3])],
                    source_text_members=[dict(index=i,original_text_index=a.get('original_text_index'),text=_text(a),bbox=aa),
                                         dict(index=j,original_text_index=b.get('original_text_index'),text=_text(b),bbox=bb)])
        if matcher._exclusion(merged): continue
        combined.append(merged);used.update([i,j])
    return [r for i,r in enumerate(records) if i not in used]+combined
