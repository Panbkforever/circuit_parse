"""Previous 153-image physical alignment, independent of prediction ID order.

The reviewed reference contains image-space boxes and observed pin relations,
never predicted nets. GT and predictions are copied/read, not edited.
"""
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
import hashlib
import json
import math
import numpy as np
from scipy.optimize import linear_sum_assignment
import evaluate_pegt_connectivity_v4 as connectivity

VERSION = 'pegt_previous153_alignment.v2'
COMPONENT_DISTANCE = 30.0
ENDPOINT_DISTANCE = 28.0
BOUNDARY_PROJECTION = 45.0


def point(value):
    return isinstance(value,(list,tuple)) and len(value)==2 and all(isinstance(x,(int,float)) and math.isfinite(x) for x in value)


def box(value):
    return isinstance(value,(list,tuple)) and len(value)==4 and all(isinstance(x,(int,float)) and math.isfinite(x) for x in value) and value[2]>value[0] and value[3]>value[1]


def identity_signature(gt):
    fields=('id','category','bbox','label','label_kind')
    epfields=('id','object_id','point','side','name','number','number_kind','name_kind','role','status','state')
    data=dict(image={k:gt.get('image',{}).get(k) for k in ('sha256','width','height','coordinate_system')},
              objects=[{k:o.get(k) for k in fields} for o in sorted(gt['objects'],key=lambda o:o['id'])],
              endpoints=[{k:e.get(k) for k in epfields} for e in sorted(gt['endpoints'],key=lambda e:e['id'])])
    return hashlib.sha256(json.dumps(data,sort_keys=True,ensure_ascii=False).encode()).hexdigest()


@lru_cache(maxsize=1)
def reference_document():
    path=Path(__file__).with_name('pegt_alignment_reference.json')
    if not path.is_file():
        raise ValueError('reviewed geometry reference missing; deploy pegt_alignment_reference.json with the evaluator')
    data=json.loads(path.read_text(encoding='utf-8'))
    if data.get('schema')!='pegt_reviewed_geometry_reference.v1':raise ValueError('unsupported reviewed geometry reference')
    return data.get('samples',{})


def assignment(cost,limit):
    """The previous global one-to-one assignment, including unmatched dummies."""
    if not cost.size:return []
    augmented=np.full((len(cost),cost.shape[1]+len(cost)),1e6)
    augmented[:,:cost.shape[1]]=cost
    for i in range(len(cost)):augmented[i,cost.shape[1]+i]=limit+1
    rows,cols=linear_sum_assignment(augmented)
    return [(int(i),int(j),float(cost[i,j])) for i,j in zip(rows,cols) if j<cost.shape[1] and cost[i,j]<=limit]


def prepare_gt(gt,sample_id):
    gt=deepcopy(gt);corrections=[]
    single_bar={'BMP384 V1':{'O011','O012'},'BMP390 V1':{'O004','O005'},
                'BMX160 V3':{'O004','O005','O006','O007'},'LSM6DSOTR V3':{'O015','O016'},'VEML6040A3OG V1':{'O005','O006'}}
    for obj in gt['objects']:
        if obj['id'] in single_bar.get(sample_id,set()) and obj['category']=='ground':
            obj['category']='T-shape';obj['upstream_category_mismatch']=False
            corrections.append(dict(object_id=obj['id'],policy='reviewed_single_bar_is_T_shape'))
    members={eid for net in gt['nets'] for eid in net['members']}
    for ep in list(gt['endpoints']):
        if ep.get('status')=='not_shown' and ep.get('point') is None and ep['id'] not in members:
            gt['endpoints'].remove(ep);corrections.append(dict(endpoint_id=ep['id'],policy='not_drawn_no_physical_contact'))
        if sample_id=='DS3231M+ V1':
            if ep['id'] in {'E006','E007'}:ep['name_kind']='annotation_role'
            if ep['id'] in {'E004','E005'} and str(ep.get('name','')).startswith('/'):ep['name']=ep['name'][1:]
        if ''.join(str(ep.get('name','')).lower().split())=='diepad':ep['role']='die_pad'
    return gt,corrections


def component_key(comp):
    # Geometry/observed identity, never internal IDs or predicted networks.
    pin_data=[dict(name=p.get('name'),number=p.get('number'),relation=p.get('source_relation'),
                   points=sorted([c['point'] for c in p.get('contacts',[]) if point(c.get('point'))]))
              for p in comp.get('pins',[])]
    return (tuple(comp.get('bbox') or []),str(comp.get('category','')),
            json.dumps(sorted(pin_data,key=lambda p:json.dumps(p,sort_keys=True)),sort_keys=True,ensure_ascii=False))


def geometry_cost(b,q):
    b=np.asarray(b,dtype=float);q=np.asarray(q,dtype=float)
    center=float(np.linalg.norm((b[:2]+b[2:]-q[:2]-q[2:])/2))
    size=float(np.linalg.norm((b[2:]-b[:2])-(q[2:]-q[:2])))
    inter=float(np.prod(np.maximum(0,np.minimum(b[2:],q[2:])-np.maximum(b[:2],q[:2]))))
    union=float(np.prod(b[2:]-b[:2])+np.prod(q[2:]-q[:2])-inter)
    return center,center+.05*size,inter/union if union else 0.0


def align(gt,debug):
    gt=deepcopy(gt)
    components=connectivity.unique(debug.get('components',[]),'prediction component')
    terminals=connectivity.unique(debug.get('terminals',[]),'prediction terminal')
    pins=connectivity.unique([p for c in components.values() for p in c.get('pins',[])],'prediction pin')
    objects=connectivity.unique(gt['objects'],'GT object')
    approved=reference_document().get(gt.get('sample_id'))
    reference=approved if approved and approved['identity_signature']==identity_signature(gt) else None
    evidence=dict(version=VERSION,reference_status='validated' if reference else 'not_available_or_GT_identity_changed',
                  component_distance_px=COMPONENT_DISTANCE,endpoint_distance_px=ENDPOINT_DISTANCE,
                  boundary_projection_px=BOUNDARY_PROJECTION,component_matches=[],endpoint_matches=[],
                  unmatched_objects=[],unmatched_endpoints=[],ambiguous_geometry=[])
    for obj in objects.values():obj['source_ref']={}
    for ep in gt['endpoints']:ep['source_ref']={}
    choices=sorted([c for c in components.values() if box(c.get('bbox'))],key=component_key)
    obj_rows=sorted([o for o in objects.values() if box(o.get('bbox'))],key=lambda o:o['id'])
    # Translate reviewed image-space component anchors to this run's objects.
    # These references contain no old C/P/T identifiers.
    ref_owner={}
    if reference:
        ref_rows=[o for o in obj_rows if box(reference['objects'].get(o['id'],{}).get('bbox'))]
        rcost=np.full((len(ref_rows),len(choices)),1e6)
        for i,obj in enumerate(ref_rows):
            for j,c in enumerate(choices):
                center,cost,iou=geometry_cost(reference['objects'][obj['id']]['bbox'],c['bbox'])
                if center<=COMPONENT_DISTANCE or iou>.2:rcost[i,j]=min(cost,40)
        for i,j,cost in assignment(rcost,40):ref_owner[ref_rows[i]['id']]=choices[j]['id']
    costs=np.full((len(obj_rows),len(choices)),1e6)
    for i,obj in enumerate(obj_rows):
        for j,c in enumerate(choices):
            center,cost,iou=geometry_cost(obj['bbox'],c['bbox'])
            overlapping=(iou>.2 and (ref_owner.get(obj['id'])==c['id'] if reference else True))
            if center<=COMPONENT_DISTANCE or overlapping:costs[i,j]=min(cost,40)
        # With no independently reviewed reference, physically indistinguishable
        # duplicate detections cannot be resolved by their arbitrary ID strings.
        if not reference:
            eligible=[j for j in range(len(choices)) if costs[i,j]<=40]
            if len(eligible)>1 and len({tuple(choices[j]['bbox']) for j in eligible})==1:
                costs[i,:]=1e6;evidence['ambiguous_geometry'].append(obj['id'])
    for i,j,cost in assignment(costs,40):
        obj,c=obj_rows[i],choices[j]
        obj['source_ref']=dict(frozen_component_id=c['id'],alignment_method=VERSION)
        evidence['component_matches'].append(dict(object_id=obj['id'],component_id=c['id'],cost=cost,
            gt_category=obj['category'],prediction_category=c['category']))
    groups={}
    for ep in gt['endpoints']:
        cid=objects[ep['object_id']]['source_ref'].get('frozen_component_id')
        groups.setdefault(cid,[]).append(ep)
        obj=objects[ep['object_id']];xy=ep.get('point')
        if cid and obj['category']=='chip' and point(xy):
            b=components[cid]['bbox'];x,y=xy
            if b[0]<=x<=b[2] and b[1]<=y<=b[3]:
                side=ep.get('side')
                for s,axis,edge in [('left',0,b[0]),('right',0,b[2]),('up',1,b[1]),('down',1,b[3])]:
                    if side==s and abs(xy[axis]-edge)<=BOUNDARY_PROJECTION:
                        q=list(xy);q[axis]=edge;ep['point']=q
    for obj in objects.values():
        if not obj['source_ref']:evidence['unmatched_objects'].append(obj['id'])
    used=set()
    for cid,endpoints in groups.items():
        endpoints=sorted(endpoints,key=lambda e:e['id'])
        available=sorted([t for t in terminals.values() if t['id'] not in used and t.get('component_id')==cid],
                         key=lambda t:(tuple(t['point']) if point(t.get('point')) else (math.inf,math.inf)))
        cost=np.full((len(endpoints),len(available)),1e6)
        for i,ep in enumerate(endpoints):
            if not point(ep.get('point')):continue
            for j,t in enumerate(available):
                pin=pins.get(t.get('pin_id'),{})
                contact=next((c for c in pin.get('contacts',[]) if c['terminal_id']==t['id']),{})
                side=contact.get('assignment',{}).get('boundary_side')
                if ep.get('side') and side and ep['side']!=side:continue
                coords=[v for v in [t.get('point'),contact.get('anchor_point')] if point(v)]
                if coords:
                    distance=min(float(np.linalg.norm(np.asarray(ep['point'])-v)) for v in coords)
                    if distance<=ENDPOINT_DISTANCE:cost[i,j]=distance
        matched=set()
        for i,j,distance in assignment(cost,ENDPOINT_DISTANCE):
            ep,t=endpoints[i],available[j];used.add(t['id']);matched.add(ep['id'])
            ep['source_ref']=dict(frozen_terminal_id=t['id'],review_status='geometry_aligned',alignment_method=VERSION)
            if t.get('pin_id'):ep['source_ref']['frozen_pin_id']=t['pin_id']
            evidence['endpoint_matches'].append(dict(endpoint_id=ep['id'],terminal_id=t['id'],pin_id=t.get('pin_id'),
                distance_px=distance,method='same_owner_side_geometry' if cid else 'unowned_wire_tip_geometry'))
        for ep in endpoints:
            if ep['id'] in matched:continue
            # Previous protocol: the known, observed upstream relation may
            # identify a pin even when there is no located wire contact.
            anchor=reference['endpoints'].get(ep['id']) if reference else None
            candidates=[]
            if anchor and cid:
                for pin in components[cid].get('pins',[]):
                    if pin.get('contacts'):continue
                    if pin.get('source_relation')!=anchor.get('source_relation'):continue
                    if anchor.get('source_relation') is None:
                        if (pin.get('number'),pin.get('name'))!=(anchor.get('number'),anchor.get('name')):continue
                    candidates.append(pin)
            elif not reference and cid and objects[ep['object_id']]['category']=='chip' and point(ep.get('point')):
                for pin in components[cid].get('pins',[]):
                    if pin.get('contacts'):continue
                    same=(ep.get('number_kind')=='printed' and pin.get('number_kind') not in ('organization','unknown')
                          and connectivity.norm(ep.get('number'))==connectivity.norm(pin.get('number')))
                    if ep.get('number_kind')!='printed':
                        same=bool(connectivity.norm(ep.get('name'))) and connectivity.norm(ep.get('name'))==connectivity.norm(pin.get('name'))
                    relation=pin.get('source_relation') or {}
                    b=components[cid]['bbox'];coords=[]
                    for q in [relation.get('pin_no_bbox'),relation.get('pin_name_bbox')]:
                        if not box(q):continue
                        x,y=(q[0]+q[2])/2,(q[1]+q[3])/2
                        for side,xy in [('left',[b[0],y]),('right',[b[2],y]),('up',[x,b[1]]),('down',[x,b[3]])]:
                            if not ep.get('side') or ep['side']==side:coords.append(xy)
                    if same and any(np.linalg.norm(np.asarray(ep['point'])-q)<=ENDPOINT_DISTANCE for q in coords):candidates.append(pin)
            if len(candidates)==1:
                pin=candidates[0]
                if not any(e['source_ref'].get('frozen_pin_id')==pin['id'] for e in gt['endpoints']):
                    ep['source_ref']=dict(frozen_pin_id=pin['id'],review_status='geometry_aligned',alignment_method=VERSION)
                    matched.add(ep['id']);evidence['endpoint_matches'].append(dict(endpoint_id=ep['id'],pin_id=pin['id'],terminal_id=None,
                        method='unlocated_identical_reviewed_source_relation' if anchor else 'observed_pin_bbox_identity'))
            if ep['id'] not in matched:evidence['unmatched_endpoints'].append(ep['id'])
    connectivity.validate_gt(gt)
    return gt,evidence
