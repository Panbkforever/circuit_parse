"""Normalize redundant chip boundary markers without changing connectivity."""
from copy import deepcopy


def normalize_chip_marker_aliases(document):
    components=document['components']
    aliases=[r['id'] for r in document.get('topology_objects',[]) if r.get('role')=='chip_pin_alias']
    for marker in components:
        if marker.get('category')!='Circle' or marker.get('pins') or marker.get('text_attributes'):
            continue
        box=marker.get('bbox')
        if not box:
            continue
        candidates=[]
        for chip in components:
            if chip.get('category')!='chip' or not chip.get('bbox'):
                continue
            x1,y1,x2,y2=chip['bbox']
            for pin in chip.get('pins',[]):
                for contact in pin.get('contacts',[]):
                    p=contact.get('anchor_point') or contact.get('point')
                    if not p or not (box[0]-2<=p[0]<=box[2]+2 and box[1]-2<=p[1]<=box[3]+2):
                        continue
                    boundary=min(abs(p[0]-x1),abs(p[0]-x2),abs(p[1]-y1),abs(p[1]-y2))
                    if boundary<=2 and x1-2<=p[0]<=x2+2 and y1-2<=p[1]<=y2+2:
                        candidates.append((chip,pin,contact))
        if len(candidates)!=1:
            continue
        chip,pin,contact=candidates[0]
        alias=deepcopy(marker)
        alias.update(role='chip_pin_alias',component_id=chip['id'],pin_id=pin['id'],
                     terminal_ids=[contact['terminal_id']],
                     normalization_evidence='uncontacted_unlabelled_circle_at_unique_chip_contact')
        document.setdefault('topology_objects',[]).append(alias)
        pin.setdefault('marker_aliases',[]).append(dict(id=marker['id'],category='Circle',bbox=deepcopy(box)))
        aliases.append(marker['id'])
    components[:]=[c for c in components if c['id'] not in aliases]
    document['port_alias_normalization']={'chip_marker_aliases':aliases,'network_members_changed':False}
