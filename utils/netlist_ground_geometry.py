"""Ground reference semantics and source-coordinate wire geometry.

Electrical nets may contain several separately drawn wire islands. Keep the
islands explicit so the renderer never adds wires between ground symbols.
"""
from copy import deepcopy
import math
import re


def _point(value):
    return (isinstance(value, (list, tuple)) and len(value) == 2
            and all(isinstance(v, (int, float)) and math.isfinite(v) for v in value))


def _reference_name(value):
    name = re.sub(r'\s+', '', str(value or '')).upper()
    if name in {'GROUND', '地'}:
        return 'GND'
    # Bound OCR can contain a pin number before a ground name.
    match = re.fullmatch(r'\d*((?:[A-Z][_A-Z0-9]*?)?GND[_A-Z0-9]*)', name)
    return match.group(1) if match else name


def _simplify(points, tolerance=0.6):
    """RDP with fixed source-pixel tolerance; keep corners and crossing arcs."""
    clean = []
    for p in points:
        if not _point(p):
            return []
        if not clean or p != clean[-1]:
            clean.append(list(p))
    if len(clean) < 3:
        return clean
    keep = {0, len(clean)-1}
    stack = [(0, len(clean)-1)]
    while stack:
        start, end = stack.pop()
        a, b = clean[start], clean[end]
        dx, dy = b[0]-a[0], b[1]-a[1]
        length = dx*dx+dy*dy
        best, index = tolerance*tolerance, None
        for i in range(start+1, end):
            p = clean[i]
            t = max(0., min(1., ((p[0]-a[0])*dx+(p[1]-a[1])*dy)/length)) if length else 0.
            distance = (p[0]-a[0]-t*dx)**2+(p[1]-a[1]-t*dy)**2
            if distance > best:
                best, index = distance, i
        if index is not None:
            keep.add(index)
            stack.extend(((start, index), (index, end)))
    return [clean[i] for i in sorted(keep)]


def prepare_ground_and_geometry(result):
    """Normalize an assembled v1 in place, before electrical graph export."""
    if result.get('ground_reference_policy') == 'explicit_ground_references.v1':
        return result
    physical_nets = deepcopy(result.get('nets', []))
    terminals = {t['id']: t for t in result.get('terminals', [])}
    components = {c['id']: c for c in result.get('components', [])}
    refs = []
    for t in terminals.values():
        c = components.get(t.get('component_id'), {})
        if c.get('category') != 'ground' or not t.get('net_id'):
            continue
        names = set()
        for a in c.get('text_attributes', []):
            content = a.get('content', '')
            name = _reference_name(content)
            if name and (a.get('role') == 'terminal_name' or 'GND' in name or name == 'GROUND'):
                names.add(name)
        if len(names) > 1:
            result.setdefault('issues', []).append({'type': 'ambiguous_ground_reference',
                'component_id': c['id'], 'names': sorted(names)})
            continue
        refs.append({'terminal_id': t['id'], 'component_id': c['id'],
                     'physical_net_id': t['net_id'], 'name': next(iter(names), None),
                     'source': 'ground_component'})
    for port in result.get('external_ports', []):
        if port.get('kind') == 'ground_reference':
            refs.append({'terminal_id': port['terminal_id'],
                         'physical_net_id': port['net_id'],
                         'name': _reference_name(port.get('name')) or None,
                         'source': 'ground_reference_port'})
    # An unnamed symbol on a named wire island inherits that island's name.
    # AGND and DGND only join if the original wires already connect them.
    named = {}
    for r in refs:
        if r['name']:
            named.setdefault(r['physical_net_id'], set()).add(r['name'])
    for r in refs:
        if r['name'] is None:
            names = named.get(r['physical_net_id'], set())
            r['name'] = next(iter(names)) if len(names) == 1 else ('GND' if not names else None)
    parent = {n['id']: n['id'] for n in physical_nets}
    def root(n):
        while parent[n] != n:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n
    by_name = {}
    for r in refs:
        nid, name = r['physical_net_id'], r['name']
        if nid not in parent or not name:
            continue
        if name in by_name:
            a, b = root(nid), root(by_name[name])
            parent[max(a, b)] = min(a, b)
        else:
            by_name[name] = nid
    aliases = {nid: root(nid) for nid in parent}
    groups = {}
    for net in physical_nets:
        groups.setdefault(aliases[net['id']], []).append(net)
    merged = []
    for nid, group in groups.items():
        net = deepcopy(group[0])
        net['id'] = nid
        net['physical_net_ids'] = [n['id'] for n in group]
        net['members'] = sorted([m for n in group for m in n['members']], key=lambda m: m['terminal_id'])
        net['resolved_pin_ids'] = sorted({m['pin_id'] for m in net['members'] if m.get('pin_id')})
        net['unassigned_terminal_ids'] = [m['terminal_id'] for m in net['members'] if not m.get('pin_id')]
        net['source_branch_ids'] = sorted({b for n in group for b in n.get('source_branch_ids', [])})
        net['upstream_review_issues'] = [i for n in group for i in n.get('upstream_review_issues', [])]
        if any(n.get('status') == 'requires_review' for n in group):
            net['status'] = 'requires_review'
        names = sorted({r['name'] for r in refs if r['name'] and aliases.get(r['physical_net_id']) == nid})
        if names:
            net['reference_names'] = names
            net['name'] = '/'.join(names)
        merged.append(net)
    for t in terminals.values():
        t['physical_net_id'] = t.get('net_id')
        t['net_id'] = aliases.get(t.get('net_id'), t.get('net_id'))
    for key in ('routes', 'external_ports', 'terminal_annotations'):
        for row in result.get(key, []):
            row['physical_net_id'] = row.get('net_id')
            row['net_id'] = aliases.get(row.get('net_id'), row.get('net_id'))
    result['nets'] = merged
    result['physical_nets'] = physical_nets
    result['ground_references'] = [{**r, 'net_id': aliases.get(r['physical_net_id'])} for r in refs]
    result['ground_reference_policy'] = 'explicit_ground_references.v1'
    branches = {b['id']: b for b in result.get('wire_branches', [])}
    geometry = []
    for net in physical_nets:
        bid_set = set(net.get('source_branch_ids', []))
        paths = []
        for bid in sorted(bid_set):
            path = _simplify(branches.get(bid, {}).get('path', []))
            if len(path) >= 2:
                paths.append({'branch_id': bid, 'points': path})
        if not paths:
            for route in result.get('routes', []):
                if route.get('physical_net_id') != net['id']:
                    continue
                segment = route.get('source_connection', {}).get('segment', [])
                path = _simplify(segment[2]) if len(segment) == 3 else []
                if len(path) >= 2:
                    paths.append({'points': path})
        junctions = []
        for node in result.get('junction_nodes', []):
            if not _point(node.get('center')):
                continue
            for partition in node.get('partition', []):
                degree = len(bid_set.intersection(partition))
                if degree >= 3:
                    junctions.append({'point': node['center'], 'degree': degree, 'source_node_id': node['id']})
        geometry.append({'id': net['id'], 'net_id': aliases[net['id']],
                         'status': net.get('status'),
                         'terminal_ids': [m['terminal_id'] for m in net['members']],
                         'paths': paths, 'junctions': junctions})
    branch_owners = {b: n['id'] for n in physical_nets for b in n.get('source_branch_ids', [])}
    crossings = []
    for node in result.get('junction_nodes', []):
        if node.get('state') != 'crossover' or not _point(node.get('center')):
            continue
        partitions = []
        for partition in node.get('partition', []):
            present = [b for b in partition if b in branch_owners]
            if len(present) < 2:
                continue
            owners = {branch_owners[b] for b in present}
            if len(owners) != 1:
                continue
            physical_id = next(iter(owners))
            directions = []
            for bid in present:
                path = branches[bid].get('path', [])
                if not path:
                    continue
                if math.dist(path[-1], node['center']) < math.dist(path[0], node['center']):
                    path = list(reversed(path))
                target = next((p for p in path if math.dist(p, node['center']) >= 4), path[-1])
                directions.append(target)
            if len(directions) >= 2:
                partitions.append({'physical_net_id': physical_id, 'net_id': aliases[physical_id],
                                   'directions': directions[:2]})
        if len(partitions) >= 2:
            crossings.append({'point': node['center'], 'partitions': partitions,
                              'source_node_id': node['id'], 'electrically_connected_at_crossing': False})
    result['wire_geometry'] = {'coordinate_system': 'source_image_pixels',
                               'simplification_tolerance_px': 0.6, 'physical_nets': geometry,
                               'crossings': crossings}
    if 'summary' in result:
        result['summary'].update(nets=len(merged), physical_wire_nets=len(physical_nets),
                                 ground_references=len(refs))
    result['electrical_graph'] = {
        'vertices': [{'id': p['id'], 'kind': 'pin', 'component_id': c['id']}
                     for c in result.get('components', []) for p in c.get('pins', [])]
                    + [{'id': n['id'], 'kind': 'net'} for n in merged],
        'edges': [{'pin_id': pid, 'net_id': n['id'], 'relation': 'belongs_to_net', 'status': n['status']}
                  for n in merged for pid in n['resolved_pin_ids']]}
    return result
