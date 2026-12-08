"""Refresh ground semantics and drawings from saved full netlists, without inference.

Example: python tools/refresh_netlist_ground_geometry.py --root INPUT --output-root OUTPUT
Always writes to a separate directory; deploying reviewed outputs is a separate step.
"""
import argparse
from copy import deepcopy
import hashlib
import importlib
import json
from pathlib import Path
import sys
import types


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def refresh(root, output_root, project):
    root, output_root, project = Path(root).resolve(), Path(output_root).resolve(), Path(project).resolve()
    if root == output_root or root in output_root.parents or output_root in root.parents:
        raise ValueError('输入和输出目录必须彼此独立')
    output_root.mkdir(parents=True, exist_ok=False)
    package = types.ModuleType('pegt_ground_refresh_utils')
    package.__path__ = [str(project/'utils')]
    sys.modules[package.__name__] = package
    generator = importlib.import_module(package.__name__+'.new_netlist_generator').NewNetlistGenerator()
    normalize = importlib.import_module(package.__name__+'.netlist_ground_geometry').prepare_ground_and_geometry
    rows = []
    for source in sorted(root.glob('*/new_netlist_debug.json')):
        old_hash = sha(source)
        old = json.loads(source.read_text(encoding='utf-8'))
        generator.validate(old)
        value = normalize(deepcopy(old))
        generator.validate(value)
        if old['components'] != value['components'] or old['topology_objects'] != value['topology_objects']:
            raise ValueError(f'器件语义被修改: {source.parent.name}')
        if value['physical_nets'] != old.get('physical_nets', old['nets']):
            raise ValueError(f'原有显式连接被修改: {source.parent.name}')
        def terminals(records):
            return [{k: v for k, v in t.items() if k not in ('net_id', 'physical_net_id')} for t in records]
        if terminals(old['terminals']) != terminals(value['terminals']):
            raise ValueError(f'端点/引脚定位被修改: {source.parent.name}')
        # Every newly joined physical island must have a confirmed ground reference.
        referenced = {r['physical_net_id'] for r in value['ground_references'] if r['name']}
        for net in value['nets']:
            if len(net['physical_net_ids']) > 1 and not set(net['physical_net_ids']) <= referenced:
                raise ValueError(f'合并了无地参考的网络: {source.parent.name}')
        target = output_root/source.parent.name
        generator.write_outputs(value, target)
        audit = json.loads((target/'netlist_visualization/visualization_debug.json').read_text(encoding='utf-8'))
        if not (target/'netlist_visualization/new_netlist_schematic.png').is_file():
            raise ValueError(f'重绘未成功: {source.parent.name}')
        if sha(source) != old_hash:
            raise ValueError(f'冻结输入被修改: {source}')
        rows.append({'sample': source.parent.name, 'source_debug_sha256': old_hash,
                     'electrical_nets_before': len(old['nets']), 'electrical_nets_after': len(value['nets']),
                     'physical_wire_nets': len(value['physical_nets']),
                     'ground_references': len(value['ground_references']),
                     'ground_nets': [{'net_id': n['id'], 'names': n.get('reference_names'),
                                     'physical_net_ids': n['physical_net_ids']} for n in value['nets'] if n.get('name')],
                     'geometry_paths': sum(len(g['paths']) for g in value['wire_geometry']['physical_nets']),
                     'geometry_junctions': len(audit['junctions']),
                     'geometry_crossings': sum(len(r['crossings']) for r in audit['routes']),
                     'render_warnings': audit['warnings'], 'components_unchanged': True,
                     'contacts_unchanged': True, 'explicit_connections_unchanged': True})
    if not rows:
        raise ValueError('没有找到完整调试网表')
    report = {'input_root': str(root), 'output_root': str(output_root), 'samples': rows,
              'count': len(rows), 'samples_with_ground_merges': sum(r['electrical_nets_before'] > r['electrical_nets_after'] for r in rows),
              'physical_nets_merged': sum(r['electrical_nets_before']-r['electrical_nets_after'] for r in rows),
              'ground_reference_count': sum(r['ground_references'] for r in rows)}
    generator._write_json_atomic(output_root/'refresh_report.json', report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True)
    parser.add_argument('--output-root', required=True)
    parser.add_argument('--project', default=str(Path(__file__).resolve().parents[1]))
    args = parser.parse_args()
    report = refresh(args.root, args.output_root, args.project)
    print(json.dumps({k: v for k, v in report.items() if k != 'samples'}, ensure_ascii=False))
