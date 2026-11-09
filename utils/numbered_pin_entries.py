"""Measure a real lead entering an observed numbered frame from an adjacent face."""
import cv2
import numpy as np
from .chip_pin_pad_geometry import _lead


def restore_numbered_frame_entries(output, source, components, resolution, frames, bridges, blocked, texts):
    if source is None:
        return []
    chip_box = (resolution or {}).get('debug', {}).get('chip_bbox')
    if not chip_box:
        return []
    pairs = (resolution or {}).get('pairs', [])
    ink = (np.min(source, axis=2) if source.ndim == 3 else source) < 180
    height, width = ink.shape
    existing = {(r.get('pin_no'), r.get('side')) for r in bridges}
    source_frames = [r for r in frames if r.get('origin') == 'chip_boundary_annotation_frame'
                     and tuple(r.get('component_bbox', [])) == tuple(chip_box)]
    opposite = dict(left='right', right='left', up='down', down='up')
    normal = dict(left=(-1, 0), right=(1, 0), up=(0, -1), down=(0, 1))
    result = []
    for index, pair in enumerate(pairs):
        side = {'top': 'up', 'bottom': 'down'}.get(pair.get('side'), pair.get('side'))
        number_box = pair.get('pin_no_bbox')
        if (pair.get('method') != 'spatial' or side not in opposite or not number_box
                or (pair.get('pin_no'), side) in existing):
            continue
        candidates = []
        for frame in source_frames:
            b = frame['bbox']
            overlap = max(0, min(b[2], number_box[2])-max(b[0], number_box[0]))*max(0, min(b[3], number_box[3])-max(b[1], number_box[1]))
            area = max(1, (number_box[2]-number_box[0])*(number_box[3]-number_box[1]))
            if frame['side'] != side or overlap/area < .85:
                continue
            # A body enclosing two printed numbers is not one physical port.
            if any(j != index and (q := other.get('pin_no_bbox'))
                   and b[0] <= (q[0]+q[2])/2 <= b[2] and b[1] <= (q[1]+q[3])/2 <= b[3]
                   for j, other in enumerate(pairs)):
                continue
            candidates.append(frame)
        if not candidates:
            continue
        frame = min(candidates, key=lambda r: (r['bbox'][2]-r['bbox'][0])*(r['bbox'][3]-r['bbox'][1]))
        b = frame['bbox']
        options = []
        for lead_side in normal:
            if lead_side in (side, opposite[side]):
                continue  # ordinary face is handled by existing transparency
            lead = _lead(ink, b, lead_side)
            if lead is None:
                continue
            x, y = lead['point']
            nx, ny = normal[lead_side]
            path = [(x+nx*d, y+ny*d) for d in range(6)]
            if any(not (0 <= px < width and 0 <= py < height) or blocked[py, px] for px, py in path):
                continue
            # A letter next to the frame is not an external wire. Ignore only
            # this pin's own number box, never a neighbouring name/OCR region.
            risks = [t.get('coord', t.get('bbox')) for t in texts or []]
            risks = [q for q in risks if q and tuple(q) != tuple(number_box)
                     and not (b[0] <= (q[0]+q[2])/2 <= b[2] and b[1] <= (q[1]+q[3])/2 <= b[3])]
            if any(any(q[0] <= px <= q[2] and q[1] <= py <= q[3] for q in risks) for px, py in path):
                continue
            options.append((lead_side, lead))
        if len(options) != 1:
            continue
        lead_side, lead = options[0]
        nx, ny = normal[lead_side]
        x, y = lead['point']
        band = lead['band']
        restored = 0
        for d in range(64):
            px, py = x+nx*d, y+ny*d
            if not (0 <= px < width and 0 <= py < height) or blocked[py, px]:
                break
            positions = [(px, tangent) for tangent in range(band[0], band[1]+1)] if nx else [(tangent, py) for tangent in range(band[0], band[1]+1)]
            if not any(ink[qy, qx] for qx, qy in positions):
                break
            for qx, qy in positions:
                if ink[qy, qx] and not blocked[qy, qx]:
                    output[qy, qx] = 0
                    restored += 1
        result.append(dict(bbox=b, component_bbox=list(chip_box), side=side, lead_side=lead_side,
            entry_point=lead['point'], arm_center_band=band, external_wire_samples=6,
            restored_lead_pixels=restored, upstream_relation_index=index,
            origin='original_numbered_pin_frame_entry'))
    return result
