"""Exclude evidenced drawing annotations before they enter the wire graph."""
import re
import cv2
import numpy as np

ASTERISK_CHARS = '*\u2217\u204e\ufe61\uff0a'


def strip_asterisks(value):
    return str(value or '').translate(str.maketrans('', '', ASTERISK_CHARS)).strip()


def _asterisk(ink):
    """An isolated compact glyph with 5-8 radial arms, not a wire crossing."""
    h, w = ink.shape
    if min(h, w) < 5 or max(h, w) > 32 or max(h, w) > 2 * min(h, w):
        return False
    distance = cv2.distanceTransform(ink.astype(np.uint8), cv2.DIST_L2, 5)
    candidates = np.argwhere(distance >= distance.max() - .01)
    center = np.array([(h - 1) / 2, (w - 1) / 2])
    cy, cx = candidates[np.argmin(np.sum((candidates-center)**2, axis=1))]
    if abs(cx-center[1]) > .25*w or abs(cy-center[0]) > .25*h:
        return False
    yy, xx = np.nonzero(ink)
    radius = np.hypot(xx-cx, yy-cy)
    outside = radius >= .68 * radius.max()
    angles = np.arctan2(yy[outside]-cy, xx[outside]-cx)
    occupied = np.zeros(36, bool)
    occupied[np.floor((angles+np.pi)/(2*np.pi)*36).astype(int) % 36] = True
    # Join angular gaps of one bin introduced by antialiasing at small sizes.
    occupied |= np.roll(occupied, 1) & np.roll(occupied, -1)
    arms = np.count_nonzero(occupied & ~np.roll(occupied, 1))
    return 5 <= arms <= 8 and np.count_nonzero(ink)/(h*w) < .75


def _asterisk_regions(ink, components, texts):
    h, w = ink.shape
    regions = []
    for text in texts or []:
        value = str(text.get('text', '')).strip()
        box = text.get('coord', text.get('bbox'))
        if box and value and not strip_asterisks(value):
            x1, y1, x2, y2 = map(int, box)
            regions.append(dict(kind='asterisk', bbox=[max(0,x1-1),max(0,y1-1),min(w-1,x2+1),min(h-1,y2+1)],
                                evidence='explicit_asterisk_text_discarded'))
    count, _, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), 8)
    for label in range(1, count):
        x, y, ww, hh, area = map(int, stats[label])
        if area < 9 or min(ww,hh) < 5 or max(ww,hh) > 32:
            continue
        box = [x, y, x+ww-1, y+hh-1]
        # A compact star missed by OCR must also disappear. Large symbols stay
        # protected; small mistaken detections of the star itself do not shield it.
        enclosed = False
        for comp in components or []:
            b = comp.get('bbox')
            if b and comp.get('category') not in ('line', 'line_connection', 'line_connector'):
                if b[0] <= x and b[1] <= y and b[2] >= x+ww-1 and b[3] >= y+hh-1 and (b[2]-b[0])*(b[3]-b[1]) > 4*ww*hh:
                    enclosed = True
                    break
        if enclosed or not _asterisk(ink[y:y+hh,x:x+ww]):
            continue
        regions.append(dict(kind='asterisk', bbox=[max(0,x-1),max(0,y-1),min(w-1,x+ww),min(h-1,y+hh)],
                            evidence='isolated_compact_radial_glyph_5_to_8_arms'))
    return regions


def _cross(ink):
    h, w = ink.shape
    if min(h, w) < 4 or max(h, w) > 2 * min(h, w):
        return False
    rows = np.flatnonzero(ink.sum(axis=1) >= .85 * w)
    cols = np.flatnonzero(ink.sum(axis=0) >= .75 * h)
    if not len(rows) or not len(cols) or len(rows) > 3 or len(cols) > 3:
        return False
    if not (0 < rows[0] <= rows[-1] < h-1 and 0 < cols[0] <= cols[-1] < w-1):
        return False
    axes = np.zeros_like(ink)
    axes[rows, :] = True
    axes[:, cols] = True
    return np.count_nonzero(ink & axes) / max(1, np.count_nonzero(ink)) >= .9


def annotation_regions(source, components, texts):
    """Discard stars; recognize capacitor polarity and detached ON/OFF diagrams.

    Polarity needs a compact cross beside a measured capacitor stem, outside
    OCR/detected objects. The stem is excluded from the search and deletion.
    State diagrams need both ON/OFF labels and an independent three-stroke
    step in original ink. A wire connected to a device cannot pass that gate.
    """
    if source is None:
        return []
    ink = (np.min(source, axis=2) if source.ndim == 3 else source) < 180
    h, w = ink.shape
    text_mask = np.zeros((h, w), np.uint8)
    object_mask = np.zeros_like(text_mask)
    for t in texts or []:
        b = t.get('coord', t.get('bbox'))
        if b:
            cv2.rectangle(text_mask, tuple(map(int, b[:2])), tuple(map(int, b[2:])), 1, -1)
    for c in components or []:
        if c.get('category') == 'line':
            continue
        b = c.get('bbox')
        if b:
            cv2.rectangle(object_mask, tuple(map(int, b[:2])), tuple(map(int, b[2:])), 1, -1)
    regions = _asterisk_regions(ink, components, texts)
    for c in components or []:
        if c.get('category') != 'capacitor' or not c.get('bbox'):
            continue
        x1, y1, x2, y2 = map(int, c['bbox'])
        width, height = x2-x1, y2-y1
        # Flat plates imply a vertical stem; rotate the search for vertical plates.
        vertical = width >= height
        extent = width if vertical else height
        axis = (x1+x2)/2 if vertical else (y1+y2)/2
        for side in (-1, 1):
            if vertical:
                lo, hi = sorted((axis+side*3, axis+side*extent))
                b = [int(lo), y1-extent, int(hi), y1-1]
            else:
                lo, hi = sorted((axis+side*3, axis+side*extent))
                b = [x1-extent, int(lo), x1-1, int(hi)]
            a, top, right, bottom = [max(0,b[0]), max(0,b[1]), min(w-1,b[2]), min(h-1,b[3])]
            if right < a or bottom < top:
                continue
            local = ink[top:bottom+1, a:right+1].astype(np.uint8)
            count, labels, stats, _ = cv2.connectedComponentsWithStats(local, 8)
            for label in range(1, count):
                xx, yy, ww, hh, area = map(int, stats[label])
                if area < 7 or max(ww, hh) > min(24, .85*extent):
                    continue
                shape = labels[yy:yy+hh, xx:xx+ww] == label
                if not _cross(shape):
                    continue
                box = [a+xx, top+yy, a+xx+ww-1, top+yy+hh-1]
                # A truncated left arm can touch the true stem through one pixel.
                # Clear its tail up to the stem guard, without clearing the stem.
                if vertical and xx == 0:
                    box[0] = max(0, int(np.floor(axis))+3) if side > 0 else box[0]
                if np.any(text_mask[box[1]:box[3]+1, box[0]:box[2]+1]) or np.any(object_mask[box[1]:box[3]+1, box[0]:box[2]+1]):
                    continue
                regions.append(dict(kind='capacitor_polarity', bbox=box,
                                    capacitor_bbox=c['bbox'], evidence='compact_cross_beside_capacitor_stem'))
    ons = [t for t in texts or [] if re.fullmatch('ON', str(t.get('text','')).strip(), re.I)]
    offs = [t for t in texts or [] if re.fullmatch('OFF', str(t.get('text','')).strip(), re.I)]
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), 8)
    for on in ons:
        ob = on.get('coord', on.get('bbox'))
        if not ob:
            continue
        for off in offs:
            fb = off.get('coord', off.get('bbox'))
            if not fb:
                continue
            scale = max(ob[3]-ob[1], fb[3]-fb[1], 4)
            if not (0 < fb[1]-ob[1] < 4*scale and abs(fb[0]-ob[0]) < 4*scale):
                continue
            for label in range(1, count):
                x,y,ww,hh,area = map(int, stats[label])
                if not (scale <= ww <= 6*scale and .5*scale <= hh <= 4*scale):
                    continue
                box = [x,y,x+ww-1,y+hh-1]
                if (abs(y-ob[3]) > scale or abs(y+hh-1-fb[3]) > scale
                        or x > fb[2] or x+ww-1 < ob[0]):
                    continue
                if np.any(object_mask[y:y+hh,x:x+ww]):
                    continue
                local = labels[y:y+hh,x:x+ww] == label
                rows = np.flatnonzero(local.sum(axis=1) >= .3*ww)
                cols = np.flatnonzero(local.sum(axis=0) >= .85*hh)
                if not len(rows) or not len(cols) or len(cols) > 3:
                    continue
                # Two horizontal levels joined by one vertical transition.
                if not (rows[0] <= 2 and rows[-1] >= hh-3 and np.all((rows<=2)|(rows>=hh-3))):
                    continue
                axes = np.zeros_like(local); axes[rows,:] = True; axes[:,cols] = True
                if np.count_nonzero(local & axes)/area < .9:
                    continue
                regions.append(dict(kind='state_waveform', bbox=box,
                                    label_bboxes=[list(ob),list(fb)], evidence='detached_step_with_on_off_labels'))
    return list({tuple(r['bbox']):r for r in regions}.values())
