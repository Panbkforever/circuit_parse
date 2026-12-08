"""Recover missed chips only where a closed colored frame and model agree."""
import cv2
import numpy as np


def box_iou(a, b):
    w = max(0., min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0., min(a[3], b[3]) - max(a[1], b[1]))
    overlap = w * h
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - overlap
    return overlap / union if union > 0 else 0.


def colored_frames(image):
    if image.ndim != 3 or image.shape[2] != 3:
        return []
    signal = image.astype(np.int16)
    mask = ((signal.max(2)-signal.min(2) > 65) & (signal.min(2) < 200)).astype(np.uint8)*255
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    frames = []
    for contour in contours:
        x,y,w,h = cv2.boundingRect(contour)
        if min(w,h) < 45 or not .2 <= w/h <= 5 or cv2.contourArea(contour)/(w*h) < .9:
            continue
        approximation = cv2.approxPolyDP(contour, .02*cv2.arcLength(contour,True), True)
        if len(approximation) != 4 or not cv2.isContourConvex(approximation):
            continue
        fill = np.mean(mask[y+3:y+h-3, x+3:x+w-3] > 0)
        if fill > .15:
            # Filled colored chip bodies need actual contrasting printed glyphs.
            # Reject featureless rectangles and partially colored artwork.
            interior = image[y+3:y+h-3, x+3:x+w-3]
            contrast = ((interior.min(2)>225) | (interior.max(2)<100)).astype(np.uint8)
            _,_,stats,_ = cv2.connectedComponentsWithStats(contrast,8)
            glyphs = sum(4 <= a <= .015*w*h and max(cw,ch) <= .18*min(w,h)
                         for _,_,cw,ch,a in stats[1:])
            if fill < .75 or glyphs < 6:
                continue
        frames.append([x,y,x+w,y+h])
    return frames


def recover_colored_chip(image, components, model, class_names, thresholds):
    frames = colored_frames(image)
    existing = [c['bbox_coords'] for c in components if c.get('class_name') == 'chip']
    frames = [b for b in frames if not any(box_iou(b, c) > .5 for c in existing)]
    # Main pipeline deliberately supports one primary chip; never replace it.
    if not frames or existing:
        return []
    from .component_categories import base_category
    chip_ids = [k for k,v in class_names.items() if base_category(v) == 'chip']
    if not chip_ids:
        return []
    threshold = min(float(thresholds.get(class_id, .44)) for class_id in chip_ids)
    monochrome = np.repeat(image.min(2)[:,:,None],3,axis=2)
    results = model(monochrome, conf=threshold, iou=.45, imgsz=960, classes=chip_ids, verbose=False)
    from .segmentation_fusion import extract_segmentation_results
    candidates = extract_segmentation_results(results, class_names, 'color_normalized_frame', thresholds)
    supported = []
    for candidate in candidates:
        matched = max(frames, key=lambda b:box_iou(b,candidate['bbox_coords']))
        overlap = box_iou(matched,candidate['bbox_coords'])
        if overlap < .8:
            continue
        candidate['color_frame_evidence'] = dict(frame_bbox=matched, model_frame_iou=overlap)
        supported.append(candidate)
    return sorted(supported, key=lambda c: c['confidence'], reverse=True)[:1]
