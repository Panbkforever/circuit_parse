"""Keep unidentified inline triangle/bar symbols from shorting their leads.

This is a wire-input exclusion, not a component classifier: do not invent a
device, a pin name or an electrical connection. Require the complete original
outline and real narrow leads on both sides, and retain those two lead tips.
"""
import cv2
import numpy as np


def isolate_inline_symbols(output, source, blocked, texts=None):
    if source is None:
        return []
    signal = np.min(source, axis=2) if source.ndim == 3 else source
    ink = signal < 180
    kept = (np.min(output, axis=2) if output.ndim == 3 else output) < 180
    contours, _ = cv2.findContours(ink.astype(np.uint8)*255, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    thick = cv2.morphologyEx(ink.astype(np.uint8)*255, cv2.MORPH_OPEN, np.ones((5,5),np.uint8))
    filled, _ = cv2.findContours(thick, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = [(c, False) for c in contours] + [(c, True) for c in filled]
    records = []
    height, width = ink.shape
    for contour, filled_body in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if not (5 <= w <= 40 and 4 <= h <= 40 and 8 <= cv2.contourArea(contour)):
            continue
        points = cv2.approxPolyDP(cv2.convexHull(contour), .08*cv2.arcLength(contour, True), True).reshape(-1, 2)
        if len(points) == 4:
            points = cv2.approxPolyDP(cv2.convexHull(contour), .10*cv2.arcLength(contour, True), True).reshape(-1, 2)
        if filled_body:
            # Opening removes thin wires and truncates a filled apex. Fit its
            # centre from the broad base and narrow opposite edge rather than
            # choosing one arbitrary corner of that small flat apex.
            hull=cv2.convexHull(contour).reshape(-1,2)
            fits=[]
            for normal_axis in (0,1):
                tangent_axis=1-normal_axis
                low,high=int(hull[:,normal_axis].min()),int(hull[:,normal_axis].max())
                for base_edge,tip_edge in [(low,high),(high,low)]:
                    base=hull[hull[:,normal_axis]==base_edge,tangent_axis]
                    tip=hull[hull[:,normal_axis]==tip_edge,tangent_axis]
                    if len(base)<2 or not len(tip):continue
                    span=int(base.max()-base.min());tip_span=int(tip.max()-tip.min())
                    if span<6 or span<1.5*max(1,tip_span):continue
                    fitted=np.zeros((3,2),np.int32)
                    fitted[:2,normal_axis]=base_edge
                    fitted[:2,tangent_axis]=[int(base.min()),int(base.max())]
                    fitted[2,normal_axis]=tip_edge
                    fitted[2,tangent_axis]=int(round(float(np.mean(tip))))
                    fits.append(fitted)
            if len(fits)!=1:continue
            points=fits[0]
        if len(points) != 3:
            continue
        # A recognized body or OCR glyph has already been handled upstream.
        # Never override it using this anonymous geometric exclusion.
        if blocked is not None and np.any(blocked[y:y+h, x:x+w] > 0):
            continue
        if any(max(0, min(x+w, b[2])-max(x, b[0]))*max(0, min(y+h, b[3])-max(y, b[1]))
               >= .25*w*h for t in texts or [] if (b := t.get('coord', t.get('bbox'))) and len(b) == 4):
            continue
        proposals = []
        for axis in (0, 1):
            tangent = 1-axis
            for tip_index in range(3):
                tip = points[tip_index]
                base = np.delete(points, tip_index, axis=0)
                span = abs(int(base[0, tangent])-int(base[1, tangent]))
                base_normal = float(np.mean(base[:, axis]))
                altitude = float(tip[axis])-base_normal
                if (span < 5 or abs(int(base[0, axis])-int(base[1, axis])) > 2
                        or not 3 <= abs(altitude) <= 30 or not .45 <= span/abs(altitude) <= 3):
                    continue
                centre = int(round(float(np.mean(base[:, tangent]))))
                if abs(int(tip[tangent])-centre) > max(3 if filled_body else 2, span*.15):
                    continue
                direction = 1 if altitude > 0 else -1
                normal_limit = width if axis == 0 else height
                tangent_limit = height if axis == 0 else width
                lo = max(0, min(int(base[0, tangent]), int(base[1, tangent]))-1)
                hi = min(tangent_limit-1, max(int(base[0, tangent]), int(base[1, tangent]))+1)

                def cross_section(normal, lower=lo, upper=hi, image=ink):
                    if not 0 <= normal < normal_limit:
                        return np.zeros(upper-lower+1, dtype=bool)
                    return image[lower:upper+1, normal] if axis == 0 else image[normal, lower:upper+1]

                bases = [n for n in range(int(round(base_normal))-3, int(round(base_normal))+4)
                         if np.mean(cross_section(n)) >= .80]
                bars = [int(tip[axis])+direction*d for d in range(1, 10 if filled_body else 5)
                        if np.mean(cross_section(int(tip[axis])+direction*d)) >= .80]
                if not bases or not bars:
                    continue
                base_edge = min(bases) if direction > 0 else max(bases)
                bar_edge = max(bars) if direction > 0 else min(bars)
                if not 5 <= abs(bar_edge-base_edge) <= 34:
                    continue
                # Separate glyph perimeter from two narrow, retained wires.
                # Three external pixels allow a genuine lead turning just
                # outside the cathode, without accepting an isolated arrow.
                witnesses = []
                for edge, outward in [(base_edge, -direction), (bar_edge, direction)]:
                    samples = []
                    retained_samples = []
                    for distance in (1, 2, 3):
                        normal = edge+outward*distance
                        lower, upper = max(0, centre-(3 if filled_body else 1)), min(tangent_limit-1, centre+(3 if filled_body else 1))
                        original = cross_section(normal, lower, upper)
                        retained = cross_section(normal, lower, upper, kept)
                        wide = cross_section(normal)
                        retained_samples.append(bool(np.any(retained)))
                        samples.append(bool(np.any(original)
                                            and np.count_nonzero(wide) <= max(5, span*.4)))
                    if not all(samples):
                        break
                    witnesses.append(dict(normal=edge+outward, samples=3, retained_samples=sum(retained_samples)))
                if len(witnesses) != 2:
                    continue
                n1, n2 = sorted([base_edge, bar_edge])
                margin=4 if filled_body else 1
                t1, t2 = max(0, lo-margin), min(tangent_limit-1, hi+margin)
                box = [n1, t1, n2, t2] if axis == 0 else [t1, n1, t2, n2]
                if blocked is not None and np.any(blocked[box[1]:box[3]+1, box[0]:box[2]+1] > 0):
                    continue
                if any(max(0, min(box[2], r['bbox'][2])-max(box[0], r['bbox'][0])) > 0
                       and max(0, min(box[3], r['bbox'][3])-max(box[1], r['bbox'][1])) > 0 for r in records):
                    continue
                lead_pixels=[]
                for edge,outward in [(base_edge,-direction),(bar_edge,direction)]:
                    for distance in range(1,25):
                        normal=edge+outward*distance
                        if not 0<=normal<normal_limit:break
                        wide=cross_section(normal)
                        if not np.any(wide) or np.count_nonzero(wide)>max(5,span*.4):break
                        for tangent_value in range(max(0,centre-1),min(tangent_limit-1,centre+1)+1):
                            px,py=(normal,tangent_value) if axis==0 else (tangent_value,normal)
                            if not ink[py,px]:continue
                            if blocked is not None and blocked[py,px]>0:continue
                            if any(b[0]<=px<=b[2] and b[1]<=py<=b[3] for t in texts or [] if (b:=t.get('coord',t.get('bbox')))):continue
                            lead_pixels.append([int(px),int(py)])
                proposals.append(dict(measured_external_lead_pixels=lead_pixels,bbox=box, axis='horizontal' if axis == 0 else 'vertical',
                    origin='original_inline_triangle_and_bar', filled_body=filled_body, device_category=None,
                    external_lead_witnesses=witnesses, status='unidentified_symbol_isolated'))
        if len(proposals) != 1:
            continue
        record = proposals[0]
        bx1, by1, bx2, by2 = record['bbox']
        output[by1:by2+1, bx1:bx2+1] = 255
        restored=0
        for px,py in record.pop('measured_external_lead_pixels'):
            restored+=int(np.any(output[py,px]!=source[py,px]))
            output[py,px]=source[py,px]
        record['restored_original_lead_pixels']=restored
        records.append(record)
    return records
