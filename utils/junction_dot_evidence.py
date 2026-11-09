"""Measure a compact filled junction core independently of its long wire arms."""
import cv2
import numpy as np


def compact_filled_core(patch, center, wire_radius):
    ink = (patch < 180).astype(np.uint8)
    cx,cy=center
    widths=[]
    for direction in (-1,1):
        for distance in (7,9,11):
            for horizontal in (True,False):
                row=cy+direction*distance if not horizontal else cy
                col=cx+direction*distance if horizontal else cx
                if not (0<=row<ink.shape[0] and 0<=col<ink.shape[1]):continue
                profile=ink[:,col] if horizontal else ink[row,:]
                middle=cy if horizontal else cx
                candidates=[i for i in range(max(0,middle-1),min(len(profile),middle+2)) if profile[i]]
                if not candidates:continue
                position=min(candidates,key=lambda q:abs(q-middle));lo=hi=position
                while lo>0 and profile[lo-1]:lo-=1
                while hi+1<len(profile) and profile[hi+1]:hi+=1
                if hi-lo+1<=9:widths.append(hi-lo+1)
    measured_width=int(round(float(np.median(widths)))) if widths else 1
    kernel_size=max(3,2*int(round(wire_radius))+1,2*(measured_width//2)+1)
    if kernel_size<=measured_width:kernel_size+=2
    if kernel_size > 9:
        return dict(supported=False)
    # A square opening removes thin wire arms. Measuring the perimeter of the
    # original connected cross instead would penalize every long wire arm.
    opened = cv2.morphologyEx(ink, cv2.MORPH_OPEN,
                             np.ones((kernel_size, kernel_size), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(opened, 8)
    cx, cy = center
    nearby = set(labels[max(0, cy-2):cy+3, max(0, cx-2):cx+3].ravel()) - {0}
    radius_map = cv2.distanceTransform(ink, cv2.DIST_L2, 5)
    for index in nearby:
        x, y, width, height, area = map(int, stats[index])
        if min(width, height) < 3 or max(width, height) > 20:
            continue
        if max(width, height) > 1.6*min(width, height) or not 8 <= area <= max(180,4*kernel_size*kernel_size):
            continue
        contours, _ = cv2.findContours((labels == index).astype(np.uint8),
                                      cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contour = max(contours, key=cv2.contourArea)
        perimeter = cv2.arcLength(contour, True)
        circularity = 4*np.pi*cv2.contourArea(contour)/max(1., perimeter**2)
        local = radius_map[max(0, cy-2):cy+3, max(0, cx-2):cx+3]
        ratio = float(local.max())/max(1., wire_radius, (measured_width+1)//2)
        if circularity >= .65 and ratio >= 1.8:
            return dict(supported=ratio>=2.4, small_core_supported=True, bbox=[x, y, x+width-1, y+height-1],
                        area=area, circularity=float(circularity),
                        core_to_wire_radius_ratio=ratio,
                        source='original_compact_filled_core_after_wire_arm_removal')
    return dict(supported=False)
