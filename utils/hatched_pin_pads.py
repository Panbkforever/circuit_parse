"""Measure hatched pin rectangles; diagonal fill is drawing, never a wire."""
import cv2
import numpy as np
from .colored_chip_recovery import colored_frames, box_iou


def measured_hatched_pads(source, chip, relations, others):
    from .chip_pin_pad_geometry import _lead, _relations
    ink=(source.max(2)<180) if source.ndim==3 else source<180
    h,w=ink.shape
    frames=colored_frames(source) if source.ndim==3 else []
    body=max(frames,key=lambda b:box_iou(b,chip['bbox']),default=None)
    if body is None or box_iou(body,chip['bbox'])<.5:
        return []
    pads=[]
    # Rotate the coordinate system for top/bottom pads, so every search uses
    # an outward horizontal normal and a vertical text row.
    for side in ('left','right','up','down'):
        transposed=side in ('up','down')
        signal=ink.T if transposed else ink
        b=[body[1],body[0],body[3],body[2]] if transposed else body
        edge=b[0] if side in ('left','up') else b[2]
        own_box=chip['bbox']
        own_edge={'left':own_box[0],'right':own_box[2],'up':own_box[1],'down':own_box[3]}[side]
        if abs(edge-own_edge)>8:
            continue
        direction=-1 if side in ('left','up') else 1
        sh,sw=signal.shape
        # Allow for the colored interior's two-pixel black body border.
        inner=int(edge+direction*5)
        max_width=min(80,int((b[3]-b[1])*.3))
        max_height=min(40,max(12,int((b[3]-b[1])*.12)))
        for relation in relations:
            label=relation.get('pin_no_bbox') or relation.get('pin_name_bbox')
            if not label:continue
            q=[label[1],label[0],label[3],label[2]] if transposed else label
            center=(q[1]+q[3])/2
            if not b[1]+max_height/2<center<b[3]-max_height/2:continue
            normal=(q[0]+q[2])/2
            if abs(normal-edge)>max(20,.25*(b[2]-b[0])):continue
            bars=[]
            for row in range(max(1,int(center-max_height)),min(sh-1,int(center+max_height)+1)):
                run=0
                for distance in range(max_width+1):
                    x=inner+direction*distance
                    if not 0<=x<sw or not np.any(signal[row-1:row+2,x]):break
                    run=distance
                if 12<=run<max_width:
                    bars.append((row,inner+direction*run))
            choices=[]
            for top,outer1 in bars:
                for bottom,outer2 in bars:
                    height=bottom-top
                    if not 10<=height<=max_height or not top+.2*height<center<bottom-.2*height or abs(outer1-outer2)>3:continue
                    outer=int(round((outer1+outer2)/2))
                    xa,xb=sorted((outer,inner))
                    if not 12<=xb-xa<=max_width:continue
                    support=[np.any(signal[y,max(0,outer-1):min(sw,outer+2)]) for y in range(top,bottom+1)]
                    if np.mean(support)<.9:continue
                    crop=signal[top+3:bottom-2,xa+3:xb-2].astype(np.uint8)
                    if crop.size<20 or not .025<=np.mean(crop)<=.45:continue
                    lines=cv2.HoughLinesP(crop,1,np.pi/180,threshold=max(5,int(height*.3)),
                        minLineLength=max(6,int(height*.5)),maxLineGap=1)
                    diagonals=[];diagonal_spans=[]
                    for item in lines if lines is not None else []:
                        x1,y1,x2,y2=item[0]
                        angle=abs(np.degrees(np.arctan2(y2-y1,x2-x1)))
                        if 25<=angle<=65 or 115<=angle<=155:
                            diagonals.append((x1+x2)/2);diagonal_spans.append(abs(y2-y1))
                    if not (any(abs(a-z)>=max(4,height*.3) for a in diagonals for z in diagonals)
                            or max(diagonal_spans,default=0)>=.55*height):continue
                    box=[xa-1,top-1,xb+1,bottom+1]
                    if transposed:box=[box[1],box[0],box[3],box[2]]
                    box=[max(0,box[0]),max(0,box[1]),min(w-1,box[2]),min(h-1,box[3])]
                    if np.any(others[box[1]:box[3]+1,box[0]:box[2]+1]):continue
                    lead=_lead(ink,box,side)
                    if lead:
                        choices.append(dict(bbox=box,side=side,component_bbox=list(chip['bbox']),
                            glyph_shape='hatched_rectangular',entry_point=lead['point'],arm_center_band=lead['band'],
                            external_wire_samples=lead['outside_samples'],origin='original_empty_chip_pin_pad',
                            rectangularity=1.0,hatched_frame_evidence=dict(body_bbox=body,diagonal_count=len(diagonals))))
            if choices:
                choice=max(choices,key=lambda p:(p['bbox'][2]-p['bbox'][0])*(p['bbox'][3]-p['bbox'][1]))
                if not any(np.linalg.norm(np.array(choice['entry_point'])-p['entry_point'])<4 for p in pads):pads.append(choice)
    _relations(pads,relations,chip['bbox'])
    return [p for p in pads if p.get('upstream_relation_index') is not None]
