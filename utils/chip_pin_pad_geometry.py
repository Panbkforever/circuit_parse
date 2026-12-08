"""Treat an empty square or rectangular chip pin block as one measured port.

The block perimeter is drawing, never a wire. A contact is established only
from a narrow outward lead in the original image; no pin semantics are made up.
"""
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


def _lead(ink, box, side, required_samples=6):
    x1,y1,x2,y2=box
    h,w=ink.shape
    horizontal=side in ('left','right')
    lo,hi=(y1+3,y2-3) if horizontal else (x1+3,x2-3)
    if hi<lo:return None
    direction=-1 if side in ('left','up') else 1
    edge=(x1 if side=='left' else x2) if horizontal else (y1 if side=='up' else y2)
    supported=[]
    for coord in range(lo,hi+1):
        hits=[]
        for delta in range(1,required_samples+1):
            normal=edge+direction*delta
            x,y=(normal,coord) if horizontal else (coord,normal)
            if not (0<=x<w and 0<=y<h):break
            hits.append(bool(ink[y,x]))
        if len(hits)==required_samples and all(hits):supported.append(coord)
    bands=[]
    for coord in supported:
        if not bands or coord>bands[-1][-1]+1:bands.append([coord])
        else:bands[-1].append(coord)
    # Two arms on the same face are not a one-port square.
    if len(bands)!=1 or len(bands[0])>8:return None
    coord=int(round(float(np.mean(bands[0]))))
    entry=(edge+direction,coord) if horizontal else (coord,edge+direction)
    return dict(point=list(entry),band=[bands[0][0],bands[0][-1]],outside_samples=required_samples)


def _relations(pads, relations, chip_box):
    if not pads or not relations:return
    costs=np.full((len(pads),len(relations)+len(pads)),1000.0)
    choices={}
    for i,pad in enumerate(pads):
        costs[i,len(relations)+i]=1.0
        side=pad['side'];axis=1 if side in ('left','right') else 0
        for j,relation in enumerate(relations):
            declared={'top':'up','bottom':'down'}.get(relation.get('side'),relation.get('side'))
            if declared and declared!=side:continue
            box=relation.get('pin_name_bbox') or relation.get('pin_no_bbox')
            if not box or len(box)!=4:continue
            cx,cy=(box[0]+box[2])/2,(box[1]+box[3])/2
            normal_distances=dict(left=abs(cx-chip_box[0]),right=abs(cx-chip_box[2]),
                                  up=abs(cy-chip_box[1]),down=abs(cy-chip_box[3]))
            observed_circle=pad.get('glyph_shape')=='circular' and relation.get('method')=='auto'
            if observed_circle:
                midx,midy=(chip_box[0]+chip_box[2])/2,(chip_box[1]+chip_box[3])/2
                half={'left':cx<midx,'right':cx>midx,'up':cy<midy,'down':cy>midy}[side]
                if not half:continue
            if not declared and not observed_circle and normal_distances[side]>min(normal_distances.values())+max(8,(box[3]-box[1])*.75):continue
            center=(box[axis]+box[axis+2])/2
            extent=abs(box[axis+2]-box[axis])
            pitch=[abs(pad['entry_point'][axis]-other['entry_point'][axis]) for other in pads
                   if other is not pad and other['side']==side]
            tolerance=max(8.0,extent*1.25)
            if pitch:tolerance=min(tolerance,max(2.0,min(pitch)*0.45))
            delta=abs(pad['entry_point'][axis]-center)
            cost=delta/tolerance if delta<=tolerance else None
            row_source='text_row'
            # External names may sit immediately above a rectangular pin
            # block, not on its wire centreline. The measured block supplies
            # the row only when the name overlaps its normal span and its
            # bottom edge agrees with this particular block's top edge.
            if (pad.get('glyph_shape')=='rectangular' and side in ('left','right')
                    and not relation.get('pin_no_bbox') and relation.get('method')=='auto'):
                b=pad['bbox'];height=max(1,box[3]-box[1])
                overlap=max(0,min(b[2],box[2])-max(b[0],box[0]))/max(1,box[2]-box[0])
                edge_delta=abs(box[3]-b[1]);edge_tolerance=max(3.0,height*.25)
                outside=(cx<=chip_box[0] if side=='left' else cx>=chip_box[2])
                if outside and overlap>=.5 and edge_delta<=edge_tolerance:
                    cost=min(cost if cost is not None else 1.0,.5*edge_delta/edge_tolerance)
                    row_source='name_above_measured_rectangular_pin'
            if cost is None:continue
            costs[i,j]=cost
            choices[i,j]=dict(center=center,extent=extent,tolerance_px=tolerance,
                              tangential_distance_px=delta,row_source=row_source)
    rows,cols=linear_sum_assignment(costs)
    for i,j in zip(rows,cols):
        if j<len(relations) and costs[i,j]<1:
            # Shared OCR rows do not create a made-up ordering.
            alternatives=sorted(costs[i,:len(relations)])
            if len(alternatives)>1 and alternatives[1]-alternatives[0]<0.15:continue
            pads[i]['upstream_relation_index']=int(j)
            pads[i]['semantic_row_evidence']=choices[i,j]


def _spans_pin_rows(box, side, relations, chip_box):
    """A loop spanning distinct observed pin rows cannot be a one-pin glyph."""
    axis=1 if side in ('left','right') else 0
    rows=[]
    for relation in relations or []:
        declared={'top':'up','bottom':'down'}.get(relation.get('side'),relation.get('side'))
        if declared and declared!=side:continue
        label=relation.get('pin_name_bbox') or relation.get('pin_no_bbox')
        if not label or len(label)!=4:continue
        cx,cy=(label[0]+label[2])/2,(label[1]+label[3])/2
        distances=dict(left=abs(cx-chip_box[0]),right=abs(cx-chip_box[2]),
                       up=abs(cy-chip_box[1]),down=abs(cy-chip_box[3]))
        if not declared and distances[side]>min(distances.values())+max(8,(label[3]-label[1])*.75):continue
        center=(label[axis]+label[axis+2])/2
        if box[axis]-1<=center<=box[axis+2]+1:rows.append(center)
    return any(abs(a-b)>2 for a in rows for b in rows)


def _verified_return_loop(box,side,relations,chip_box,ink,others,rectangularity):
    # Curved circles alongside the chip border can enclose a non-rectangular
    # hole between adjacent pin rows. They are not a rectangular return wire.
    if rectangularity<.94 or not _spans_pin_rows(box,side,relations,chip_box):return False
    x1,y1,x2,y2=box
    outside=ink[y1:y2+1,x1:x2+1].copy()
    yy,xx=np.indices(outside.shape);xx+=x1;yy+=y1
    outside[(chip_box[0]<=xx)&(xx<=chip_box[2])&(chip_box[1]<=yy)&(yy<=chip_box[3])]=False
    # A second detected body interrupting the loop is unresolved upstream
    # evidence. Do not restore just one disconnected arm as a complete contact.
    return not np.any(outside & (others[y1:y2+1,x1:x2+1]>0))


def _restore_return_loop(output,box,chip_box,ink):
    # A measured gray return wire can be lighter than the global threshold.
    # Normalize only evidenced outside-body ink, exactly as for measured pad
    # leads. Missing/white pixels and the chip border are never drawn back.
    x1,y1,x2,y2=box
    keep=ink[y1:y2+1,x1:x2+1].copy()
    yy,xx=np.indices(keep.shape);xx+=x1;yy+=y1
    keep[(chip_box[0]<=xx)&(xx<=chip_box[2])&(chip_box[1]<=yy)&(yy<=chip_box[3])]=False
    output[y1:y2+1,x1:x2+1][keep]=0


def normalize_pin_pads(output,source,components,chip_resolution,body_mask=None):
    if source is None:return []
    ink=(np.min(source,axis=2)<180) if source.ndim==3 else source<180
    h,w=ink.shape
    contours,_=cv2.findContours(ink.astype(np.uint8)*255,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    black_ink=(np.max(source,axis=2)<180) if source.ndim==3 else ink
    if np.any(black_ink!=ink):
        black_contours,_=cv2.findContours(black_ink.astype(np.uint8)*255,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
        contours=list(contours)+list(black_contours)
    chips=[c for c in components or [] if c.get('category')=='chip']
    authority=(chip_resolution or {}).get('debug',{}).get('chip_bbox')
    others=np.zeros((h,w),np.uint8)
    for component in components or []:
        if component.get('category') in ('chip','line','line_connector'):continue
        polygon=component.get('segmentation') or []
        if len(polygon)>=3:cv2.fillPoly(others,[np.asarray(polygon,np.int32)],255)
        elif component.get('bbox'):
            x1,y1,x2,y2=map(int,component['bbox']);cv2.rectangle(others,(x1,y1),(x2,y2),255,-1)
    accepted=[]
    for chip in chips:
        cx1,cy1,cx2,cy2=map(int,chip['bbox'])
        # Preserve the established transparency of boundary annotation frames,
        # including numbered boxes whose interiors cannot be empty pads. They
        # are erased without supplying a measured or semantic pin candidate.
        for contour in contours:
            x,y,ww,hh=cv2.boundingRect(contour)
            if not (4<=ww<=40 and 4<=hh<=40):continue
            rectangularity=cv2.contourArea(contour)/max(1,(ww-1)*(hh-1))
            if rectangularity<.75:continue
            sides=[]
            if ww<=32 and x<cx1-3 and abs(x+ww-1-cx1)<=4 and cy1<y<cy2-hh:sides.append('left')
            if ww<=32 and x+ww>cx2+3 and abs(x-cx2)<=4 and cy1<y<cy2-hh:sides.append('right')
            if hh<=32 and y<cy1-3 and abs(y+hh-1-cy1)<=4 and cx1<x<cx2-ww:sides.append('up')
            if hh<=32 and y+hh>cy2+3 and abs(y-cy2)<=4 and cx1<x<cx2-ww:sides.append('down')
            if not sides:continue
            box=[max(0,x-1),max(0,y-1),min(w-1,x+ww),min(h-1,y+hh)]
            if _verified_return_loop(box,sides[0],(chip_resolution or {}).get('pairs',[]),chip['bbox'],ink,others,rectangularity):
                _restore_return_loop(output,box,chip['bbox'],ink)
                continue
            region=np.zeros((h,w),np.uint8)
            cv2.rectangle(region,tuple(box[:2]),tuple(box[2:]),255,-1)
            outside=region>0;outside[max(0,cy1):min(h,cy2+1),max(0,cx1):min(w,cx2+1)]=False
            blocked=body_mask if body_mask is not None else others
            if np.count_nonzero(outside & (blocked>0))>.25*max(1,np.count_nonzero(outside)):continue
            output[region>0]=255
            accepted.append(dict(bbox=box,side=sides[0],component_bbox=list(chip['bbox']),rectangularity=float(rectangularity),
                                 origin='chip_boundary_annotation_frame'))
        from .hatched_pin_pads import measured_hatched_pads
        candidates=measured_hatched_pads(source,chip,(chip_resolution or {}).get('pairs',[]),others)
        # Pin blocks may be rectangular as well as square. Their normal
        # extent is often twice the height of one pin row. The same empty
        # interior, measured outgoing lead and return-loop guards still apply.
        square_maximum=max(16,min(80,int(min(cx2-cx1,cy2-cy1)*0.18)))
        maximum=max(16,min(80,int(min(cx2-cx1,cy2-cy1)*0.30)))
        for contour in contours:
            x,y,ww,hh=cv2.boundingRect(contour)
            square=(10<=ww<=square_maximum and 10<=hh<=square_maximum and .65<=ww/hh<=1.5)
            rectangle=(10<=ww<=maximum and 10<=hh<=maximum and min(ww,hh)<=square_maximum
                       and (1.5<ww/hh<=3 or 1/3<=ww/hh<.65))
            perimeter=cv2.arcLength(contour,True)
            circle=(4<=ww<=min(24,square_maximum) and 4<=hh<=min(24,square_maximum)
                    and .70<=ww/hh<=1.43 and perimeter>0
                    and 4*np.pi*cv2.contourArea(contour)/(perimeter*perimeter)>=.75)
            if not (square or rectangle or circle):continue
            rectangularity=cv2.contourArea(contour)/max(1,(ww-1)*(hh-1))
            if rectangularity<.94 and not circle:continue
            if rectangularity>=.94:
                circle=False
                if not (square or rectangle):continue
            interior=ink[y+2:y+hh-2,x+2:x+ww-2]
            if circle:
                yy,xx=np.indices((hh,ww))
                core=((xx-(ww-1)/2)**2+(yy-(hh-1)/2)**2)<(min(ww,hh)*.30)**2
                interior=ink[y:y+hh,x:x+ww][core]
            ignore_color=False
            if not interior.size:continue
            if np.mean(interior)>.025:
                black_interior=black_ink[y+2:y+hh-2,x+2:x+ww-2]
                if circle:black_interior=black_ink[y:y+hh,x:x+ww][core]
                if not black_interior.size or np.mean(black_interior)>.025:continue
                ignore_color=True
            # The hole contour describes the inner frame edge. Measure the
            # remaining outer stroke, including thicker/slanted scan borders,
            # rather than leaving two sides behind after a fixed 2px erasure.
            widths=[]
            for horizontal in (False,True):
                for direction in (-1,1):
                    edge=(x if direction<0 else x+ww-1) if horizontal else (y if direction<0 else y+hh-1)
                    tangents=[int(round((y if horizontal else x)+fraction*((hh if horizontal else ww)-1))) for fraction in (.25,.75)]
                    for tangent in tangents:
                        count=0
                        for delta in range(1,9):
                            normal=edge+direction*delta
                            px,py=(normal,tangent) if horizontal else (tangent,normal)
                            if not (0<=px<w and 0<=py<h) or not ink[py,px]:break
                            count+=1
                        if count<8:widths.append(count)
            padding=max(2,max(widths,default=1)+1)
            box=[max(0,x-padding),max(0,y-padding),min(w-1,x+ww-1+padding),min(h-1,y+hh-1+padding)]
            # Numbered annotation frames already have a separate transparent
            # path. Do not erase its crossing stroke a second time as a pad.
            numbered=False
            for relation in (chip_resolution or {}).get('pairs',[]):
                number_box=relation.get('pin_no_bbox')
                if number_box:
                    overlap=max(0,min(box[2],number_box[2])-max(box[0],number_box[0]))*max(0,min(box[3],number_box[3])-max(box[1],number_box[1]))
                    area=max(1,(number_box[2]-number_box[0])*(number_box[3]-number_box[1]))
                    if overlap/area>=.6:numbered=True;break
            if numbered:continue
            # A hole inside an observed pin-name glyph (D/O/0) is text, not
            # another physical pin block beside the chip.
            center=(x+(ww-1)/2,y+(hh-1)/2)
            if any((b:=r.get('pin_name_bbox')) and b[0]<=center[0]<=b[2]
                   and b[1]<=center[1]<=b[3] for r in (chip_resolution or {}).get('pairs',[])):continue
            px,py=x+(ww-1)/2,y+(hh-1)/2
            distances=dict(left=abs(px-cx1),right=abs(px-cx2),up=abs(py-cy1),down=abs(py-cy2))
            possible=[]
            for side,distance in distances.items():
                if rectangle and not square:
                    # A newly supported wide pin block must actually join the
                    # chip boundary on its inner face. A nearby empty rectangle
                    # separated by white space is not a chip port.
                    inner_gap={'left':abs(x+ww-1-cx1),'right':abs(x-cx2),
                               'up':abs(y+hh-1-cy1),'down':abs(y-cy2)}[side]
                    if inner_gap>8 or ((side in ('left','right')) != (ww>hh)):
                        continue
                if circle and distance>max(4,(ww if side in ('left','right') else hh)*.65):continue
                normal_size=ww if side in ('left','right') else hh
                if distance>max(6,normal_size*2):continue
                tangent_margin_y=(hh-1)/2+1 if circle else hh
                tangent_margin_x=(ww-1)/2+1 if circle else ww
                if side in ('left','right') and not cy1+tangent_margin_y<py<cy2-tangent_margin_y:continue
                if side in ('up','down') and not cx1+tangent_margin_x<px<cx2-tangent_margin_x:continue
                if side=='left' and px>(cx1+cx2)/2:continue
                if side=='right' and px<(cx1+cx2)/2:continue
                if side=='up' and py>(cy1+cy2)/2:continue
                if side=='down' and py<(cy1+cy2)/2:continue
                if _verified_return_loop(box,side,(chip_resolution or {}).get('pairs',[]),chip['bbox'],ink,others,rectangularity):
                    _restore_return_loop(output,box,chip['bbox'],ink)
                    continue
                lead=_lead(black_ink if ignore_color else ink,box,side)
                if not lead and circle:
                    # A small round pin may meet a wire bend within six
                    # pixels. Three observed straight pixels still locate
                    # its sole entry; require an independent unique text row
                    # below before it may supply a contact.
                    lead=_lead(black_ink if ignore_color else ink,box,side,required_samples=3)
                if lead:possible.append((side,lead))
            if not possible and circle:continue
            if not possible:
                # An unwired pad is still a non-electrical drawing glyph.
                # Erase only a square touching the exterior body boundary;
                # without a measured outward lead it supplies no contact.
                exterior=[]
                boundary_tolerance=8 if rectangle else 4
                if x<cx1-3 and abs(x+ww-1-cx1)<=boundary_tolerance:exterior.append('left')
                if x+ww>cx2+3 and abs(x-cx2)<=boundary_tolerance:exterior.append('right')
                if y<cy1-3 and abs(y+hh-1-cy1)<=boundary_tolerance:exterior.append('up')
                if y+hh>cy2+3 and abs(y-cy2)<=boundary_tolerance:exterior.append('down')
                if rectangle and not square:
                    # A wide U-shaped return below a chip (or a tall return
                    # beside it) joins distinct pins, including shared OCR
                    # name groups. It is tangential, not a single pin block.
                    exterior=[s for s in exterior if (s in ('left','right')) == (ww>hh)]
                if len(exterior)==1 and not np.any(others[box[1]:box[3]+1,box[0]:box[2]+1]):
                    if _verified_return_loop(box,exterior[0],(chip_resolution or {}).get('pairs',[]),chip['bbox'],ink,others,rectangularity):
                        _restore_return_loop(output,box,chip['bbox'],ink)
                        continue
                    output[box[1]:box[3]+1,box[0]:box[2]+1]=255
                    accepted.append(dict(bbox=box,side=exterior[0],component_bbox=list(chip['bbox']),
                                         origin='original_unwired_empty_chip_pin_pad'))
                continue
            if len(possible)!=1:continue
            side,lead=possible[0]
            x1,y1,x2,y2=box
            if np.any(others[y1:y2+1,x1:x2+1]):continue
            candidate=dict(bbox=box,side=side,component_bbox=list(chip['bbox']),
                           glyph_shape='circular' if circle else 'rectangular' if rectangle else 'square',
                           entry_point=lead['point'],arm_center_band=lead['band'],
                           external_wire_samples=lead['outside_samples'],rectangularity=float(rectangularity),
                           origin='original_empty_chip_pin_pad',
                           colored_overlay_ignored=ignore_color)
            duplicate=False
            for old in candidates:
                a,b=old['bbox'],box
                overlap=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
                if overlap>.6*min((a[2]-a[0])*(a[3]-a[1]),(b[2]-b[0])*(b[3]-b[1])):
                    duplicate=True;break
            if not duplicate:candidates.append(candidate)
        if (authority and tuple(authority)==tuple(chip['bbox'])) or (not authority and len(chips)==1):
            _relations(candidates,(chip_resolution or {}).get('pairs',[]),chip['bbox'])
        candidates=[p for p in candidates if not (p.get('colored_overlay_ignored')
                    or p.get('external_wire_samples',6)<6) or p.get('upstream_relation_index') is not None]
        for pad in candidates:
            pad_ink=black_ink if pad.get('colored_overlay_ignored') else ink
            x1,y1,x2,y2=pad['bbox'];output[y1:y2+1,x1:x2+1]=255
            side=pad['side'];horizontal=side in ('left','right')
            direction=-1 if side in ('left','up') else 1
            normal=pad['entry_point'][0 if horizontal else 1]
            coord=pad['entry_point'][1 if horizontal else 0]
            boundary={'left':cx1,'right':cx2,'up':cy1,'down':cy2}[side]
            # An oversized chip mask may have swallowed the real outward lead.
            # Restore its measured pixels, stopping at a gap or other device.
            # Raw OCR erasure can also cover the wire immediately outside a
            # pad (an external pin number is often beside this very stroke).
            # Retain the continuous measured strip up to a blank/other body,
            # with a local 64px cap; no absent source pixel is fabricated.
            run=max(64,int((boundary-normal)*direction)+12)
            restored=0
            last=pad['entry_point']
            for d in range(run):
                value=normal+direction*d
                px,py=(value,coord) if horizontal else (coord,value)
                if not (0<=px<w and 0<=py<h) or others[py,px]:break
                band=pad['arm_center_band']
                positions=[(px,a) if horizontal else (a,py) for a in range(band[0],band[1]+1)]
                if not any(pad_ink[qy,qx] for qx,qy in positions):break
                for qx,qy in positions:
                    if pad_ink[qy,qx] and not others[qy,qx]:
                        # Preserve measured gray terminal strokes through the
                        # later global binarization. Only verified source-ink
                        # pixels in this one outgoing strip receive black ink.
                        output[qy,qx]=0
                        restored+=1
                last=[px,py]
            pad['restored_lead_pixels']=restored
            pad['lead_start']=pad['entry_point']
            pad['lead_end']=last
            accepted.append(pad)
    return accepted
