"""Re-read missed numeric glyphs in an independently observed chip-pin lane."""
from collections import Counter,defaultdict
import re
import cv2
import numpy as np


def numeric_lane_crops(image,chip_box,existing):
    chip=list(map(int,chip_box));groups=defaultdict(list)
    for record in existing:
        text=str(record.get('extracted_content','')).strip();box=record.get('bbox_coords')
        if not box or not re.fullmatch(r'[1-9][0-9]{0,2}',text):continue
        cx,cy=(box[0]+box[2])/2,(box[1]+box[3])/2
        # Pin numbers can be printed outside a chip, inside its lead boxes.
        # Select the nearby face, preserving the observed lane on that side;
        # external annotations far from the chip never become lane anchors.
        dx=max(chip[0]-cx,cx-chip[2],0);dy=max(chip[1]-cy,cy-chip[3],0)
        limit=max(10,2*(box[3]-box[1]))
        if dx>limit or dy>limit or (dx and dy):continue
        distances=dict(left=abs(cx-chip[0]),right=abs(chip[2]-cx),up=abs(cy-chip[1]),down=abs(chip[3]-cy))
        side=min(distances,key=distances.get)
        if distances[side]>limit:continue
        groups[side].append((text,box))
    crops=[]
    for side,members in groups.items():
        if len(members)<3:continue
        horizontal=side in ('left','right');normal=0 if horizontal else 1
        centers=[(b[normal]+b[normal+2])/2 for _,b in members]
        typical=float(np.median([b[3]-b[1] for _,b in members]))
        if max(centers)-min(centers)>max(6,typical):continue
        lo=int(min(b[normal] for _,b in members))-2;hi=int(max(b[normal+2] for _,b in members))+2
        interior=chip[normal]<float(np.median(centers))<chip[normal+2]
        if horizontal:
            bounds=[max(chip[0]+3,lo) if interior else max(0,lo),chip[1]+3,
                    min(chip[2]-3,hi) if interior else min(image.shape[1],hi),chip[3]-3]
        else:
            bounds=[chip[0]+3,max(chip[1]+3,lo) if interior else max(0,lo),chip[2]-3,
                    min(chip[3]-3,hi) if interior else min(image.shape[0],hi)]
        x1,y1,x2,y2=bounds
        if x2<=x1 or y2<=y1:continue
        patch=image[y1:y2,x1:x2];signal=patch.min(2) if patch.ndim==3 else patch
        # Gray-filled bodies have another dedicated observed-block reader.
        if np.median(signal)<225:continue
        count,_,stats,_=cv2.connectedComponentsWithStats((signal<180).astype(np.uint8),8)
        fragments=[]
        for x,y,w,h,area in stats[1:]:
            if area<2 or max(w,h)>max(typical*2.2,20) or min(w,h)<1:continue
            fragments.append([int(x+x1),int(y+y1),int(x+x1+w),int(y+y1+h)])
        rows=[];axis=1 if horizontal else 0
        for box in sorted(fragments,key=lambda b:(b[axis]+b[axis+2])/2):
            center=(box[axis]+box[axis+2])/2
            if not rows or abs(center-rows[-1]['center'])>max(2,typical*.45):rows.append(dict(center=center,boxes=[box]))
            else:rows[-1]['boxes'].append(box)
        for row in rows:
            boxes=row['boxes'];b=[min(q[0] for q in boxes),min(q[1] for q in boxes),max(q[2] for q in boxes),max(q[3] for q in boxes)]
            if any(q.get('bbox_coords') and max(0,min(b[2],q['bbox_coords'][2])-max(b[0],q['bbox_coords'][0]))
                   *max(0,min(b[3],q['bbox_coords'][3])-max(b[1],q['bbox_coords'][1]))>.25*(b[2]-b[0])*(b[3]-b[1]) for q in existing):continue
            bw,bh=b[2]-b[0],b[3]-b[1]
            if (not 3<=bh<=max(20,typical*1.7) or bw<2 or bw>max(20,typical*2)
                    or not .12<=bw/bh<=2.5):continue
            crop=image[b[1]:b[3],b[0]:b[2]];gray=crop.min(2) if crop.ndim==3 else crop
            # Preserve antialiased strokes at both scales. Binarization can
            # remove the lower stroke of a tiny '4' and turn it into an 'A'.
            padded=cv2.copyMakeBorder(gray,3,3,3,3,cv2.BORDER_CONSTANT,value=255)
            variants=[cv2.cvtColor(cv2.resize(padded,None,fx=scale,fy=scale,
                interpolation=cv2.INTER_CUBIC),cv2.COLOR_GRAY2BGR) for scale in (4,6)]
            crops.append(dict(bbox=b,side=side,variants=variants,observed_peer_numbers=[t for t,_ in members]))
    return crops


def recover_observed_numeric_lanes(processor,image,image_path,chip_boxes,existing):
    if not chip_boxes:return []
    chip=chip_boxes[0]
    if isinstance(chip,dict):chip=chip.get('bbox',chip.get('bbox_coords'))
    if not chip:return []
    crops=numeric_lane_crops(image,chip,existing)
    if not crops:return []
    recognizer=processor._get_text_recognizer();inputs=[v for c in crops for v in c['variants']]
    predictions=[processor._recognizer_result_to_text(p) for p in recognizer.predict(input=inputs,batch_size=16)]
    existing_numbers={str(r.get('extracted_content','')).strip() for r in existing
        if r.get('bbox_coords') and chip[0]<(r['bbox_coords'][0]+r['bbox_coords'][2])/2<chip[2]
        and chip[1]<(r['bbox_coords'][1]+r['bbox_coords'][3])/2<chip[3]}
    existing_numbers.update(t for crop in crops for t in crop['observed_peer_numbers'])
    proposed=[]
    for index,crop in enumerate(crops):
        options=[(str(t).strip(),float(c)) for t,c in predictions[index*2:index*2+2]]
        if (len(options)!=2 or any(not re.fullmatch(r'[1-9][0-9]{0,2}',t) or c<.95 for t,c in options)
                or options[0][0]!=options[1][0]):continue
        number=options[0][0]
        if number in existing_numbers:continue
        proposed.append(dict(crop,number=number,score=min(c for t,c in options),recognition_evidence=options))
    counts=Counter(p['number'] for p in proposed);accepted=[]
    for p in proposed:
        if counts[p['number']]!=1:continue
        polygon=processor._box_to_polygon(p['bbox'])
        result=processor._build_result(image_path=image_path,result_index=len(existing)+1,text=p['number'],score=p['score'],
            polygon=polygon,mask_polygon=polygon,image_shape=image.shape,chip_boxes=chip_boxes)
        if result is None:continue
        result.update(ocr_source='observed_numeric_lane',state='high-resolution',
            observed_numeric_lane_side=p['side'],observed_numeric_lane_peers=p['observed_peer_numbers'],
            observed_numeric_lane_recognition=p['recognition_evidence'])
        existing.append(result);accepted.append({k:v for k,v in p.items() if k!='variants'})
    return accepted
