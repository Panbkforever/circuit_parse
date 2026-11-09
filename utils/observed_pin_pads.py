"""Read printed numbers and names in measured white pin blocks on gray chips."""
from collections import Counter
import re
import cv2
import numpy as np


def find_pin_blocks(image, chip_box):
    x1,y1,x2,y2=map(int,chip_box)
    x1,y1=max(0,x1),max(0,y1);x2,y2=min(image.shape[1],x2),min(image.shape[0],y2)
    if x2<=x1 or y2<=y1:return []
    roi=image[y1:y2,x1:x2];signal=roi.min(2) if roi.ndim==3 else roi
    # A white chip interior is a single large region and supplies no pin blocks.
    n,_,stats,_=cv2.connectedComponentsWithStats((signal>235).astype(np.uint8),8)
    blocks=[]
    for x,y,w,h,area in stats[1:]:
        if (min(w,h)<14 or max(w,h)>.3*min(x2-x1,y2-y1) or area<150
                or not .5<=w/h<=2.4 or area/(w*h)<.5):continue
        bx,by=int(x+x1),int(y+y1)
        center=((bx+w/2),(by+h/2));distances=dict(left=center[0]-x1,right=x2-center[0],up=center[1]-y1,down=y2-center[1])
        side=min(distances,key=distances.get)
        if distances[side]>.23*min(x2-x1,y2-y1):continue
        blocks.append(dict(bbox=[bx,by,int(bx+w),int(by+h)],side=side))
    if len(blocks)<4 or len({b['side'] for b in blocks})<2:return []
    return blocks


def row_crops(image, block):
    bx,by,x2,y2=block['bbox'];w,h=x2-bx,y2-by
    crop=image[by+3:y2-3,bx+3:x2-3];signal=crop.min(2) if crop.ndim==3 else crop
    ink=signal<205
    rows=np.flatnonzero(ink.any(1));groups=[]
    for row in rows:
        if not groups or row-groups[-1][-1]>max(2,h*.06):groups.append([int(row)])
        else:groups[-1].append(int(row))
    if len(groups)!=2:return []
    result=[]
    for group in groups:
        cols=np.flatnonzero(ink[group[0]:group[-1]+1].any(0))
        if not len(cols):return []
        xa,xb=max(0,int(cols[0])-2),min(crop.shape[1],int(cols[-1])+3)
        ya,yb=max(0,group[0]-2),min(crop.shape[0],group[-1]+3)
        gray=signal[ya:yb,xa:xb]
        if gray.size<8:return []
        variants=[gray,cv2.threshold(gray,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)[1]]
        result.append(dict(bbox=[bx+3+xa,by+3+ya,bx+3+xb,by+3+yb],
            variants=[cv2.cvtColor(cv2.resize(v,None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC),cv2.COLOR_GRAY2BGR) for v in variants]))
    return result


def recognize_pin_blocks(image, chip_box, recognizer, parse_result):
    blocks=find_pin_blocks(image,chip_box);pending=[];inputs=[]
    for block in blocks:
        rows=row_crops(image,block)
        if not rows:continue
        pending.append((block,rows,len(inputs)))
        inputs.extend(v for row in rows for v in row['variants'])
    if not inputs:return []
    predictions=[parse_result(r) for r in recognizer.predict(input=inputs,batch_size=16)]
    accepted=[]
    for block,rows,offset in pending:
        number_options=[(str(t).strip(),float(c)) for t,c in predictions[offset:offset+2]]
        number_options=[(t,c) for t,c in number_options if re.fullmatch(r'[1-9][0-9]{0,3}',t) and c>=.90]
        if not number_options:continue
        number,number_score=max(number_options,key=lambda q:q[1])
        if any(t!=number for t,c in number_options):continue
        names=[(re.sub(r'\s+','',str(t)).strip(),float(c)) for t,c in predictions[offset+2:offset+4]]
        names=[(t,c) for t,c in names if re.fullmatch(r'[A-Za-z][A-Za-z0-9_/.+()-]{1,30}',t) and c>=.70]
        if not names:continue
        name,name_score=max(names,key=lambda q:q[1])
        accepted.append(dict(block,number=int(number),name=name,number_bbox=rows[0]['bbox'],name_bbox=rows[1]['bbox'],
            number_score=number_score,name_score=name_score,original_variants=dict(number=predictions[offset:offset+2],name=predictions[offset+2:offset+4])))
    counts=Counter(p['number'] for p in accepted)
    return [p for p in accepted if counts[p['number']]==1]


def recover_observed_pin_blocks(processor,image,image_path,chip_boxes,accepted_results):
    if not chip_boxes:return []
    box=chip_boxes[0]
    if isinstance(box,dict):box=box.get('bbox',box.get('bbox_coords'))
    if not box or not find_pin_blocks(image,box):return []
    records=recognize_pin_blocks(image,box,processor._get_text_recognizer(),processor._recognizer_result_to_text)
    if not records:return []
    # Re-read text observations within that block. Keep unrelated original OCR.
    def inside(r,b):
        q=r.get('bbox_coords')
        if not q:return False
        return b[0]<=(q[0]+q[2])/2<=b[2] and b[1]<=(q[1]+q[3])/2<=b[3]
    completed=[]
    for record in records:
        replacements=[]
        for role,text,coordinate,score in [('number',str(record['number']),record['number_bbox'],record['number_score']),
                                          ('name',record['name'],record['name_bbox'],record['name_score'])]:
            polygon=processor._box_to_polygon(coordinate)
            result=processor._build_result(image_path=image_path,result_index=len(accepted_results)+1,text=text,score=score,
                polygon=polygon,mask_polygon=polygon,image_shape=image.shape,chip_boxes=chip_boxes)
            if result is None:break
            result.update(ocr_source='observed_pin_block',state='high-resolution',observed_pin_pad_bbox=record['bbox'],
                observed_pin_pad_role=role,observed_pin_pad_side=record['side'],observed_pin_pad_chip_bbox=list(box),
                observed_pin_pad_evidence=dict(number_score=record['number_score'],name_score=record['name_score'],
                    original_variants=record['original_variants']))
            replacements.append(result)
        if len(replacements)!=2:continue
        accepted_results[:]=[r for r in accepted_results if not inside(r,record['bbox'])]
        accepted_results.extend(replacements)
        completed.append(record)
    return completed
