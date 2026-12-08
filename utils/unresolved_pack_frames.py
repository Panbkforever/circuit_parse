"""Protect an observed battery-pack case when the upstream body was missed."""
import re
import cv2
import numpy as np


def guard_pack_frames(output,source,protected,components=None,texts=None):
    if source is None:return []
    labels={'+':[],'-':[]}
    for text in texts or []:
        value=re.sub(r'\s+','',str(text.get('text',''))).upper().replace('−','-').replace('–','-')
        box=text.get('coord',text.get('bbox'))
        if box and value in ('PACK+','PACK-'):labels[value[-1]].append(box)
    if not labels['+'] or not labels['-']:return []
    ink=(source.min(2)<180) if source.ndim==3 else source<180
    horizontal=cv2.morphologyEx(ink.astype(np.uint8),cv2.MORPH_OPEN,np.ones((1,20),np.uint8))
    _,_,stats,_=cv2.connectedComponentsWithStats(horizontal,8)
    bars=[tuple(map(int,s[:4])) for s in stats[1:] if 25<=s[2]<=120 and s[3]<=4]
    records=[];height,width=ink.shape
    for x,y,w,h in bars:
        for xx,yy,ww,hh in bars:
            if not 25<=yy-y<=120 or abs(x-xx)>3 or abs(x+w-xx-ww)>3:continue
            left=min(x,xx)-1;right=max(x+w,xx+ww)-1;top=y;bottom=yy+hh-1
            if not .25<=(right-left)/(bottom-top)<=4:continue
            # The case boundary is independently observed on all four sides.
            sides=[np.mean(np.any(ink[max(0,top-1):top+2,left:right+1],axis=0)),
                   np.mean(np.any(ink[bottom-1:min(height,bottom+2),left:right+1],axis=0)),
                   np.mean(np.any(ink[top:bottom+1,max(0,left-1):left+2],axis=1)),
                   np.mean(np.any(ink[top:bottom+1,right-1:min(width,right+2)],axis=1))]
            if min(sides)<.9:continue
            upper=[b for b in labels['+'] if left-8<(b[0]+b[2])/2<right+25 and -30<=(b[1]+b[3])/2-top<=12]
            lower=[b for b in labels['-'] if left-8<(b[0]+b[2])/2<right+25 and -12<=(b[1]+b[3])/2-bottom<=30]
            if not upper or not lower:continue
            box=[max(0,left-1),max(0,top-1),min(width-1,right+1),min(height-1,bottom+1)]
            if any(c.get('category') not in {'line','line_connector'} and (b:=c.get('bbox'))
                   and max(box[0],b[0])<min(box[2],b[2]) and max(box[1],b[1])<min(box[3],b[3]) for c in components or []):continue
            leads=[]
            # A multi-terminal body can have several leads on one face.
            # These witnesses only protect the body; they assign no pin IDs.
            for side in ('left','right','up','down'):
                horizontal=side in ('left','right');direction=-1 if side in ('left','up') else 1
                edge={'left':box[0],'right':box[2],'up':box[1],'down':box[3]}[side]
                lo,hi=(box[1]+3,box[3]-3) if horizontal else (box[0]+3,box[2]-3)
                values=[]
                for coordinate in range(lo,hi+1):
                    points=[(edge+direction*d,coordinate) if horizontal else (coordinate,edge+direction*d) for d in range(1,7)]
                    if all(0<=px<width and 0<=py<height and ink[py,px] for px,py in points):values.append(coordinate)
                bands=[]
                for coordinate in values:
                    if not bands or coordinate>bands[-1][-1]+1:bands.append([coordinate])
                    else:bands[-1].append(coordinate)
                leads.extend(dict(side=side,band=[b[0],b[-1]],outside_samples=6) for b in bands if len(b)<=4)
            if len({lead['side'] for lead in leads})<2:continue
            if any(max(box[0],r['bbox'][0])<min(box[2],r['bbox'][2]) and max(box[1],r['bbox'][1])<min(box[3],r['bbox'][3]) for r in records):continue
            x1,y1,x2,y2=box;output[y1:y2+1,x1:x2+1]=255;protected[y1:y2+1,x1:x2+1]=255
            records.append(dict(bbox=box,status='unresolved_pack_body',source='closed_case_with_printed_pack_terminal_labels',
                printed_labels=dict(positive=upper,negative=lower),frame_side_support=sides,
                external_leads=leads,joins_terminals=False))
    return records
