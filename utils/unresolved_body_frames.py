"""Guard a clearly observed unrecognized labelled body without classifying it."""
import cv2
import numpy as np


def guard_unresolved_frames(output,source,protected,components=None,texts=None):
    if source is None:return []
    ink=(np.min(source,axis=2) if source.ndim==3 else source)<180
    height,width=ink.shape
    contours,_=cv2.findContours(ink.astype(np.uint8)*255,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    records=[]
    for contour in contours:
        x,y,w,h=cv2.boundingRect(contour)
        if min(w,h)<45 or w*h<4000 or max(w,h)>1200:continue
        if not .2<w/h<5 or cv2.contourArea(contour)/max(1,(w-1)*(h-1))<.92:continue
        # A feedback wire around known devices is not another body. Never
        # override any recognized electrical symbol lying inside the frame.
        if any(c.get('category') not in {'line','line_connector'} and (b:=c.get('bbox'))
               and max(x,b[0])<min(x+w,b[2]) and max(y,b[1])<min(y+h,b[3]) for c in components or []):continue
        labels=[t for t in texts or [] if (b:=t.get('coord',t.get('bbox')))
                and x+3<(b[0]+b[2])/2<x+w-3 and y+3<(b[1]+b[3])/2<y+h-3]
        if len(labels)<3:continue
        if np.mean(ink[y+3:y+h-3,x+3:x+w-3])>.20:continue
        box=[max(0,x-2),max(0,y-2),min(width-1,x+w+1),min(height-1,y+h+1)]
        bx1,by1,bx2,by2=box
        # At least three distinct continuous leads, distributed over two
        # faces, distinguish a body from a caption or enclosing wire loop.
        leads=[]
        for side in ('left','right','up','down'):
            horizontal=side in ('left','right')
            edge={'left':bx1,'right':bx2,'up':by1,'down':by2}[side]
            direction=-1 if side in ('left','up') else 1
            lo,hi=(by1+5,by2-5) if horizontal else (bx1+5,bx2-5)
            rows=[]
            for row in range(lo,hi+1):
                points=[(edge+direction*d,row) if horizontal else (row,edge+direction*d) for d in range(1,7)]
                if all(0<=px<width and 0<=py<height and ink[py,px] for px,py in points):rows.append(row)
            bands=[]
            for row in rows:
                if not bands or row>bands[-1][-1]+1:bands.append([row])
                else:bands[-1].append(row)
            for band in bands:
                if len(band)<=4:leads.append(dict(side=side,coordinate=float(np.mean(band)),outside_samples=6))
        if len(leads)<3 or len({r['side'] for r in leads})<2:continue
        if any(max(bx1,r['bbox'][0])<=min(bx2,r['bbox'][2])
               and max(by1,r['bbox'][1])<=min(by2,r['bbox'][3]) for r in records):continue
        output[by1:by2+1,bx1:bx2+1]=255
        protected[by1:by2+1,bx1:bx2+1]=255
        records.append(dict(bbox=box,status='unresolved_symbol_region',
            source='original_closed_labelled_body_with_independent_leads',
            detected_category=None,source_text_count=len(labels),external_lead_witnesses=leads))
    return records
