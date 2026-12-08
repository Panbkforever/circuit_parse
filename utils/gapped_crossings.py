"""Recover the interrupted axis of explicit, undotted crossing-gap glyphs.

Two blank intervals around a continuous perpendicular wire denote a crossing,
not three disconnected wires. Require original and retained arms on all four
sides and exclude bodies/text. Junction reasoning still uses the original image
to keep the two axes electrically separate.
"""
import cv2
import numpy as np


def restore_gapped_crossings(output, source, blocked, texts=None, components=None):
    if source is None:
        return []
    original = (np.min(source,axis=2) if source.ndim==3 else source) < 180
    current = (np.min(output,axis=2) if output.ndim==3 else output) < 180
    forbidden = blocked > 0
    forbidden = forbidden.copy()
    for component in components or []:
        if component.get('category')!='line_connector':continue
        box=component.get('bbox')
        if box:
            x1,y1,x2,y2=map(int,box)
            cv2.rectangle(forbidden.view(np.uint8),(max(0,x1-1),max(0,y1-1)),
                          (min(output.shape[1]-1,x2+1),min(output.shape[0]-1,y2+1)),1,-1)
    for text in texts or []:
        box = text.get('coord',text.get('bbox'))
        if box:
            x1,y1,x2,y2=map(int,box)
            cv2.rectangle(forbidden.view(np.uint8),(max(0,x1-1),max(0,y1-1)),
                          (min(output.shape[1]-1,x2+1),min(output.shape[0]-1,y2+1)),1,-1)
    found=[]
    for transpose in (False,True):
        ink=original.T if transpose else original
        kept=current.T if transpose else current
        denied=forbidden.T if transpose else forbidden
        hh,ww=ink.shape
        for row in range(8,hh-8):
            indices=np.flatnonzero(ink[row])
            if not len(indices):continue
            splits=np.where(np.diff(indices)>1)[0]+1
            runs=np.split(indices,splits)
            for left,center,right in zip(runs,runs[1:],runs[2:]):
                if len(left)<5 or len(right)<5 or not 1<=len(center)<=4:continue
                a,b=int(left[-1]),int(right[0])
                if not (2<=int(center[0])-a-1<=8 and 2<=b-int(center[-1])-1<=8):continue
                middle=int(round(float(np.mean(center))))
                reach=max(7,(b-a)//2+2)
                if row-reach<0 or row+reach>=hh:continue
                # No dot or shoulder: the perpendicular stroke remains narrow
                # at the crossing, and continues through the full gap neighborhood.
                if not np.all(ink[row-reach:row+reach+1,middle]):continue
                if not np.all(kept[row-reach:row+reach+1,middle]):continue
                if np.any(denied[row-1:row+2,a:b+1]):continue
                if not (np.all(kept[row,a-3:a+1]) and np.all(kept[row,b:b+4])):continue
                point=[row,middle] if transpose else [middle,row]
                if any(np.linalg.norm(np.asarray(point)-p['center'])<5 for p in found):continue
                start=[row,a] if transpose else [a,row]
                end=[row,b] if transpose else [b,row]
                cv2.line(output,tuple(start),tuple(end),(0,0,0) if output.ndim==3 else 0,1)
                found.append(dict(center=point,start=start,end=end,
                                  interrupted_axis='vertical' if transpose else 'horizontal',
                                  origin='original_undotted_double_gap_crossing'))
    return found
