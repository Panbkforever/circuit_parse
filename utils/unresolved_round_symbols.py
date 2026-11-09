"""Protect an unrecognized round source body from being traced as wire."""
import cv2
import numpy as np


def isolate_round_sources(output, source, protected, components):
    if source is None:return []
    from .chip_pin_pad_geometry import _lead
    ink=(source.min(2)<180) if source.ndim==3 else source<180
    contours,hierarchy=cv2.findContours(ink.astype(np.uint8),cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:return []
    records=[];height,width=ink.shape
    for contour,links in zip(contours,hierarchy[0]):
        child=int(links[2])
        if links[3]<0 or child<0:continue
        x,y,w,h=cv2.boundingRect(contour)
        perimeter=cv2.arcLength(contour,True)
        if (not 15<=min(w,h)<=60 or max(w,h)>1.25*min(w,h) or perimeter<=0
                or 4*np.pi*cv2.contourArea(contour)/perimeter**2<.82):continue
        # A disconnected, thin, elongated inner glyph distinguishes a source
        # from an empty terminal, connection dot or chip pin circle.
        glyph=contours[child];gx,gy,gw,gh=cv2.boundingRect(glyph)
        glyph_pixels=np.count_nonzero(ink[gy:gy+gh,gx:gx+gw])
        if (hierarchy[0][child][0]>=0 or hierarchy[0][child][2]>=0
                or min(gw,gh)<3 or not 1.3<=gw/gh<=4
                or not .015<=glyph_pixels/max(1,cv2.contourArea(contour))<=.15):continue
        if gx<=x+2 or gy<=y+2 or gx+gw>=x+w-2 or gy+gh>=y+h-2:continue
        box=[max(0,x-2),max(0,y-2),min(width-1,x+w+1),min(height-1,y+h+1)]
        if any(c.get('bbox') and max(0,min(box[2],c['bbox'][2])-max(box[0],c['bbox'][0]))
               *max(0,min(box[3],c['bbox'][3])-max(box[1],c['bbox'][1]))>0
               for c in components or [] if c.get('category') not in {'line','line_connector'}):continue
        leads={side:_lead(ink,box,side) for side in ('left','right','up','down')}
        sides={side for side,lead in leads.items() if lead}
        if sides not in ({'up','down'},{'left','right'}):continue
        if sides=={'up','down'} and abs(leads['up']['point'][0]-leads['down']['point'][0])>2:continue
        if sides=={'left','right'} and abs(leads['left']['point'][1]-leads['right']['point'][1])>2:continue
        x1,y1,x2,y2=box
        output[y1:y2+1,x1:x2+1]=255
        protected[y1:y2+1,x1:x2+1]=255
        records.append(dict(bbox=box,status='unresolved_round_source_body',
            source='closed_round_body_with_disconnected_inner_glyph_and_opposed_leads',
            glyph_bbox=[gx,gy,gx+gw,gy+gh],lead_evidence={s:leads[s] for s in sides},
            joins_external_leads=False))
    return records
