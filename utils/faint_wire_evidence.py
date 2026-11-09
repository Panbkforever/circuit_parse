"""Normalize existing low-contrast straight ink; never fill a white gap."""
import cv2
import numpy as np


def normalize_cleaned_wire_input(wires, source, components=None):
    """Normalize only observed gray pixels still present after OCR cleanup.

    OCR boxes protect raw text in the first pass. After text erasure and
    evidence-based wire restoration, they must not suppress the restored
    wire's contrast. The original source must contain each changed pixel.
    """
    if source is None or wires is None:return wires, []
    normalized,mask,records=normalize_faint_wires(wires,components,[])
    if mask is None:return wires, []
    signal=source.min(2) if source.ndim==3 else source
    current=wires.min(2) if wires.ndim==3 else wires
    eligible=(mask>0)&(signal>=128)&(signal<205)&(current<205)
    output=wires.copy();output[eligible]=0
    return output,records


def normalize_faint_wires(source, components=None, texts=None):
    if source is None:
        return source, None, []
    signal=np.min(source,axis=2) if source.ndim==3 else source
    height,width=signal.shape
    protected=np.zeros(signal.shape,np.uint8)
    for component in components or []:
        if component.get('category') in {'line','line_connector'}:
            continue
        if len(component.get('segmentation') or [])>=3:
            cv2.fillPoly(protected,[np.array(component['segmentation'],np.int32)],255)
        elif component.get('bbox'):
            b=list(map(int,component['bbox']))
            cv2.rectangle(protected,(b[0],b[1]),(b[2],b[3]),255,-1)
    for text in texts or []:
        b=text.get('coord',text.get('bbox'))
        if b:
            b=list(map(int,b))
            cv2.rectangle(protected,(max(0,b[0]-1),max(0,b[1]-1)),
                          (min(width-1,b[2]+1),min(height-1,b[3]+1)),255,-1)
    ink=(signal<205).astype(np.uint8)
    accepted=np.zeros(signal.shape,np.uint8)
    records=[]
    for horizontal in (True,False):
        long=cv2.morphologyEx(ink,cv2.MORPH_OPEN,np.ones((1,15) if horizontal else (15,1),np.uint8))
        count,labels,stats,_=cv2.connectedComponentsWithStats(long,8)
        for index in range(1,count):
            x,y,w,h,_=stats[index]
            if (h if horizontal else w)>3:
                continue
            local=(labels[y:y+h,x:x+w]==index)&(protected[y:y+h,x:x+w]==0)
            values=signal[y:y+h,x:x+w][local]
            if len(values)<12 or not np.any(values>=128):
                continue
            # A near-white compression halo alone is not a conductor. Require
            # substantive contrast on at least twelve pixels of the same run.
            if np.count_nonzero(values<205)<12:
                continue
            # Normalize the darkest measured centre of each cross-section.
            # Existing black centres stay untouched, so antialias halos cannot
            # grow a normal black wire or change its junction thickness.
            pixels=np.zeros(local.shape,dtype=bool)
            patch=signal[y:y+h,x:x+w]
            section_states=[]
            for offset in range(w if horizontal else h):
                selection=local[:,offset] if horizontal else local[offset,:]
                vals=patch[:,offset] if horizontal else patch[offset,:]
                if not np.any(selection):
                    section_states.append(-1)
                    continue
                darkest=int(np.min(vals[selection]))
                section_states.append(0 if darkest<128 else 1)
                if not 128<=darkest<225:continue
                coordinates=np.flatnonzero(selection&(vals==darkest))
                center=int(coordinates[len(coordinates)//2])
                px,py=(x+offset,y+center) if horizontal else (x+center,y+offset)
                if horizontal:pixels[center,offset]=True
                else:pixels[offset,center]=True
            if np.count_nonzero(pixels)<12:
                # A short gray section between black parts of the same
                # measured narrow stroke is also real ink. Require three
                # black cross-sections on both sides; white gaps and halos
                # adjacent to an existing black centre cannot pass.
                supported=np.zeros_like(pixels)
                index=0
                while index<len(section_states):
                    if section_states[index]!=1:
                        index+=1;continue
                    end=index
                    while end<len(section_states) and section_states[end]==1:end+=1
                    if (end-index<=6 and index>=3 and end+3<=len(section_states)
                            and section_states[index-3:index]==[0]*3
                            and section_states[end:end+3]==[0]*3):
                        if horizontal:supported[:,index:end]=pixels[:,index:end]
                        else:supported[index:end,:]=pixels[index:end,:]
                    index=end
                pixels=supported
                if not np.any(pixels):continue
            accepted[y:y+h,x:x+w][pixels]=255
            records.append(dict(bbox=[int(x),int(y),int(x+w-1),int(y+h-1)],
                axis='horizontal' if horizontal else 'vertical',pixel_count=int(np.count_nonzero(pixels)),
                origin='original_low_contrast_straight_ink',fills_blank_pixels=False))
    output=source.copy()
    output[accepted>0]=0
    return output,accepted,records
