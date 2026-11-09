"""Exclude an observed alternating symbol stroke, without creating a device.



Require at least three alternating excursions and two collinear real leads.

Ordinary corners, one-hop crossing bridges and OCR strokes cannot qualify.

"""

import cv2

import numpy as np





def find_inline_zigzags(skeleton, graph, source, components=None, texts=None, exclusions=None):

    if source is None:

        return []

    height, width = skeleton.shape

    blocked = np.zeros(skeleton.shape, np.uint8)

    for c in components or []:

        if c.get('category') in {'line', 'line_connector'}:

            continue

        if len(c.get('segmentation') or []) >= 3:

            cv2.fillPoly(blocked, [np.array(c['segmentation'], np.int32)], 255)

        elif c.get('bbox'):

            b = list(map(int, c['bbox']))

            cv2.rectangle(blocked, (b[0], b[1]), (b[2], b[3]), 255, -1)

    component_mask=blocked.copy()
    for r in [*(texts or []), *(exclusions or [])]:

        b = r.get('coord', r.get('bbox'))

        if b:

            b = list(map(int, b))

            cv2.rectangle(blocked, (max(0,b[0]-1), max(0,b[1]-1)),

                          (min(width-1,b[2]+1), min(height-1,b[3]+1)), 255, -1)

    signal = np.min(source, axis=2) if source.ndim == 3 else source

    records = []

    for branch in graph['branches']:

        if branch['start_node'] == branch['end_node'] or len(branch['path']) < 20:

            continue

        path = np.asarray(branch['path'], np.int32)

        poly = cv2.approxPolyDP(path.reshape(-1,1,2), 2.0, False).reshape(-1,2)

        for start in range(1, len(poly)-4):

            for stop in range(start+4, min(len(poly)-1, start+12)):

                points = poly[start:stop+1]

                for axis in (0,1):

                    tangent = 1-axis

                    delta = int(points[-1,axis]-points[0,axis])

                    if not 10 <= abs(delta) <= 80 or abs(int(points[-1,tangent]-points[0,tangent])) > 2:

                        continue

                    direction = 1 if delta > 0 else -1

                    if np.any(np.diff(points[:,axis])*direction < 2):

                        continue

                    baseline = np.linspace(points[0,tangent], points[-1,tangent], len(points))

                    deviations = points[:,tangent]-baseline

                    peaks = deviations[1:-1]

                    if len(peaks)<3 or np.any(np.abs(peaks)<2) or np.any(peaks[:-1]*peaks[1:]>=0):

                        continue

                    if np.max(np.abs(peaks))>15 or np.max(np.abs(peaks))/np.min(np.abs(peaks))>2.5:

                        continue

                    gaps = np.abs(np.diff(points[:,axis]))

                    if np.max(gaps)/np.min(gaps)>3.5:

                        continue

                    # Both ends sit on the same actual straight conductor axis.

                    previous, first = poly[start-1], points[0]

                    last, following = points[-1], poly[stop+1]

                    if ((first[axis]-previous[axis])*direction<4

                            or (following[axis]-last[axis])*direction<4

                            or abs(int(previous[tangent]-first[tangent]))>1

                            or abs(int(following[tangent]-last[tangent]))>1):

                        continue

                    x1,y1=np.min(points,axis=0)-1

                    x2,y2=np.max(points,axis=0)+1

                    x1,y1=max(0,int(x1)),max(0,int(y1))

                    x2,y2=min(width-1,int(x2)),min(height-1,int(y2))

                    if np.any(blocked[y1:y2+1,x1:x2+1]):

                        continue

                    # Verify this measured stroke against raw ink, never an

                    # inferred repair path or a white gap between two wires.

                    indices=np.where(np.all(path==first,axis=1))[0]

                    ends=np.where(np.all(path==last,axis=1))[0]

                    if not len(indices) or not len(ends):

                        continue

                    trace=path[min(indices[0],ends[0]):max(indices[0],ends[0])+1]

                    support=[np.any(signal[max(0,y-1):min(height,y+2),max(0,x-1):min(width,x+2)]<180)

                             for x,y in trace]

                    if not support or np.mean(support)<.95:

                        continue

                    box=[x1,y1,x2,y2]

                    if any(max(x1,r['bbox'][0])<=min(x2,r['bbox'][2]) and

                           max(y1,r['bbox'][1])<=min(y2,r['bbox'][3]) for r in records):

                        continue

                    records.append(dict(bbox=box, axis='horizontal' if axis==0 else 'vertical',

                        origin='original_inline_alternating_stroke', device_category=None,

                        alternating_extrema=len(peaks), ink_support=float(np.mean(support)),

                        external_lead_points=[first.tolist(), last.tolist()]))

    _find_compact_profiles(signal,blocked,records,component_mask)
    return records


def _find_compact_profiles(signal,blocked,records,component_mask):
    """A small zigzag can be split by two-pixel skeleton corner spurs.

    Independently measure its original median ink profile between two long
    collinear stems. Every column must contain one narrow connected stroke;
    at least three regularly spaced alternating excursions are required.
    """
    for horizontal in (True,False):
        image=signal if horizontal else signal.T
        foreground=(image<180).astype(np.uint8)
        long=cv2.morphologyEx(foreground,cv2.MORPH_OPEN,np.ones((1,13),np.uint8))
        height,width=image.shape
        for row in np.flatnonzero(np.any(long,axis=1)):
            positions=np.flatnonzero(long[row])
            cuts=np.flatnonzero(np.diff(positions)>1)+1
            runs=[r for r in np.split(positions,cuts) if len(r)>=13]
            for left,right in zip(runs,runs[1:]):
                first,last=int(left[-1]),int(right[0])
                if not 10<=last-first<=64:continue
                low,high=max(0,row-8),min(height-1,row+8)
                profile=[]
                valid=True
                for column in range(first-2,last+3):
                    if not 0<=column<width:valid=False;break
                    pixels=np.flatnonzero(foreground[low:high+1,column])+low
                    if not len(pixels) or pixels[-1]-pixels[0]+1>8 or np.any(np.diff(pixels)>1):
                        valid=False;break
                    profile.append(float(np.median(pixels)))
                if not valid:continue
                profile=np.asarray(profile)
                if abs(profile[0]-profile[-1])>1.5:continue
                baseline=np.linspace(profile[0],profile[-1],len(profile))
                deviation=profile-baseline
                signs=np.sign(deviation)
                signs[np.abs(deviation)<1.5]=0
                groups=[]
                for offset,sign in enumerate(signs):
                    if not sign:continue
                    if not groups or groups[-1][0]!=sign:groups.append([sign,[offset]])
                    else:groups[-1][1].append(offset)
                if not 3<=len(groups)<=10:continue
                peaks=[max(indices,key=lambda i:abs(deviation[i])) for _,indices in groups]
                amplitude=np.abs(deviation[peaks])
                spacing=np.diff(peaks)
                if (amplitude.min()<1.5 or amplitude.max()>15 or amplitude.max()/amplitude.min()>2.5
                        or spacing.min()<2 or spacing.max()/spacing.min()>2.5):continue
                a,b=first,max(0,int(np.floor(profile.min()))-1)
                c,d=last,min(height-1,int(np.ceil(profile.max()))+1)
                box=[a,b,c,d] if horizontal else [b,a,d,c]
                x1,y1,x2,y2=box
                if np.any(component_mask[y1:y2+1,x1:x2+1]):continue
                text_fraction=float(np.mean(blocked[y1:y2+1,x1:x2+1]>0))
                if text_fraction>.25:continue
                if any(max(x1,r['bbox'][0])<=min(x2,r['bbox'][2]) and
                       max(y1,r['bbox'][1])<=min(y2,r['bbox'][3]) for r in records):continue
                records.append(dict(bbox=box,axis='horizontal' if horizontal else 'vertical',
                    origin='original_compact_alternating_profile',device_category=None,
                    alternating_extrema=len(groups),ink_support=1.,ocr_overlap_fraction=text_fraction,
                    evidence='two_long_collinear_stems_and_single_continuous_original_ink_profile'))

