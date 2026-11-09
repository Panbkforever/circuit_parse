"""Require a consistent original ink corridor for an unlabelled chip contact."""
import numpy as np


def original_corridor(signal,start,end,transparent=(), measured_boundary=False):
    delta=np.asarray(end,float)-np.asarray(start,float)
    distance=float(np.linalg.norm(delta))
    if measured_boundary and distance>=3:
        # Segmentation may place its edge a few pixels inside the actual chip.
        # Snap only to a witnessed perpendicular body stroke, never over a gap.
        unit=delta/distance
        normal=np.array([-unit[1],unit[0]])
        height,width=signal.shape
        for inset in range(4):
            candidate=np.asarray(end,float)-unit*inset
            probe=np.rint(candidate+np.arange(-4,5)[:,None]*normal).astype(int)
            support=sum(0<=x<width and 0<=y<height and signal[y,x]<180 for x,y in probe)
            if support>=7:
                end=candidate
                delta=np.asarray(end,float)-np.asarray(start,float)
                distance=float(np.linalg.norm(delta))
                break
    steps=max(2,int(np.ceil(distance)))
    points=np.rint(np.linspace(start,end,steps+1)).astype(int)
    normal=np.array([-delta[1],delta[0]])/max(1.,distance)
    best=dict(supported=False,support=0.,max_empty_run=steps+1)
    height,width=signal.shape
    for offset in (-1,0,1):
        shift=np.rint(normal*offset).astype(int)
        samples=[]
        for x,y in points+shift:
            if any(b[0]<=x<=b[2] and b[1]<=y<=b[3] for b in transparent):continue
            samples.append(bool(0<=x<width and 0<=y<height and signal[y,x]<180))
        if len(samples)<3:continue
        longest=current=0
        for yes in samples:
            current=0 if yes else current+1
            longest=max(longest,current)
        support=float(np.mean(samples))
        decision=dict(supported=support>=.9 and longest<2,support=support,
                      max_empty_run=longest,fixed_perpendicular_offset=offset,sample_count=len(samples))
        if decision['supported']:return decision
        if support>best['support']:best=decision
    return best
