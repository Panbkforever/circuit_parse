#!/usr/bin/env python3
"""十类器件实例分割评测：完整流程已保存结果的 P/R/F1 和 Mask mAP。

不评价端点、连接点或 T-shape，不运行 OCR、文本绑定、网表推理或 VLM。
GT 使用原图坐标系多边形；同类别实例一对一匹配，先最大化 TP 数，再最大化 IoU。
GT 外包络口径不等同于黑色笔画像素；使用过预测预标注的 GT 存在边界偏倚风险。
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import sys

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLASSES = ['arrow', 'capacitor', 'chip', 'ground', 'motor', 'resistor',
           'zener_diode', 'mov', 'fuse', 'inductor']
# 原始模型消融的基础阈值与当前流程默认值对齐；范围均为 0～1。
# conf 越高越易漏检；NMS IoU 越低去重越强。这不是逐类别后处理阈值。
MODEL_VALIDATION_CONF = 0.15
MODEL_VALIDATION_NMS_IOU = 0.45


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def box_from_points(points):
    a=np.asarray(points, dtype=float)
    if a.ndim!=2 or a.shape[1]!=2 or len(a)<3 or not np.isfinite(a).all():
        return None
    return [float(a[:,0].min()), float(a[:,1].min()), float(a[:,0].max()), float(a[:,1].max())]


def box_iou(a, b):
    if a is None or b is None:
        return 0.0
    inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    union=max(0,a[2]-a[0])*max(0,a[3]-a[1])+max(0,b[2]-b[0])*max(0,b[3]-b[1])-inter
    return inter/union if union>0 else 0.0


def raster_polygon(points, width, height):
    """按原图像素栅格填充局部多边形；四舍五入，边界包含在区域中。

    局部掩码避免为小箭头分配整张图；空/非法预测不退化成矩形，仍计入 FP。
    完整流程的工作点指标与 AP 均使用此原图栅格口径。
    """
    box=box_from_points(points)
    if box is None:
        return None
    a=np.rint(np.asarray(points)).astype(np.int32)
    a[:,0]=np.clip(a[:,0],0,width-1);a[:,1]=np.clip(a[:,1],0,height-1)
    if len(np.unique(a,axis=0))<3 or abs(cv2.contourArea(a))==0:
        return None
    x0,y0=a.min(axis=0);x1,y1=a.max(axis=0)+1
    mask=np.zeros((y1-y0,x1-x0),dtype=np.uint8)
    cv2.fillPoly(mask,[a-[x0,y0]],1)
    return {'mask':mask,'box':(int(x0),int(y0),int(x1),int(y1)), 'area':int(mask.sum())}


def mask_iou(a,b):
    if a is None or b is None:
        return 0.0
    ax,ay,ar,ab=a['box'];bx,by,br,bb=b['box']
    x,y,r,d=max(ax,bx),max(ay,by),min(ar,br),min(ab,bb)
    if r<=x or d<=y:
        return 0.0
    inter=int(np.count_nonzero(a['mask'][y-ay:d-ay,x-ax:r-ax] & b['mask'][y-by:d-by,x-bx:r-bx]))
    return inter/(a['area']+b['area']-inter)


def match_instances(ious, gt_classes, pred_classes, threshold):
    """同类别硬约束、一对一、最大 TP 优先，避免贪心匹配制造额外漏检。

    每条有效边收益 K+IoU，K=min(G,P)+1，大于全部 IoU 次级收益可能差值。
    为每个 GT 提供虚拟未匹配列，禁止强配低于阈值的预测。
    """
    g,p=ious.shape
    if not g or not p:
        return []
    same=np.asarray(gt_classes)[:,None]==np.asarray(pred_classes)[None,:]
    valid=(ious>=threshold)&same
    score=np.zeros((g,p+g),dtype=float)
    score[:,:p]=np.where(valid,min(g,p)+1+ious,-1)
    rows,cols=linear_sum_assignment(score,maximize=True)
    return [(int(i),int(j),float(ious[i,j])) for i,j in zip(rows,cols) if j<p and valid[i,j]]


def metrics(tp,fp,fn):
    # 无预测的精确率、无 GT 的召回率记为 null，不能用 100% 掩盖样本缺失。
    precision=tp/(tp+fp) if tp+fp else None
    recall=tp/(tp+fn) if tp+fn else None
    return {'tp':tp,'fp':fp,'fn':fn,'precision':precision,'recall':recall,
            'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None}


def load_gt(gt_root):
    manifest=json.loads((gt_root/'annotation_manifest.json').read_text(encoding='utf-8'))
    if (gt_root/'classes.txt').read_text().splitlines()!=CLASSES:
        raise ValueError('GT 类别顺序与十类定义不一致')
    seen=set();records=[]
    for r in manifest['records']:
        if r['name'] in seen:
            raise ValueError('重复 GT 图片: '+r['name'])
        seen.add(r['name'])
        image=gt_root/'images'/r['name']
        if hashlib.sha256(image.read_bytes()).hexdigest()!=r['sha256']:
            raise ValueError('图片 SHA256 与 GT 不一致: '+str(image))
        # 以可编辑的逐图 LabelMe 为评测真值，避免后续人工修改 JSON 后仍读旧清单坐标。
        data=json.loads((gt_root/'labelme'/f"{r['stem']}.json").read_text())
        if (data['imageWidth'],data['imageHeight'])!=(r['width'],r['height']):
            raise ValueError('GT 尺寸不一致: '+r['name'])
        objects=[]
        for i,s in enumerate(data['shapes']):
            if s['label'] not in CLASSES or s['shape_type']!='polygon':
                raise ValueError('GT 需要十类 polygon: '+r['name'])
            mask=raster_polygon(s['points'],r['width'],r['height'])
            if mask is None:
                raise ValueError('GT 多边形退化: '+r['name'])
            objects.append({'id':f'G{i+1:03d}','category':s['label'],'points':s['points'],
                            'bbox':box_from_points(s['points']),'mask':mask})
        records.append(dict(r,objects=objects))
    return records


def load_predictions(root, record, allow_missing):
    # 文本绑定的完整组件清单保存了分割轮廓；不用网表可能删改对象后的业务字段。
    path=root/record['stem']/'match'/'text_binding_result.json'
    if not path.exists():
        if allow_missing:
            return [],{'path':str(path),'missing':True,'excluded':{}},[]
        raise FileNotFoundError(f'缺少预测输出，不允许静默缩小分母: {path}')
    data=json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(data.get('components'),list):
        raise ValueError('不支持的预测结构: '+str(path))
    result=[];excluded=Counter();invalid=[]
    for i,row in enumerate(data['components']):
        raw=row.get('component')
        if not isinstance(raw,dict):
            raise ValueError('缺少 component: '+str(path))
        category=raw.get('category')
        if category not in CLASSES:
            excluded[str(category)]+=1
            continue
        points=raw.get('segmentation',[])
        mask=raster_polygon(points,record['width'],record['height'])
        box=raw.get('bbox')
        if not isinstance(box,(list,tuple)) or len(box)!=4 or not all(math.isfinite(float(v)) for v in box):
            box=box_from_points(points)
        obj={'id':f'P{i+1:03d}','category':category,'points':points,'bbox':box,
             'confidence':raw.get('conf'),'mask':mask}
        # AP 必须使用实际保存的分数排序，不能给缺失分数补 1 或用 GT 推算置信度。
        score=obj['confidence']
        if isinstance(score,bool) or not isinstance(score,(int,float)) or not math.isfinite(score) or not 0<=score<=1:
            raise ValueError(f'AP 需要有效的 conf（0～1）: {path}, {obj["id"]}')
        obj['confidence']=float(score)
        result.append(obj)
        if mask is None:
            invalid.append({'image':record['name'],'prediction_id':obj['id'],'type':'invalid_mask'})
    return result,{'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                   'missing':False,'excluded':dict(excluded)},invalid


def analyze_image(gt, pred):
    g,p=len(gt),len(pred)
    masks=np.zeros((g,p));boxes=np.zeros((g,p))
    for i,a in enumerate(gt):
        for j,b in enumerate(pred):
            masks[i,j]=mask_iou(a['mask'],b['mask']);boxes[i,j]=box_iou(a['bbox'],b['bbox'])
    gc=[o['category'] for o in gt];pc=[o['category'] for o in pred]
    mask_matches={str(t):match_instances(masks,gc,pc,t) for t in (.5,.75)}
    box_matches=match_instances(boxes,gc,pc,.5)
    # 平均 IoU/Dice 只针对同类 Box IoU>=0.5 的一对一定位匹配，避免只统计分割成功者。
    matched_ious=[float(masks[i,j]) for i,j,_ in box_matches]
    issues=[];pairs=mask_matches['0.5'];mg={i for i,_,_ in pairs};mp={j for _,j,_ in pairs}
    for side,objects,matched,matrix,bmatrix,others in [
        ('gt',gt,mg,masks,boxes,pred),('pred',pred,mp,masks.T,boxes.T,gt)]:
        for i,obj in enumerate(objects):
            if i in matched:
                continue
            best=int(matrix[i].argmax()) if others else None
            best_iou=float(matrix[i,best]) if best is not None else 0.0
            same=[j for j,o in enumerate(others) if o['category']==obj['category']]
            best_box=max((float(bmatrix[i,j]) for j in same),default=0.0)
            if side=='pred' and obj['mask'] is None:
                reason='invalid_mask'
            elif best_iou>=.5 and others[best]['category']!=obj['category']:
                reason='class_error'
            elif best_iou>=.5 and others[best]['category']==obj['category']:
                reason='duplicate_or_competing_instance'
            elif best_box>=.5:
                reason='mask_boundary_error'
            else:
                reason='missed_or_bad_localization' if side=='gt' else 'false_or_bad_localization'
            issues.append({'side':side,'id':obj['id'],'category':obj['category'],'reason':reason,
                           'best_mask_iou_any_class':best_iou,'best_same_class_box_iou':best_box,
                           'best_other_id':others[best]['id'] if best is not None else None})
    return {'mask_matches':mask_matches,'box_matches':box_matches,'localized_mask_ious':matched_ious,
            'mask_ious':masks,
            'issues':issues}


def interpolated_ap(tp_flags, gt_count):
    """按分数排序的 TP 序列计算 101 点插值 AP；漏检限制可达到的最大召回率。

    召回采样为 0、0.01、…、1；每点取不低于该召回率的最大精确率。
    无 GT 类别返回 null，不参与 mAP；有 GT 但无预测时 AP 为 0。
    """
    if not gt_count:
        return None
    if not len(tp_flags):
        return 0.0
    tp=np.cumsum(np.asarray(tp_flags,dtype=float))
    recall=tp/gt_count
    precision=tp/np.arange(1,len(tp)+1)
    envelope=np.maximum.accumulate(precision[::-1])[::-1]
    indices=np.searchsorted(recall,np.linspace(0,1,101),side='left')
    sampled=np.zeros(101)
    valid=indices<len(envelope)
    sampled[valid]=envelope[indices[valid]]
    return float(sampled.mean())


def pipeline_mask_ap(samples):
    """对最终保留的掩码计算类别宏平均 AP，不重新运行模型或 VLM。

    每类预测按原始 conf 降序，同分按图片/实例输入顺序稳定排序；每图每个
    IoU 阈值独立按置信度优先、一对一匹配尚未占用且 IoU 最大的同类 GT。
    阈值固定为 0.50～0.95、步长 0.05；不再施加 max_det 或分数过滤。
    已被完整流程删除的预测不恢复，其漏检保留在召回分母内。因此该 AP
    评价的是后处理系统输出，并非低阈值原始模型验证器的 mAP。
    """
    thresholds=[round(.5+.05*i,2) for i in range(10)]
    rows=[]
    for category in CLASSES:
        gt_indices={i:[j for j,o in enumerate(s['gt']) if o['category']==category]
                    for i,s in enumerate(samples)}
        count=sum(len(indices) for indices in gt_indices.values())
        predictions=[(float(o['confidence']),i,j) for i,s in enumerate(samples)
                     for j,o in enumerate(s['pred']) if o['category']==category]
        predictions.sort(key=lambda item:-item[0])
        aps=[]
        for threshold in thresholds:
            used={i:set() for i in range(len(samples))};flags=[]
            for _,i,j in predictions:
                matrix=samples[i]['analysis']['mask_ious']
                available=[g for g in gt_indices[i] if g not in used[i] and matrix[g,j]>=threshold]
                if available:
                    best=max(available,key=lambda g:matrix[g,j])
                    used[i].add(best);flags.append(True)
                else:
                    flags.append(False)
            aps.append(interpolated_ap(flags,count))
        rows.append({'category':category,'gt':count,'predictions':len(predictions),
                     'ap50':aps[0],'ap50_95':float(np.mean(aps)) if count else None,
                     'ap_by_iou':dict(zip(map(str,thresholds),aps))})
    valid=[row for row in rows if row['gt']]
    return {'map50':float(np.mean([r['ap50'] for r in valid])) if valid else None,
            'map50_95':float(np.mean([r['ap50_95'] for r in valid])) if valid else None,
            'classes':rows,'config':{'source':'saved_final_pipeline_components',
            'iou_thresholds':thresholds,'recall_samples':101,'max_det':None,
            'mask_coordinates':'original_image_pixels','matching':'confidence_order_greedy_max_iou',
            'class_average':'macro_over_classes_with_gt','score':'saved_component.conf',
            'note':'仅最终保留预测；不恢复已过滤候选，不等同于原始模型低阈值验证'}}


def aggregate(samples):
    result={'images':len(samples),'gt':sum(len(s['gt']) for s in samples),
            'predictions':sum(len(s['pred']) for s in samples),'classes':[]}
    for key,threshold in [('mask_iou50','0.5'),('mask_iou75','0.75'),('box_iou50',None)]:
        pairs=lambda s: s['analysis']['box_matches'] if threshold is None else s['analysis']['mask_matches'][threshold]
        tp=sum(len(pairs(s)) for s in samples)
        result[key]=metrics(tp,result['predictions']-tp,result['gt']-tp)
        result[key]['exact_images']=sum(len(pairs(s))==len(s['gt'])==len(s['pred']) for s in samples)
        result[key]['exact_image_rate']=result[key]['exact_images']/len(samples) if samples else None
    for name in CLASSES:
        g=sum(sum(o['category']==name for o in s['gt']) for s in samples)
        p=sum(sum(o['category']==name for o in s['pred']) for s in samples)
        row={'category':name,'gt':g,'predictions':p}
        for key,t in [('mask_iou50','0.5'),('mask_iou75','0.75'),('box_iou50',None)]:
            tp=sum(sum(s['gt'][i]['category']==name for i,_,_ in
                       (s['analysis']['box_matches'] if t is None else s['analysis']['mask_matches'][t])) for s in samples)
            row[key]=metrics(tp,p-tp,g-tp)
        values=[mask_iou(s['gt'][i]['mask'],s['pred'][j]['mask']) for s in samples
                for i,j,_ in s['analysis']['box_matches'] if s['gt'][i]['category']==name]
        row['localized_mask_iou_mean']=float(np.mean(values)) if values else None
        result['classes'].append(row)
    values=[v for s in samples for v in s['analysis']['localized_mask_ious']]
    result['localized_pairs']=len(values)
    result['localized_mask_iou_mean']=float(np.mean(values)) if values else None
    result['localized_dice_mean']=float(np.mean([2*v/(1+v) for v in values])) if values else None
    # 同类 Mask IoU>=0.5 匹配的 IoU 总和 / (TP+FP+FN)，漏检误检都受惩罚，不称 mIoU/PQ。
    m=result['mask_iou50'];union=m['tp']+m['fp']+m['fn']
    result['penalized_instance_iou']=sum(v for s in samples for _,_,v in s['analysis']['mask_matches']['0.5'])/union if union else None
    result['issue_counts']=dict(Counter(i['side']+':'+i['reason'] for s in samples for i in s['analysis']['issues']))
    result['pipeline_mask_ap']=pipeline_mask_ap(samples)
    return result


def save_visualization(sample, gt_root, output):
    r=sample['record'];im=cv2.imread(str(gt_root/'images'/r['name']))
    if im is None:
        raise ValueError('图片读取失败: '+r['name'])
    gtview=im.copy();predview=im.copy()
    pairs=sample['analysis']['mask_matches']['0.5'];mg={i for i,_,_ in pairs};mp={j for _,j,_ in pairs}
    for view,objects,matched in [(gtview,sample['gt'],mg),(predview,sample['pred'],mp)]:
        for i,obj in enumerate(objects):
            color=(0,150,0) if i in matched else ((0,150,255) if view is gtview else (0,0,255))
            points=np.rint(np.asarray(obj['points'])).astype(np.int32)
            if points.ndim==2 and points.shape[1]==2 and len(points)>=3:
                cv2.polylines(view,[points],True,color,1,cv2.LINE_AA)
                x,y=points[0]
                cv2.putText(view,obj['id']+':'+obj['category'],(int(x),max(10,int(y)-2)),
                            cv2.FONT_HERSHEY_SIMPLEX,.3,color,1,cv2.LINE_AA)
    canvas=np.full((im.shape[0]+44,im.shape[1]*2,3),255,np.uint8)
    canvas[44:,:im.shape[1]]=gtview;canvas[44:,im.shape[1]:]=predview
    cv2.putText(canvas,'GT (orange = FN)',(4,18),cv2.FONT_HERSHEY_SIMPLEX,.42,(0,0,0),1)
    cv2.putText(canvas,'PRED (red = FP; green = TP)',(im.shape[1]+4,18),cv2.FONT_HERSHEY_SIMPLEX,.42,(0,0,0),1)
    cv2.putText(canvas,'Same class, one-to-one Mask IoU >= 0.50',(4,36),cv2.FONT_HERSHEY_SIMPLEX,.37,(0,0,0),1)
    if not cv2.imwrite(str(output/f"{r['stem']}.png"),canvas):
        raise IOError('核查图保存失败')


def official_model_eval(args, records, subsets):
    """加载一次模型，分别在全集及候选去重集验证，不运行项目其它阶段。

    conf=0.15、NMS IoU=0.45 与当前流程默认基础推理阈值对齐。
    max_det=300 保持不变；仍不应用逐类别过滤、主要芯片筛选或 VLM。
    AP 仅基于达到 conf 的候选，不能解释为原始低阈值的完整 PR 曲线。
    """
    import torch
    import ultralytics
    from ultralytics import YOLO
    if args.device!='cpu' and not torch.cuda.is_available():
        raise RuntimeError('指定 GPU 但 CUDA 不可用')
    model=YOLO(str(args.model))
    if [model.names[i] for i in range(10)]!=CLASSES or len(model.names)!=10:
        raise ValueError('模型类别与 GT 不一致')
    dataset=args.output/'model_eval_dataset'
    (dataset/'images').mkdir(parents=True);(dataset/'labels').mkdir()
    # 单文件符号链接与独立标签目录使验证缓存只写新测评目录，不修改 GT。
    for r in records:
        (dataset/'images'/r['name']).symlink_to((args.gt/'images'/r['name']).resolve())
        # 从实际读取的 LabelMe GT 导出临时 YOLO 标签，避免两种 GT 格式后续编辑不同步。
        lines=[]
        for o in r['objects']:
            nums=[v/(r['width'] if i%2==0 else r['height'])
                  for i,v in enumerate([v for p in o['points'] for v in p])]
            lines.append(str(CLASSES.index(o['category']))+' '+' '.join(f'{v:.8f}' for v in nums))
        (dataset/'labels'/f"{r['stem']}.txt").write_text('\n'.join(lines)+'\n')
    results={}
    for name,samples in subsets.items():
        if not samples:
            continue
        list_path=dataset/f'{name}.txt'
        list_path.write_text('\n'.join(str(dataset/'images'/s['record']['name']) for s in samples)+'\n')
        yaml=dataset/f'{name}.yaml'
        yaml.write_text(f'path: {dataset.resolve()}\ntrain: {list_path.resolve()}\nval: {list_path.resolve()}\nnames:\n'
                        +''.join(f'  {i}: {c}\n' for i,c in enumerate(CLASSES)))
        val=model.val(data=str(yaml),imgsz=args.imgsz,batch=args.batch,device=args.device,workers=2,
                      conf=MODEL_VALIDATION_CONF,iou=MODEL_VALIDATION_NMS_IOU,max_det=300,plots=True,verbose=False,
                      project=str(args.output/'raw_model'),name=name,exist_ok=False)
        per_class=[]
        for kind,metric in [('box',val.box),('mask',val.seg)]:
            for index,cid in enumerate(metric.ap_class_index):
                per_class.append({'metric':kind,'category':CLASSES[int(cid)],
                                  'precision_best_f1':float(metric.p[index]),'recall_best_f1':float(metric.r[index]),
                                  'f1_best_f1':float(metric.f1[index]),
                                  'ap50':float(metric.ap50[index]),'ap50_95':float(metric.ap[index])})
        results[name]={'images':len(samples),'overall':{k:float(v) for k,v in val.results_dict.items()},
                       'mask_f1_macro_best_f1':float(np.mean(val.seg.f1)),
                       'classes':per_class,'speed_ms':{k:float(v) for k,v in val.speed.items()}}
        write_json(args.output/'raw_model'/f'{name}_metrics.json',results[name])
    results['config']={'model':str(args.model),'model_sha256':hashlib.sha256(args.model.read_bytes()).hexdigest(),
                       'ultralytics':ultralytics.__version__,'torch':torch.__version__,'device':args.device,
                       'imgsz':args.imgsz,'batch':args.batch,'conf':MODEL_VALIDATION_CONF,
                       'nms_iou':MODEL_VALIDATION_NMS_IOU,'max_det':300,
                       'cudnn':torch.backends.cudnn.version(),'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                       'environment':{k:os.environ.get(k) for k in ['LD_LIBRARY_PATH','OMP_NUM_THREADS','DISABLE_MODEL_SOURCE_CHECK']},
                       'precision_recall_operating_point':'验证器自动选择最佳 F1 工作点，不等于生产类别阈值'}
    return results


def fmt(v):
    return '—' if v is None else f'{100*v:.2f}%'


def write_model_only_report(args, results):
    """独立记录原始模型标准验证；不把已有完整流程预测混入该实验。"""
    rows=['# 原始器件分割模型测评\n',
          f'只运行分割模型与 Ultralytics 验证器，不读取完整流程预测，不执行项目类别阈值、主芯片筛选或 VLM 校验。基础 conf={MODEL_VALIDATION_CONF}，NMS IoU={MODEL_VALIDATION_NMS_IOU}，max_det=300。\n',
          '| 数据范围 | 图数 | Mask Precision | Mask Recall | Mask F1 | Mask mAP50 | Mask mAP50–95 |',
          '| --- | --- | --- | --- | --- | --- | --- |']
    for scope,r in results.items():
        if scope=='config':
            continue
        m=r['overall']
        rows.append(f"| {scope} | {r['images']} | {fmt(m.get('metrics/precision(M)'))} | {fmt(m.get('metrics/recall(M)'))} | {fmt(r['mask_f1_macro_best_f1'])} | {fmt(m.get('metrics/mAP50(M)'))} | {fmt(m.get('metrics/mAP50-95(M)'))} |")
    rows+=['\nPrecision/Recall/F1 是验证器在最佳平均 F1 工作点的类别宏平均；F1 先按类别计算再平均，不是平均 P/R 的调和平均。mAP 使用验证器口径。输入 imgsz、NMS IoU、conf、max_det 等配置记录于 raw_model_metrics.json。',
           '此结果与完整流程评测的 micro P/R/F1、原图掩码栅格化和 101 点系统 AP 口径不同，不能直接据两张表声称严格消融收益；正式比较应统一推理与评测设置。',
           'GT 来源及数据重复风险不变：参考预测预标注后视觉核查；候选子集只排除已知逐字节训练重复及批内重复，不能保证独立测试。']
    (args.output/'report.md').write_text('\n'.join(rows)+'\n',encoding='utf-8')


def write_report(args, results, per_images, raw_model):
    overlap_path=args.gt/'audit'/'dataset_overlap.json'
    overlap=json.loads(overlap_path.read_text()) if overlap_path.exists() else {}
    train_duplicates=overlap.get('split_counts',{}).get('train.txt')
    rows=['# 器件实例分割测评\n',
          '仅测十类器件；端点、连接点、T-shape 不计入。既有预测读取 `match/text_binding_result.json` 的 component 原始框/轮廓/类别，不重新做文本绑定或网表判断。工作点沿用既有输出的实际筛选；不在评测中调整阈值。\n',
          '## 当前流程输出：同类别、一对一实例匹配\n',
          '| 数据范围 | 图数 | GT / 预测 | Mask P@50 | Mask R@50 | Mask F1@50 | Mask mAP50 | Mask mAP50–95 | 完整图片@50 |',
          '| --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    for name,r in results.items():
        m=r['mask_iou50']
        ap=r['pipeline_mask_ap']
        rows.append(f"| {name} | {r['images']} | {r['gt']} / {r['predictions']} | {fmt(m['precision'])} | {fmt(m['recall'])} | {fmt(m['f1'])} | {fmt(ap['map50'])} | {fmt(ap['map50_95'])} | {m['exact_images']}/{r['images']} |")
    rows+=['\n完整图片指该图全部十类实例均同类 Mask IoU≥0.5 匹配且无多检，不是像素级完全相等，更不是网表完全复原。P/R/F1 是跨图累计的 micro 指标。\n',
           '五项主指标均基于同一份完整流程最终分割输出。AP 按保存的 conf 排序，使用原图 Mask IoU、101 点插值及同类别置信度优先匹配；mAP50–95 在 0.50～0.95、步长 0.05 上平均，再对有 GT 类别做宏平均。无 max_det 截断，不恢复被流程过滤的预测。P/R/F1 使用工作点最大匹配数量优先，匹配策略与 AP 不同；两者分别适用于固定输出计数和分数排序评价。该系统 AP 不是原始模型低阈值验证结果。\n',
           '## 全集分类结果\n','| 类别 | GT | 预测 | TP | FP | FN | Mask P@50 | Mask R@50 | Mask F1@50 | Mask AP50 | Mask AP50–95 |',
           '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    for r,ap in zip(results['all']['classes'],results['all']['pipeline_mask_ap']['classes']):
        m=r['mask_iou50']
        rows.append(f"| {r['category']} | {r['gt']} | {r['predictions']} | {m['tp']} | {m['fp']} | {m['fn']} | {fmt(m['precision'])} | {fmt(m['recall'])} | {fmt(m['f1'])} | {fmt(ap['ap50'])} | {fmt(ap['ap50_95'])} |")
    rows+=['\n## 轮廓质量与错误口径\n']
    for name,r in results.items():
        rows.append(f"- {name}：Mask F1@75 {fmt(r['mask_iou75']['f1'])}，Box F1@50 {fmt(r['box_iou50']['f1'])}。")
        rows.append(f"- {name}：同类 Box IoU≥0.5 定位匹配 {r['localized_pairs']} 对，平均 Mask IoU {fmt(r['localized_mask_iou_mean'])}，平均 Dice {fmt(r['localized_dice_mean'])}；含漏检/误检惩罚的实例 IoU {fmt(r['penalized_instance_iou'])}。")
    rows+=['\nMask 错误包含漏检、类别错误与边界偏差；Box 匹配不代表掩码合格。平均轮廓指标仅对定位匹配实例计算，漏检另由 Recall/F1 和惩罚指标反映。惩罚指标 = TP 的 IoU 总和/(TP+FP+FN)，不是标准 mIoU 或 PQ。\n',
           '错误自动诊断依据几何关系，只是定位线索，不是逐图人工裁定；一处类别错可能同时造成 GT FN 和预测 FP，两边不能相加当作独立错误器件数量。\n',
           '## 问题较多的图片（按 FP+FN）\n',
           '| 图片 | GT | 预测 | TP | FP | FN |', '| --- | --- | --- | --- | --- | --- |']
    for r in sorted(per_images,key=lambda r:(r['fp']+r['fn'],r['fn']),reverse=True)[:20]:
        rows.append(f"| {r['image']} | {r['gt']} | {r['predictions']} | {r['tp']} | {r['fp']} | {r['fn']} |")
    if raw_model:
        rows+=['\n## 原始分割模型：Ultralytics 标准验证\n',
               '| 数据范围 | Box mAP50 | Box mAP50–95 | Mask mAP50 | Mask mAP50–95 |',
               '| --- | --- | --- | --- | --- |']
        for name,r in raw_model.items():
            if name=='config':
                continue
            m=r['overall']
            rows.append(f"| {name} | {fmt(m.get('metrics/mAP50(B)'))} | {fmt(m.get('metrics/mAP50-95(B)'))} | {fmt(m.get('metrics/mAP50(M)'))} | {fmt(m.get('metrics/mAP50-95(M)'))} |")
        rows.append(f'\n原始模型验证单独加载模型一次，conf={MODEL_VALIDATION_CONF}、NMS IoU={MODEL_VALIDATION_NMS_IOU}；无项目类别过滤、主芯片保留或 arrow/ground VLM 纠正。mAP 是有 GT 类别的 macro 平均，与当前流程 micro F1 不能直接比较。模型设置详见 `raw_model_metrics.json`。')
    rows+=['\n## 数据与标注限制\n',
           f"all 包含 {results['all']['images']} 张图片；candidate_no_known_train_overlap 使用 GT 附带候选清单，已知训练集逐字节重复数量为 {train_duplicates if train_duplicates is not None else '未提供'}，排除并批内去重后剩 {results['candidate_no_known_train_overlap']['images']} 张。未排除裁剪、缩放或其它近重复，因此不能保证完全独立测试。",
           'GT 由预测预标注再视觉复核制作，部分轮廓保留预测几何，可能使边界指标偏乐观；不应称为独立盲标。小样本类别（例如保险丝、MOV 各 1 个）不具有稳定统计意义。',
           '边界是器件外包络，不是黑色笔画。报告不涉及 OCR、器件文本、引脚匹配、导线连通性或网表效果。\n',
           '逐图和逐类完整结果见 CSV/JSON，`visualizations/` 左图是真值、右图是预测：绿色 TP、橙色 FN、红色 FP。']
    (args.output/'report.md').write_text('\n'.join(rows)+'\n',encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gt',type=Path,default=PROJECT_ROOT/'Final/Final_Data/Data_gt/component_seg')
    parser.add_argument('--pred-root',type=Path,default=PROJECT_ROOT/'Final/Final_experiment')
    parser.add_argument('--output',type=Path,required=True,help='必须使用不存在的新目录，保护已完成实验')
    parser.add_argument('--allow-missing',action='store_true',help='缺失预测文件按全部漏检计入；默认报错而非忽略图片')
    model_mode=parser.add_mutually_exclusive_group()
    model_mode.add_argument('--run-model',action='store_true',help='额外运行原始分割模型标准 mAP 验证，加载一次模型')
    model_mode.add_argument('--model-only',action='store_true',help='只测原始分割模型，不读取完整流程预测，不调用 VLM')
    parser.add_argument('--model',type=Path,default=PROJECT_ROOT/'runs/yolo11_seg/stage1_960_clean318/weights/best.pt')
    parser.add_argument('--imgsz',type=int,default=960,help='模型验证输入长边尺寸，单位像素；沿用现有模型测评设置')
    parser.add_argument('--batch',type=int,default=8,help='仅模型验证批大小；显存不足时减小，不改变指标定义')
    parser.add_argument('--device',default='0',help='模型验证设备；默认 GPU 0，也可填 cpu')
    args=parser.parse_args()
    if args.output.exists():
        parser.error('输出目录已经存在，请使用一个新目录')
    records=load_gt(args.gt)
    candidate_file=args.gt/'candidate_eval_images.txt'
    candidate={Path(line.strip()).name for line in candidate_file.read_text().splitlines() if line.strip()}
    if not candidate or not candidate.issubset({r['name'] for r in records}):
        raise ValueError('候选评测清单为空或含未知图片')
    args.output.mkdir(parents=True)
    if args.model_only:
        # 模型模式只需要图片清单和 GT；完全不访问 --pred-root 或业务处理阶段。
        subsets={'all':[{'record':r} for r in records],
                 'candidate_no_known_train_overlap':[{'record':r} for r in records if r['name'] in candidate]}
        raw_model=official_model_eval(args,records,subsets)
        write_json(args.output/'raw_model_metrics.json',raw_model)
        write_model_only_report(args,raw_model)
        print('原始模型测评保存到: '+str(args.output),flush=True)
        return
    (args.output/'visualizations').mkdir()
    samples=[];per_images=[];source_audit=[];invalid=[]
    for index,r in enumerate(records,1):
        pred,audit,bad=load_predictions(args.pred_root,r,args.allow_missing)
        source_audit.append(dict(image=r['name'],**audit));invalid.extend(bad)
        analysis=analyze_image(r['objects'],pred)
        sample={'record':r,'gt':r['objects'],'pred':pred,'analysis':analysis};samples.append(sample)
        tp=len(analysis['mask_matches']['0.5']);row={'image':r['name'],'gt':len(r['objects']),
               'predictions':len(pred),**metrics(tp,len(pred)-tp,len(r['objects'])-tp),
               'candidate_eval':r['name'] in candidate,'issues':analysis['issues'],
               'mask_matches_50':analysis['mask_matches']['0.5'],
               'mask_matches_75':analysis['mask_matches']['0.75'],'box_matches_50':analysis['box_matches']}
        per_images.append(row);save_visualization(sample,args.gt,args.output/'visualizations')
        if index%20==0:
            print(f'工作点评测：{index}/{len(records)}',flush=True)
    subsets={'all':samples,'candidate_no_known_train_overlap':[s for s in samples if s['record']['name'] in candidate]}
    results={name:aggregate(items) for name,items in subsets.items()}
    write_json(args.output/'summary.json',results);write_json(args.output/'per_image.json',per_images)
    write_json(args.output/'input_audit.json',{'sources':source_audit,'invalid_masks':invalid,
               'gt_manifest_sha256':hashlib.sha256((args.gt/'annotation_manifest.json').read_bytes()).hexdigest(),
               'python':sys.version,'platform':platform.platform(),'numpy':np.__version__,'opencv':cv2.__version__,
               'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    with (args.output/'per_image.csv').open('w',newline='',encoding='utf-8-sig') as f:
        fields=['image','gt','predictions','tp','fp','fn','precision','recall','f1','candidate_eval']
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(per_images)
    with (args.output/'per_class.csv').open('w',newline='',encoding='utf-8-sig') as f:
        fields=['scope','category','gt','predictions','tp','fp','fn','precision','recall','f1','localized_mask_iou_mean','mask_ap50','mask_ap50_95']
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for scope,r in results.items():
            for c,ap in zip(r['classes'],r['pipeline_mask_ap']['classes']):
                writer.writerow({'scope':scope,'category':c['category'],'gt':c['gt'],'predictions':c['predictions'],
                                 **c['mask_iou50'],'localized_mask_iou_mean':c['localized_mask_iou_mean'],
                                 'mask_ap50':ap['ap50'],'mask_ap50_95':ap['ap50_95']})
    # 先保存工作点报告；模型验证失败时已完成结果仍可用，进程保持非零退出。
    write_report(args,results,per_images,None)
    if args.run_model:
        raw_model=official_model_eval(args,records,subsets)
        write_json(args.output/'raw_model_metrics.json',raw_model)
        write_report(args,results,per_images,raw_model)
    print(json.dumps({name:{k:r[k] for k in ['images','gt','predictions','mask_iou50','box_iou50','localized_mask_iou_mean','pipeline_mask_ap']}
                      for name,r in results.items()},ensure_ascii=False,indent=2),flush=True)
    print('测评保存到: '+str(args.output),flush=True)


if __name__=='__main__':
    main()
