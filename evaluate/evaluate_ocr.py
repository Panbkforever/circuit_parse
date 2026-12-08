"""按独立 GT 评测初始及最终 OCR，记录检测、识别和端到端结果。"""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
import re
import unicodedata
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


def normalize_text(value, mode='basic', ignore_case=True):
    """默认忽略下划线与大小写，不把 O/0、名称或编号误识别按语义修正。"""
    text=str(value or '')
    if mode=='basic':
        text=unicodedata.normalize('NFKC',text)
        text=text.replace('µ','μ')
        text=text.translate(str.maketrans({symbol:'-' for symbol in '−–—‐‑﹣－'}))
        text=re.sub(r'[\s_]','',text)
    if ignore_case:
        text=text.casefold()
    return text


def read_box(row):
    """读取原图坐标框，拒绝不合法坐标而不悄悄丢弃候选。"""
    bbox=row.get('bbox',row.get('bbox_coords'))
    if bbox is None and row.get('polygon'):
        points=row['polygon'];bbox=[min(p[0] for p in points),min(p[1] for p in points),
                                   max(p[0] for p in points),max(p[1] for p in points)]
    if bbox is None or len(bbox)!=4:
        raise ValueError('缺少合法文本框：'+str(row.get('id',row.get('index',''))))
    bbox=list(map(float,bbox))
    if not all(math.isfinite(v) for v in bbox) or bbox[2]<=bbox[0] or bbox[3]<=bbox[1]:
        raise ValueError('文本框无效：'+str(bbox))
    return bbox


def intersection(a,b):
    """计算两个矩形的交集面积。"""
    return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))


def area(box):
    """计算矩形面积。"""
    return (box[2]-box[0])*(box[3]-box[1])


def box_iou(a,b):
    """使用原图矩形框计算 IoU。"""
    overlap=intersection(a,b)
    return overlap/(area(a)+area(b)-overlap)


def best_assignment(overlaps, eligible):
    """先最大化一对一匹配数量，再最大化总 IoU，禁止重复使用同一个框。"""
    n,m=overlaps.shape
    if n==0 or m==0:
        return []
    bonus=min(n,m)+1
    weights=np.where(eligible,bonus+overlaps,0.0)
    rows,cols=linear_sum_assignment(-weights)
    return [(int(i),int(j),float(overlaps[i,j])) for i,j in zip(rows,cols) if eligible[i,j]]


def edit_distance(a,b):
    """计算 Unicode 字符的编辑距离，保留插入、删除和替换造成的误差。"""
    previous=list(range(len(b)+1))
    for i,ca in enumerate(a,1):
        current=[i]
        for j,cb in enumerate(b,1):
            current.append(min(current[-1]+1,previous[j]+1,previous[j-1]+(ca!=cb)))
        previous=current
    return previous[-1]


def prf(tp,fp,fn):
    """计算微平均精确率、召回率与 F1；分母为零时保留明确的约定。"""
    precision=tp/(tp+fp) if tp+fp else 0.0
    recall=tp/(tp+fn) if tp+fn else 0.0
    return {'tp':tp,'fp':fp,'fn':fn,'precision':precision,'recall':recall,
            'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.0}


def evaluate_rows(gt_rows,pred_rows,iou_threshold=0.5,text_mode='basic',ignore_case=True,ignore_overlap=0.5):
    """几何匹配与端到端匹配分别计算；识别准确率只统计已匹配的文字框。"""
    gt=[];ignored=[]
    for index,row in enumerate(gt_rows):
        item={'id':str(row.get('id',index+1)),'text':str(row.get('text','')),'bbox':read_box(row)}
        (ignored if row.get('ignore',False) else gt).append(item)
    preds=[];ignored_pred=[]
    for index,row in enumerate(pred_rows):
        item={'id':str(row.get('box_id',row.get('id',row.get('index',index+1)))),
              'text':str(row.get('text',row.get('extracted_content','')) or ''),'bbox':read_box(row),
              'score':row.get('score',row.get('confidence')),'ocr_source':row.get('ocr_source','')}
        overlaps_valid=any(box_iou(item['bbox'],g['bbox'])>=iou_threshold for g in gt)
        if not overlaps_valid and any(intersection(item['bbox'],g['bbox'])/area(item['bbox'])>=ignore_overlap for g in ignored):
            ignored_pred.append(item)
        else:
            preds.append(item)
    n,m=len(gt),len(preds)
    overlaps=np.zeros((n,m),dtype=float)
    for i,g in enumerate(gt):
        for j,p in enumerate(preds):
            overlaps[i,j]=box_iou(g['bbox'],p['bbox'])
    gtexts=[normalize_text(g['text'],text_mode,ignore_case) for g in gt]
    ptexts=[normalize_text(p['text'],text_mode,ignore_case) for p in preds]
    eligible=overlaps>=iou_threshold
    pairs=best_assignment(overlaps,eligible)
    text_equal=np.zeros((n,m),dtype=bool)
    for i,a in enumerate(gtexts):
        for j,b in enumerate(ptexts):
            text_equal[i,j]=bool(a) and a==b
    e2e_pairs=best_assignment(overlaps,eligible & text_equal)
    casefold_equal=np.zeros((n,m),dtype=bool)
    for i,g in enumerate(gt):
        for j,p in enumerate(preds):
            a=normalize_text(g['text'],text_mode,True);b=normalize_text(p['text'],text_mode,True)
            casefold_equal[i,j]=bool(a) and a==b
    casefold_pairs=best_assignment(overlaps,eligible & casefold_equal)
    matched_g={i for i,j,v in pairs};matched_p={j for i,j,v in pairs}
    exact=sum(gtexts[i]==ptexts[j] for i,j,v in pairs)
    literal=sum(gt[i]['text']==preds[j]['text'] for i,j,v in pairs)
    edits=sum(edit_distance(gtexts[i],ptexts[j]) for i,j,v in pairs)
    matched_chars=sum(len(gtexts[i]) for i,j,v in pairs)
    errors=[];matches=[]
    for i,j,v in pairs:
        record={'gt':gt[i],'prediction':preds[j],'iou':v,
                'gt_comparison_text':gtexts[i],'prediction_comparison_text':ptexts[j],
                'correct':gtexts[i]==ptexts[j],'edit_distance':edit_distance(gtexts[i],ptexts[j])}
        matches.append(record)
        if not record['correct']:
            errors.append({'type':'recognition_error',**record})
    def related(box,rows):
        # 仅作错误诊断，不用包含关系代替严格 IoU 或提高正式得分。
        candidates=[]
        for row in rows:
            v=box_iou(box,row['bbox']);inside=intersection(box,row['bbox'])/min(area(box),area(row['bbox']))
            ratio=max(area(box),area(row['bbox']))/min(area(box),area(row['bbox']))
            if v>=0.1 or (inside>=0.8 and ratio<=20):
                candidates.append({'id':row['id'],'text':row['text'],'bbox':row['bbox'],'iou':v,'intersection_over_smaller':inside})
        return sorted(candidates,key=lambda row:row['iou'],reverse=True)
    for i,g in enumerate(gt):
        if i not in matched_g:
            neighbors=related(g['bbox'],preds)
            errors.append({'type':'missed_gt','gt':g,'overlapping_predictions':neighbors,
                           'same_text_nearby':any(normalize_text(p['text'],text_mode,ignore_case)==gtexts[i] for p in neighbors)})
    for j,p in enumerate(preds):
        if j not in matched_p:
            errors.append({'type':'extra_prediction','prediction':p,'overlapping_gt':related(p['bbox'],gt)})
    return {'counts':{'gt':n,'predictions':m,'ignored_gt':len(ignored),'ignored_predictions':len(ignored_pred),
                      'matched':len(pairs),'correct_text':exact,'literal_exact_text':literal,
                      'matched_gt_characters':matched_chars,'matched_character_edits':edits,
                      'e2e_tp':len(e2e_pairs),'casefold_e2e_tp':len(casefold_pairs)},
            'detection':prf(len(pairs),m-len(pairs),n-len(pairs)),
            'recognition':{'matched_exact_accuracy':exact/len(pairs) if pairs else None,
                           'matched_literal_accuracy':literal/len(pairs) if pairs else None,
                           'matched_cer':edits/matched_chars if matched_chars else None},
            'end_to_end':prf(len(e2e_pairs),m-len(e2e_pairs),n-len(e2e_pairs)),
            'case_insensitive_end_to_end':prf(len(casefold_pairs),m-len(casefold_pairs),n-len(casefold_pairs)),
            'exact_image':len(e2e_pairs)==n==m,'matches':matches,'errors':errors}


def aggregate(records):
    """按框数量汇总，另给整图完全正确数量，避免用图均值冒充总体指标。"""
    keys=['gt','predictions','ignored_gt','ignored_predictions','matched','correct_text','literal_exact_text',
          'matched_gt_characters','matched_character_edits','e2e_tp','casefold_e2e_tp']
    c={key:sum(record['counts'][key] for record in records) for key in keys}
    return {'image_count':len(records),'counts':c,
            'detection':prf(c['matched'],c['predictions']-c['matched'],c['gt']-c['matched']),
            'recognition':{'matched_exact_accuracy':c['correct_text']/c['matched'] if c['matched'] else None,
                           'matched_literal_accuracy':c['literal_exact_text']/c['matched'] if c['matched'] else None,
                           'matched_cer':c['matched_character_edits']/c['matched_gt_characters'] if c['matched_gt_characters'] else None},
            'end_to_end':prf(c['e2e_tp'],c['predictions']-c['e2e_tp'],c['gt']-c['e2e_tp']),
            'case_insensitive_end_to_end':prf(c['casefold_e2e_tp'],c['predictions']-c['casefold_e2e_tp'],c['gt']-c['casefold_e2e_tp']),
            'exact_images':sum(record['exact_image'] for record in records),
            'error_breakdown':{'recognition_errors':c['matched']-c['correct_text'],
                               'missed_gt':c['gt']-c['matched'],'extra_predictions':c['predictions']-c['matched'],
                               'missed_gt_with_same_text_nearby':sum(e.get('same_text_nearby',False) for record in records for e in record['errors'] if e['type']=='missed_gt')}}


def load_stage(payload,stage):
    """明确读取最终或初始字段，缺少 final_results 时禁止退回初始结果。"""
    key='final_results' if stage=='final' else 'detections'
    if key not in payload or not isinstance(payload[key],list):
        raise ValueError('OCR JSON 缺少列表字段：'+key)
    return payload[key]


def percentage(value):
    """把比例转换为报告中的百分数，缺失数据保留为空。"""
    return '无匹配框' if value is None else f'{value*100:.2f}%'




def edit_operation_counts(reference,prediction):
    """回溯最小字符编辑路径，分别记录替换、删除和插入；同代价优先替换。"""
    n,m=len(reference),len(prediction)
    costs=[list(range(m+1))]+[[i]+[0]*m for i in range(1,n+1)]
    for i in range(1,n+1):
        for j in range(1,m+1):
            costs[i][j]=min(costs[i-1][j]+1,costs[i][j-1]+1,
                            costs[i-1][j-1]+(reference[i-1]!=prediction[j-1]))
    i,j=n,m;substitutions=deletions=insertions=0
    while i or j:
        if i and j and reference[i-1]==prediction[j-1] and costs[i][j]==costs[i-1][j-1]:
            i-=1;j-=1
        elif i and j and costs[i][j]==costs[i-1][j-1]+1:
            substitutions+=1;i-=1;j-=1
        elif i and costs[i][j]==costs[i-1][j]+1:
            deletions+=1;i-=1
        else:
            insertions+=1;j-=1
    return {'substitutions':substitutions,'deletions':deletions,'insertions':insertions,
            'character_edits':costs[n][m]}


def content_cer(gt,predictions):
    """无序条目先匹配相同文本，余项按最小总编辑代价对齐，完整计入漏字和多字。"""
    gt_characters=sum(len(text)*count for text,count in gt.items())
    prediction_characters=sum(len(text)*count for text,count in predictions.items())
    common=gt & predictions
    remaining_gt=sorted((gt-common).elements())
    remaining_predictions=sorted((predictions-common).elements())
    n,m=len(remaining_gt),len(remaining_predictions)
    pairs=[]
    if n and m:
        costs=np.zeros((n,m),dtype=np.int64)
        for i,reference in enumerate(remaining_gt):
            for j,prediction in enumerate(remaining_predictions):
                # 配对后的编辑代价减去原本整条删除与插入的代价，避免偏向匹配短文本。
                costs[i,j]=edit_distance(reference,prediction)-len(reference)-len(prediction)
        rows,columns=linear_sum_assignment(costs)
        pairs=list(zip(map(int,rows),map(int,columns)))
    matched_gt={i for i,j in pairs};matched_predictions={j for i,j in pairs}
    totals={'substitutions':0,'deletions':0,'insertions':0,'character_edits':0}
    alignment=[]
    def record(reference,prediction):
        counts=edit_operation_counts(reference,prediction)
        for key in totals:
            totals[key]+=counts[key]
        alignment.append({'gt_text':reference,'prediction_text':prediction,**counts})
    for i,j in pairs:
        record(remaining_gt[i],remaining_predictions[j])
    for i,reference in enumerate(remaining_gt):
        if i not in matched_gt:
            record(reference,'')
    for j,prediction in enumerate(remaining_predictions):
        if j not in matched_predictions:
            record('',prediction)
    return {'rate':totals['character_edits']/gt_characters if gt_characters else None,
            'gt_characters':gt_characters,'prediction_characters':prediction_characters,**totals},alignment


def evaluate_content_rows(gt_rows,pred_rows,text_mode='basic',ignore_case=True):
    """只核对文本及出现次数，不读取坐标、不考虑顺序，不把重复内容合并成集合。"""
    gt=Counter(normalize_text(row.get('text',''),text_mode,ignore_case)
               for row in gt_rows if not row.get('ignore',False))
    predictions=Counter(normalize_text(row.get('text',row.get('extracted_content','')),text_mode,ignore_case)
                        for row in pred_rows)
    correct=gt & predictions
    missing=gt-predictions;extra=predictions-gt
    n=sum(gt.values());m=sum(predictions.values());tp=sum(correct.values())
    cer,cer_alignment=content_cer(gt,predictions)
    return {'cer':cer,'cer_alignment':cer_alignment,'counts':{'gt':n,'predictions':m,'correct_text':tp},
            'content':prf(tp,m-tp,n-tp),'exact_image':gt==predictions,
            'missing_texts':dict(sorted(missing.items())),
            'extra_texts':dict(sorted(extra.items()))}


def aggregate_content(records):
    """汇总纯内容的微平均指标和整图完全正确率。"""
    counts={key:sum(record['counts'][key] for record in records)
            for key in ['gt','predictions','correct_text']}
    n=len(records);exact=sum(record['exact_image'] for record in records)
    char_keys=['gt_characters','prediction_characters','substitutions','deletions','insertions','character_edits']
    char_counts={key:sum(record['cer'][key] for record in records) for key in char_keys}
    cer={'rate':char_counts['character_edits']/char_counts['gt_characters'] if char_counts['gt_characters'] else None,**char_counts}
    return {'image_count':n,'counts':counts,'cer':cer,
            'content':prf(counts['correct_text'],counts['predictions']-counts['correct_text'],
                          counts['gt']-counts['correct_text']),
            'exact_images':exact,'exact_image_rate':exact/n if n else None}


def run_content_evaluation(args):
    """离线评测纯文字内容，缺少结果时明确报错，不使用文本框或几何匹配。"""
    gt_root=Path(args.gt_root);prediction_root=Path(args.prediction_root);out=Path(args.output_dir)
    stages=list(dict.fromkeys(args.stages));inputs=[];problems=[]
    for file in sorted(gt_root.glob('*.json')):
        data=json.loads(file.read_text(encoding='utf-8-sig'))
        if not isinstance(data,dict) or 'texts' not in data or 'image' not in data:
            continue
        image=data['image'];pred=prediction_root/Path(image).stem/'ocr/ocr_results.json'
        try:
            if not pred.exists():
                raise ValueError('缺少预测：'+str(pred))
            payload=json.loads(pred.read_text(encoding='utf-8-sig'))
            if payload.get('image') and Path(payload['image']).name!=Path(image).name:
                raise ValueError('预测图片名与 GT 不一致')
            stage_rows={stage:load_stage(payload,stage) for stage in stages}
            if args.image_root:
                original=Path(args.image_root)/image
                if not original.exists():
                    raise ValueError('原图不存在：'+str(original))
                if data.get('image_sha256') and hashlib.sha256(original.read_bytes()).hexdigest()!=data['image_sha256']:
                    raise ValueError('原图版本与 GT 不一致')
            inputs.append((file,data,pred,stage_rows))
        except ValueError as exc:
            problems.append(image+'：'+str(exc))
    if problems:
        raise SystemExit('测评输入不完整：\n'+'\n'.join(problems))
    if not inputs:
        raise SystemExit('未找到 OCR GT')
    out.mkdir(parents=True,exist_ok=True)
    snapshots=out/'gt_snapshot';snapshots.mkdir(exist_ok=True)
    details=out/'per_image';details.mkdir(exist_ok=True)
    records={stage:[] for stage in stages};unique_records={stage:[] for stage in stages}
    casefold_records={stage:[] for stage in stages};seen=set();table=[]
    exact_names={stage:[] for stage in stages};gt_hash=hashlib.sha256();prediction_hash=hashlib.sha256()
    with (out/'errors.jsonl').open('w',encoding='utf-8') as error_file:
        for file,data,pred,stage_rows in inputs:
            image=data['image'];digest=data.get('image_sha256') or image
            unique=digest not in seen;seen.add(digest)
            gt_bytes=file.read_bytes();(snapshots/file.name).write_bytes(gt_bytes)
            gt_hash.update(file.name.encode());gt_hash.update(gt_bytes)
            prediction_hash.update(image.encode());prediction_hash.update(pred.read_bytes())
            detail={'image':image,'gt_file':str(file),'prediction_file':str(pred),'stages':{}}
            for stage in stages:
                result=evaluate_content_rows(data['texts'],stage_rows[stage],args.text_mode,args.ignore_case)
                records[stage].append(result);detail['stages'][stage]=result
                casefold_records[stage].append(evaluate_content_rows(data['texts'],stage_rows[stage],args.text_mode,True))
                if unique:
                    unique_records[stage].append(result)
                if result['exact_image']:
                    exact_names[stage].append(image)
                counts=result['counts'];metric=result['content']
                table.append({'image':image,'stage':stage,'gt_count':counts['gt'],
                    'prediction_count':counts['predictions'],'correct_text':counts['correct_text'],
                    'missing_count':metric['fn'],'extra_count':metric['fp'],
                    'precision':metric['precision'],'recall':metric['recall'],'f1':metric['f1'],
                    'cer':result['cer']['rate'],'gt_characters':result['cer']['gt_characters'],
                    'character_edits':result['cer']['character_edits'],
                    'substitutions':result['cer']['substitutions'],'deletions':result['cer']['deletions'],
                    'insertions':result['cer']['insertions'],'exact_image':result['exact_image']})
                if not result['exact_image']:
                    error_file.write(json.dumps({'image':image,'stage':stage,
                        'missing_texts':result['missing_texts'],'extra_texts':result['extra_texts']},ensure_ascii=False)+'\n')
            (details/(Path(image).stem+'.json')).write_text(json.dumps(detail,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    summary={'settings':{'evaluation_mode':'content_only','uses_coordinates':False,
        'matching':'unordered_text_multiset_with_occurrence_counts','text_mode':args.text_mode,
        'ignore_case':args.ignore_case,'ignore_underscores':args.text_mode=='basic',
        'cer_alignment':'unordered_entries_minimum_total_character_edits_with_unmatched_insertions_and_deletions',
        'cer_denominator':'all_non_ignored_normalized_gt_characters','initial_source':'detections','final_source':'final_results'},
        'gt_root':str(gt_root),'gt_snapshot':str(snapshots),'prediction_root':str(prediction_root),
        'gt_bundle_sha256':gt_hash.hexdigest(),'prediction_bundle_sha256':prediction_hash.hexdigest(),
        'image_count':len(inputs),'unique_image_count':len(seen),
        'stages':{stage:aggregate_content(records[stage]) for stage in stages},
        'unique_images_stages':{stage:aggregate_content(unique_records[stage]) for stage in stages},
        'case_insensitive_stages':{stage:aggregate_content(casefold_records[stage]) for stage in stages},
        'exact_image_names':exact_names}
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    with (out/'per_image.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(table[0]));writer.writeheader();writer.writerows(table)
    lines=['# OCR 纯文字内容测评','',f'图片 {len(inputs)} 张，按图片哈希去重 {len(seen)} 张。',
        '不读取或比较框坐标，不要求文本出现顺序；相同文字按出现次数核对。',
        '整图完全正确要求 GT 与预测文字及其数量完全一致，没有缺失或多余文字。',
        '每条 GT 文本与每条 OCR 文本作为一个比较单位；跨条目的拆分或合并不会自动算成相同文本。',
        '基本模式忽略空白和下划线、统一 Unicode 排版、微符号及负号，不做 O/0、uF/μF 等语义纠错。',
        '主指标大小写：'+('忽略。' if args.ignore_case else '保留；另列忽略大小写参考。'),'',
        'CER 使用相同的文字归一化；忽略条目顺序，按最小总字符编辑代价对齐，漏条目计删除、多条目计插入。',
        'CER = 全部替换、删除、插入字符数之和 / 全部有效 GT 字符数；总体值按字符总数汇总，越低越好。',
        '该值为无序文本条目对齐后的 CER；没有正确阅读顺序时不拼接全图文字，多余字符较多时 CER 可以超过 100%。',
        '| 阶段 | GT 文本 | 预测文本 | 正确文本 | 精确率 | 召回率 | F1 | CER ↓ | 完全正确图片 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for stage in stages:
        value=summary['stages'][stage];counts=value['counts'];metric=value['content']
        label='初始 OCR' if stage=='initial' else '最终 OCR'
        lines.append(f"| {label} | {counts['gt']} | {counts['predictions']} | {counts['correct_text']} | "+
            ' | '.join(percentage(metric[key]) for key in ['precision','recall','f1'])+
            ' | '+percentage(value['cer']['rate'])+
            f" | {value['exact_images']}/{value['image_count']}（{percentage(value['exact_image_rate'])}） |")
    lines.extend(['','## 参考统计',''])
    for stage in stages:
        insensitive=summary['case_insensitive_stages'][stage];unique=summary['unique_images_stages'][stage]
        lines.append(f"- {stage}：忽略大小写时完全正确 {insensitive['exact_images']}/{insensitive['image_count']}；去重后完全正确 {unique['exact_images']}/{unique['image_count']}，F1 {percentage(unique['content']['f1'])}，CER {percentage(unique['cer']['rate'])}。")
        (out/(stage+'_correct_images.txt')).write_text('\n'.join(exact_names[stage])+'\n',encoding='utf-8')
    lines.extend(['','summary.json 保存总体指标，per_image.csv 保存逐图指标与字符错误计数；per_image/ 还保存 CER 对齐及替换、删除、插入明细。errors.jsonl 记录缺失和多余文字。',
        'GT 来源为机器辅助预标并经视觉核验，难例标注仍建议人工复核；本脚本不根据预测修改 GT。'])
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines));print('测评目录：'+str(out))


def main():
    """读取现有结果完成离线测评，不加载或重跑 OCR 模型。"""
    parser=argparse.ArgumentParser(description='OCR 检测、识别及端到端测评')
    parser.add_argument('--gt-root',required=True)
    parser.add_argument('--prediction-root',required=True)
    parser.add_argument('--output-dir',required=True)
    parser.add_argument('--image-root',default=None,help='校验 GT 的图片尺寸和哈希；不执行 OCR')
    parser.add_argument('--stages',nargs='+',choices=['initial','final'],default=['initial','final'])
    parser.add_argument('--iou-threshold',type=float,default=0.50)
    parser.add_argument('--text-mode',choices=['basic','exact'],default='basic')
    parser.add_argument('--ignore-case',dest='ignore_case',action='store_true',default=True,help='忽略大小写，默认启用')
    parser.add_argument('--case-sensitive',dest='ignore_case',action='store_false',help='显式恢复区分大小写，仅用于原文 GT 的严格比较')
    parser.add_argument('--content-only',action='store_true',help='只核对文字内容及出现次数，完全不使用文本框')
    args=parser.parse_args()
    if args.content_only:
        run_content_evaluation(args)
        return
    if not 0<args.iou_threshold<=1:
        parser.error('IoU 阈值必须大于 0 且不超过 1')
    gt_root=Path(args.gt_root);prediction_root=Path(args.prediction_root);out=Path(args.output_dir)
    stages=list(dict.fromkeys(args.stages));inputs=[];problems=[]
    for file in sorted(gt_root.glob('*.json')):
        data=json.loads(file.read_text(encoding='utf-8-sig'))
        if not isinstance(data,dict) or 'texts' not in data or 'image' not in data:
            continue
        image=data['image'];stem=Path(image).stem
        pred=prediction_root/stem/'ocr/ocr_results.json'
        if not pred.exists():
            problems.append('缺少预测：'+str(pred));continue
        payload=json.loads(pred.read_text(encoding='utf-8-sig'))
        if payload.get('image') and Path(payload['image']).name!=Path(image).name:
            problems.append('预测图片名与 GT 不一致：'+image);continue
        try:
            stage_rows={stage:load_stage(payload,stage) for stage in stages}
            for row in data['texts']:
                read_box(row)
            for rows in stage_rows.values():
                for row in rows:
                    read_box(row)
            if args.image_root:
                source=Path(args.image_root)/image
                if not source.exists():
                    raise ValueError('原图不存在：'+str(source))
                if data.get('image_sha256') and hashlib.sha256(source.read_bytes()).hexdigest()!=data['image_sha256']:
                    raise ValueError('原图版本与 GT 不一致')
            inputs.append((file,data,pred,stage_rows))
        except ValueError as exc:
            problems.append(image+'：'+str(exc))
    if problems:
        raise SystemExit('测评输入不完整，不能静默忽略失败图片：\n'+'\n'.join(problems))
    if not inputs:
        raise SystemExit('未找到包含 image 和 texts 的 OCR GT')
    out.mkdir(parents=True,exist_ok=True);details_dir=out/'per_image';details_dir.mkdir(exist_ok=True)
    snapshot_dir=out/'gt_snapshot';snapshot_dir.mkdir(exist_ok=True)
    for file,data,pred,stage_rows in inputs:
        (snapshot_dir/file.name).write_bytes(file.read_bytes())
    records={stage:[] for stage in stages};unique_records={stage:[] for stage in stages};seen=set();table=[]
    with (out/'errors.jsonl').open('w',encoding='utf-8') as error_file:
        for file,data,pred,stage_rows in inputs:
            image=data['image'];digest=data.get('image_sha256') or image
            unique=digest not in seen;seen.add(digest)
            detail={'image':image,'gt_file':str(file),'prediction_file':str(pred),'stages':{}}
            for stage in stages:
                result=evaluate_rows(data['texts'],stage_rows[stage],args.iou_threshold,args.text_mode,args.ignore_case)
                records[stage].append(result)
                if unique:
                    unique_records[stage].append(result)
                detail['stages'][stage]=result
                c=result['counts'];det=result['detection'];e2e=result['end_to_end'];rec=result['recognition']
                table.append({'image':image,'stage':stage,'gt_count':c['gt'],'prediction_count':c['predictions'],
                    'det_tp':det['tp'],'det_fp':det['fp'],'det_fn':det['fn'],'det_precision':det['precision'],
                    'det_recall':det['recall'],'det_f1':det['f1'],'matched_text_accuracy':rec['matched_exact_accuracy'],
                    'matched_cer':rec['matched_cer'],'e2e_tp':e2e['tp'],'e2e_fp':e2e['fp'],'e2e_fn':e2e['fn'],
                    'e2e_precision':e2e['precision'],'e2e_recall':e2e['recall'],'e2e_f1':e2e['f1'],
                    'exact_image':result['exact_image']})
                for error in result['errors']:
                    error_file.write(json.dumps({'image':image,'stage':stage,**error},ensure_ascii=False)+'\n')
            (details_dir/(Path(image).stem+'.json')).write_text(json.dumps(detail,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    gt_hash=hashlib.sha256();prediction_hash=hashlib.sha256()
    for file,data,pred,stage_rows in inputs:
        gt_hash.update(file.name.encode());gt_hash.update(file.read_bytes())
        prediction_hash.update(data['image'].encode());prediction_hash.update(pred.read_bytes())
    summary={'gt_bundle_sha256':gt_hash.hexdigest(),'prediction_bundle_sha256':prediction_hash.hexdigest(),'settings':{'iou_threshold':args.iou_threshold,'geometry':'axis_aligned_bbox',
        'matching':'maximum_cardinality_then_maximum_total_iou_one_to_one','text_mode':args.text_mode,
        'ignore_case':args.ignore_case,'ignore_underscores':args.text_mode=='basic','initial_source':'detections（全部整图候选，含低分框）',
        'final_source':'final_results（高分辨率恢复、编号补回及规则处理之后）'},
        'gt_root':str(gt_root),'gt_snapshot':str(snapshot_dir),'prediction_root':str(prediction_root),'image_count':len(inputs),
        'unique_image_count':len(seen),'stages':{stage:aggregate(records[stage]) for stage in stages},
        'unique_images_stages':{stage:aggregate(unique_records[stage]) for stage in stages}}
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    with (out/'per_image.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(table[0]));writer.writeheader();writer.writerows(table)
    lines=['# OCR 效果测评','',f'图片：{len(inputs)} 张；按图片 SHA256 去重：{len(seen)} 张。',
           f'框匹配：原图矩形框 IoU ≥ {args.iou_threshold:.2f}；全局一对一最大匹配数量，同数量时取总 IoU 最大。',
           '文字比较：'+('NFKC、忽略空白与下划线、统一微符号和负号；不做 O/0 或单位语义纠错。' if args.text_mode=='basic' else '逐字符原文严格比较。'),
           '主指标大小写：'+('忽略。' if args.ignore_case else '保留；另列忽略大小写的参考结果。'),'',
           '| 阶段 | GT 框 | 预测框 | 检测 P | 检测 R | 检测 F1 | 匹配框文字准确率 | 匹配框 CER | 端到端 P | 端到端 R | 端到端 F1 |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for stage in stages:
        s=summary['stages'][stage];c=s['counts'];det=s['detection'];rec=s['recognition'];e=s['end_to_end']
        label='初始整图 OCR' if stage=='initial' else '最终 OCR'
        lines.append('| '+label+' | '+str(c['gt'])+' | '+str(c['predictions'])+' | '+' | '.join(percentage(v) for v in [det['precision'],det['recall'],det['f1'],rec['matched_exact_accuracy'],rec['matched_cer'],e['precision'],e['recall'],e['f1']])+' |')
    lines.extend(['','## 统计口径','',
        '检测得分只看位置；端到端要求位置和文字同时正确。两种匹配分别求最优，不用文字影响检测匹配。',
        '匹配框文字准确率、CER 只覆盖检测已匹配的框，不能代表全部文字的识别率。漏检和多检会计入端到端的 FN、FP。',
        '初始阶段包含灰色低置信度框；最终阶段直接读取 final_results，不取文本属性分类或网表内容。',
        '包含关系和附近相同文字仅用于错误排查，不加到正式 TP。拆分、合并、过大的框在 IoU 标准下可能失配。',
        '这是这批数据及当前 GT 标注口径下的离线结果，不等同于官方 ICDAR 榜单指标；GT 的机器预标来源与被测 OCR 同属 PaddleOCR，尽管经过逐图核验，仍建议复核难例标注。',
        '脚本不会根据当前预测修改 GT。', '','## 错误数量',''])
    for stage in stages:
        s=summary['stages'][stage];err=s['error_breakdown']
        lines.append(f"- {stage}：识别错误 {err['recognition_errors']}；未匹配 GT {err['missed_gt']}；多余预测 {err['extra_predictions']}；其中未匹配但附近有相同文字的 GT {err['missed_gt_with_same_text_nearby']}。")
        lines.append(f"  忽略大小写端到端 F1：{percentage(s['case_insensitive_end_to_end']['f1'])}；整图完全正确：{s['exact_images']}/{s['image_count']}。")
    lines.extend(['','## 按图片哈希去重的结果',''])
    for stage in stages:
        s=summary['unique_images_stages'][stage]
        lines.append(f"- {stage}：{s['image_count']} 张；检测 F1 {percentage(s['detection']['f1'])}；端到端 F1 {percentage(s['end_to_end']['f1'])}。")
    lines.extend(['','## 逐图详细数据','',
        '- summary.json：整体及按图片哈希去重的指标，以及 GT、预测文件集合的 SHA256。',
        '- gt_snapshot/：本次实际使用的 GT 快照，便于后续按同一标注复测。',
        '- per_image.csv：逐图、逐阶段的数量和指标。',
        '- errors.jsonl：漏检、多检和识别错误，附框坐标与附近候选。',
        '- per_image/：每图完整匹配详情，保留 GT 和预测的原始文字。'])
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    print('测评报告：'+str(out/'report.md'))


if __name__=='__main__':
    main()
