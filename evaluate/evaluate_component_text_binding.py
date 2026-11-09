"""Evaluate frozen text/component ownership. Python standard library only.

Run: python evaluate/evaluate_component_text_binding.py --root experiment/text_component_match
Outputs: evaluation_component_text/{metrics.json,summary.md,per_image.csv,errors.csv,audit.json}.
Instance alignment uses content + box for text, category + box for components;
no owner is inferred by proximity. Ambiguous alignments are reported.
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

ROLES = {'reference', 'value', 'attribute', 'terminal_name'}
OUTSIDE = {'chip', 'line_connector'}


def roles_match(category, predicted, truth, strict=False):
    """Circle/T-shape的value与terminal_name等价；其它角色及arrow仍严格比较。

    strict保留历史严格口径，避免把评测口径放宽报告成算法修复。
    """
    predicted, truth = set(predicted), set(truth)
    if not strict and category in {'Circle', 'T-shape'}:
        def canonical(values):
            return {('endpoint_value_or_name' if r in {'value', 'terminal_name'} else r) for r in values}
        return canonical(predicted) == canonical(truth)
    return predicted == truth


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def box(obj):
    return tuple(obj.get('bbox', obj.get('coord', [])))


def close(a, b, tolerance):
    return len(a) == len(b) == 4 and max(abs(x-y) for x, y in zip(a, b)) <= tolerance


def prf(tp, predicted, actual):
    p = tp / predicted if predicted else None
    r = tp / actual if actual else None
    f = 2*tp/(predicted+actual) if predicted+actual else None
    return dict(tp=tp, predicted=predicted, actual=actual, precision=p, recall=r, f1=f)


def rate(n, d):
    return dict(correct=n, total=d, accuracy=n/d if d else None)


def validate(gt, name):
    issues = []
    if set(gt) != {'components', 'texts'}:
        issues.append('GT 顶层字段不符合规范')
    cs = {c['component_id']: c for c in gt['components']}
    if len(cs) != len(gt['components']): issues.append('器件 ID 重复')
    if len({t['text_id'] for t in gt['texts']}) != len(gt['texts']): issues.append('文本 ID 重复')
    arrows = Counter()
    for c in gt['components']:
        b = box(c)
        if len(b) != 4 or not (0 <= b[0] < b[2] and 0 <= b[1] < b[3]): issues.append('器件坐标无效: '+c['component_id'])
    for t in gt['texts']:
        tid, owner, status, roles = t['text_id'], t['owner_id'], t['status'], t['roles']
        b = box(t)
        if len(b) != 4 or not (0 <= b[0] < b[2] and 0 <= b[1] < b[3]): issues.append('文本坐标无效: '+tid)
        if status not in {'valid', 'excluded', 'pending'}: issues.append('文本状态无效: '+tid)
        if not isinstance(roles, list) or not set(roles) <= ROLES or len(roles) != len(set(roles)): issues.append('角色无效: '+tid)
        if status != 'valid' or owner is None:
            if owner is not None or roles: issues.append('空归属状态冲突: '+tid)
        elif owner not in cs or cs[owner].get('status') == 'excluded' or cs[owner]['category'] in OUTSIDE:
            issues.append('归属对象无效: '+tid)
        elif not roles: issues.append('有效绑定无角色: '+tid)
        elif cs[owner]['category'] == 'arrow':
            arrows[owner] += 1
            if roles != ['terminal_name']: issues.append('箭头角色无效: '+tid)
    issues.extend('箭头绑定多条: '+cid for cid, n in arrows.items() if n > 1)
    return [{'image': name, 'issue': s} for s in issues]


def evaluate_image(gt, result, diagnostics, tolerance, name, strict_roles=False):
    cs = {c['component_id']: c for c in gt['components']}
    texts = gt['texts']
    records = defaultdict(set)
    diag_by_tid = defaultdict(list)
    audit = []
    observed = set()
    lack_ids = set()

    def text_id(t):
        exact = [g['text_id'] for g in texts if g['text'] == t.get('text') and box(g) == box(t)]
        hits = exact or [g['text_id'] for g in texts if g['text'] == t.get('text') and close(box(g), box(t), tolerance)]
        if len(hits) == 1: return hits[0]
        audit.append(dict(image=name, issue='text_alignment_ambiguous' if hits else 'prediction_text_not_in_gt', text=t.get('text'), bbox=box(t), candidates=hits))
        return None

    def owner_id(c):
        exact = [g['component_id'] for g in cs.values() if g['category'] == c.get('category') and box(g) == box(c)]
        hits = exact or [g['component_id'] for g in cs.values() if g['category'] == c.get('category') and close(box(g), box(c), tolerance)]
        if len(hits) == 1: return hits[0]
        audit.append(dict(image=name, issue='component_alignment_ambiguous' if hits else 'prediction_component_not_in_gt', category=c.get('category'), bbox=box(c), candidates=hits))
        return 'unmapped:'+str(c.get('category'))+':'+str(box(c))

    for row in (result or {}).get('components', []):
        c = row.get('component', row)
        owner = owner_id(c)
        for t in row.get('matched_texts', []):
            tid = text_id(t)
            if tid is None: continue
            observed.add(tid)
            # Preserve out-of-scope predicted targets as incorrect owners for valid GT texts.
            roles = t.get('roles', t.get('star_roles', t.get('star_role', t.get('role', []))))
            if isinstance(roles, str): roles = [roles] if roles else []
            records[tid].add((owner, tuple(sorted(set(roles or [])))))
    for t in (result or {}).get('explanatory_texts', []):
        tid = text_id(t)
        if tid is not None: records[tid].add((None, ())); observed.add(tid)
    for t in (result or {}).get('lack_component_texts', []):
        tid = text_id(t)
        if tid is not None:
            records[tid].add((None, ())); observed.add(tid); lack_ids.add(tid)
    # Diagnostics explicitly distinguish null assignment from missing output.
    for row in (diagnostics or {}).get('rows', []):
        tid = text_id(row)
        if tid is None: continue
        diag_by_tid[tid].append(row)
        if row.get('decision') in {'explanatory', 'lack component'} and not records[tid]:
            records[tid].add((None, ())); observed.add(tid)
            if row.get('decision') == 'lack component': lack_ids.add(tid)

    counts = Counter({k: 0 for k in ['valid', 'excluded', 'pending', 'binding_tp', 'binding_pred', 'binding_gt', 'note_tp', 'note_pred', 'note_gt', 'ownership_correct', 'role_correct', 'role_den', 'joint_correct', 'images', 'images_correct', 'wrong_owner', 'missed_binding', 'explanatory_misbound', 'missing_prediction', 'duplicate_assignment', 'role_error', 'candidate_hit', 'candidate_den', 'set_nonempty_correct', 'set_nonempty_den', 'set_empty_correct', 'set_empty_den', 'set_omitted_incomplete']})
    errors = []
    valid = {t['text_id']: t for t in texts if t['status'] == 'valid'}
    true_sets, pred_sets = defaultdict(set), defaultdict(set)
    all_correct = True
    blocked_components = set()
    for t in texts:
        counts[t['status']] += 1
        if t['status'] != 'valid':
            # Pending owner is deliberately null; use candidate component boxes conservatively.
            if t['status'] == 'pending':
                for row in diag_by_tid.get(t['text_id'], []):
                    for cand in row.get('candidates', []):
                        blocked_components.update(cid for cid, c in cs.items() if close(box(c), tuple(cand.get('component_bbox', [])), tolerance))
            continue
        tid, truth = t['text_id'], t['owner_id']
        opts = records.get(tid, set())
        owners = {o for o, roles in opts}
        pred_bound = {o for o in owners if o is not None}
        null_pred = owners == {None}
        counts['binding_pred'] += len(pred_bound)
        counts['binding_gt'] += truth is not None
        counts['note_gt'] += truth is None
        counts['note_pred'] += null_pred and tid not in lack_ids
        counts['lack_component_predictions'] += tid in lack_ids
        correct = owners == {truth}
        counts['ownership_correct'] += correct
        counts['binding_tp'] += truth is not None and truth in pred_bound
        counts['note_tp'] += truth is None and null_pred and tid not in lack_ids
        if truth: true_sets[truth].add(tid)
        for cid in pred_bound: pred_sets[cid].add(tid)
        problems = []
        if not opts: counts['missing_prediction'] += 1; problems.append('missing_prediction')
        if len(owners) > 1: counts['duplicate_assignment'] += 1; problems.append('duplicate_assignment')
        if truth is not None:
            if not pred_bound: counts['missed_binding'] += 1; problems.append('missed_binding')
            elif pred_bound != {truth}: counts['wrong_owner'] += 1; problems.append('wrong_owner')
            if correct:
                counts['role_den'] += 1
                predicted_roles = set().union(*(set(r) for o, r in opts if o == truth))
                rc = roles_match(cs[truth]['category'], predicted_roles, t['roles'], strict_roles)
                counts['role_correct'] += rc
                if not rc: counts['role_error'] += 1; problems.append('role_error')
            rows = diag_by_tid.get(tid, [])
            if rows:
                counts['candidate_den'] += 1
                counts['candidate_hit'] += any(close(box(cs[truth]), tuple(c.get('component_bbox', [])), tolerance) for r in rows for c in r.get('candidates', []))
        elif pred_bound: counts['explanatory_misbound'] += 1; problems.append('explanatory_misbound')
        joint = correct and (truth is None or roles_match(cs[truth]['category'], set().union(*(set(r) for o, r in opts if o == truth)), t['roles'], strict_roles))
        counts['joint_correct'] += joint
        all_correct &= correct
        if problems:
            errors.append(dict(image=name, text_id=tid, text=t['text'], bbox=t['bbox'], gt_owner=truth, gt_roles=t['roles'], predicted=[{'owner_id': o, 'roles': list(r)} for o, r in sorted(opts, key=str)], errors=problems))
    for cid, c in cs.items():
        if c.get('status') == 'excluded' or c['category'] in OUTSIDE: continue
        if c.get('text_set_status') in {'incomplete', 'pending'} or cid in blocked_components:
            counts['set_omitted_incomplete'] += 1; continue
        kind = 'nonempty' if true_sets[cid] else 'empty'
        counts['set_'+kind+'_den'] += 1
        counts['set_'+kind+'_correct'] += true_sets[cid] == pred_sets[cid] and not any(tid not in observed for tid in true_sets[cid])
    counts['images'] = 1
    counts['images_correct'] = bool(valid) and all_correct
    for tid, t in valid.items():
        if tid not in observed: audit.append(dict(image=name, issue='valid_gt_text_missing_prediction', text_id=tid, text=t['text'], bbox=t['bbox']))
    seconds = (diagnostics or {}).get('seconds')
    return counts, errors, audit, seconds


def summarize(c):
    return {'counts': dict(c), 'binding': prf(c['binding_tp'], c['binding_pred'], c['binding_gt']), 'explanatory': prf(c['note_tp'], c['note_pred'], c['note_gt']), 'ownership': rate(c['ownership_correct'], c['valid']), 'roles_on_correct_bindings': rate(c['role_correct'], c['role_den']), 'ownership_and_roles': rate(c['joint_correct'], c['valid']), 'component_sets_with_text': rate(c['set_nonempty_correct'], c['set_nonempty_den']), 'component_sets_without_text': rate(c['set_empty_correct'], c['set_empty_den']), 'exact_images': rate(c['images_correct'], c['images']), 'candidate_recall_observed': rate(c['candidate_hit'], c['candidate_den'])}


def percentile(values, q):
    if not values: return None
    vs = sorted(values); x=(len(vs)-1)*q; lo=int(x);hi=min(lo+1,len(vs)-1)
    return vs[lo]+(vs[hi]-vs[lo])*(x-lo)


def write_csv(path, rows, fields):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w=csv.DictWriter(f, fieldnames=fields);w.writeheader()
        for row in rows: w.writerow({k: json.dumps(row[k], ensure_ascii=False) if isinstance(row.get(k),(list,dict)) else row.get(k) for k in fields})


def run(root, output, batches, tolerance, strict_roles=False):
    output.mkdir(parents=True, exist_ok=True)
    aggregate=Counter(); per_image=[]; errors=[]; audit=[]; invalid=[]; groups={}; times=[]
    for batch in batches:
        counts=Counter(); bt=[]; files=sorted((root/(batch+'images_gt')).glob('*.json'))
        files=[p for p in files if p.name!='manifest.json']
        if not files: raise ValueError('No GT files: '+str(root/(batch+'images_gt')))
        for path in files:
            gt=read(path); name=path.stem; label=batch+'/'+name
            problems=validate(gt,label);invalid.extend(problems)
            if problems: continue
            pred=root/('ALL_testResults'+batch)/name/'match/text_binding_result.json'
            diag=pred.with_name('text_binding_diagnostics.json')
            if not pred.exists():audit.append(dict(image=label,issue='prediction_file_missing',path=str(pred)))
            c,e,a,secs=evaluate_image(gt,read(pred) if pred.exists() else None,read(diag) if diag.exists() else None,tolerance,label,strict_roles)
            counts.update(c);errors.extend(e);audit.extend(a)
            if isinstance(secs,(int,float)):bt.append(secs);times.append(secs)
            per_image.append(dict(batch=batch,image=name,**dict(c)))
        groups[batch]=summarize(counts);groups[batch]['invalid_gt_images']=len({p['image'] for p in problems}) if not files else len({x['image'] for x in invalid if x['image'].startswith(batch+'/')})
        groups[batch]['solver_seconds']={'observations':len(bt),'p50':percentile(bt,.5),'p95':percentile(bt,.95)}
        aggregate.update(counts)
    metrics={'scope':'fixed OCR/detection inputs; valid GT only; arrow included; chip/line_connector excluded','alignment_bbox_tolerance_px':tolerance,'missing_prediction_policy':'missing is not explanatory; bound GT missing => FN','batches':groups,'overall':summarize(aggregate),'invalid_gt':invalid,'audit_count':len(audit),'solver_seconds':{'observations':len(times),'p50':percentile(times,.5),'p95':percentile(times,.95)},'limitations':['器件集合指标仅比较 valid 文本；没有 text_set_status 的上游缺失影响不能从 null owner 自动定位，完整率分母需结合 GT 人工复核。','候选召回仅对存在诊断行的应绑定文本计算；耗时为诊断中的绑定求解耗时，非整条识别流程耗时。','GT 的语义质量不由结构校验保证。']}
    metrics['role_policy'] = 'strict' if strict_roles else 'Circle/T-shape: value与terminal_name等价；其它角色严格比较；arrow仅terminal_name'
    for filename,obj in [('metrics.json',metrics),('errors.json',errors),('audit.json',audit)]: (output/filename).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    write_csv(output/'per_image.csv',per_image,['batch','image']+sorted(aggregate))
    write_csv(output/'errors.csv',errors,['image','text_id','text','bbox','gt_owner','gt_roles','predicted','errors'])
    def fmt(x): return 'N/A' if x is None else f'{100*x:.2f}%'
    lines=['# 文本器件绑定评测','', '仅评价 valid 文本；excluded/pending 单列，不进入指标。错绑同时产生绑定 FP 和 FN；缺失输出不当作说明性文本。','', '| 数据集 | 图片 | valid / excluded / pending | 绑定 P | 绑定 R | 绑定 F1 | 说明文本 F1 | 归属准确率 | 角色准确率（正确绑定） | 整图归属全对 |','|---|---:|---|---:|---:|---:|---:|---:|---:|---:|']
    for b,g in list(groups.items())+[('合计',metrics['overall'])]:
        c=g['counts'];bn=g['binding'];lines.append(f"| {b} | {c.get('images',0)} | {c.get('valid',0)} / {c.get('excluded',0)} / {c.get('pending',0)} | {fmt(bn['precision'])} | {fmt(bn['recall'])} | {fmt(bn['f1'])} | {fmt(g['explanatory']['f1'])} | {fmt(g['ownership']['accuracy'])} | {fmt(g['roles_on_correct_bindings']['accuracy'])} | {g['exact_images']['correct']}/{g['exact_images']['total']} |")
    lines+=['','| 数据集 | 有文本器件集合全对 | 零文本器件集合全对 | 错绑 | 漏绑 | 说明文本误绑 | 缺失预测 | 角色错误 |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for b,g in list(groups.items())+[('合计',metrics['overall'])]:
        c=g['counts'];lines.append(f"| {b} | {fmt(g['component_sets_with_text']['accuracy'])} | {fmt(g['component_sets_without_text']['accuracy'])} | {c.get('wrong_owner',0)} | {c.get('missed_binding',0)} | {c.get('explanatory_misbound',0)} | {c.get('missing_prediction',0)} | {c.get('role_error',0)} |")
    lines+=['',f'GT 结构问题记录：{len(invalid)}；对齐/输入审计记录：{len(audit)}。有结构问题的图片不纳入指标。','',*['- '+s for s in metrics['limitations']],'','错误逐条见 errors.csv/errors.json；逐图见 per_image.csv；对齐问题见 audit.json。']
    (output/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    return metrics


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]/'experiment/text_component_match')
    p.add_argument('--output',type=Path)
    p.add_argument('--batches',nargs='+',default=['30','45'])
    p.add_argument('--bbox-tolerance',type=int,default=2)
    p.add_argument('--strict-roles',action='store_true',help='按历史严格角色口径对照，不改变GT')
    args=p.parse_args()
    metrics=run(args.root,args.output or args.root/'evaluation_component_text',args.batches,args.bbox_tolerance,args.strict_roles)
    print(json.dumps(metrics['overall'],ensure_ascii=False,indent=2))
