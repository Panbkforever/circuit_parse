#!/usr/bin/env python3
"""Append certified GED/NED to a hash-verified PEGT connectivity report."""
import argparse
import concurrent.futures
import hashlib
import json
import multiprocessing
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import pegt_ned
import evaluate_pegt_connectivity_v4 as connectivity


def evaluate_one(task):
    name, args, row, reference = task
    gt, debug, hashes = connectivity.verify_inputs(Path(args['data_root'])/name, Path(args['frozen_root']), Path(args['images']), reference)
    if debug is None:
        debug = dict(components=[], terminals=[], physical_nets=[])
    # No previously saved identity mapping is used without its exact input lock.
    expected = row['input_hashes']
    expected['upstream'] = {k.replace('\\','/'):v for k,v in expected['upstream'].items()}
    hashes['upstream'] = {k.replace('\\','/'):v for k,v in hashes['upstream'].items()}
    if hashes != expected:
        raise ValueError('F1 report and NED inputs differ: '+name)
    result = pegt_ned.evaluate_ned(gt, debug, row, time_limit=args['time_limit'], cache={})
    return dict(sample_id=name, ned=result)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input-report',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--data-root',type=Path)
    ap.add_argument('--frozen-root',type=Path)
    ap.add_argument('--images',type=Path)
    ap.add_argument('--reference-manifest',type=Path)
    ap.add_argument('--time-limit',type=float,default=60)
    ap.add_argument('--workers',type=int,default=2)
    ap.add_argument('--resume',type=Path,help='Prior report with NED; reuse only exact results of this module and same input hash')
    args=ap.parse_args()
    if args.time_limit<0 or args.workers<1:
        ap.error('invalid solver limits')
    report=connectivity.load_json(args.input_report)
    if not report['aggregate']['complete']:
        ap.error('connectivity report is incomplete')
    manifest_path=args.reference_manifest or Path(report['reference_manifest'])
    if connectivity.sha256(manifest_path)!=report['reference_manifest_sha256']:
        ap.error('reviewed manifest hash mismatch')
    manifest=connectivity.load_json(manifest_path)
    module_hash=connectivity.sha256(pegt_ned.__file__)
    rows={r['sample_id']:r for r in report['samples']}
    parameters=dict(data_root=str(args.data_root or report['data_root']), frozen_root=str(args.frozen_root or report['frozen_root']),
                    images=str(args.images or report['images']),time_limit=args.time_limit)
    reusable={}
    if args.resume:
        previous=connectivity.load_json(args.resume)
        if previous.get('ned_evaluator',{}).get('module_sha256')!=module_hash:
            ap.error('cannot resume a different NED implementation')
        if previous['reference_manifest_sha256']!=report['reference_manifest_sha256']:
            ap.error('resume manifest differs')
        reusable={r['sample_id']:r for r in previous['samples'] if r.get('ned') and all(r['ned'][v]['exact'] for v in ('full','scoped'))}
    todo=[]
    for name,row in rows.items():
        if name in reusable:
            old=reusable[name]
            if old['input_hashes']!=row['input_hashes']:
                ap.error('resume input hash differs: '+name)
            # Revalidate even reused certificates against current frozen inputs.
            connectivity.verify_inputs(Path(parameters['data_root'])/name,Path(parameters['frozen_root']),Path(parameters['images']),manifest['samples'][name])
            row['ned']=old['ned']
        else:
            todo.append((name,parameters,row,manifest['samples'][name]))
    report['ned_evaluator']=dict(protocol=pegt_ned.PROTOCOL,module_sha256=module_hash,
        runner_sha256=connectivity.sha256(__file__),input_connectivity_report_sha256=connectivity.sha256(args.input_report),
        created_utc=datetime.now(timezone.utc).isoformat(),time_limit_seconds=args.time_limit,workers=args.workers,
        definition_source=pegt_ned.PAPER)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    def save():
        report['aggregate']['ned']=pegt_ned.aggregate_ned(report['samples'])
        temp=args.output.with_name(args.output.name+'.writing')
        temp.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        os.replace(temp,args.output)
    save()
    errors=[]
    # Spawn avoids forking a running numerical-library thread pool.
    context=multiprocessing.get_context('spawn')
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers,mp_context=context) as pool:
        futures={pool.submit(evaluate_one,task):task[0] for task in todo}
        for future in concurrent.futures.as_completed(futures):
            name=futures[future]
            try:
                result=future.result()
                rows[name]['ned']=result['ned']
                value=result['ned']['scoped']
                print(json.dumps(dict(sample=name,status=value['status'],ged=value['ged'],ned=value['ned'],
                                      lower=value['ged_lower_bound'],upper=value['ged_upper_bound'],elapsed=value['elapsed_seconds']),ensure_ascii=False),flush=True)
            except Exception as exc:
                rows[name]['ned_error']=str(exc)
                errors.append(dict(sample=name,reason=str(exc)))
                print(json.dumps(errors[-1],ensure_ascii=False),flush=True)
            save()
    report['ned_evaluator']['errors']=errors
    save()
    print(json.dumps(report['aggregate']['ned'],ensure_ascii=False,indent=2),flush=True)
    if errors:
        raise SystemExit(2)


if __name__=='__main__':
    main()
