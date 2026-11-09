#!/usr/bin/env python3
"""Evaluate new PEGT runs against fixed image GT using independent geometry."""
from __future__ import annotations
import argparse
import concurrent.futures
from datetime import datetime, timezone
import json
import multiprocessing
import os
from pathlib import Path

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(key, '1')
import evaluate_pegt_connectivity_v4 as ev
import pegt_alignment as alignment
import pegt_ned
import pegt_five_metrics
from PIL import Image

IMAGE_SUFFIXES = {'.png', '.jpg', '.jpeg', '.bmp', '.webp'}
UPSTREAM = ('match/text_binding_result.json', 'match/chip_text_resolution.json',
            'ocr/ocr_results.json', 'connect_process/topology_input.png',
            'netlist_visualization/new_netlist_schematic.png')


def save(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.writing')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


def inventory(gt_root, images, prediction_root):
    image_map = {}
    for p in sorted(Path(images).iterdir()):
        if not p.is_file() or p.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        if p.stem in image_map:
            raise ValueError('duplicate original image identity: ' + p.stem)
        image_map[p.stem] = p
    if not image_map:
        raise ValueError('original image set is empty')
    paths = []
    for name, image in image_map.items():
        gp = Path(gt_root)/name/'ground_truth.json'
        if not gp.is_file():
            raise ValueError('missing GT (cannot shrink denominator): ' + name)
        paths += [gp, image]
        folder = Path(prediction_root)/name
        paths += [p for p in [folder/'new_netlist_debug.json', *[folder/x for x in UPSTREAM]] if p.is_file()]
    return image_map, paths


def evaluate_one(task):
    name, gt_root, pred_root, image, time_limit, compute_ned, *extra = task
    reference_images = extra[0] if extra else []
    aliases = extra[1] if len(extra) > 1 else []
    gp = Path(gt_root)/name/'ground_truth.json'; folder = Path(pred_root)/name
    dp = folder/'new_netlist_debug.json'
    current = dict(gt=ev.sha256(gp), image=ev.sha256(image), prediction=ev.sha256(dp) if dp.is_file() else None,
                   upstream={rel:ev.sha256(folder/rel) for rel in UPSTREAM if (folder/rel).is_file()})
    try:
        gt = ev.load_json(gp)['pegt_gt']
        if gt.get('sample_id', name) != name:
            raise ValueError('GT sample identity differs from original image')
        original = gt['image']
        if Path(original['filename']).name != original['filename']:
            raise ValueError('GT original image identity mismatch')
        image_evidence = dict(method='identical_original_file_sha256')
        if original['sha256'] != current['image']:
            alias = next((x for x in aliases if x['sample_id'] == name
                          and x.get('review_status') == 'coordinate_frame_reviewed'
                          and x['annotation_image_sha256'] == original['sha256']
                          and x['current_image_sha256'] == current['image']),None)
            if alias:
                with Image.open(image) as img:
                    if img.size != (alias['width'],alias['height']) or img.size != (original['width'],original['height']):
                        raise ValueError('reviewed image alias coordinate dimensions differ')
                image_evidence = dict(method='independently_reviewed_image_alias',review=alias)
            # Re-encoding JPEG as PNG changes the file digest but not pixels.
            # Require the original annotated file's digest AND exact decoded RGB
            # equality; same filename/dimensions alone never proves identity.
            reference = next((Path(root)/original['filename'] for root in reference_images
                              if (Path(root)/original['filename']).is_file()
                              and ev.sha256(Path(root)/original['filename']) == original['sha256']),None)
            if reference is None and alias is None:
                raise ValueError('GT original image hash mismatch; no verified source for pixel comparison')
            if alias is None:
                with Image.open(reference) as a, Image.open(image) as b:
                    equal = a.size == b.size and a.convert('RGB').tobytes() == b.convert('RGB').tobytes()
                if not equal:
                    raise ValueError('GT original image pixels differ; coordinates cannot be assumed valid')
                current['upstream']['annotation_reference_image:' + str(reference.resolve())] = ev.sha256(reference)
                image_evidence = dict(method='identical_decoded_RGB_pixels',reference_file=str(reference.resolve()),
                                      reference_sha256=original['sha256'])
        debug = ev.load_json(dp) if dp.is_file() else dict(components=[],terminals=[],physical_nets=[])
        if 'physical_nets' not in debug:
            raise ValueError('physical_nets absent; merged nets cannot replace drawn-only topology')
        gt, corrections = alignment.prepare_gt(gt, name)
        aligned, evidence = alignment.align(gt, debug)
        score = ev.evaluate_documents(aligned, debug)
        row = dict(sample_id=name,status='evaluated' if dp.is_file() else 'missing_prediction',
                   input_hashes=current,alignment=evidence,image_identity=image_evidence,
                   gt_read_only_corrections=corrections,**score)
        if compute_ned:
            row['ned'] = pegt_ned.evaluate_ned(aligned, debug, score, time_limit, cache={})
        return row
    except (ValueError, KeyError, TypeError, OSError) as exc:
        return dict(sample_id=name,status='invalid_input',input_hashes=current,reason=str(exc))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--gt-root', type=Path, required=True)
    ap.add_argument('--pred-root', type=Path, required=True)
    ap.add_argument('--images', type=Path, required=True)
    ap.add_argument('--output-dir', type=Path, required=True)
    ap.add_argument('--manual-json', type=Path)
    ap.add_argument('--reference-images', type=Path, action='append', default=[],
                    help='Original annotated image directories; accept re-encoding only when decoded pixels are exactly equal')
    ap.add_argument('--image-aliases', type=Path, default=Path(__file__).with_name('pegt_image_aliases.json'),
                    help='Independently reviewed annotation/current image digest pairs; never a wildcard bypass')
    ap.add_argument('--time-limit', type=float, default=60)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--expected-samples', type=int)
    ap.add_argument('--skip-ned', action='store_true', help='Connectivity-only diagnostic; public NED remains uncomputed')
    args = ap.parse_args()
    if args.output_dir.exists():
        ap.error('output directory already exists; use a new directory')
    if args.time_limit <= 0 or args.workers < 1:
        ap.error('solver limits must be positive')
    images, paths = inventory(args.gt_root,args.images,args.pred_root)
    if args.expected_samples is not None and len(images) != args.expected_samples:
        ap.error('original image count does not match expected sample count')
    if args.manual_json:
        paths.append(args.manual_json)
    aliases = []
    if args.image_aliases and args.image_aliases.is_file():
        alias_document = ev.load_json(args.image_aliases)
        if alias_document.get('schema') != 'pegt_reviewed_image_aliases.v1':
            ap.error('invalid reviewed image alias schema')
        aliases = alias_document['samples']; paths.append(args.image_aliases)
    for root in args.reference_images:
        paths += [p for p in root.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES] if root.is_dir() else []
    paths += [Path(__file__),Path(alignment.__file__),Path(ev.__file__),Path(pegt_ned.__file__),
              Path(pegt_five_metrics.__file__),Path(__file__).with_name('pegt_evaluation_policy.py')]
    reference_path = Path(alignment.__file__).with_name('pegt_alignment_reference.json')
    paths.append(reference_path)
    before = {str(p.resolve()):ev.sha256(p) for p in paths}
    # Lock absence as well as contents: a missing prediction appearing mid-run
    # invalidates the measurement instead of being silently counted as missing.
    absent = [str((args.pred_root/n/'new_netlist_debug.json').resolve()) for n in images
              if not (args.pred_root/n/'new_netlist_debug.json').is_file()]
    args.output_dir.mkdir(parents=True)
    audit = dict(schema='pegt_current_inputs.v1',alignment_version=alignment.VERSION,
                 before=before,missing_predictions=absent,samples=sorted(images),verified_unchanged=False)
    save(args.output_dir/'input_audit.json',audit)
    tasks = [(name,str(args.gt_root),str(args.pred_root),str(image),args.time_limit,not args.skip_ned,
              [str(p) for p in args.reference_images],aliases)
             for name,image in images.items()]
    rows = []
    context = multiprocessing.get_context('spawn')
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers,mp_context=context) as pool:
        for row in pool.map(evaluate_one,tasks):
            rows.append(row)
            save(args.output_dir/'samples'/f"{row['sample_id']}.json",row)
            print(json.dumps(dict(done=len(rows),total=len(tasks),sample=row['sample_id'],status=row['status']),ensure_ascii=False),flush=True)
    changed = [p for p,d in before.items() if not Path(p).is_file() or ev.sha256(p) != d]
    changed += [p for p in absent if Path(p).exists()]
    if changed:
        save(args.output_dir/'failure.json',dict(reason='inputs changed during evaluation',paths=changed))
        raise RuntimeError('inputs changed during evaluation')
    audit['verified_unchanged'] = True
    save(args.output_dir/'input_audit.json',audit)
    report = dict(evaluator='pegt_aligned_evaluation.v1',created_utc=datetime.now(timezone.utc).isoformat(),
                  alignment_version=alignment.VERSION,gt_root=str(args.gt_root.resolve()),
                  prediction_root=str(args.pred_root.resolve()),samples=rows,aggregate=ev.aggregate(rows))
    report['aggregate']['ned'] = pegt_ned.aggregate_ned(rows)
    save(args.output_dir/'connectivity_ned.json',report)
    manual = ev.load_json(args.manual_json) if args.manual_json else None
    public = pegt_five_metrics.summarize(report,manual)
    save(args.output_dir/'metrics.json',public)
    (args.output_dir/'report.md').write_text(pegt_five_metrics.render(public),encoding='utf-8')
    # A template, never an automatically generated human judgement.
    save(args.output_dir/'manual_review_template.json',dict(evaluation_policy=rows[0].get('evaluation_policy'),
         samples=[dict(sample_id=x['sample_id'],reviewed=False,mark=None,input_hashes=x['input_hashes']) for x in rows]))
    print(json.dumps(public['metrics'],ensure_ascii=False),flush=True)
    if not report['aggregate']['complete']:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
