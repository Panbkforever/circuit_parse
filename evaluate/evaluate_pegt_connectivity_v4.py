#!/usr/bin/env python3
"""Evaluate independently reviewed A-layer GT against one audited frozen run.

Physical contact identity uses the reviewed source_ref, locked by an external
SHA-256 manifest. Semantic pin identity is matched by printed number/name,
never by optimizing network agreement. B/C-layer accuracy is not implemented.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from pegt_evaluation_policy import normalize_text, power_body_exclusions, VERSION as POLICY_VERSION

VERSION = "pegt_frozen_connectivity_v4_user_policy_20261011"


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def norm(value):
    return normalize_text(value)


def unique(rows, label):
    result = {}
    for row in rows:
        key = row["id"]
        if key in result:
            raise ValueError(f"duplicate {label}: {key}")
        result[key] = row
    return result


def pairs(nets):
    return {p for net in nets for p in itertools.combinations(sorted(net), 2)}


def metric_counts(tp, fp, fn):
    # Empty pair universes carry no evidence of successful reconstruction.
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    denominator = 2 * tp + fp + fn
    return dict(tp=tp, fp=fp, fn=fn, precision=precision, recall=recall,
                f1=2 * tp / denominator if denominator else None)


def metric(gt, prediction):
    return metric_counts(len(gt & prediction), len(prediction - gt), len(gt - prediction))


def validate_gt(gt):
    objects = unique(gt["objects"], "GT object")
    endpoints = unique(gt["endpoints"], "GT endpoint")
    unique(gt["nets"], "GT net")
    membership = {}
    for net in gt["nets"]:
        if net.get("status") != "connected":
            raise ValueError("Only independently adjudicated connected nets are supported")
        if not net["members"] or len(net["members"]) != len(set(net["members"])):
            raise ValueError(f"empty/duplicate GT net members: {net['id']}")
        for eid in net["members"]:
            if eid not in endpoints or endpoints[eid].get("status") != "connected":
                raise ValueError(f"dangling/non-connected GT net member: {eid}")
            if eid in membership:
                raise ValueError(f"GT endpoint in multiple nets: {eid}")
            membership[eid] = net["id"]
    for eid, endpoint in endpoints.items():
        if endpoint["object_id"] not in objects:
            raise ValueError(f"dangling GT object: {eid}")
        if endpoint.get("status") not in ("open", "connected"):
            raise ValueError(f"unadjudicated GT endpoint state: {eid}")
        if (endpoint["status"] == "connected") != (eid in membership):
            raise ValueError(f"GT state/net inconsistency: {eid}")
    return objects, endpoints


def attach(mapping, key, eid):
    if not key:
        return
    if key in mapping and mapping[key] != eid:
        raise ValueError(f"identity collision: {key}: {mapping[key]} / {eid}")
    mapping[key] = eid


def build_alignment(gt, debug):
    objects, endpoints = validate_gt(gt)
    components = unique(debug.get("components", []), "prediction component")
    terminals = unique(debug.get("terminals", []), "prediction terminal")
    pins = unique([p for c in components.values() for p in c.get("pins", [])], "prediction pin")
    physical, semantic, eligible, diagnostics = {}, {}, set(), []
    owner_refs = {}
    for obj in objects.values():
        cid = obj.get("source_ref", {}).get("frozen_component_id")
        if cid and cid in components:
            if cid in owner_refs:
                raise ValueError(f"duplicate GT component reference: {cid}")
            owner_refs[cid] = obj["id"]
    for eid, endpoint in endpoints.items():
        obj = objects[endpoint["object_id"]]
        ref = endpoint.get("source_ref", {})
        cid = obj.get("source_ref", {}).get("frozen_component_id")
        component = components.get(cid)
        tid, pid = ref.get("frozen_terminal_id"), ref.get("frozen_pin_id")
        if tid and tid not in terminals:
            raise ValueError(f"stale reviewed terminal reference: {eid}: {tid}")
        if pid and pid not in pins:
            raise ValueError(f"stale reviewed pin reference: {eid}: {pid}")
        if (tid or pid) and ref.get("review_status") != "geometry_aligned":
            raise ValueError(f"unreviewed physical endpoint reference: {eid}")
        attach(physical, ("terminal", tid) if tid else None, eid)
        attach(physical, ("pin", pid) if pid else None, eid)
        if obj["category"] != "chip" or endpoint.get("name_kind") == "annotation_role":
            # Unprinted pad/VCC/GND role names are annotation labels, not OCR GT.
            attach(semantic, ("terminal", tid) if tid else None, eid)
            attach(semantic, ("pin", pid) if pid else None, eid)
            if obj["category"] == "external_port" or (component and component["category"] == obj["category"]):
                eligible.add(eid)
            continue
        candidates = []
        if component:
            for pin in component.get("pins", []):
                if endpoint.get("number_kind") == "printed":
                    matched = pin.get("number_kind") not in ("organization", "unknown") and norm(pin.get("number")) == norm(endpoint.get("number"))
                else:
                    matched = bool(norm(endpoint.get("name"))) and norm(pin.get("name")) == norm(endpoint.get("name"))
                if matched:
                    candidates.append(pin)
        if len(candidates) != 1:
            diagnostics.append(dict(kind="missing_or_ambiguous_upstream_pin_identity", endpoint_id=eid,
                                    candidate_ids=[p["id"] for p in candidates]))
            continue
        pin = candidates[0]
        attach(semantic, ("pin", pin["id"]), eid)
        for contact in pin.get("contacts", []):
            # One terminal may legitimately carry several explicit semantic pins.
            # A pin_id is authoritative; do not collapse those identities to one.
            key = ("terminal", contact["terminal_id"])
            if key not in semantic:
                semantic[key] = eid
            elif semantic[key] != eid:
                semantic[key] = None
        if component["category"] == obj["category"]:
            eligible.add(eid)  # eligibility does not require successful localization
        if endpoint.get("name") and norm(endpoint["name"]) != norm(pin.get("name")):
            diagnostics.append(dict(kind="upstream_pin_name_mismatch", endpoint_id=eid,
                                    gt_name=endpoint["name"], prediction_name=pin.get("name")))
    return physical, semantic, eligible, diagnostics, objects, endpoints, components, pins, terminals


def exclusion_sets(gt, physical, components):
    excluded_gt, excluded_prediction, applied = set(), set(), []
    for item in gt.get("scope_exclusions", []):
        if item.get("status") not in ("deferred", "accepted_omission"):
            continue
        if any(task in ("connectivity", "battery_branch_connectivity") for task in item.get("tasks", [])):
            excluded_gt.update(item.get("endpoint_ids", []))
            excluded_gt.update(e["id"] for e in gt["endpoints"] if e["object_id"] in item.get("object_ids", []))
            applied.append(item["id"])
    unknown = excluded_gt - {e["id"] for e in gt["endpoints"]}
    if unknown:
        raise ValueError(f"scope refers to missing GT endpoints: {sorted(unknown)}")
    # Only explicitly reviewed, non-electrical special regions can remove an
    # otherwise unmatched object. Never remove a GT electrode or whole net.
    active = {x.get("kind") for x in gt.get("scope_exclusions", []) if x.get("status") == "deferred"}
    aliases = {"capacitor_polarity": "polarity_plus", "state_waveform": "ON_OFF_state_diagram", "wire_wave_omission": "wire_wave_omission"}
    mapped_pins = {key[1] for key in physical if key[0] == "pin"}
    for region in gt.get("special_annotation_region_candidates", []):
        if region.get("status") != "deferred" or region.get("electrical_object") is not False:
            continue
        if aliases.get(region.get("kind")) not in active or region.get("source") != "prediction_provided_region_visually_checked_against_original":
            continue
        box = region["bbox"]
        for comp in components.values():
            bbox = comp.get("bbox")
            if not bbox or comp.get("category") not in ("Circle", "T-shape", "line_connector"):
                continue
            cx, cy = (bbox[0]+bbox[2])/2, (bbox[1]+bbox[3])/2
            overlap = max(0, min(box[2], bbox[2])-max(box[0], bbox[0])) * max(0, min(box[3], bbox[3])-max(box[1], bbox[1]))
            area = max(1, (bbox[2]-bbox[0])*(bbox[3]-bbox[1]))
            if box[0] <= cx <= box[2] and box[1] <= cy <= box[3] and overlap/area >= 0.5 and not any(p["id"] in mapped_pins for p in comp.get("pins", [])):
                excluded_prediction.add(comp["id"])
                applied.append(f"region:{region['kind']}:{comp['id']}")
    return excluded_gt, excluded_prediction, sorted(set(applied))


def prediction_nets(debug, mapping, allowed, excluded_gt, excluded_prediction, components):
    if "physical_nets" not in debug:
        raise ValueError("physical_nets absent; merged electrical nets cannot score drawn-only GT")
    result, unknown, unassigned, membership = [], set(), set(), {}
    for net in debug["physical_nets"]:
        members = set()
        for member in net.get("members", []):
            pid, tid = member.get("pin_id"), member.get("terminal_id")
            eid = mapping.get(("pin", pid)) or mapping.get(("terminal", tid))
            cid = member.get("component_id")
            if cid in excluded_prediction or eid in excluded_gt:
                continue
            if eid:
                if allowed is None or eid in allowed:
                    members.add(eid)
            elif cid and (pid or tid):
                token = "PRED:" + pid if pid else f"PRED_CONTACT:{cid}:{tid}"
                unknown.add(token)
                # Fixed-upstream metric includes unknown pins on eligible owners.
                if allowed is None or cid in components:
                    members.add(token)
            elif tid:
                unassigned.add(tid)  # no independent B-layer truth for free tips
        if members:
            result.append(members)
            for member in members:
                membership.setdefault(member, set()).add(net["id"])
    return result, unknown, unassigned, membership


def score_view(gt, debug, mapping, allowed=None, excluded_gt=None, excluded_prediction=None, eligible_owners=None):
    power_gt, power_prediction = power_body_exclusions(gt, debug.get("components", []))
    excluded_gt = set(excluded_gt or ()) | power_gt
    excluded_prediction = set(excluded_prediction or ()) | power_prediction
    ids = {e["id"] for e in gt["endpoints"]} - excluded_gt
    if allowed is not None:
        ids &= allowed
    gn = [set(n["members"]) & ids for n in gt["nets"]]
    gn = [n for n in gn if n]
    pn, unknown, unassigned, membership = prediction_nets(debug, mapping, allowed, excluded_gt, excluded_prediction, eligible_owners or set())
    gp, pp = pairs(gn), pairs(pn)
    rows = metric(gp, pp)
    gs, ps = {frozenset(n) for n in gn}, {frozenset(n) for n in pn}
    opens = {e["id"] for e in gt["endpoints"] if e["status"] == "open"} & ids
    connected = {e["id"] for e in gt["endpoints"] if e["status"] == "connected"} & ids
    identified = set(mapping.values()) & ids
    attached = set(membership) & ids
    open_attached = opens & attached
    open_missing = opens - identified
    missing_connected = connected - attached
    duplicate_members = {e: sorted(n) for e, n in membership.items() if len(n) > 1}
    net_metric = metric(gs, ps)
    net_metric.update(gt_net_count=len(gs), prediction_net_count=len(ps))
    rows.update(gt_pair_count=len(gp), predicted_pair_count=len(pp),
                missing_pairs=sorted(gp-pp), false_pairs=sorted(pp-gp),
                net_metric=net_metric, pair_exact=gp == pp,
                gt_endpoint_count=len(ids), identified_endpoint_count=len(identified),
                connected_endpoint_count=len(connected), attached_connected_endpoint_count=len(connected & attached),
                missing_connected_endpoint_ids=sorted(missing_connected),
                open_endpoint_count=len(opens), correct_open_endpoint_count=len(opens - open_attached - open_missing),
                falsely_attached_open_endpoint_ids=sorted(open_attached), missing_open_identity_ids=sorted(open_missing),
                unknown_prediction_pins=sorted(unknown), unassigned_terminal_count=len(unassigned),
                duplicate_endpoint_net_membership=duplicate_members,
                strict_topology_match=(bool(ids) and gs == ps and not open_attached and not open_missing and not missing_connected and not duplicate_members))
    return rows


def evaluate_documents(gt, debug):
    physical, semantic, eligible, diagnostics, objects, endpoints, components, pins, terminals = build_alignment(gt, debug)
    excluded_gt, excluded_prediction, applied = exclusion_sets(gt, physical, components)
    power_gt, power_prediction = power_body_exclusions(gt, components)
    excluded_gt |= power_gt
    excluded_prediction |= power_prediction
    if power_gt or power_prediction:
        applied.append("policy:power_bodies_ignored")
    owners = {obj.get("source_ref", {}).get("frozen_component_id") for obj in objects.values()
              if any(e["object_id"] == obj["id"] and e["id"] in eligible for e in endpoints.values())}
    owners.discard(None)
    result = dict(
        physical_full=score_view(gt, debug, physical),
        physical_scoped=score_view(gt, debug, physical, excluded_gt=excluded_gt, excluded_prediction=excluded_prediction),
        semantic_full=score_view(gt, debug, semantic),
        semantic_scoped=score_view(gt, debug, semantic, excluded_gt=excluded_gt, excluded_prediction=excluded_prediction),
        semantic_fixed_upstream=score_view(gt, debug, semantic, eligible, excluded_gt, excluded_prediction, owners),
        scope=dict(excluded_gt_endpoint_ids=sorted(excluded_gt), excluded_prediction_component_ids=sorted(excluded_prediction),
                   applied_connectivity_exclusions=applied, declared_exclusions=gt.get("scope_exclusions", [])),
        identity=dict(gt_endpoint_count=len(endpoints), upstream_eligible_count=len(eligible), upstream_eligible_endpoint_ids=sorted(eligible),
                      physical_mapping=[dict(kind=k[0], prediction_id=k[1], endpoint_id=e) for k, e in sorted(physical.items())],
                      semantic_mapping=[dict(kind=k[0], prediction_id=k[1], endpoint_id=e) for k, e in sorted(semantic.items()) if e]),
        diagnostics=diagnostics,
        geometry=dict(scored=False, status=gt.get("geometry_annotation_status"), note="B-layer wire/junction GT is not complete; geometry metrics are N/A"),
        end_to_end=dict(scored=False, note="Complete C-layer detection/OCR/binding GT and drawing metrics are not available"))
    result["evaluation_policy"] = POLICY_VERSION
    result["semantic_fixed_upstream"]["eligibility_note"] = "Eligible objects/pin identities do not require successful contact localization; this is a subset metric, not complete-image accuracy"
    result["ambiguities"] = gt.get("ambiguities", [])
    if result["ambiguities"]:
        for field in ("physical_full", "physical_scoped", "semantic_full", "semantic_scoped", "semantic_fixed_upstream"):
            result[field]["strict_topology_match"] = False
    return result


def verify_inputs(folder, frozen_root, images, reference):
    gt_path = folder / "ground_truth.json"
    debug_path = frozen_root / folder.name / "new_netlist_debug.json"
    gt = load_json(gt_path)["pegt_gt"]
    hashes = dict(gt=sha256(gt_path), prediction=sha256(debug_path) if debug_path.exists() else None)
    if hashes["gt"] != reference["gt_sha256"]:
        raise ValueError("GT hash differs from reviewed mapping manifest")
    image_name = gt["image"]["filename"]
    if Path(image_name).name != image_name:
        raise ValueError("GT image filename must be a basename")
    image_path = images / image_name
    hashes["image"] = sha256(image_path)
    if hashes["image"] != reference["image_sha256"] or hashes["image"] != gt["image"]["sha256"]:
        raise ValueError("original image hash mismatch")
    hashes["upstream"] = {}
    for item in reference["upstream_files"]:
        relative = Path(item["relative_path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("unsafe upstream relative path")
        value = sha256(frozen_root / folder.name / relative)
        hashes["upstream"][str(relative)] = value
        if value != item["sha256"]:
            raise ValueError(f"upstream snapshot mismatch: {relative}")
    if not debug_path.exists():
        return gt, None, hashes
    if hashes["prediction"] != reference["prediction_sha256"]:
        raise ValueError("prediction hash differs from audited source_ref snapshot; re-review identities before scoring")
    debug = load_json(debug_path)
    # Detect writes while reading; the manifest also pins the exact read bytes.
    if sha256(debug_path) != hashes["prediction"] or sha256(gt_path) != hashes["gt"]:
        raise ValueError("evaluation inputs changed while reading")
    return gt, debug, hashes


def aggregate(samples):
    rows = [r for r in samples if r["status"] == "evaluated"]
    failed = [r for r in samples if r["status"] != "evaluated"]
    result = dict(expected_sample_count=len(samples), evaluated_sample_count=len(rows),
                  failed_samples=[dict(sample_id=r["sample_id"], status=r["status"], reason=r.get("reason")) for r in failed],
                  complete=not failed, geometry_scored_sample_count=0, end_to_end_scored_sample_count=0)
    for field in ("physical_full", "physical_scoped", "semantic_full", "semantic_scoped", "semantic_fixed_upstream"):
        metrics = [r[field] for r in rows]
        # Missing predictions count as empty predictions, including all GT recall.
        # Invalid truth/snapshot failures cannot be assigned a fabricated score.
        if field != "semantic_fixed_upstream":
            metrics += [r[field] for r in failed if r["status"] == "missing_prediction"]
        tp, fp, fn = (sum(r[k] for r in metrics) for k in ("tp", "fp", "fn"))
        result[field] = dict(pair_micro=metric_counts(tp, fp, fn),
                             strict_topology_count=sum(r[field]["strict_topology_match"] for r in rows),
                             strict_topology_denominator=len(samples),
                             score_valid=len(metrics) == len(samples),
                             gt_connected_endpoint_count=sum(r["connected_endpoint_count"] for r in metrics),
                             attached_connected_endpoint_count=sum(r["attached_connected_endpoint_count"] for r in metrics),
                             open_endpoint_count=sum(r["open_endpoint_count"] for r in metrics),
                             correct_open_endpoint_count=sum(r["correct_open_endpoint_count"] for r in metrics),
                             falsely_attached_open_endpoint_count=sum(len(r["falsely_attached_open_endpoint_ids"]) for r in metrics),
                             missing_open_identity_count=sum(len(r["missing_open_identity_ids"]) for r in metrics),
                             net_micro=metric_counts(*(sum(r["net_metric"][k] for r in metrics) for k in ("tp", "fp", "fn"))))
        if not result[field]["score_valid"]:
            result[field]["pair_micro"] = None
            result[field]["net_micro"] = None
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--frozen-root", type=Path, required=True)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--reference-manifest", type=Path, required=True)
    ap.add_argument("--expected-samples", type=int)
    ap.add_argument("--excluded-sample", action="append", default=[],
                    help="Explicitly allow this extra GT/prediction folder outside the reviewed sample set")
    ap.add_argument("--output", type=Path, default=Path("pegt_eval_report.json"))
    args = ap.parse_args()
    reference = load_json(args.reference_manifest)
    if reference.get("schema_version") != "pegt_frozen_identity_manifest.v1":
        ap.error("unsupported reviewed identity manifest")
    names = sorted(reference["samples"])
    excluded = set(args.excluded_sample)
    if excluded.intersection(names):
        ap.error("excluded samples must be outside the reviewed manifest")
    if args.expected_samples is not None and len(names) != args.expected_samples:
        ap.error(f"expected {args.expected_samples} samples, manifest has {len(names)}")
    gt_names = {p.parent.name for p in args.data_root.glob("*/ground_truth.json")}
    prediction_names = {p.parent.name for p in args.frozen_root.glob("*/new_netlist_debug.json")}
    extra_gt = sorted(gt_names-set(names)-excluded)
    extra_prediction = sorted(prediction_names-set(names)-excluded)
    rows = []
    for name in names:
        try:
            gt, debug, hashes = verify_inputs(args.data_root/name, args.frozen_root, args.images, reference["samples"][name])
            if debug is None:
                # Empty prediction is an explicit failure, never removed from recall.
                empty = {"physical_nets": [], "components": [], "terminals": []}
                unreferenced = json.loads(json.dumps(gt))
                for obj in unreferenced["objects"]:
                    obj["source_ref"] = {}
                for ep in unreferenced["endpoints"]:
                    ep["source_ref"] = {}
                result = evaluate_documents(unreferenced, empty)
                rows.append(dict(sample_id=name, status="missing_prediction", input_hashes=hashes, **result))
            else:
                rows.append(dict(sample_id=name, status="evaluated", input_hashes=hashes, gt_revision=gt.get("revision"), **evaluate_documents(gt, debug)))
        except (ValueError, KeyError, OSError, TypeError) as exc:
            rows.append(dict(sample_id=name, status="invalid_input", reason=str(exc)))
    report = dict(evaluator=VERSION, evaluator_sha256=sha256(__file__), created_utc=datetime.now(timezone.utc).isoformat(),
                  data_root=str(args.data_root.resolve()), frozen_root=str(args.frozen_root.resolve()), images=str(args.images.resolve()),
                  reference_manifest=str(args.reference_manifest.resolve()), reference_manifest_sha256=sha256(args.reference_manifest),
                  prediction_field="physical_nets", samples=rows, aggregate=aggregate(rows),
                  extra_gt_samples=extra_gt, extra_prediction_samples=extra_prediction,
                  limitations=["Frozen-run identity manifest must come from independent review, not be regenerated to accept changed outputs",
                               "Physical connectivity is a diagnostic distinct from semantic pin connectivity",
                               "Topology exactness does not assert OCR, device values, drawing layout, or full-image correctness",
                               "Unassigned free wire tips are reported, not scored without complete B-layer truth"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if excluded:
        report["dataset_exclusions"] = dict(declared_samples=sorted(excluded),
            ignored_gt_samples=sorted((gt_names-set(names)) & excluded),
            ignored_prediction_samples=sorted((prediction_names-set(names)) & excluded))
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(report["aggregate"], ensure_ascii=False, indent=2))
    if not report["aggregate"]["complete"] or extra_gt or extra_prediction:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
