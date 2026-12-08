#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""统一调用各模块测评，汇总完整流程与引脚匹配消融的指标。"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
MODULE_NAMES = {
    "component_seg": "器件检测分割", "ocr": "OCR 内容识别",
    "pin_match": "引脚编号名称匹配", "text_binding": "文本器件绑定",
    "netlist_pin_match": "最终网表引脚编号名称", "pegt": "PEGT 连接与复原",
    "text_category": "文本属性分类",
}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def flat_gt(root, keys):
    """忽略目录中的清单文件，但不忽略结构错误的实际标注。"""
    if not root.is_dir():
        raise ValueError("GT 目录不存在：" + str(root))
    rows = [(p, read(p)) for p in sorted(root.glob("*.json")) if p.name != "manifest.json"]
    result = []
    for path, data in rows:
        if isinstance(data, dict) and not any(k in data for k in keys):
            continue
        if not isinstance(data, dict) or not all(k in data for k in keys):
            raise ValueError("GT 结构错误：" + str(path))
        result.append((path, data))
    if not result:
        raise ValueError("GT 为空：" + str(root))
    return result


def dataset_inputs(data_root, modules=None):
    """所有组使用同一批 GT；各模块不同的标注覆盖率单独记录。"""
    gt_root = data_root / "Data_gt"
    if modules == ["pegt"]:
        return gt_root, {}, [], [], []
    seg = gt_root / "component_seg"
    manifest = seg / "annotation_manifest.json"
    records = read(manifest)["records"]
    if not records or len({r["stem"] for r in records}) != len(records):
        raise ValueError("器件分割标注为空或图片身份重复")
    ocr = flat_gt(gt_root / "ocr", ("image", "texts"))
    pins = flat_gt(gt_root / "PIN_MATCH_gt", ("pins",))
    binding = flat_gt(gt_root / "COMPONENT-TEXT_MATCH_gt", ("components", "texts"))
    from evaluate_component_text_binding import validate
    errors = [item for p, d in binding for item in validate(d, p.stem)]
    if errors:
        raise ValueError("文本绑定 GT 结构不合法：" + json.dumps(errors, ensure_ascii=False))
    stems = {
        "component_seg": [r["stem"] for r in records],
        "ocr": [Path(d["image"]).stem for _, d in ocr],
        "pin_match": [p.stem for p, _ in pins],
        "text_binding": [p.stem for p, _ in binding],
        "netlist_pin_match": [p.stem for p, _ in pins],
    }
    for module, names in stems.items():
        if len(set(names)) != len(names):
            raise ValueError("GT 中的图片身份重复：" + module)
    gt_files = [manifest, seg / "classes.txt", seg / "candidate_eval_images.txt"]
    gt_files += [seg / "labelme" / (r["stem"] + ".json") for r in records]
    gt_files += [p for rows in (ocr, pins, binding) for p, _ in rows]
    images = [data_root / "Data" / d["image"] for _, d in ocr]
    images += [seg / "images" / r["name"] for r in records]
    return gt_root, stems, gt_files + images, pins, binding


def netlist_pairs(payload):
    """只取正式网表的主芯片语义引脚；接触点不当成编号名称配对。"""
    components = payload.get("components")
    if not isinstance(components, list):
        raise ValueError("正式网表缺少 components 列表")
    chips = [c for c in components if c.get("category") == "chip"]
    if len(chips) > 1:
        raise ValueError("正式网表存在多个芯片，当前单芯片评测不能猜测主芯片")
    rows = []
    for chip in chips:
        for pin in chip.get("pins", []):
            if pin.get("number_kind") not in ("upstream", "organization"):
                continue
            number = str(pin.get("number", ""))
            if not re.fullmatch(r"[1-9]\d*|0+[1-9]\d*", number):
                raise ValueError("语义引脚编号不是正整数：" + str(pin.get("id")))
            name = str(pin.get("name") or "")
            if "\n" in name or "\r" in name:
                raise ValueError("引脚名称中包含换行，不能转换为逐条评测输入")
            rows.append((int(number), name))
    return rows


def prediction_inputs(root, stems, label):
    """缺失输出直接报错，防止只比较成功跑出的那部分图片。"""
    if not root.is_dir():
        raise ValueError("预测目录不存在：" + str(root))
    files = []
    missing = []
    from evaluate_pin_matching import find_prediction_file
    for module, names in stems.items():
        for name in names:
            folder = root / name
            if module == "pin_match":
                path = find_prediction_file(folder)
            else:
                rel = {"component_seg": "match/text_binding_result.json",
                       "text_binding": "match/text_binding_result.json",
                       "ocr": "ocr/ocr_results.json",
                       "netlist_pin_match": "new_netlist.json"}[module]
                path = folder / rel
            if path is None or not path.is_file():
                missing.append(f"{module}: {name}")
            else:
                files.append(path)
                if module == "netlist_pin_match":
                    netlist_pairs(read(path))
            if module == "text_binding":
                diag = folder / "match/text_binding_diagnostics.json"
                if diag.exists():
                    files.append(diag)
    # 运行方式存储在调试网表中；避免把完整组误传为消融组。
    for name in sorted(set().union(*map(set, stems.values()))):
        path = root / name / "new_netlist_debug.json"
        if path.exists():
            files.append(path)
            actual = read(path).get("provenance", {}).get("pin_matcher")
            if actual is not None and actual != label:
                raise ValueError(f"{name} 的 pin_matcher={actual}，与 {label} 组不符")
    if missing:
        raise ValueError(f"{label} 组缺少 {len(missing)} 项输出，不能缩小测评分母：\n" + "\n".join(missing))
    return files


def snapshot(paths):
    return {str(p.resolve()): digest(p) for p in sorted(set(paths))}


def check_unchanged(before):
    changed = [p for p, value in before.items() if not Path(p).is_file() or digest(p) != value]
    if changed:
        raise ValueError("测评过程中输入发生变化，本次对比无效：\n" + "\n".join(changed))


def invoke(script, arguments, folder):
    """复用原测评公式，保留实际命令、全部输出与退出码。"""
    folder.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, str(HERE / script), *map(str, arguments)]
    print("正在测评：" + str(folder), flush=True)
    save(folder / "command.json", command)
    with (folder / "evaluation.log").open("w", encoding="utf-8") as stream:
        completed = subprocess.run(command, cwd=PROJECT, stdout=stream, stderr=subprocess.STDOUT)
    save(folder / "execution.json", {"exit_code": completed.returncode})
    if completed.returncode:
        raise RuntimeError(f"{script} 退出码 {completed.returncode}，详见 {folder / 'evaluation.log'}")


def links(directory, entries):
    """只在测评输出下创建适配目录，不改原 GT 和原预测。"""
    directory.mkdir(parents=True, exist_ok=True)
    for name, target in entries:
        (directory / name).symlink_to(target.resolve(), target_is_directory=target.is_dir())


def metric(values, key, name, value, images, direction="higher", note=""):
    values[key] = {"name": name, "value": value, "image_count": images,
                   "direction": direction, "note": note}


def prf(values, prefix, row, images, note=""):
    for key, title in (("precision", "精确率"), ("recall", "召回率"), ("f1", "F1")):
        metric(values, prefix + key, title, row[key], images, note=note)


def extract(module, data):
    """保留各模块原来的统计口径，不将不同指标平均为一个总分。"""
    values = {}
    if module == "component_seg":
        d = data["all"]; n = d["images"]
        prf(values, "mask_", d["mask_iou50"], n, "同类 Mask IoU≥0.50，micro P/R/F1")
        for key, title in (("map50", "Mask mAP50"), ("map50_95", "Mask mAP50–95")):
            metric(values, key, title, d["pipeline_mask_ap"][key], n, note="最终保留器件；保存置信度排序；GT 类别宏平均")
        metric(values, "exact", "整图器件全对率", d["mask_iou50"]["exact_image_rate"], n)
    elif module == "ocr":
        d = data["stages"]["final"]; n = d["image_count"]
        prf(values, "content_", d["content"], n, "只比内容；忽略大小写、空白、下划线；保留重复次数")
        metric(values, "cer", "CER", d["cer"]["rate"], n, "lower", "无序条目最小总字符编辑距离；计入漏检和多检；分母为全部 GT 字符")
        metric(values, "exact", "整图 OCR 内容全对率", d["exact_image_rate"], n)
    elif module in ("pin_match", "netlist_pin_match"):
        n = data["image_count"]
        prf(values, "pair_", data["overall"], n, "编号名称一对一匹配；GT 编号 0 匹配任意正整数；沿用引脚测评文本规范化")
        metric(values, "exact", "整图配对全对率", data["exact_image_rate"], n)
    elif module == "text_binding":
        d = data["overall"]; n = d["counts"].get("images", 0)
        note = "只计 valid GT；chip/line_connector 排除；框容差 2px；沿用固定 OCR 候选评测口径"
        prf(values, "binding_", d["binding"], n, note)
        prf(values, "explanatory_", d["explanatory"], n, note)
        for key, title in (("ownership", "文本归属准确率"), ("roles_on_correct_bindings", "正确绑定的角色准确率"),
                           ("ownership_and_roles", "归属及角色共同准确率"), ("component_sets_with_text", "有文本器件集合全对率"),
                           ("component_sets_without_text", "零文本器件集合全对率"), ("exact_images", "整图归属全对率"),
                           ("candidate_recall_observed", "可观测候选召回率")):
            metric(values, key, title, d[key]["accuracy"], n, note=note)
    elif module == "pegt":
        n = data["metadata"]["sample_count"]
        for key, value in data["metrics"].items():
            definition = data["definitions"][key]
            note = definition["definition"]
            if value is None:
                note += "；" + data["metadata"].get("manual_status" if key == "complete_reconstruction_rate" else "ned_status", "输入不足")
            metric(values, key, definition["name"], value, n, definition["direction"], note)
    return values


def prepare_pegt(args, label, root, gt_root, all_paths):
    """默认按原图几何重新对齐；冻结身份协议仅保留为显式兼容模式。"""
    manifest_path = getattr(args, "pegt_manifest_" + label)
    manual_path = getattr(args, "pegt_manual_" + label)
    pegt_gt = getattr(args, "pegt_gt_" + label) or gt_root / "PEGT_gt"
    if getattr(args, "pegt_mode", "geometry") == "geometry":
        if manifest_path:
            raise ValueError("新预测几何测评不需要旧身份清单；如需复现冻结测评请显式使用 --pegt-mode frozen")
        from evaluate_pegt_aligned import inventory
        image_map, paths = inventory(pegt_gt, args.data_root / "Data", root)
        for name in image_map:
            debug = root / name / "new_netlist_debug.json"
            if debug.is_file():
                actual = read(debug).get("provenance", {}).get("pin_matcher")
                if actual is not None and actual != label:
                    raise ValueError(f"{name} 的 pin_matcher={actual}，与 {label} 组不符")
        all_paths.extend(paths)
        alias_file = HERE / "pegt_image_aliases.json"
        if alias_file.is_file():
            all_paths.append(alias_file)
        for directory in getattr(args, "pegt_reference_images", []):
            if directory.is_dir():
                all_paths.extend(p for p in directory.iterdir() if p.is_file())
        if manual_path:
            all_paths.append(manual_path)
        return {"mode": "geometry", "manual": manual_path, "gt": pegt_gt, "names": sorted(image_map)}
    if not manifest_path:
        raise ValueError("--pegt-mode frozen 必须提供对应组的身份清单")
    manifest = read(manifest_path)
    if manifest.get("schema_version") != "pegt_frozen_identity_manifest.v1" or not manifest.get("samples"):
        raise ValueError("PEGT 核查清单结构不合法：" + str(manifest_path))
    from evaluate_pegt_connectivity_v4 import verify_inputs
    for name, reference in manifest["samples"].items():
        if Path(name).name != name or name in (".", ".."):
            raise ValueError("PEGT 样本名称不是安全的目录名")
        verify_inputs(pegt_gt / name, root, args.data_root / "Data", reference)
        all_paths.append(pegt_gt / name / "ground_truth.json")
        all_paths.append(root / name / "new_netlist_debug.json")
        for item in reference["upstream_files"]:
            all_paths.append(root / name / item["relative_path"])
    all_paths.append(manifest_path)
    if manual_path:
        all_paths.append(manual_path)
    return {"mode": "frozen", "manifest": manifest_path, "manual": manual_path, "gt": pegt_gt,
            "names": sorted(manifest["samples"])}


def pegt_truth(path):
    """允许两组核查身份不同，但实际图像、器件、端点及连接真值必须一致。"""
    gt = read(path)["pegt_gt"]
    image = gt["image"]
    fields = ("objects", "endpoints", "nets", "scope_exclusions", "ambiguities")
    def without_refs(value):
        if isinstance(value, dict):
            return {k: without_refs(v) for k, v in value.items() if k != "source_ref"}
        if isinstance(value, list):
            return [without_refs(v) for v in value]
        return value
    return {"image": {k: image[k] for k in ("filename", "sha256", "width", "height")},
            **{k: without_refs(gt.get(k)) for k in fields}}


def evaluate_group(args, label, root, gt_root, pins, binding, pegt):
    out = args.output_dir / label
    results = {}
    selected = set(getattr(args, "modules", None) or MODULE_NAMES)
    jobs = [
        ("component_seg", "evaluate_component_seg.py", ["--gt", gt_root / "component_seg", "--pred-root", root, "--output", out / "component_seg/results"], "results/summary.json"),
        ("ocr", "evaluate_ocr.py", ["--gt-root", gt_root / "ocr", "--prediction-root", root, "--image-root", args.data_root / "Data", "--output-dir", out / "ocr/results", "--content-only", "--stages", "final"], "results/summary.json"),
    ]
    for module, script, argv, report in jobs:
        if module not in selected:
            continue
        folder = out / module
        invoke(script, argv, folder)
        results[module] = {"status": "evaluated", "report": str(folder / report), "metrics": extract(module, read(folder / report))}
    pin_gt = out / "adapters/pin_gt"
    links(pin_gt, [(p.name, p) for p, _ in pins])
    for module in ("pin_match", "netlist_pin_match"):
        if module not in selected:
            continue
        folder = out / module
        prediction = root
        if module == "netlist_pin_match":
            prediction = out / "adapters/netlist_pairs"
            for path, _ in pins:
                rows = netlist_pairs(read(root / path.stem / "new_netlist.json"))
                target = prediction / path.stem / "match/pin_match.txt"
                target.parent.mkdir(parents=True, exist_ok=True)
                text = "\n".join(f"pin_no: {number}, pin_name: {name}, pin_no_bbox: (), pin_name_bbox: ()" for number, name in rows)
                target.write_text(text + "\n", encoding="utf-8")
        invoke("evaluate_pin_matching.py", ["--gt-root", pin_gt, "--prediction-root", prediction, "--output-dir", folder / "results"], folder)
        report = folder / "results/pin_matching_evaluation.json"
        results[module] = {"status": "evaluated", "report": str(report), "metrics": extract(module, read(report))}
    if "text_binding" in selected:
        adapter = out / "adapters/text_binding"
        links(adapter / "allimages_gt", [(p.name, p) for p, _ in binding])
        links(adapter, [("ALL_testResultsall", root)])
        folder = out / "text_binding"
        invoke("evaluate_component_text_binding.py", ["--root", adapter, "--batches", "all", "--output", folder / "results"], folder)
        report = folder / "results/metrics.json"
        results["text_binding"] = {"status": "evaluated", "report": str(report), "metrics": extract("text_binding", read(report)), "limitations": read(report)["limitations"]}
        results["text_category"] = {"status": "not_evaluable", "reason": "当前 GT 没有独立的最终文本属性类别标注；绑定角色准确率不能替代分类准确率。", "metrics": {}}
    if "pegt" not in selected:
        return results
    if pegt and pegt.get("mode") == "geometry":
        folder = out / "pegt"
        argv = ["--gt-root", pegt["gt"], "--pred-root", root,
                "--images", args.data_root / "Data", "--output-dir", folder / "results",
                "--expected-samples", len(pegt["names"]), "--time-limit", args.ned_time_limit,
                "--workers", args.ned_workers]
        if pegt["manual"]:
            argv += ["--manual-json", pegt["manual"]]
        for directory in args.pegt_reference_images:
            argv += ["--reference-images", directory]
        invoke("evaluate_pegt_aligned.py", argv, folder)
        report = folder / "results/metrics.json"
        results["pegt"] = {"status": "evaluated", "report": str(report),
                           "metrics": extract("pegt", read(report))}
    elif not pegt:
        from pegt_five_metrics import DEFINITIONS
        reason = "缺少本次预测对应的 PEGT 身份核查清单；不能把旧预测的 source_ref 或旧评分直接用于本次输出。"
        values = {}
        for key, (title, definition, direction) in DEFINITIONS.items():
            metric(values, key, title, None, None, direction, definition)
        results["pegt"] = {"status": "needs_reviewed_identity", "reason": reason, "metrics": values}
    else:
        folder = out / "pegt"
        adapter = out / "adapters/pegt"
        links(adapter / "gt", [(name, pegt["gt"] / name) for name in pegt["names"]])
        links(adapter / "predictions", [(name, root / name) for name in pegt["names"]])
        base = ["--data-root", adapter / "gt", "--frozen-root", adapter / "predictions", "--images", args.data_root / "Data", "--reference-manifest", pegt["manifest"]]
        raw = folder / "connectivity.json"
        invoke("evaluate_pegt_gt.py", base + ["--output", raw], folder / "connectivity")
        with_ned = folder / "connectivity_ned.json"
        invoke("add_pegt_ned.py", ["--input-report", raw, "--output", with_ned, *base, "--time-limit", args.ned_time_limit, "--workers", args.ned_workers], folder / "ned")
        report = folder / "metrics.json"
        argv = ["--report-json", with_ned, "--metrics-json", report, "--output", folder / "report.md"]
        if pegt["manual"]:
            argv += ["--manual-json", pegt["manual"]]
        invoke("build_pegt_evaluation_report.py", argv, folder / "public")
        results["pegt"] = {"status": "evaluated", "report": str(report), "metrics": extract("pegt", read(report))}
    return results


def comparison(groups, selected=None):
    """差值使用消融减完整；只比较同模块、同指标、同分母。"""
    rows = []
    for module, title in MODULE_NAMES.items():
        if selected is not None and module not in selected and not (module == "text_category" and "text_binding" in selected):
            continue
        keys = sorted({k for group in groups.values() for k in group.get(module, {}).get("metrics", {})})
        if not keys:
            keys = ["unavailable"]
        for key in keys:
            full = groups.get("full", {}).get(module, {}).get("metrics", {}).get(key)
            ablation = groups.get("ablation", {}).get(module, {}).get("metrics", {}).get(key)
            example = full or ablation
            if full and ablation and full["value"] is not None and ablation["value"] is not None and full["image_count"] != ablation["image_count"]:
                raise ValueError("两组指标的图片分母不同：" + module + "." + key)
            f = full["value"] if full else None; a = ablation["value"] if ablation else None
            notes = [example["note"]] if example else []
            for label, group in groups.items():
                result = group.get(module, {})
                if result.get("reason"):
                    notes.append(label + "：" + result["reason"])
            if full and ablation and full["note"] != ablation["note"]:
                notes.append("ablation：" + ablation["note"])
            rows.append({"module": module, "module_name": title, "metric": key,
                         "metric_name": example["name"] if example else "无法计分",
                         "full": f, "ablation": a, "delta_ablation_minus_full": a - f if a is not None and f is not None else None,
                         "image_count": example["image_count"] if example else None,
                         "direction": example["direction"] if example else "", "note": "；".join(notes)})
    return rows


def write_summary(args, groups, rows, audit):
    summary = {"schema": "pipeline_evaluation.v1", "created_utc": datetime.now(timezone.utc).isoformat(),
               "data_root": str(args.data_root), "gt_policy": "同模块两组使用相同 GT；各模块覆盖率单列；不计算跨模块平均总分",
               "all_modules_scored": all(result["status"] == "evaluated" and all(m["value"] is not None for m in result["metrics"].values())
                                         for modules in groups.values() for result in modules.values()),
               "input_audit": str(args.output_dir / "input_audit.json"), "groups": groups, "comparison": rows}
    save(args.output_dir / "summary.json", summary)
    save(args.output_dir / "input_audit.json", audit)
    with (args.output_dir / "summary.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    lines = ["# 完整流程与引脚匹配消融统一测评", "", "差值为消融减完整。P/R/F1、准确率以百分比显示，差值为百分点；CER 越低越好，NED 按原始数值显示。",
             "各模块的 GT 覆盖率不同，不能将本表各指标平均为一个总分。N/A 表示没有可用评分，不能当作 0。", "",
             "| 模块 | 指标 | 图片数 | 完整 | 消融 | 消融−完整 | 趋势 |", "|---|---|---:|---:|---:|---:|---|"]
    for row in rows:
        scale = 1 if row["metric"] == "ned" else 100
        def fmt(v):
            return "N/A" if v is None else f"{v * scale:.4f}" + ("%" if scale == 100 else "")
        delta = row["delta_ablation_minus_full"]
        change = "N/A" if delta is None else f"{delta * scale:+.4f}" + (" pp" if scale == 100 else "")
        lines.append(f"| {row['module_name']} | {row['metric_name']} | {row['image_count'] or 'N/A'} | {fmt(row['full'])} | {fmt(row['ablation'])} | {change} | {'越低越好' if row['direction'] == 'lower' else '越高越好' if row['direction'] else ''} |")
    lines += ["", "## 口径与未计分原因", ""]
    lines += [f"- {row['module_name']} / {row['metric_name']}：{row['note']}" for row in rows if row["note"]]
    lines += ["", "逐图错误及各模块原始报告位于 full/、ablation/ 下；evaluation.log 记录完整调用输出。",
              "最终网表引脚配对读 new_netlist.json 的芯片语义引脚，排除没有语义编号的 contact_only 接触点。",
              "PEGT 默认根据GT位置重新对齐新预测，旧预测内部编号与哈希不参与身份选择；完整复原率还需同一输入的逐图人工核查。"]
    (args.output_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, default=PROJECT / "Final/Final_Data")
    p.add_argument("--full-root", type=Path)
    p.add_argument("--ablation-root", type=Path)
    p.add_argument("--output-dir", type=Path, required=True, help="新目录，避免覆盖已有实验报告")
    p.add_argument("--modules", nargs="+", choices=[x for x in MODULE_NAMES if x != "text_category"],
                   default=[x for x in MODULE_NAMES if x != "text_category"], help="默认测全部模块；--modules pegt只测连接与复原")
    p.add_argument("--pegt-mode", choices=("geometry", "frozen"), default="geometry",
                   help="默认按原图位置重新对齐新预测；frozen仅用于复现旧身份清单测评")
    p.add_argument("--pegt-reference-images", type=Path, action="append",
                   help="GT原始标注图片目录；文件编码变化时必须验证像素完全一致")
    for label in ("full", "ablation"):
        p.add_argument("--pegt-manifest-" + label, type=Path, help="本次输出的人工身份核查清单")
        p.add_argument("--pegt-manual-" + label, type=Path, help="完整复原率所需的逐图人工核查文件")
        p.add_argument("--pegt-gt-" + label, type=Path, help="与身份核查清单对应的 PEGT GT；省略则用公共 GT")
    p.add_argument("--ned-time-limit", type=float, default=60)
    p.add_argument("--ned-workers", type=int, default=2)
    return p


def main():
    p = parser(); args = p.parse_args()
    if not args.full_root and not args.ablation_root:
        p.error("至少提供 --full-root 或 --ablation-root；提供两者则自动对比")
    if args.ned_time_limit <= 0 or args.ned_workers < 1:
        p.error("NED 时间上限和工作进程数必须为正数")
    args.data_root = args.data_root.resolve(); args.output_dir = args.output_dir.resolve()
    if args.pegt_reference_images is None:
        project = args.data_root.parent.parent
        args.pegt_reference_images = [p for p in (project / "experiment/pegt/45images", project / "experiment/pegt/30images") if p.is_dir()]
    else:
        args.pegt_reference_images = [p.resolve() for p in args.pegt_reference_images]
    if args.output_dir.exists():
        p.error("输出目录已存在，请使用一个新的目录")
    roots = {label: getattr(args, label + "_root").resolve() for label in ("full", "ablation") if getattr(args, label + "_root")}
    if len(set(roots.values())) != len(roots):
        p.error("完整组和消融组不能指向同一个目录")
    gt_root, stems, paths, pins, binding = dataset_inputs(args.data_root,args.modules)
    stems = {k:v for k,v in stems.items() if k in args.modules}
    pegt = {}
    for label, root in roots.items():
        for field in ("pegt_manifest_", "pegt_manual_", "pegt_gt_"):
            value = getattr(args, field + label)
            if value:
                setattr(args, field + label, value.resolve())
        paths += prediction_inputs(root, stems, label)
        if "pegt" in args.modules:
            pegt[label] = prepare_pegt(args, label, root, gt_root, paths)
    if len(roots) == 2 and pegt and all(pegt.values()):
        if pegt["full"]["names"] != pegt["ablation"]["names"]:
            raise ValueError("两组 PEGT 核查清单覆盖的图片不同，不能直接比较")
        for name in pegt["full"]["names"]:
            if pegt_truth(pegt["full"]["gt"] / name / "ground_truth.json") != pegt_truth(pegt["ablation"]["gt"] / name / "ground_truth.json"):
                raise ValueError("两组 PEGT 的实际标注真值不一致：" + name)
    before = snapshot(paths)
    if pegt:
        stems["pegt"] = next(iter(pegt.values()))["names"]
    scripts = snapshot([path for path in HERE.glob("*.py")])
    args.output_dir.mkdir(parents=True)
    save(args.output_dir / "input_audit.json", {"before": before, "scripts": scripts, "coverage": stems, "verified_unchanged": False})
    groups = {}
    try:
        for label, root in roots.items():
            groups[label] = evaluate_group(args, label, root, gt_root, pins, binding, pegt.get(label))
        check_unchanged(before); check_unchanged(scripts)
        audit = {"before": before, "scripts": scripts, "coverage": stems, "verified_unchanged": True}
        write_summary(args, groups, comparison(groups,args.modules), audit)
    except Exception as exc:
        save(args.output_dir / "failure.json", {"reason": str(exc), "completed_groups": groups, "comparison_valid": False})
        raise
    print("统一报告：" + str(args.output_dir / "report.md"), flush=True)
    unavailable = [label + ":" + module for label, modules in groups.items() for module, result in modules.items() if result["status"] != "evaluated"]
    if unavailable:
        print("以下模块尚不能计分，原因已写入报告：" + "、".join(unavailable), flush=True)


if __name__ == "__main__":
    main()
