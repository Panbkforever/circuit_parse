#!/usr/bin/env python3
"""对完整主流程和消融实验的输出统一计算25项评测指标。

复用现有评分器，不加载推理模型。以原图目录确定参评样本，要求每个样本
具有完整的真实标注和预测输出，并沿用固定候选文本绑定及物理拓扑评分口径。
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

try:
    from .inference_timing_metrics import evaluate_inference_timing
except ImportError:
    from inference_timing_metrics import evaluate_inference_timing

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".webp"}
GROUPS = ("full", "wo_seg", "wo_ocr", "wo_pin_match", "wo_component_text_match", "wo_pegt",
          "wo_pegt_repair", "wo_pegt_junction")
GROUP_LABELS = dict(zip(GROUPS, ("Full", "seg消融", "ocr消融", "pin-match消融", "component-text-match消融", "PEGT消融",
                               "PEGT断线修复消融", "PEGT交点推理消融")))
# 两个子机制组名与主入口开关显式对应，只扩展来源核验，不改变任何指标定义。
GROUP_ABLATIONS = {"wo_pegt_repair": "pegt_no_repair", "wo_pegt_junction": "pegt_bfs"}
MODULES = ("seg", "ocr", "pin_match", "component_text_match", "pegt")


def metric_specs():
    """按固定顺序输出24项准确性指标及1项真实推理时间指标。"""
    rows = []

    def add(module, key, name, formula, note, direction="higher"):
        rows.append(dict(module=module, key=key, name=name, formula=formula,
                         note=note, direction=direction,
                         unit="normalized_distance" if key == "pegt_ned" else "ratio"))

    formulas = {"precision": "TP/(TP+FP)", "recall": "TP/(TP+FN)", "f1": "2TP/(2TP+FP+FN)"}
    titles = {"precision": "Precision", "recall": "Recall", "f1": "F1"}
    for stat in formulas:
        add("seg", "seg_" + stat, "Mask " + titles[stat] + "@0.50", formulas[stat],
            "十类器件；同类Mask IoU≥0.50一对一匹配；跨图累计TP/FP/FN。")
    add("seg", "seg_mask_map50", "Mask mAP50", "(1/C) Σ_c AP(c,0.50)",
        "最终保留掩码按conf排序；101点插值；有GT类别宏平均。")
    add("seg", "seg_mask_map50_95", "Mask mAP50–95", "(1/(10C)) Σ_c Σ_t AP(c,t), t=0.50:0.05:0.95",
        "与mAP50使用相同系统输出与匹配口径；不是单独IoU=0.95。")
    for stat in formulas:
        add("ocr", "ocr_text_" + stat, "文本字段 " + titles[stat], formulas[stat],
            "最终OCR纯内容；忽略大小写、空白、下划线；保留重复次数；跨图累计。")
    add("ocr", "ocr_cer", "CER", "Σ_i(S_i+D_i+I_i)/Σ_i GT字符数_i",
        "无序条目最小总字符编辑代价；计入漏检、多检；分母为有效规范化GT字符。", "lower")
    for stat in formulas:
        add("pin_match", "pin_" + stat, "引脚匹配 " + titles[stat], formulas[stat],
            "全部参评图片累计TP/FP/FN后统一计算，不区分编号类型；名称规范化保留下划线。"
            "明确编号与名称须相同；GT编号0仍可匹配任意正整数，名称须相同。")
    for stat in formulas:
        add("component_text_match", "binding_" + stat, "绑定 " + titles[stat], formulas[stat],
            "沿用固定候选评分；仅valid GT；文本原文相同且框差≤2px；未对齐预测仅审计。")
    add("component_text_match", "binding_ownership_accuracy", "归属准确率", "正确归属valid文本数/全部valid文本数",
        "包含GT为空归属；必须显式预测空归属；多归属不算正确。")
    add("component_text_match", "binding_role_accuracy", "角色准确率", "角色正确绑定文本数/归属正确的有归属文本数",
        "条件准确率；Circle/T-shape的value与terminal_name等价，其余严格比较。")
    add("component_text_match", "binding_exact_image_rate", "整图归属全对率", "全部valid文本归属正确图片数/参评图片数",
        "要求图内至少一条valid文本；只检查归属，不检查角色。")
    add("component_text_match", "binding_component_set_accuracy", "有文本器件集合全对率", "文本ID集合全对器件数/可评测有文本器件数",
        "器件级比例；排除chip、line_connector及incomplete/pending文本集合；不检查角色。")
    add("pegt", "pegt_net_topology_f1", "Net Topology F1", "2TP_pair/(2TP_pair+FP_pair+FN_pair)",
        "physical_scoped：同物理net内所有无序端点对；跨图micro计数。")
    add("pegt", "pegt_semantic_connectivity_f1", "语义连通 F1", "2TP_semantic/(2TP_semantic+FP_semantic+FN_semantic)",
        "semantic_scoped：器件对齐后，芯片优先按GT印刷编号、无明确编号时按名称确认引脚身份，"
        "再比较同net内无序端点对；沿用既有排除范围，跨全部参评图micro计数。"
        "明确编号匹配时名称差异仅诊断；不是普通文字、器件参数或型号的准确率。")
    add("pegt", "pegt_net_f1", "整网 F1", "2TP_net/(2TP_net+FP_net+FN_net)",
        "完整端点成员集合完全相同才匹配；包含单端网；跨图micro计数。")
    add("pegt", "pegt_strict_topology_rate", "严格拓扑全对率", "严格拓扑通过图片数/全部参评图片数",
        "网络分区、开路身份与状态、端点保留及重复归属检查均通过。")
    add("pegt", "pegt_ned", "NED", "(1/N) Σ_i GED_i/(GT器件数_i+GT net数_i+GT已连接端口数_i)",
        "scoped单位代价类型图编辑；精确样本取精确值，超时样本取NED上下界中点，再计算逐图平均；保留估计标记和上下界。", "lower")
    rows.append(dict(module="runtime", key="pipeline_mean_inference_seconds",
                     name="平均端到端推理耗时（秒/图）", formula="Σ_i elapsed_seconds_i/N",
                     note="逐图完整处理入口的GPU同步墙钟计时；包含读图、五模块、API等待、可视化与写盘；"
                          "不含调用前共享模型加载，图内惰性初始化计入；缺失、失败、哈希不符或范围不一致则N/A。",
                     direction="lower", unit="seconds_per_image"))
    return rows


SPECS = metric_specs()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".writing")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def digest(path):
    with Path(path).open("rb") as stream:
        result = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def link(source, destination):
    source, destination = Path(source).resolve(), Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        destination.symlink_to(source, target_is_directory=source.is_dir())
    except OSError:
        if source.is_dir():
            raise RuntimeError("目录符号链接不可用，请在支持符号链接的环境运行")
        shutil.copy2(source, destination)


def image_inventory(directory):
    if not directory.is_dir():
        raise ValueError("原图目录不存在：" + str(directory))
    images = {}
    for path in sorted(directory.iterdir()):
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        if path.stem in images or path.stem in {".", ".."} or "\\" in path.stem:
            raise ValueError("原图身份重复或无效：" + path.name)
        images[path.stem] = path
    if not images:
        raise ValueError("原图目录没有参评图片")
    return images


def selected_inventory(directory, samples=None):
    images = image_inventory(directory)
    if samples is None:
        return images
    if not samples or len(set(samples)) != len(samples):
        raise ValueError("--samples 必须非空且不能重复")
    missing = set(samples) - set(images)
    if missing:
        raise ValueError("指定图片不在原图范围：" + ", ".join(sorted(missing)))
    return {name: images[name] for name in sorted(samples)}


def flat_annotations(directory, required):
    if not directory.is_dir():
        raise ValueError("GT目录不存在：" + str(directory))
    result = {}
    for path in sorted(directory.glob("*.json")):
        value = read(path)
        if isinstance(value, dict) and not any(key in value for key in required):
            continue  # 元数据不作为样本；样本真实标注结构不完整时必须报错。
        if not isinstance(value, dict) or not all(key in value for key in required):
            raise ValueError("GT结构不完整：" + str(path))
        result[path.stem] = (path, value)
    return result


def parse_runs(raw, config=None):
    runs = {}
    if config:
        configured = read(config)
        if not isinstance(configured, dict) or set(configured) - {"runs", "schema"}:
            raise ValueError("配置只支持schema和runs字段")
        if not isinstance(configured.get("runs"), dict):
            raise ValueError("配置runs必须是组名到预测目录的对象")
        for name, path in configured["runs"].items():
            if not isinstance(path, str):
                raise ValueError("预测目录必须为字符串")
            resolved = Path(path).expanduser()
            runs[name] = resolved if resolved.is_absolute() else config.resolve().parent / resolved
    for item in raw:
        if "=" not in item:
            raise ValueError("--run 使用组名=预测目录格式")
        name, path = item.split("=", 1)
        if not name or not path or name in runs:
            raise ValueError("组名为空或重复：" + name)
        runs[name] = Path(path).expanduser()
    if not runs or set(runs) - set(GROUPS):
        raise ValueError("至少提供一组，允许组名：" + ", ".join(GROUPS))
    result = {name: runs[name].resolve() for name in GROUPS if name in runs}
    if len(set(result.values())) != len(result):
        raise ValueError("不同实验组不能使用同一预测目录")
    return result


def collect_inputs(args, runs):
    """范围内缺少真实标注或输出时终止评测，并保留范围外样本清单。"""
    from evaluate_component_text_binding import validate
    from evaluate_pin_matching import find_prediction_file, read_gt
    data_root = args.data_root.resolve()
    gt = data_root / "Data_gt"
    images = selected_inventory(data_root / "Data", args.samples)
    names = set(images)
    if args.expected_samples is not None and len(images) != args.expected_samples:
        raise ValueError("图片数量与--expected-samples不一致")
    manifest_path = gt / "component_seg/annotation_manifest.json"
    manifest = read(manifest_path)
    if not isinstance(manifest.get("records"), list):
        raise ValueError("分割GT清单缺少records")
    seg = {}
    for row in manifest["records"]:
        if row["stem"] in seg:
            raise ValueError("分割GT身份重复：" + row["stem"])
        seg[row["stem"]] = row
    all_annotations = {
        "ocr": flat_annotations(gt / "ocr", ("image", "texts")),
        "pin_match": flat_annotations(gt / "PIN_MATCH_gt", ("pins",)),
        "component_text_match": flat_annotations(gt / "COMPONENT-TEXT_MATCH_gt", ("components", "texts")),
    }
    pegt_names = {p.name for p in (gt / "PEGT_gt").iterdir() if p.is_dir() and (p / "ground_truth.json").is_file()}
    covered = {"seg": set(seg), "pegt": pegt_names,
               **{module: set(rows) for module, rows in all_annotations.items()}}
    for module, available in covered.items():
        if names - available:
            raise ValueError(module + "缺少范围内GT：" + ", ".join(sorted(names - available)))
    files = {manifest_path, gt / "component_seg/classes.txt", *images.values()}
    for name in images:
        record = seg[name]
        if Path(record["name"]).name != record["name"] or Path(record["name"]).stem != name:
            raise ValueError("分割GT图片名不合法：" + name)
        seg_image = gt / "component_seg/images" / record["name"]
        files.update((seg_image, gt / "component_seg/labelme" / (name + ".json"), gt / "PEGT_gt" / name / "ground_truth.json"))
        for module, rows in all_annotations.items():
            path, value = rows[name]
            files.add(path)
            if module == "ocr":
                if Path(value["image"]).stem != name or Path(value["image"]).name != value["image"]:
                    raise ValueError("OCR GT图片身份不一致：" + name)
                if value.get("image_sha256") and value["image_sha256"] != digest(images[name]):
                    raise ValueError("OCR GT与当前原图SHA256不一致：" + name)
            elif module == "component_text_match":
                issues = validate(value, name)
                if issues:
                    raise ValueError("文本绑定GT不合法：" + json.dumps(issues, ensure_ascii=False))
            else:
                read_gt(path)
        if seg_image.is_file() and digest(seg_image) != digest(images[name]):
            from PIL import Image
            with Image.open(seg_image) as a, Image.open(images[name]) as b:
                if a.size != b.size or a.convert("RGB").tobytes() != b.convert("RGB").tobytes():
                    raise ValueError("分割GT原图与当前Data像素不一致：" + name)
    required = ("ocr/ocr_results.json", "match/text_binding_result.json", "new_netlist_debug.json")
    provenance = {}
    absent = set()
    for group, root in runs.items():
        if not root.is_dir():
            raise ValueError("预测目录不存在：" + str(root))
        provenance[group] = {}
        for name in images:
            folder = root / name
            for rel in required:
                files.add(folder / rel)
            pin = find_prediction_file(folder)
            if pin is None:
                raise ValueError(group + "缺少引脚输出：" + name)
            files.add(pin)
            if pin.name != "pin_match.txt":
                absent.add(folder / "match/pin_match.txt")
            for rel in ("match/text_binding_diagnostics.json", "match/chip_text_resolution.json",
                        "connect_process/topology_input.png", "netlist_visualization/new_netlist_schematic.png",
                        "inference_timing.json", "new_netlist.json", "inference_source_netlist.json"):
                path = folder / rel
                if path.is_file():
                    files.add(path)
                else:
                    absent.add(path)
            debug = folder / "new_netlist_debug.json"
            if debug.is_file():
                payload = read(debug)
                if "physical_nets" not in payload:
                    raise ValueError(group + "缺少physical_nets：" + name)
                marker = payload.get("provenance", {}).get("pin_matcher")
                expected = "ablation" if group == "wo_pin_match" else "full"
                if marker is not None and marker != expected:
                    raise ValueError(f"{group}/{name}的pin_matcher={marker}，预期{expected}")
                declared = payload.get("provenance", {}).get("ablation_module")
                expected_module = None if group == "full" else GROUP_ABLATIONS.get(group, group.removeprefix("wo_"))
                if declared is not None and declared != expected_module:
                    raise ValueError(f"{group}/{name}的ablation_module不一致")
                provenance[group][name] = dict(pin_matcher=marker, ablation_module=declared)
    files.update(HERE.glob("*.py"))
    files.add(HERE / "pegt_alignment_reference.json")
    aliases = HERE / "pegt_image_aliases.json"
    if aliases.is_file():
        files.add(aliases)
    if args.config:
        files.add(args.config.resolve())
    for directory in args.pegt_reference_images:
        if directory.is_dir():
            files.update(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
    missing = [str(p) for p in files if not p.is_file()]
    if missing:
        raise ValueError("缺少测评输入，不能缩小分母：\n" + "\n".join(sorted(missing)))
    return dict(images=images, seg=seg, manifest=manifest, annotations=all_annotations,
                files=files, absent=absent, gt=gt, provenance=provenance,
                ignored_gt={module: sorted(available - names) for module, available in covered.items()})


def prepare_adapters(inputs, output):
    root = output / "adapters"
    gt = inputs["gt"]
    for name, path in inputs["images"].items():
        link(path, root / "images" / path.name)
        record = inputs["seg"][name]
        link(gt / "component_seg/images" / record["name"], root / "component_seg/images" / record["name"])
        link(gt / "component_seg/labelme" / (name + ".json"), root / "component_seg/labelme" / (name + ".json"))
        for module, rows in inputs["annotations"].items():
            path, value = rows[name]
            link(path, root / module / (name + ".json"))
    link(gt / "component_seg/classes.txt", root / "component_seg/classes.txt")
    manifest = dict(inputs["manifest"], records=[inputs["seg"][name] for name in inputs["images"]])
    save(root / "component_seg/annotation_manifest.json", manifest)
    return root


def evaluate_seg(gt_root, prediction, output):
    """调用评分器的公共函数，不纳入与当前评测无关的候选子集分数。"""
    import evaluate_component_seg as seg
    output.mkdir(parents=True)
    samples, per_image, sources, invalid = [], [], [], []
    for record in seg.load_gt(gt_root):
        predicted, audit, bad = seg.load_predictions(prediction, record, False)
        analysis = seg.analyze_image(record["objects"], predicted)
        samples.append(dict(record=record, gt=record["objects"], pred=predicted, analysis=analysis))
        tp = len(analysis["mask_matches"]["0.5"])
        per_image.append(dict(image=record["name"], gt=len(record["objects"]), predictions=len(predicted),
                              **seg.metrics(tp, len(predicted)-tp, len(record["objects"])-tp),
                              issues=analysis["issues"]))
        sources.append(dict(image=record["name"], **audit))
        invalid.extend(bad)
    summary = dict(all=seg.aggregate(samples))
    save(output / "summary.json", summary)
    save(output / "per_image.json", per_image)
    save(output / "input_audit.json", dict(sources=sources, invalid_masks=invalid))
    write_csv(output / "per_image.csv", per_image, ("image", "gt", "predictions", "tp", "fp", "fn", "precision", "recall", "f1"))
    classes = summary["all"]["classes"]
    ap = summary["all"]["pipeline_mask_ap"]["classes"]
    rows = [dict(category=row["category"], gt=row["gt"], predictions=row["predictions"],
                 **row["mask_iou50"], ap50=score["ap50"], ap50_95=score["ap50_95"]) for row, score in zip(classes, ap)]
    write_csv(output / "per_class.csv", rows, ("category", "gt", "predictions", "tp", "fp", "fn", "precision", "recall", "f1", "ap50", "ap50_95"))
    return summary


def invoke(script, arguments, folder):
    folder.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, str(HERE / script), *map(str, arguments)]
    save(folder / "command.json", command)
    with (folder / "evaluation.log").open("w", encoding="utf-8") as stream:
        completed = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, cwd=PROJECT)
    save(folder / "execution.json", dict(exit_code=completed.returncode))
    if completed.returncode:
        raise RuntimeError(f"{script}退出码{completed.returncode}；诊断见{folder/'evaluation.log'}")


def extract_metrics(raw, image_count):
    values, denominators, counts = {}, {}, {}
    seg = raw["seg"]["all"]
    ocr = raw["ocr"]["stages"]["final"]
    binding = raw["component_text_match"]["overall"]
    for module, prefix, score, n, truth, predicted in (
        ("seg", "seg_", seg["mask_iou50"], image_count, seg["gt"], seg["predictions"]),
        ("ocr", "ocr_text_", ocr["content"], image_count, ocr["counts"]["gt"], ocr["counts"]["predictions"]),
        ("component_text_match", "binding_", binding["binding"], image_count, binding["binding"]["actual"], binding["binding"]["predicted"]),
        ("pin_match", "pin_", raw["pin_match"]["overall"], raw["pin_match"]["image_count"],
         raw["pin_match"]["total_gt"], raw["pin_match"]["total_predictions"]),
    ):
        for stat in ("precision", "recall", "f1"):
            key = prefix + stat
            values[key] = score[stat]
            counts[key] = n
            denominators[key] = dict(name="预测数" if stat == "precision" else "GT数" if stat == "recall" else "预测数+GT数",
                                     value=predicted if stat == "precision" else truth if stat == "recall" else predicted+truth)
    for key, source in (("seg_mask_map50", "map50"), ("seg_mask_map50_95", "map50_95")):
        values[key] = seg["pipeline_mask_ap"][source]
        categories = sum(row["gt"] > 0 for row in seg["pipeline_mask_ap"]["classes"])
        denominators[key] = dict(name="有GT类别数" if source == "map50" else "类别与IoU阈值组合数",
                                 value=categories if source == "map50" else 10*categories)
    values["ocr_cer"] = ocr["cer"]["rate"]
    denominators["ocr_cer"] = dict(name="有效规范化GT字符数", value=ocr["cer"]["gt_characters"])
    for key, field in (("binding_ownership_accuracy", "ownership"), ("binding_role_accuracy", "roles_on_correct_bindings"),
                       ("binding_exact_image_rate", "exact_images"), ("binding_component_set_accuracy", "component_sets_with_text")):
        values[key] = binding[field]["accuracy"]
        denominators[key] = dict(name=field, value=binding[field]["total"])
    for field in ("net_topology_f1", "net_f1", "strict_topology_rate", "ned"):
        key = "pegt_" + field
        values[key] = raw["pegt"]["metrics"][field]
        if field in ("strict_topology_rate", "ned"):
            denominators[key] = dict(name="参评图片数", value=image_count)
        else:
            count_key = "pair_micro" if field == "net_topology_f1" else "net_micro"
            measure = raw["pegt_connectivity"]["aggregate"]["physical_scoped"][count_key]
            denominators[key] = dict(name="2TP+FP+FN", value=2*measure["tp"]+measure["fp"]+measure["fn"] if measure else None)
    semantic = raw["pegt_connectivity"]["aggregate"]["semantic_scoped"]
    pairs = semantic["pair_micro"]
    values["pegt_semantic_connectivity_f1"] = pairs["f1"] if semantic.get("score_valid") and pairs else None
    denominators["pegt_semantic_connectivity_f1"] = dict(
        name="2TP_semantic+FP_semantic+FN_semantic",
        value=2*pairs["tp"]+pairs["fp"]+pairs["fn"] if pairs else None)
    timing = raw["runtime"]
    values["pipeline_mean_inference_seconds"] = timing["mean_seconds"]
    denominators["pipeline_mean_inference_seconds"] = dict(name="全部参评图片数（要求计时完整）", value=image_count)
    expected = {row["key"] for row in SPECS}
    if set(values) != expected:
        raise ValueError(f"提取的指标集合不是已确认的{len(SPECS)}项")
    result = []
    for spec in SPECS:
        value = values[spec["key"]]
        if value is not None and (not isinstance(value, (int, float)) or not math.isfinite(value)):
            raise ValueError("指标不是有限数值：" + spec["key"])
        note = spec["note"]
        if spec["key"] == "pegt_ned":
            note += " 当前求解状态：" + raw["pegt"]["metadata"]["ned_status"]
        if spec["module"] == "runtime":
            note += f" 当前有效计时 {timing['measured_sample_count']}/{image_count}；" + timing["note"]
        status = "available" if value is not None else "unavailable"
        if spec["key"] == "pegt_ned" and value is not None and not raw["pegt_connectivity"]["aggregate"]["ned"]["scoped"].get("complete_exact"):
            status = "estimated"
        result.append(dict(spec, value=value, image_count=counts.get(spec["key"], image_count),
                           denominator=denominators[spec["key"]], status=status, note=note))
    return result


def evaluate_run(args, group, prediction, inputs, adapters):
    folder = args.output_dir / "runs" / group
    raw = {}
    print(f"[{group}] seg", flush=True)
    raw["seg"] = evaluate_seg(adapters / "component_seg", prediction, folder / "seg/results")
    print(f"[{group}] ocr", flush=True)
    invoke("evaluate_ocr.py", ["--gt-root", adapters / "ocr", "--prediction-root", prediction,
           "--image-root", args.data_root / "Data", "--output-dir", folder / "ocr/results", "--content-only", "--stages", "final"], folder / "ocr")
    raw["ocr"] = read(folder / "ocr/results/summary.json")
    print(f"[{group}] pin_match", flush=True)
    invoke("evaluate_pin_matching.py", ["--gt-root", adapters / "pin_match", "--prediction-root", prediction,
           "--output-dir", folder / "pin_match/results"], folder / "pin_match")
    raw["pin_match"] = read(folder / "pin_match/results/pin_matching_evaluation.json")
    print(f"[{group}] component_text_match", flush=True)
    binding_adapter = folder / "binding_adapter"
    link(adapters / "component_text_match", binding_adapter / "allimages_gt")
    link(prediction, binding_adapter / "ALL_testResultsall")
    invoke("evaluate_component_text_binding.py", ["--root", binding_adapter, "--batches", "all",
           "--output", folder / "component_text_match/results"], folder / "component_text_match")
    raw["component_text_match"] = read(folder / "component_text_match/results/metrics.json")
    print(f"[{group}] pegt (GED每图上限{args.ned_time_limit:g}秒)", flush=True)
    argv = ["--gt-root", inputs["gt"] / "PEGT_gt", "--images", adapters / "images", "--pred-root", prediction,
            "--output-dir", folder / "pegt/results", "--expected-samples", len(inputs["images"]),
            "--time-limit", args.ned_time_limit, "--workers", args.ned_workers]
    for path in args.pegt_reference_images:
        argv.extend(("--reference-images", path))
    invoke("evaluate_pegt_aligned.py", argv, folder / "pegt")
    raw["pegt"] = read(folder / "pegt/results/metrics.json")
    raw["pegt_connectivity"] = read(folder / "pegt/results/connectivity_ned.json")
    native_counts = (raw["seg"]["all"]["images"], raw["ocr"]["image_count"], raw["pin_match"]["image_count"],
                     raw["component_text_match"]["overall"]["counts"]["images"], raw["pegt"]["metadata"]["sample_count"])
    if any(n != len(inputs["images"]) for n in native_counts):
        raise ValueError("模块参评图片数不一致：" + repr(native_counts))
    if raw["component_text_match"].get("invalid_gt"):
        raise ValueError("绑定评分排除了无效GT，整组比较无效")
    expected_ablation = None if group == "full" else GROUP_ABLATIONS.get(group, group.removeprefix("wo_"))
    raw["runtime"] = evaluate_inference_timing(prediction, inputs["images"], expected_ablation)
    save(folder / "runtime/results/timing.json", raw["runtime"])
    result = dict(prediction_root=str(prediction), image_count=len(inputs["images"]),
                  metrics=extract_metrics(raw, len(inputs["images"])),
                  diagnostics=dict(inference_timing=raw["runtime"], pin_overall=raw["pin_match"]["overall"],
                                   binding_alignment_audit_count=raw["component_text_match"]["audit_count"],
                                   ned=raw["pegt_connectivity"]["aggregate"]["ned"]["scoped"],
                                   semantic_connectivity=dict(view="semantic_scoped",
                                       **raw["pegt_connectivity"]["aggregate"]["semantic_scoped"])),
                  reports={module: str(folder / module / "results") for module in (*MODULES, "runtime")})
    save(folder / "metrics.json", result)
    return result


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def comparison_rows(results):
    by_group = {group: {m["key"]: m for m in result["metrics"]} for group, result in results.items()}
    rows = []
    for spec in SPECS:
        baseline = by_group.get("full", {}).get(spec["key"])
        row = dict(module=spec["module"], key=spec["key"], name=spec["name"], direction=spec["direction"], unit=spec["unit"])
        for group, values in by_group.items():
            current = values[spec["key"]]
            if baseline and current["image_count"] != baseline["image_count"]:
                raise ValueError("比较分母对应的GT图片范围不一致：" + spec["key"])
            row[group] = current["value"]
            row[group + "_image_count"] = current["image_count"]
            row[group + "_denominator"] = current["denominator"]["value"]
            row[group + "_delta"] = current["value"] - baseline["value"] if baseline and current["value"] is not None and baseline["value"] is not None else None
            # 设备或包含范围不同的计时仍可展示，但不提供误导性的跨配置差值。
            if spec["module"] == "runtime" and baseline and results[group]["diagnostics"]["inference_timing"].get("contract") != results["full"]["diagnostics"]["inference_timing"].get("contract"):
                row[group + "_delta"] = None
        rows.append(row)
    return rows


def formatted(value, unit):
    return "N/A" if value is None else f"{value:.6f}" if unit in {"normalized_distance", "seconds_per_image"} else f"{100*value:.4f}%"


def publish(args, inputs, results, audit):
    rows = comparison_rows(results)
    groups = list(results)
    summary = dict(schema="all_25_metrics.v1", created_utc=datetime.now(timezone.utc).isoformat(),
                   measurement_valid=True, sample_count=len(inputs["images"]), samples=list(inputs["images"]),
                   metric_count=len(SPECS), definitions=SPECS, groups=results, comparison=rows,
                   ignored_out_of_scope_gt=inputs["ignored_gt"], input_audit=str(args.output_dir / "input_audit.json"),
                   all_values_available=all(m["value"] is not None for result in results.values() for m in result["metrics"]))
    save(args.output_dir / "summary.json", summary)
    flat = [dict(group=group, module=m["module"], metric=m["key"], name=m["name"], value=m["value"],
                 image_count=m["image_count"], denominator=m["denominator"]["value"], unit=m["unit"], status=m["status"], note=m["note"])
            for group, result in results.items() for m in result["metrics"]]
    write_csv(args.output_dir / "metrics.csv", flat,
              ("group", "module", "metric", "name", "value", "image_count", "denominator", "unit", "status", "note"))
    fields = ["module", "key", "name", "direction", "unit"]
    fields += [field for group in groups for field in (group, group+"_delta", group+"_image_count", group+"_denominator")]
    write_csv(args.output_dir / "comparison.csv", rows, fields)
    lines = ["# 全流程消融统一测评", "", f"参评图片 {len(inputs['images'])} 张，每组{len(SPECS)}项指标；已核实测评输入未变化。",
             "差值为本组减Full；比例指标差值以百分点显示，NED使用原始数值，推理耗时使用秒/图。N/A不是0；各模块不平均为总分。", "",
             "| 模块 | 指标 | 趋势 | " + " | ".join(GROUP_LABELS[g] for g in groups) + " |",
             "|---|---|---|" + "---:|" * len(groups)]
    for row in rows:
        lines.append("| " + " | ".join([row["module"], row["name"], "↓" if row["direction"] == "lower" else "↑",
                      *[formatted(row[g], row["unit"]) for g in groups]]) + " |")
    if "full" in groups and len(groups) > 1:
        others = [g for g in groups if g != "full"]
        lines += ["", "## 相对Full的差值", "", "| 指标 | " + " | ".join(GROUP_LABELS[g] for g in others) + " |",
                  "|---|" + "---:|" * len(others)]
        for row in rows:
            def delta(group):
                value = row[group + "_delta"]
                return "N/A" if value is None else f"{value:+.6f} s/image" if row["unit"] == "seconds_per_image" else f"{value:+.6f}" if row["unit"] == "normalized_distance" else f"{100*value:+.4f} pp"
            lines.append("| " + row["name"] + " | " + " | ".join(delta(g) for g in others) + " |")
    lines += ["", "## 评分口径", "", "引脚匹配不区分编号类型，累计全部参评图片的TP、FP、FN后统一计算Precision、Recall、F1。角色准确率仅针对正确绑定；器件文本集合指标是器件级比例。",
              "器件文本绑定沿用已确认的固定候选评分：文字原文相同、框差≤2px；未对齐新预测只进入审计。",
              "PEGT物理连接指标采用physical_scoped，新增语义连通F1采用semantic_scoped：按芯片引脚编号或名称确认身份后跨图累计连接对；参数、型号和普通标签不在此项评分范围。",
              "NED采用scoped；精确样本取精确NED，超时样本取上下界中点，再计算逐图平均；含估计值时明确标记。",
              "推理耗时读取逐图inference_timing.json，覆盖完整处理入口并包含API等待和结果写盘；不含调用前共享模型加载。"
              "缺少任一图的有效计时则整组N/A，不使用局部求解时间、GED测评时间或文件时间戳补值。",
              "组名是调用者声明的实验配置；记录可用provenance，无法仅凭结果文件证明其它四个模块完全固定。", ""]
    for group, result in results.items():
        ned = result["diagnostics"]["ned"]
        lines.append(f"- {GROUP_LABELS[group]}：NED精确 {ned['exact_sample_count']}/{ned['expected_sample_count']}；" +
                     f"中点估计 {ned.get('estimated_sample_count', ned['bounded_sample_count'])} 张；" +
                     f"平均上下界 {ned.get('mean_ned_lower_bound')}～{ned.get('mean_ned_upper_bound')}；" +
                     f"绑定对齐审计 {result['diagnostics']['binding_alignment_audit_count']} 条。")
        timing = result["diagnostics"]["inference_timing"]
        lines.append(f"  推理计时：有效 {timing['measured_sample_count']}/{timing['expected_sample_count']}；"
                     + timing["note"] + (f"；逐图累计 {timing['total_seconds']:.6f} 秒。" if timing["complete"] else "。"))
    lines += ["", "## 范围外GT", ""]
    for module, names in inputs["ignored_gt"].items():
        lines.append(f"- {module}：{len(names)}份GT没有进入本次原图/指定样本范围，清单见input_audit.json。")
    (args.output_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def protect_output(output, data_root, runs):
    if output.exists():
        raise ValueError("输出目录已存在，请使用新目录：" + str(output))
    for source in (data_root, *runs.values(), HERE):
        if output == source or output.is_relative_to(source):
            raise ValueError("输出目录不能位于GT、原图、预测或测评源码目录内")


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, default=PROJECT / "Final/Final_Data")
    p.add_argument("--run", action="append", default=[], metavar="GROUP=ROOT", help="可重复；组名：" + ", ".join(GROUPS))
    p.add_argument("--config", type=Path, help="JSON的runs对象；相对预测路径相对配置文件目录")
    p.add_argument("--output-dir", type=Path, required=True, help="必须是新目录")
    p.add_argument("--samples", nargs="+", help="仅用于明确指定子集；使用图片主干名，所有模块/组使用同一子集")
    p.add_argument("--expected-samples", type=int)
    p.add_argument("--ned-time-limit", type=float, default=60, help="每图GED求解上限，秒")
    p.add_argument("--ned-workers", type=int, default=2)
    p.add_argument("--pegt-reference-images", type=Path, action="append", default=None)
    p.add_argument("--check-only", action="store_true", help=f"仅检查{len(SPECS)}项所需输入并保存审计，不计算分数")
    return p


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    args.data_root = args.data_root.resolve()
    args.output_dir = args.output_dir.resolve()
    audit, results = None, {}
    try:
        if args.ned_time_limit <= 0 or args.ned_workers < 1 or (args.expected_samples is not None and args.expected_samples < 1):
            raise ValueError("样本数和GED求解参数必须为正")
        args.pegt_reference_images = [path.resolve() for path in (args.pegt_reference_images or
            [path for path in (PROJECT / "experiment/pegt/45images", PROJECT / "experiment/pegt/30images") if path.is_dir()])]
        runs = parse_runs(args.run, args.config)
        protect_output(args.output_dir, args.data_root, runs)
        print("检查同一原图范围、GT和各组完整输出…", flush=True)
        inputs = collect_inputs(args, runs)
        before = {str(path.resolve()): digest(path) for path in sorted(inputs["files"])}
        original_image_set = {name: str(path) for name, path in image_inventory(args.data_root / "Data").items()}
        args.output_dir.mkdir(parents=True)
        audit = dict(schema="all_metrics_input_audit.v1", data_root=str(args.data_root),
                     samples=list(inputs["images"]), sample_count=len(inputs["images"]),
                     groups={name: str(path) for name, path in runs.items()}, input_sha256=before,
                     absent_input_paths=[str(path.resolve()) for path in sorted(inputs["absent"])],
                     ignored_out_of_scope_gt=inputs["ignored_gt"], provenance=inputs["provenance"],
                     verified_unchanged=False, check_only=args.check_only)
        save(args.output_dir / "input_audit.json", audit)
        save(args.output_dir / "metric_definitions.json", SPECS)
        save(args.output_dir / "command.json", [sys.executable, str(Path(__file__).resolve()), *(sys.argv[1:] if argv is None else argv)])
        if not args.check_only:
            adapters = prepare_adapters(inputs, args.output_dir)
            for group, prediction in runs.items():
                results[group] = evaluate_run(args, group, prediction, inputs, adapters)
                save(args.output_dir / "partial_results.json", results)
        changed = [path for path, value in before.items() if not Path(path).is_file() or digest(path) != value]
        changed += [str(path) for path in inputs["absent"] if path.exists()]
        if original_image_set != {name: str(path) for name, path in image_inventory(args.data_root / "Data").items()}:
            changed.append("Data图片清单发生变化")
        if changed:
            raise ValueError("测评输入发生变化，本次结果无效：\n" + "\n".join(changed))
        audit["verified_unchanged"] = True
        save(args.output_dir / "input_audit.json", audit)
        if args.check_only:
            save(args.output_dir / "check_result.json", dict(input_valid=True, measurement_valid=False,
                 sample_count=len(inputs["images"]), metric_count=len(SPECS), groups=list(runs), reason="仅输入检查，未计算分数"))
            print(f"输入检查通过：{len(inputs['images'])}张，{len(runs)}组，{len(SPECS)}项所需输入完整。", flush=True)
        else:
            publish(args, inputs, results, audit)
            print(f"全部{len(SPECS)}项测评已完成：" + str(args.output_dir / "report.md"), flush=True)
        return 0
    except (ValueError, KeyError, TypeError, OSError, RuntimeError) as exc:
        if audit is not None:
            save(args.output_dir / "failure.json", dict(measurement_valid=False, reason=str(exc),
                 finished_groups=list(results), partial_results="partial_results.json"))
        print("测评失败：" + str(exc), file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
