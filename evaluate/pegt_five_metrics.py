"""最新PEGT五项正式指标；原始评分与人工核查证据保留为诊断。"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from pegt_ned import reported_ned

SCHEMA = "pegt_five_metrics.v2"
VIEW = "physical_scoped"
DEFINITIONS = {
    "net_topology_f1": ("Net Topology F1（连通 F1）", "同一net内所有无序端点对的F1；数据集先合并TP/FP/FN再计算。", "higher"),
    "semantic_connectivity_f1": ("语义连通 F1", "semantic_scoped完整范围：器件对齐后，芯片优先按GT印刷编号、无明确编号时按名称确认引脚身份，再比较同net内无序端点对；跨全部参评图累计TP/FP/FN计算micro F1。", "higher"),
    "net_f1": ("整网 F1", "每个net的端点成员集合必须完全一致；按完整网络计算micro F1。", "higher"),
    "strict_topology_rate": ("严格拓扑全对率", "网络分区、单端有线网络、开路状态、端点保留及重复归属检查全部通过的图片数/参评图片数。", "higher"),
    "ned": ("NED", "GED/(GT器件数+GT net数+GT已连接端口数)；精确求解取精确值，超时取NED上下界中点，数据集取逐图算术平均。", "lower"),
}


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def manual_records(manual):
    if not manual or not isinstance(manual.get("samples"), list):
        return {}, "缺少包含逐图记录的人工核查文件"
    result = {}
    for row in manual["samples"]:
        name = row.get("sample_id") or row.get("sample")
        if not name or name in result:
            return {}, "人工核查图片身份缺失或重复"
        result[name] = row
    return result, None


def verified_manual(sample, records, manual):
    row = records.get(sample["sample_id"])
    if row is None:
        return None, "没有对应的逐图人工核查"
    if row.get("reviewed") is not True or row.get("marker_status", "reviewed") != "reviewed":
        return None, "人工结论尚未完成或需要按新规则重判"
    policy = sample.get("evaluation_policy")
    if not policy or row.get("evaluation_policy", manual.get("evaluation_policy")) != policy:
        return None, "人工核查与自动评分的规则版本不一致"
    hashes = sample.get("input_hashes")
    if not hashes or row.get("input_hashes") != hashes:
        return None, "人工核查未锁定同一份原图、GT、预测及上游输入"
    if row.get("mark") not in ("✅", "❌❌", "❌", "❌✅"):
        return None, "人工结论未裁定"
    return row, None


def summarize(report, manual=None):
    aggregate = report["aggregate"]
    samples = report["samples"]
    names = [s["sample_id"] for s in samples]
    expected = aggregate["expected_sample_count"]
    if expected != len(samples) or len(set(names)) != len(names):
        raise ValueError("参评图片数量或身份与汇总不一致")
    records, manual_error = manual_records(manual)
    public = []
    for sample in samples:
        physical = sample.get(VIEW, {})
        scored = sample.get("status") in ("evaluated", "missing_prediction") and bool(physical)
        semantic = sample.get("semantic_scoped", {})
        semantic_scored = sample.get("status") in ("evaluated", "missing_prediction") and bool(semantic)
        ned = sample.get("ned", {}).get("scoped", {})
        reviewed, reason = verified_manual(sample, records, manual or {})
        metrics = {
            "net_topology_f1": physical.get("f1") if scored else None,
            "semantic_connectivity_f1": semantic.get("f1") if semantic_scored else None,
            "net_f1": physical.get("net_metric", {}).get("f1") if scored else None,
            "strict_topology_rate": int(bool(physical.get("strict_topology_match"))) if scored else None,
            "ned": reported_ned(ned),
        }
        issues = []
        for key, label in (("missing_pairs", "漏连端点对"), ("false_pairs", "误连端点对"),
                           ("missing_connected_endpoint_ids", "缺失有线端点"),
                           ("falsely_attached_open_endpoint_ids", "开路端点误接"),
                           ("missing_open_identity_ids", "开路端点身份缺失")):
            if physical.get(key):
                issues.append(label + ": " + json.dumps(physical[key], ensure_ascii=False))
        if sample.get("status") not in ("evaluated", "missing_prediction"):
            issues.append("输入异常: " + str(sample.get("reason", sample.get("status"))))
        if reviewed and reviewed.get("result"):
            issues.append("人工: " + str(reviewed["result"]))
        public.append(dict(sample_id=sample["sample_id"], metrics=metrics,
                           ned_is_estimate=metrics["ned"] is not None and not ned.get("exact", False),
                           manual_mark=reviewed["mark"] if reviewed else None,
                           manual_status=reason, issues=issues))
    view = aggregate[VIEW]
    valid = view.get("score_valid", False)
    semantic_view = aggregate.get("semantic_scoped", {})
    semantic_pairs = semantic_view.get("pair_micro")
    semantic_valid = bool(semantic_view.get("score_valid") and semantic_pairs)
    semantic_status = ("已按全部参评图片累计语义连接对计分" if semantic_valid else
                       "缺少完整有效的semantic_scoped评分；不使用物理连通或前置正确子集代替")
    ned_summary = aggregate.get("ned", {}).get("scoped", {})
    all_reviewed = bool(public) and all(s["manual_mark"] is not None for s in public)
    strict_count = view.get("strict_topology_count")
    strict_denominator = view.get("strict_topology_denominator")
    strict_valid = valid and strict_denominator == expected and bool(expected)
    metrics = {
        "net_topology_f1": (view.get("pair_micro") or {}).get("f1") if valid else None,
        "semantic_connectivity_f1": semantic_pairs.get("f1") if semantic_valid else None,
        "net_f1": (view.get("net_micro") or {}).get("f1") if valid else None,
        "strict_topology_rate": strict_count / expected if strict_valid else None,
        "ned": ned_summary.get("mean_ned"),
    }
    policies = sorted({s.get("evaluation_policy", "未标注（历史评分）") for s in samples})
    return dict(schema=SCHEMA, metrics=metrics,
                definitions={k: dict(name=v[0], definition=v[1], direction=v[2]) for k, v in DEFINITIONS.items()},
                metadata=dict(sample_count=expected, connectivity_view=VIEW, semantic_connectivity_view="semantic_scoped", ned_view="scoped",
                              semantic_connectivity_status=semantic_status,
                              evaluation_policies=policies,
                              strict_topology_pass_count=strict_count if strict_valid else None,
                              manual_reviewed_count=sum(s["manual_mark"] is not None for s in public),
                              complete_reconstruction_pass_count=sum(s["manual_mark"] == "✅" for s in public) if all_reviewed else None,
                              manual_status="已逐图核查并验证同一输入" if all_reviewed else manual_error or "部分人工核查缺失、过期或未完成；不输出全批复原率",
                              ned_status="精确" if ned_summary.get("complete_exact") else "含上下界中点估计" if metrics["ned"] is not None else "未计算或缺少上下界",
                              ned_is_estimate=metrics["ned"] is not None and not ned_summary.get("complete_exact", False),
                              note="正式五项与统一总入口一致；人工完整复原不再作为正式指标，人工核查仅保留为诊断。原始计数及编辑证据仍保留用于复核。"),
                samples=public)


def format_score(value):
    return f"{value * 100:.2f}%" if value is not None else "N/A"


def format_ned(value):
    return f"{value:.6f}" if value is not None else "N/A"


def render(summary):
    metadata = summary["metadata"]
    n = metadata["sample_count"]
    lines = [f"# {n}张 PEGT 测评（五项指标）", "",
             "物理连接指标使用physical_scoped，语义连通F1使用semantic_scoped，NED使用scoped。", "",
             "评分规则版本：" + "、".join(metadata["evaluation_policies"]) + "。", "",
             "| 指标 | 结果 | 定义 |", "|---|---:|---|"]
    for key, (name, definition, _) in DEFINITIONS.items():
        value = summary["metrics"][key]
        display = format_ned(value) if key == "ned" else format_score(value)
        lines.append(f"| {name} | {display} | {definition} |")
    lines += ["", "语义连通状态：" + metadata["semantic_connectivity_status"] + "。",
              "NED状态：" + metadata["ned_status"] + "。",
              "语义连通F1按引脚身份计分；明确编号匹配时名称差异仅作诊断，不全面评价型号、参数及普通文本。",
              "沿用已确认计分范围：电源本体忽略，供电端标记仍评价；单横杠为T-shape；文本上横线有无均接受；星号丢弃；已声明的特殊待定内容排除。",
              "人工核查记录仅作为附加诊断保留，不列为正式五项指标。", "",
              "| 图片 | 连通 F1 | 语义连通 F1 | 整网 F1 | 严格拓扑 | NED |",
              "|---|---:|---:|:---:|---:|:---:|"]
    for sample in summary["samples"]:
        m = sample["metrics"]
        strict = "N/A" if m["strict_topology_rate"] is None else "通过" if m["strict_topology_rate"] else "未通过"
        ned_display = format_ned(m['ned']) + ("（估计）" if sample.get("ned_is_estimate") else "")
        lines.append(f"| {sample['sample_id'].replace('|', '／')} | {format_score(m['net_topology_f1'])} | {format_score(m['semantic_connectivity_f1'])} | {format_score(m['net_f1'])} | {strict} | {ned_display} |")
    lines += ["", "## 逐图问题说明", ""]
    for sample in summary["samples"]:
        lines += ["### " + sample["sample_id"], ""]
        if sample["issues"]:
            lines += ["- " + x for x in sample["issues"]] + [""]
        else:
            lines += ["自动连接检查未列出错误。", ""]
    return "\n".join(lines)


def write_outputs(report_path, output_path, manual_path=None, metrics_path=None):
    report_path, output_path = Path(report_path), Path(output_path)
    summary = summarize(load(report_path), load(manual_path) if manual_path else None)
    summary["metadata"]["source_report"] = str(report_path)
    summary["metadata"]["source_report_sha256"] = hashlib.sha256(report_path.read_bytes()).hexdigest()
    metrics_path = Path(metrics_path) if metrics_path else output_path.with_suffix(".metrics.json")
    if metrics_path.resolve() == report_path.resolve() or output_path.resolve() == report_path.resolve():
        raise ValueError("五指标输出不能覆盖原始评分证据")
    if metrics_path.resolve() == output_path.resolve():
        raise ValueError("Markdown报告与五指标JSON需要使用不同输出路径")
    for path, content in ((output_path, render(summary)),
                          (metrics_path, json.dumps(summary, ensure_ascii=False, indent=2) + "\n")):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    return summary
