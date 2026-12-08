"""汇总真实端到端计时；历史缺失或混合范围的数据不生成部分样本平均数。"""
import hashlib
import json
import math
from pathlib import Path


CONTRACT_FIELDS = ("scope", "clock", "includes_output_io", "includes_shared_model_loading",
                   "includes_lazy_initialization", "devices", "omp_num_threads")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def evaluate_inference_timing(prediction, images, expected_ablation):
    """只接受同范围、同配置且与原图/最终网表哈希对应的成功逐图计时。

    时间单位为秒；均值分母固定为参评图片数，任一缺失或失效则整体 N/A。
    冻结上游的拓扑重放、GED求解和局部阶段耗时均不能当作端到端推理时间。
    """
    rows, contracts = [], []
    for sample, image in images.items():
        folder = Path(prediction) / sample
        path = folder / "inference_timing.json"
        row = dict(sample=sample, path=str(path), status="unavailable")
        if not path.is_file():
            row["reason"] = "没有逐图端到端计时记录"
            rows.append(row)
            continue
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            if record.get("schema") != "pipeline_inference_timing.v1" or record.get("status") != "success":
                raise ValueError("不是成功的标准计时记录")
            if record.get("sample") != sample or record.get("ablation_module") != expected_ablation:
                raise ValueError("样本或消融配置不一致")
            if record.get("scope") != "end_to_end" or record.get("clock") != "perf_counter":
                raise ValueError("不是完整推理入口的墙钟计时")
            if (record.get("includes_output_io") is not True or
                    record.get("includes_shared_model_loading") is not False or
                    record.get("includes_lazy_initialization") is not True):
                raise ValueError("计时包含范围不符合共同口径")
            if not isinstance(record.get("devices"), list) or not record["devices"]:
                raise ValueError("缺少设备记录")
            seconds = record.get("elapsed_seconds")
            if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds <= 0:
                raise ValueError("耗时必须是有限正数，单位为秒")
            if record.get("image_sha256") != digest(image):
                raise ValueError("计时与当前原图哈希不一致")
            filename = record.get("prediction_filename", "new_netlist.json")
            if filename not in {"new_netlist.json", "new_netlist_debug.json", "inference_source_netlist.json"}:
                raise ValueError("计时关联的预测文件名不合法")
            netlist = folder / filename
            if not netlist.is_file() or record.get("netlist_sha256") != digest(netlist):
                raise ValueError("计时与当前最终网表哈希不一致")
            contract = {k: record.get(k) for k in CONTRACT_FIELDS}
            contracts.append(contract)
            row.update(status="available", elapsed_seconds=seconds, contract=contract)
        except (ValueError, TypeError, OSError, AttributeError) as error:
            row["reason"] = str(error)
        rows.append(row)
    measured = [r["elapsed_seconds"] for r in rows if r["status"] == "available"]
    same_contract = bool(contracts) and all(c == contracts[0] for c in contracts)
    complete = bool(images) and len(measured) == len(images) and same_contract
    reason = ("全部参评图片均有同口径真实计时" if complete else
              "计时配置或设备不一致，禁止混合平均" if len(measured) == len(images) and not same_contract else
              "缺少完整有效计时；不对部分样本计算整组平均，不以局部耗时或测评时间补值")
    return dict(expected_sample_count=len(images), measured_sample_count=len(measured),
                complete=complete, mean_seconds=sum(measured) / len(images) if complete else None,
                total_seconds=sum(measured) if complete else None,
                contract=contracts[0] if complete else None, note=reason, samples=rows)
