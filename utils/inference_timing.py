"""逐图记录真实推理墙钟时间，不从局部求解时间反推总时间。"""
from datetime import datetime, timezone
from functools import wraps
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import time


SCHEMA = "pipeline_inference_timing.v1"


def file_sha256(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def synchronize_accelerators():
    """只同步已经加载且使用 GPU 的后端，不为计时额外加载模型或框架。"""
    devices = []
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.synchronize()
        devices.append("torch:" + torch.cuda.get_device_name(torch.cuda.current_device()))
    paddle = sys.modules.get("paddle")
    if paddle is not None and paddle.device.get_device().startswith("gpu"):
        paddle.device.cuda.synchronize()
        devices.append("paddle:" + paddle.device.get_device())
    return devices or ["cpu"]


def save_record(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".writing")
    temp.write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def record_pipeline_time(function):
    """计时图像处理入口的完整调用，保留函数接口与返回值。

    包括读图、五模块处理、API等待、可视化和结果写盘；不包含调用前已加载的
    共享模型，首次图像内的惰性模型初始化仍计入。起止同步 GPU，最后的哈希
    核验和计时文件写入不计入。失败记录覆盖旧计时，避免旧结果被误当作新成功。
    """
    signature = inspect.signature(function)

    @wraps(function)
    def measured(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        image = Path(bound.arguments["image_path"])
        output = Path(bound.arguments["output_dir"])
        processor = bound.arguments["self"]
        record_path = output / "inference_timing.json"
        record = dict(schema=SCHEMA, sample=image.stem, image_path=str(image.resolve()),
                      image_sha256=file_sha256(image), scope="end_to_end", clock="perf_counter",
                      includes_output_io=True, includes_shared_model_loading=False,
                      includes_lazy_initialization=True,
                      ablation_module=None if processor.ablation == "none" else processor.ablation,
                      omp_num_threads=os.environ.get("OMP_NUM_THREADS"),
                      started_utc=datetime.now(timezone.utc).isoformat(), status="running")
        save_record(record_path, record)
        started = None
        try:
            synchronize_accelerators()
            started = time.perf_counter()
            value = function(*args, **kwargs)
            record["devices"] = synchronize_accelerators()
            record["elapsed_seconds"] = time.perf_counter() - started
            netlist = output / "new_netlist.json"
            if not netlist.is_file():
                raise RuntimeError("本图未生成最终网表，不能记录为推理成功")
            record.update(status="success", netlist_sha256=file_sha256(netlist),
                          finished_utc=datetime.now(timezone.utc).isoformat())
            save_record(record_path, record)
            print(f"  端到端推理耗时: {record['elapsed_seconds']:.6f} 秒（含结果写盘）")
            return value
        except BaseException as error:
            record.update(status="failed", error_type=type(error).__name__,
                          finished_utc=datetime.now(timezone.utc).isoformat())
            if started is not None:
                record["elapsed_seconds"] = time.perf_counter() - started
            save_record(record_path, record)
            raise

    return measured
