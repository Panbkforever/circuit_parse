"""三个原生baseline的统一计时入口；不修改原生模型、算法或权重。"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from functools import wraps
import importlib.util
import inspect
import json
import os
from pathlib import Path
import sys
import time


PROJECT = Path(__file__).resolve().parents[1]
BASELINES = {"img2sim": "Img2Sim", "sina": "SINA", "netlistify": "Netlistify-main"}


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# 直接加载纯计时工具，避免将主项目根目录加入sys.path后覆盖baseline自己的依赖。
timing = load_module(PROJECT / "utils/inference_timing.py", "baseline_shared_timing")


def timed_native(function, baseline, image_key, output_key):
    """计时原生逐图完整入口，模型加载在外；返回原生结果，不更改预测图。

    原图读取、OCR、检测、拓扑、可视化及原生写盘均计入；起止同步GPU，
    使用与Full相同的perf_counter。计时JSON和哈希核验本身不计入。
    """
    signature = inspect.signature(function)

    @wraps(function)
    def measured(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        image = Path(bound.arguments[image_key])
        output = Path(bound.arguments[output_key])
        path = output / "inference_timing.json"
        record = dict(schema=timing.SCHEMA, sample=image.stem, image_path=str(image.resolve()),
                      image_sha256=timing.file_sha256(image), scope="end_to_end", clock="perf_counter",
                      includes_output_io=True, includes_shared_model_loading=False,
                      includes_lazy_initialization=True, ablation_module=None, baseline=baseline,
                      omp_num_threads=os.environ.get("OMP_NUM_THREADS"),
                      started_utc=datetime.now(timezone.utc).isoformat(), status="running",
                      prediction_filename="new_netlist_debug.json")
        # 原生SINA/Img2Sim要求在函数内部创建逐图目录，计时前不能抢先创建。
        # 启动器已拒绝整个旧输出目录，因此不会把上一次的计时误当作本次结果。
        started = None
        try:
            timing.synchronize_accelerators()
            started = time.perf_counter()
            result = function(*args, **kwargs)
            record["devices"] = timing.synchronize_accelerators()
            record["elapsed_seconds"] = time.perf_counter() - started
            prediction = output / "new_netlist_debug.json"
            if not prediction.is_file() or isinstance(result, dict) and result.get("status", "success") != "success":
                raise RuntimeError("原生推理未产生成功的最终预测")
            record.update(status="success", netlist_sha256=timing.file_sha256(prediction),
                          finished_utc=datetime.now(timezone.utc).isoformat())
            timing.save_record(path, record)
            print(f"[统一计时] {image.stem}: {record['elapsed_seconds']:.6f} 秒", flush=True)
            return result
        except BaseException as error:
            record.update(status="failed", error_type=type(error).__name__,
                          finished_utc=datetime.now(timezone.utc).isoformat())
            if started is not None:
                record["elapsed_seconds"] = time.perf_counter() - started
            timing.save_record(path, record)
            raise

    return measured


def finish_run(output, baseline, images):
    """原生结果保持不变，独立汇总新计时，并记录计时入口的代码哈希。"""
    rows = []
    for image in images:
        path = output / image.stem / "inference_timing.json"
        row = dict(sample=image.stem, status="missing")
        if path.is_file():
            row = json.loads(path.read_text(encoding="utf-8"))
        rows.append(row)
    valid = [r for r in rows if r.get("status") == "success"]
    complete = len(valid) == len(images)
    producer = dict(entry=str(Path(__file__).resolve()), entry_sha256=timing.file_sha256(__file__),
                    shared_timer=str(PROJECT / "utils/inference_timing.py"),
                    shared_timer_sha256=timing.file_sha256(PROJECT / "utils/inference_timing.py"))
    summary = dict(schema="baseline_timing_summary.v1", baseline=baseline,
                   expected_sample_count=len(images), measured_sample_count=len(valid), complete=complete,
                   mean_seconds=sum(r["elapsed_seconds"] for r in valid) / len(images) if complete else None,
                   total_seconds=sum(r["elapsed_seconds"] for r in valid) if complete else None,
                   timing_producer=producer, samples=rows)
    timing.save_record(output / "timing_summary.json", summary)
    meta_path = output / ("run_manifest.json" if baseline == "netlistify" else "run_metadata.json")
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text())
        meta["timing_producer"] = producer
        timing.save_record(meta_path, meta)
    print(f"统一计时完成: {len(valid)}/{len(images)}；平均秒/图: {summary['mean_seconds']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, choices=BASELINES)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--expected-samples", type=int, default=153)
    parser.add_argument("native_args", nargs=argparse.REMAINDER, help="-- 后可追加原生推理参数")
    args = parser.parse_args()
    source, output = args.input.resolve(), args.output.resolve()
    suffixes = {".jpg", ".jpeg", ".png", ".bmp"}
    if args.baseline == "img2sim":
        suffixes.update({".tif", ".tiff"})
    elif args.baseline == "sina":
        suffixes.add(".webp")
    images = ([source] if source.is_file() and source.suffix.lower() in suffixes else
              sorted(p for p in source.iterdir() if p.is_file() and p.suffix.lower() in suffixes))
    if not images or len(images) != args.expected_samples or len({p.stem.casefold() for p in images}) != len(images):
        parser.error("图片数量与expected-samples不符，或存在同名主干")
    if output.exists():
        parser.error("输出目录已存在，请使用新的实验目录")
    if output == source or source in output.parents:
        parser.error("输出不得位于原图目录中")
    extra = args.native_args[1:] if args.native_args[:1] == ["--"] else args.native_args
    if any(x.split("=")[0] in {"--input", "--image", "--output"} for x in extra):
        parser.error("不能通过原生附加参数覆盖输入输出")
    os.environ["OMP_NUM_THREADS"] = "1"
    folder = PROJECT / "baseline" / BASELINES[args.baseline]
    sys.path.insert(0, str(folder))
    # SINA兼容入口仅转发main，必须包装实际模块中的predict才能覆盖逐图调用。
    entry = folder / ("adapters/pipeline.py" if args.baseline == "sina" else "full_pipeline.py")
    module = load_module(entry, "timed_native_baseline")
    if args.baseline in {"img2sim", "sina"}:
        module.predict = timed_native(module.predict, args.baseline, "image_path", "out")
    else:
        module.Pipeline.run = timed_native(module.Pipeline.run, args.baseline, "path", "out")
    input_flag = "--image" if source.is_file() and args.baseline != "netlistify" else "--input"
    sys.argv = [str(entry), input_flag, str(source), "--output", str(output), *extra]
    try:
        module.main()
    finally:
        if output.is_dir():
            finish_run(output, args.baseline, images)


if __name__ == "__main__":
    main()
