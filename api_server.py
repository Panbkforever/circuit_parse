#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
PCB 图像解析 API 服务
基于 FastAPI，接收图片上传，返回 new_netlist.json 结果
"""

import sys
import json
import shutil
import tempfile
from pathlib import Path
from datetime import datetime
import time

# 添加项目根目录
project_root = Path(__file__).parent.absolute()
sys.path.insert(0, str(project_root))

import torch
from ultralytics import YOLO
from utils.image_processor import ImageProcessor
from utils.config import Config

from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import JSONResponse, HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
import uvicorn
from PIL import Image

# ============================================================
#  应用初始化
# ============================================================

app = FastAPI(
    title="PCB 图像解析 API",
    description="上传 PCB 电路图，自动识别元件、文本、导线连接，返回 JSON 网表",
    version="1.0.0"
)

# 全局模型（懒加载）
line_connector_model = None
segmentation_model = None
image_processor = None
_device = None

UPLOAD_DIR = project_root / "api_uploads"
OUTPUT_DIR = project_root / "api_outputs"
UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)


def get_device():
    if torch.cuda.is_available():
        return 0
    return 'cpu'


def load_models():
    """加载所有模型（首次请求时调用）"""
    global line_connector_model, segmentation_model, image_processor, _device

    if segmentation_model is not None and line_connector_model is not None:
        return  # 已加载

    config = Config()
    _device = get_device()
    print(f"[API] 使用设备: {_device}")

    print(f"[API] 加载分割模型: {config.segmentation_model_path}")
    segmentation_model = YOLO(str(config.segmentation_model_path))

    print(f"[API] 加载line_connector模型: {config.line_connector_model_path}")
    line_connector_model = YOLO(str(config.line_connector_model_path))

    image_processor = ImageProcessor()
    print("[API] 所有模型加载完成 ✓")


# ============================================================
#  API 路由
# ============================================================

@app.get("/", response_class=HTMLResponse)
async def index():
    """返回前端页面"""
    html_path = project_root / "api_templates" / "index.html"
    if html_path.exists():
        return html_path.read_text(encoding="utf-8")
    return "<h1>PCB Image API is running</h1>"


@app.post("/api/detect")
async def detect_image(
    image: UploadFile = File(...),
    mode: str = Form("detect_and_segment"),
):
    """
    上传 PCB 图像，执行完整解析流程，返回 new_netlist.json

    Args:
        image: PCB 电路图图片文件
        mode: 运行模式 (detect_and_segment / detect_only)

    Returns:
        netlist JSON 数据
    """
    start_time = time.time()  # 新增：开始计时
    # 验证文件类型
    ext = Path(image.filename).suffix.lower() if image.filename else ".png"
    if ext not in (".jpg", ".jpeg", ".png", ".bmp", ".tiff"):
        return JSONResponse(
            status_code=400,
            content={"error": f"不支持的图像格式: {ext}，仅支持 jpg/png/bmp/tiff"}
        )

    # 生成唯一输出目录
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    img_stem = Path(image.filename).stem if image.filename else "upload"
    run_dir = OUTPUT_DIR / f"{timestamp}_{img_stem}"
    run_dir.mkdir(parents=True, exist_ok=True)

    # 保存上传的图片
    img_path = run_dir / f"{img_stem}{ext}"
    try:
        contents = await image.read()
        with open(img_path, "wb") as f:
            f.write(contents)
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"error": f"保存上传文件失败: {str(e)}"}
        )

    print(f"[API] 收到图片: {image.filename} ({len(contents)} bytes)")

    # 加载模型
    try:
        load_models()
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"error": f"模型加载失败: {str(e)}"}
        )

    # 执行检测流程
    try:
        print(f"[API] 开始处理: {img_path}")
        print(f"[API] 输出目录: {run_dir}")

        if mode != "detect_and_segment":
            return JSONResponse(
                status_code=400,
                content={"error": f"不支持的运行模式: {mode}"},
            )
        image_processor.process_detection_and_segmentation(
            str(img_path),
            segmentation_model,
            output_dir=str(run_dir),
            segmentation_conf=0.05,
            enable_endpoint_detection=True,
            line_connector_model=line_connector_model,
        )

    except Exception as e:
        import traceback
        traceback.print_exc()
        return JSONResponse(
            status_code=500,
            content={"error": f"图像处理失败: {str(e)}"}
        )

    # 读取生成的 new_netlist.json
    netlist_path = run_dir / "new_netlist.json"
    if not netlist_path.exists():
        # 尝试在子目录中查找
        found = list(run_dir.rglob("new_netlist.json"))
        if found:
            netlist_path = found[0]
        else:
            return JSONResponse(
                status_code=500,
                content={
                    "error": "new_netlist.json 未生成",
                    "output_dir": str(run_dir)
                }
            )

    try:
        with open(netlist_path, "r", encoding="utf-8") as f:
            netlist = json.load(f)
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"error": f"读取 new_netlist.json 失败: {str(e)}"}
        )

    # 收集端点检测结果
    endpoints_data = None
    endpoints_dir = run_dir / "endpoints"
    if endpoints_dir.exists():
        ep_files = list(endpoints_dir.glob("*.json"))
        if ep_files:
            try:
                with open(ep_files[0], "r", encoding="utf-8") as f:
                    endpoints_data = json.load(f)
            except Exception:
                pass

    # 读取图片尺寸
    img_w, img_h = 0, 0
    try:
        pil_img = Image.open(str(img_path))
        img_w, img_h = pil_img.size
    except Exception:
        pass

    # 调试证据保存在根目录 new_netlist_debug.json，不随中间目录清理。
    cleanup_intermediates(run_dir, img_path)

    # 整理返回结果
    result = {
        "success": True,
        "filename": image.filename,
        "image_url": f"/api/image/{run_dir.relative_to(OUTPUT_DIR)}/{img_path.name}",
        "image_size": [img_w, img_h],
        "components_count": len(netlist.get("components", [])),
        "nets_count": len(netlist.get("nets", [])),
        # 正式网表不再保存派生电气图；同网重复接触只统计一次引脚归属。
        "net_memberships_count": sum(
            len({member['pin_id'] for member in net.get('members', []) if member.get('pin_id')})
            for net in netlist.get('nets', [])
        ),
        "netlist": netlist,
        "endpoints": endpoints_data,
        "output_dir": str(run_dir),
    }
    elapsed = time.time() - start_time  # 新增：总耗时（秒）
    minutes = int(elapsed // 60)
    seconds = int(elapsed % 60)
    print(f"[API] 处理耗时: {elapsed:.2f}秒（{minutes}分{seconds}秒）")
    return JSONResponse(content=result)


@app.get("/api/health")
async def health():
    """健康检查"""
    return {
        "status": "ok",
        "models_loaded": segmentation_model is not None and line_connector_model is not None,
        "device": str(_device) if _device is not None else "not loaded"
    }


@app.get("/api/image/{path:path}")
async def serve_image(path: str):
    """提供输出目录中的图片文件"""
    file_path = OUTPUT_DIR / path
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="图片不存在")
    # 安全检查：确保在 OUTPUT_DIR 内
    try:
        file_path.resolve().relative_to(OUTPUT_DIR.resolve())
    except ValueError:
        raise HTTPException(status_code=403, detail="禁止访问")
    return FileResponse(str(file_path))


# ============================================================
#  清理函数
# ============================================================

def cleanup_intermediates(run_dir: Path, keep_image: Path):
    """清理可再生中间产物，保留正式网表、完整调试文件和上传图片。"""
    intermediates = [
        'classes', 'connect_process', 'debug', 'detection_results',
        'original', 'processed_after_detection', 'segmented', 'segmented_out',
        'endpoints',  # 端点数据已在上面读入内存
    ]
    intermediate_files = [
        'text_results.txt', 'matching_result.png',
    ]

    removed = []
    for subdir in intermediates:
        d = run_dir / subdir
        if d.exists():
            try:
                shutil.rmtree(str(d))
                removed.append(subdir + '/')
            except Exception as e:
                print(f"[API] 清理目录失败 {subdir}: {e}")

    for fname in intermediate_files:
        f = run_dir / fname
        if f.exists():
            try:
                f.unlink()
                removed.append(fname)
            except Exception as e:
                print(f"[API] 清理文件失败 {fname}: {e}")

    if removed:
        print(f"[API] 已清理 {len(removed)} 个中间产物: {', '.join(removed)}")
    else:
        print("[API] 没有需要清理的中间产物")

    # 列出保留的文件
    remaining = list(run_dir.iterdir())
    print(f"[API] 保留文件 ({len(remaining)}个): {[r.name for r in remaining]}")


def print_banner():
    """打印 ASCII 启动横幅"""
    C = '\033[36m'     # 青色：机器人
    Y = '\033[1;33m'   # 黄色粗体：中文
    W = '\033[1;37m'   # 白色粗体：英文
    R = '\033[0m'      # 重置

    robot = [
        "      ┌──────────────────┐    ",
        "      │▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄│    ",
        "      │█ ▄▀▄    ▄▀▄ █    │    ",
        "      │█   ◉     ◉  █    │    ",
        "      │█    ╺━━╸    █    │    ",
        "      │└────┬────┘      │    ",
        "      └──────┬──────────┘    ",
    ]

    text_lines = [
        "",
        "",
        f"{Y}     西  安  交  通  大  学{R}     ",
        f"{W}     Xi'an Jiaotong University{R}     ",
        "",
        "",
        "",
    ]

    # 补齐 text 到 8 行
    while len(text_lines) < len(robot):
        text_lines.insert(0, "")
    while len(text_lines) > len(robot):
        text_lines.pop()

    print()
    for r, t in zip(robot, text_lines):
        print(f"{C}{r}{R}  {t}")
    print()
    print(f"  {W}PCB 图像解析系统  ·  API v1.0  ·  http://localhost:8000{R}")
    print(f"  {R}使用前必须联系公司运维加上端口映射{R}")
    print(f"  {R}使用前必须联系公司运维加上端口映射{R}")
    print(f"  {R}使用前必须联系公司运维加上端口映射{R}")
    print(f"  {C}{'─' * 66}{R}")
    print()


# ============================================================
#  启动入口
# ============================================================

if __name__ == "__main__":
    print_banner()

    # 预加载模型（可选，首次请求时也会自动加载）
    try:
        load_models()
        print("[API] 模型预加载完成")
    except Exception as e:
        print(f"[API] 模型预加载失败（将在首次请求时加载）: {e}")

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info"
    )
