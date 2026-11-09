#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
主程序文件
功能：加载YOLO模型，执行目标检测，并将选定类别的检测框区域变为纯白色
"""

import sys
import argparse
import os
from pathlib import Path
import torch

# 添加项目根目录到Python路径
project_root = Path(__file__).parent.absolute()
sys.path.insert(0, str(project_root))

from ultralytics import YOLO
from utils.image_processor import ImageProcessor
from utils.config import Config

ABLATION_CHOICES = ('none', 'seg', 'ocr', 'pin_match', 'component_text_match', 'pegt',
                    'pegt_no_repair', 'pegt_bfs')


def resolve_ablation(ablation, pin_matcher):
    """统一新旧参数，阻止冲突配置及尚未接入的模块消融。"""
    legacy_ablation = 'pin_match' if pin_matcher == 'ablation' else 'none'
    if ablation is None:
        ablation = legacy_ablation
    elif pin_matcher is not None and ablation != legacy_ablation:
        raise ValueError('--ablation 与旧参数 --pin_matcher 指定的消融配置冲突，请只使用 --ablation')
    if ablation not in ABLATION_CHOICES:
        raise ValueError(f'未知消融配置: {ablation}')
    return ablation


def get_device():
    """自动检测可用设备"""
    if torch.cuda.is_available():
        return 0  # 使用第一个GPU
    else:
        return 'cpu'  # 使用CPU

def process_folder_images_with_segmentation(segmentation_model, line_connector_model, image_processor, input_folder, segmentation_conf, output_dir):
    """复用模型逐张处理图像，每张图像写入独立的同名目录。"""
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
    input_images = sorted(
        (file for file in input_folder.iterdir()
         if file.is_file() and file.suffix.lower() in image_extensions),
        key=lambda file: file.name.lower(),
    )
    if not input_images:
        print(f"警告: 在 {input_folder} 目录中未找到图像文件")
        return False

    # 同名但扩展名不同的图片不能写入同一个目录，提前阻止覆盖。
    output_names = [file.stem for file in input_images]
    if len(set(output_names)) != len(output_names):
        raise ValueError("输入目录存在相同文件名主干的图片，请先改名以避免结果覆盖")
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    print(f"找到 {len(input_images)} 个待处理图像，模型在当前进程内复用")

    success_count = 0
    failed_images = []
    for i, image_path in enumerate(input_images, 1):
        image_output = output_root / image_path.stem
        print(f"\n处理图像 ({i}/{len(input_images)}): {image_path}")
        print(f"输出目录: {image_output}")
        try:
            image_processor.process_detection_and_segmentation(
                str(image_path),
                segmentation_model,
                str(image_output),
                segmentation_conf,
                enable_endpoint_detection=True,
                line_connector_model=line_connector_model,
            )
            success_count += 1
            print(f"处理完成: {image_path.name}")
        except Exception:
            import traceback
            failed_images.append(image_path.name)
            print(f"处理失败: {image_path.name}")
            traceback.print_exc()

    print(f"\n处理完成! 成功处理 {success_count}/{len(input_images)} 张图像")
    if failed_images:
        print("失败图片: " + ", ".join(failed_images))
    return not failed_images

def main():
    """主函数"""
    # 设置命令行参数
    # 例子   python main.py -i ./**.png -o runs/run1
    parser = argparse.ArgumentParser(description='电路图OCR、端点检测与元件分割')
    parser.add_argument('--image', '-i', type=str, help='单张图像路径')
    parser.add_argument('--folder', '-f', type=str, help='图像文件夹路径')
    parser.add_argument('--output', '-o', type=str, default='predict_res', help='输出目录路径')
    parser.add_argument('--segmentation-conf', '-sc', type=float, default=0.05, help='segmentation global minimum confidence')
    parser.add_argument('--text-matcher', choices=['star_joint', 'star_flow'],
                        default=os.environ.get('PCB_TEXT_MATCHER', 'star_joint'),
                        help='器件文本绑定后端；默认联合模型，star_flow 用于旧算法对照')
    parser.add_argument('--ablation', choices=ABLATION_CHOICES, default=None,
                        help='单项消融选择，默认 none；PEGT 新对照为 pegt_no_repair、pegt_bfs；pegt 保留旧版')
    parser.add_argument('--pin_matcher', choices=['full', 'ablation'], default=None,
                        help='兼容旧命令：full 为完整方法，ablation 为引脚消融；新命令请使用 --ablation')
    parser.add_argument('--text-matcher-config', type=str, default=None,
                        help='STARFlow-J 参数 JSON 路径；仅控制绑定阶段')
    parser.add_argument(
        '--mode', '-m',
        choices=['detect_and_segment'],
        default='detect_and_segment',
        help='兼容旧调用；当前仅支持完整处理流程',
    )
    

    args = parser.parse_args()
    try:
        args.ablation = resolve_ablation(args.ablation, args.pin_matcher)
    except ValueError as exc:
        parser.error(str(exc))
    args.pin_matcher = 'ablation' if args.ablation == 'pin_match' else 'full'
    # 下游按需创建匹配器，通过进程内环境传递开关，不改 Shell 或模型环境。
    os.environ['PCB_TEXT_MATCHER'] = args.text_matcher
    if args.text_matcher_config:
        os.environ['PCB_STAR_JOINT_CONFIG'] = str(Path(args.text_matcher_config).resolve())
    

    # 检查参数
    if not args.image and not args.folder:
        print("错误: 必须指定 --image 或 --folder 参数")
        print("使用 --help 查看详细用法")
        return
    
    # 初始化配置
    config = Config()
    
    # 检查模型文件是否存在
    if not config.segmentation_model_path.exists():
        print(f"错误: 分割模型文件不存在: {config.segmentation_model_path}")
        print("请先训练分割模型或检查模型路径")
        return

    if not config.line_connector_model_path.exists():
        print(f"错误: line_connector分割模型文件不存在: {config.line_connector_model_path}")
        return
    
    # 初始化图像处理器
    image_processor = ImageProcessor(ablation=args.ablation)
    
    # 加载训练好的模型
    print(f"正在加载分割模型: {config.segmentation_model_path}")
    segmentation_model = YOLO(str(config.segmentation_model_path))
    print("分割模型加载成功!")

    print(f"正在加载line_connector分割模型: {config.line_connector_model_path}")
    line_connector_model = YOLO(str(config.line_connector_model_path))
    print("line_connector分割模型加载成功!")
    
    # 获取设备信息
    device = get_device()
    print(f"使用设备: {device}")
    
    # 获取处理参数
    segmentation_conf = args.segmentation_conf
    output_dir = args.output
    
    print(f"分割置信度阈值: {segmentation_conf}")
    print(f"输出目录: {output_dir}")
    print(f"消融配置: {args.ablation}")
    print(f"引脚匹配后端: {args.pin_matcher}")
    
    # 处理单张图像
    if args.image:
        image_path = Path(args.image)
        if not image_path.exists():
            print(f"错误: 图像文件不存在: {image_path}")
            return
        
        if image_path.suffix.lower() not in ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']:
            print(f"错误: 不支持的图像格式: {image_path.suffix}")
            return
            
        image_processor.process_detection_and_segmentation(
            str(image_path),
            segmentation_model,
            output_dir,
            segmentation_conf,
            enable_endpoint_detection=True,
            line_connector_model=line_connector_model,
        )
    
    # 处理文件夹中的图像
    elif args.folder:
        input_folder = Path(args.folder)
        if not input_folder.is_dir():
            print(f"错误: 文件夹不存在: {input_folder}")
            return
            
        if not process_folder_images_with_segmentation(
            segmentation_model, line_connector_model, image_processor,
            input_folder, segmentation_conf, output_dir,
        ):
            raise SystemExit(1)

if __name__ == "__main__":
    main()
