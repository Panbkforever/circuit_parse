#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""模块说明：endpoint_detector相关处理逻辑。"""

import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO


def get_background_color_advanced(image):
    """获取图像背景色（取四个角的平均颜色）"""
    h, w = image.shape[:2]
    corners = [
        image[0, 0],           # 左上
        image[0, w-1],         # 右上
        image[h-1, 0],         # 左下
        image[h-1, w-1]        # 右下
    ]
    bg_color = np.mean(corners, axis=0).astype(int)
    return tuple(bg_color.tolist())


def detect_endpoints(cleaned_image, endpoint_model_path=None, device='cpu', 
                     save_dir=None, image_filename=None, endpoint_model=None):
    """函数detect_endpoints：执行对应的数据处理逻辑。"""
    if endpoint_model_path is None:
        endpoint_model_path = (
            Path(__file__).parent.parent / 'runs' / 'endDetect' / 'best.pt'
        )
    
    if endpoint_model is None and not Path(endpoint_model_path).exists():
        print(f"警告: 端点检测模型不存在 - {endpoint_model_path}")
        return {'t_shapes': [], 'circles': [], 'annotated_image': cleaned_image}
    
    print("\n" + "="*50)
    print("开始端点检测 (T形 + 圆形)...")
    print("="*50)
    
    # 优先使用调用方传入的模型，兼容原有的单次调用方式。
    if endpoint_model is None:
        endpoint_model = YOLO(str(endpoint_model_path))
    
    # 执行检测
    results = endpoint_model.predict(
        source=cleaned_image,
        conf=0.25,
        iou=0.45,
        save=False,
        show=False,
        verbose=False,
        device=device
    )
    
    # 初始化结果
    t_shapes = []
    circles = []
    
    # 创建带标注的图像副本
    annotated_image = cleaned_image.copy()
    
    # 获取背景色
    bg_color = get_background_color_advanced(cleaned_image)
    
    # 处理检测结果
    for result in results:
        if result.boxes is not None and len(result.boxes):
            for box, cls_id, conf in zip(
                result.boxes.xyxy.cpu().numpy(),
                result.boxes.cls.cpu().numpy(),
                result.boxes.conf.cpu().numpy()
            ):
                x1, y1, x2, y2 = map(int, box)
                cls_id = int(cls_id)
                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)
                
                # 将检测框内的区域填充为背景色（隐藏黑色线条）
                cv2.rectangle(annotated_image, (x1, y1), (x2, y2), bg_color, -1)
                
                # 绘制检测框和标签
                if cls_id == 0:  # 设置当前处理参数
                    color = (0, 0, 255)
                    label = f'T {conf:.2f}'
                    
                    cv2.rectangle(annotated_image, (x1, y1), (x2, y2), color, 3)
                    cv2.putText(annotated_image, label, (x1, y1 - 10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                    
                    t_shapes.append({
                        'x': cx,
                        'y': cy,
                        'x1': x1, 'y1': y1,
                        'x2': x2, 'y2': y2,
                        'conf': round(float(conf), 3)
                    })
                    
                elif cls_id == 1:  # 设置当前处理参数
                    color = (0, 255, 0)
                    label = f'C {conf:.2f}'
                    
                    cv2.rectangle(annotated_image, (x1, y1), (x2, y2), color, 3)
                    cv2.putText(annotated_image, label, (x1, y1 - 10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                    
                    circles.append({
                        'cx': cx,
                        'cy': cy,
                        'x1': x1, 'y1': y1,
                        'x2': x2, 'y2': y2,
                        'conf': round(float(conf), 3)
                    })
    
    # 打印检测结果
    print(f"\n检测到 {len(t_shapes)} 个T形端点 (triend):")
    for i, t in enumerate(t_shapes):
        print(f"  T#{i+1}: ({t['x']}, {t['y']}) conf={t['conf']}")
    
    print(f"\n检测到 {len(circles)} 个圆形端点 (circlend):")
    for i, c in enumerate(circles):
        print(f"  C#{i+1}: ({c['cx']}, {c['cy']}) conf={c['conf']}")
    
    print(f"\n总计: {len(t_shapes)} 个T形, {len(circles)} 个圆形")
    print("="*50 + "\n")
    
    # 保存结果
    if save_dir and image_filename:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # 保存标注图像
        annotated_path = save_dir / f"{image_filename}_endpoints.jpg"
        cv2.imwrite(str(annotated_path), annotated_image)
        print(f"端点检测结果已保存: {annotated_path}")
        
        # T形 (triend) - 红色
        import json
        result_data = {
            't_shapes': t_shapes,
            'circles': circles,
            'image': image_filename
        }
        json_path = save_dir / f"{image_filename}_endpoints.json"
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(result_data, f, indent=2, ensure_ascii=False)
        print(f"端点检测数据已保存: {json_path}")
    
    return {
        't_shapes': t_shapes,
        'circles': circles,
        'annotated_image': annotated_image
    }
