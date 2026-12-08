"""模块说明：result_json_generator相关处理逻辑。"""

import json
from pathlib import Path
from typing import List, Dict, Any, Optional


def generate_result_json(
    components: List[Dict],
    connections: List[Dict],
    output_dir: str,
    filename: str = "result.json"
) -> Path:
    """函数generate_result_json：执行对应的数据处理逻辑。"""
    # 构建标准格式的数据结构
    result_data = {
        "components": _format_components(components),
        "connections": _format_connections(connections)
    }
    
    # 保存到 run 文件夹根目录
    output_path = Path(output_dir)
    json_path = output_path / filename
    
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(result_data, f, ensure_ascii=False, indent=2)
    
    print(f"✅ 结果 JSON 已保存: {json_path}")
    return json_path


def _format_components(components: List[Dict]) -> List[Dict]:
    """函数_format_components：执行对应的数据处理逻辑。"""
    formatted = []
    ref_counters = {}  # 用于生成唯一引用编号
    
    for comp in components:
        category = comp.get('category', 'unknown')
        
        # 生成引用编号（如 C1, C2, U1, R1 等）
        prefix = _get_component_prefix(category)
        if prefix not in ref_counters:
            ref_counters[prefix] = 0
        ref_counters[prefix] += 1
        ref = f"{prefix}{ref_counters[prefix]}"
        
        # 格式化元件信息
        comp_formatted = {
            "ref": ref,
            "type": _translate_category(category),
            "value": comp.get('value', ''),
            "pins": _extract_pins(comp),
            "desc": f"位置: {comp.get('bbox', (0,0,0,0))}"
        }
        
        formatted.append(comp_formatted)
    
    return formatted


def _format_connections(connections: List[Dict]) -> List[Dict]:
    """函数_format_connections：执行对应的数据处理逻辑。"""
    formatted = []
    
    for conn in connections:
        start_obj = conn.get('start_connected')
        end_obj = conn.get('end_connected')
        segment = conn.get('segment', (None, None, None))
        
        # 只有当两端都有连接对象时才记录
        if start_obj and end_obj:
            # 格式化起点
            start_str = _format_connection_endpoint(start_obj)
            # 格式化终点
            end_str = _format_connection_endpoint(end_obj)
            # 计算连接方向
            position = _calculate_connection_position(segment, start_obj, end_obj)
            
            if start_str and end_str:
                formatted.append({
                    "start": start_str,
                    "end": end_str,
                    "position": position
                })
    
    return formatted


def _get_component_prefix(category: str) -> str:
    """根据元件类别获取引用前缀"""
    category_lower = category.lower()
    
    prefix_map = {
        'capacitor': 'C',
        'cap': 'C',
        'resistor': 'R',
        'res': 'R',
        'inductor': 'L',
        'diode': 'D',
        'transistor': 'Q',
        'ic': 'U',
        'chip': 'U',
        'connector': 'J',
        'header': 'J',
        'power': 'V',
        'vdd': 'V',
        'gnd': 'G',
        'ground': 'G',
        'label': 'LB',
        'global_label': 'LB',
        'text': 'T',
    }
    
    for key, prefix in prefix_map.items():
        if key in category_lower:
            return prefix
    
    return 'U'  # 默认使用 U（IC）


def _translate_category(category: str) -> str:
    """翻译元件类别为中文"""
    category_lower = category.lower()
    
    translate_map = {
        'capacitor': '电容',
        'cap': '电容',
        'resistor': '电阻',
        'res': '电阻',
        'inductor': '电感',
        'diode': '二极管',
        'transistor': '晶体管',
        'ic': 'IC芯片',
        'chip': 'IC芯片',
        'connector': '连接器',
        'header': '连接器',
        'power': '电源符号',
        'vdd': '电源符号',
        'gnd': '接地符号',
        'ground': '接地符号',
        'label': '标签',
        'global_label': '全局标签',
        'text': '文本',
    }
    
    for key, cn_name in translate_map.items():
        if key in category_lower:
            return cn_name
    
    return category


def _extract_pins(comp: Dict) -> List[Dict]:
    """
    从元件信息中提取引脚列表
    
    目前的检测器不提供引脚信息，返回空列表或默认格式
    """
    # 如果元件有引脚信息，提取它
    if 'pins' in comp:
        return comp['pins']
    
    # 否则返回空列表
    # TODO: 后续可以结合元件位置和线段连接推断引脚
    return []


def _format_connection_endpoint(obj: Dict) -> Optional[str]:
    """函数_format_connection_endpoint：执行对应的数据处理逻辑。"""
    if not obj:
        return None
    
    obj_type = obj.get('type')
    data = obj.get('data', {})
    
    if obj_type == 'component':
        # 元件连接
        # TODO: 需要元件的引用编号和引脚号
        # 目前暂时使用类别+位置
        category = data.get('category', 'unknown')
        bbox = data.get('bbox', (0, 0, 0, 0))
        return f"{category}.{bbox}"
    
    elif obj_type == 'text':
        # 文本/标签连接
        text_content = data.get('text', '')
        
        # 判断是否为特殊标签（电源、地、全局标签）
        text_upper = text_content.upper()
        if text_upper in ['VDD', 'VCC', 'VCC3.3', 'VCC5']:
            return f"VDD.{text_content}"
        elif text_upper in ['GND', 'GNDA', 'GNDD']:
            return f"GND.{text_content}"
        else:
            return f"global_label.{text_content}"
    
    return None


def _calculate_connection_position(
    segment: tuple,
    start_obj: Dict,
    end_obj: Dict
) -> str:
    """
    计算连接方向
    
    根据线段起终点位置判断连接方向
    """
    if not segment or len(segment) < 2:
        return ""
    
    start_point, end_point = segment[0], segment[1]
    
    # 获取终点对象位置
    end_obj_data = end_obj.get('data', {})
    if 'bbox' in end_obj_data:
        bbox = end_obj_data['bbox']  # 处理检测框坐标和空间位置
        center_x = (bbox[0] + bbox[2]) / 2
        center_y = (bbox[1] + bbox[3]) / 2
        
        # 计算相对方向
        dx = center_x - end_point[0]
        dy = center_y - end_point[1]
        
        # 判断主方向
        if abs(dx) > abs(dy):
            return "right" if dx > 0 else "left"
        else:
            return "down" if dy > 0 else "up"
    
    elif 'coord' in end_obj_data:
        coord = end_obj_data['coord']
        center_x = (coord[0] + coord[2]) / 2
        center_y = (coord[1] + coord[3]) / 2
        
        dx = center_x - end_point[0]
        dy = center_y - end_point[1]
        
        if abs(dx) > abs(dy):
            return "right" if dx > 0 else "left"
        else:
            return "down" if dy > 0 else "up"
    
    return ""


# ============================================================
# 工具函数：合并检测结果和线段连接结果
# ============================================================

def merge_and_save_results(
    detection_result: Dict,
    connection_result: Dict,
    output_dir: str,
    filename: str = "result.json"
) -> Path:
    """函数merge_and_save_results：执行对应的数据处理逻辑。"""
    # 提取元件列表
    components = detection_result.get('components', [])
    
    # 提取连接关系
    connections = connection_result.get('connections', [])
    
    # 生成 JSON
    return generate_result_json(
        components=components,
        connections=connections,
        output_dir=output_dir,
        filename=filename
    )
