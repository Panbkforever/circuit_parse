"""
线段可视化模块

包含骨架/线段可视化保存、详细连接关系图生成等功能
"""

import cv2
from pathlib import Path
from typing import List, Dict


class SegmentVisualizer:
    """线段可视化器"""

    def visualize_results(
        self, img, skeleton, feature_points, segments, output_dir, image_filename
    ):
        """函数visualize_results：执行对应的数据处理逻辑。"""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # 保存骨架图
        skeleton_output_path = output_path / f"{image_filename}_skeleton.jpg"
        cv2.imwrite(str(skeleton_output_path), skeleton)

        # 在骨架图上叠加特征点和线段编号
        result_img = cv2.cvtColor(skeleton, cv2.COLOR_GRAY2BGR)

        for point_type, (x, y) in feature_points:
            color = {'endpoint': (0, 0, 255), 'junction': (255, 0, 0), 'corner': (0, 180, 0)}.get(point_type, (128, 128, 128))
            cv2.circle(result_img, (x, y), 3, color, -1)

        for idx, (start, end, path) in enumerate(segments, 1):
            for i in range(len(path) - 1):
                cv2.line(result_img, path[i], path[i + 1], (0, 255, 0), 1)
            mid_idx = len(path) // 2
            mid_x, mid_y = path[mid_idx]
            cv2.putText(result_img, str(idx), (mid_x, mid_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)

        result_output_path = output_path / f"{image_filename}_with_segments.jpg"
        cv2.imwrite(str(result_output_path), result_img)

        return skeleton_output_path, result_output_path

    def visualize_topology(
        self, topology, original_image, connections, output_dir, image_filename
    ):
        """函数visualize_topology：执行对应的数据处理逻辑。"""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        canvas = original_image.copy()
        if len(canvas.shape) == 2:
            canvas = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)

        palette = [
            (31, 119, 180), (255, 127, 14), (44, 160, 44),
            (214, 39, 40), (148, 103, 189), (23, 190, 207),
        ]
        branch_to_net = {}
        for net in topology.get("nets", []):
            for branch_id in net.get("branch_ids", []):
                branch_to_net[branch_id] = net["id"]
        for branch in topology.get("branches", []):
            color = palette[branch_to_net.get(branch["id"], 0) % len(palette)]
            path = branch.get("path", [])
            for first, second in zip(path, path[1:]):
                cv2.line(canvas, tuple(map(int, first)), tuple(map(int, second)), color, 2)

        state_colors = {
            "terminal": (0, 255, 255), "corner": (0, 180, 0),
            "t_junction": (255, 0, 0), "dot_cross": (0, 0, 255),
            "crossover": (255, 0, 255), "bridge": (255, 128, 0),
        }
        for node in topology.get("nodes", []):
            center = tuple(map(int, node["center"]))
            state = node.get("state", "unknown")
            cv2.circle(canvas, center, 4, state_colors.get(state, (128, 128, 128)), -1)
            if state not in {"terminal", "corner"}:
                label = f"{state}:{node.get('confidence', 0.0):.2f}"
                cv2.putText(canvas, label, (center[0] + 5, center[1] - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (20, 20, 20), 1)

        for assignment in topology.get("terminal_assignments", {}).values():
            if not assignment:
                continue
            anchor = tuple(map(lambda value: int(round(value)), assignment["anchor_point"]))
            terminal_id = next(
                (tid for tid, item in topology["terminal_assignments"].items()
                 if item is assignment), None
            )
            terminal = next(
                (item for item in topology.get("terminals", []) if item["id"] == terminal_id),
                None,
            )
            if terminal:
                point = tuple(map(int, terminal["point"]))
                cv2.line(canvas, point, anchor, (0, 255, 255), 1)
                cv2.circle(canvas, anchor, 3, (0, 255, 255), -1)

        result_path = output_path / f"{image_filename}_pegt_topology.png"
        cv2.imwrite(str(result_path), canvas)
        return result_path

    def generate_detailed_visualizations(
        self, connections: List[Dict], original_image, output_dir, image_filename
    ):
        """为每条线段生成详细的连接关系可视化图像"""
        details_dir = Path(output_dir) / "details"
        details_dir.mkdir(parents=True, exist_ok=True)

        for connection in connections:
            segment_id = connection['segment_id']
            start_point, end_point, path = connection['segment']
            start_connected = connection['start_connected']
            end_connected = connection['end_connected']

            result_img = original_image.copy()

            # 绘制线段
            for i in range(len(path) - 1):
                cv2.line(result_img, path[i], path[i + 1], (0, 255, 0), 2)

            # 绘制编号
            mid_idx = len(path) // 2
            if 0 <= mid_idx < len(path):
                cv2.putText(result_img, str(segment_id), path[mid_idx],
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

            # 高亮连接对象
            for conn_obj in [start_connected, end_connected]:
                if not conn_obj:
                    continue
                if conn_obj['type'] == 'component':
                    x1, y1, x2, y2 = conn_obj['data']['bbox']
                    cv2.rectangle(result_img, (x1, y1), (x2, y2), (255, 0, 0), 2)
                    cv2.putText(result_img, conn_obj['data']['category'],
                                (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)
                elif conn_obj['type'] == 'text':
                    x1, y1, x2, y2 = conn_obj['data']['coord']
                    cv2.rectangle(result_img, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    cv2.putText(result_img, f"文本:{conn_obj['data']['text']}",
                                (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)

            detail_path = details_dir / f"connection_{segment_id}.jpg"
            cv2.imwrite(str(detail_path), result_img)
            print(f"  保存连接 {segment_id} 的详细图像: {detail_path}")

    def generate_connection_markdown(
        self, connections: List[Dict], output_dir, image_filename
    ):
        """生成连接关系的文本摘要文件"""
        markdown_path = Path(output_dir) / "details" / "connection_summary.md"

        with open(markdown_path, 'w', encoding='utf-8') as f:
            f.write(f"# 线段连接关系摘要\n\n")
            f.write(f"## 图像: {image_filename}\n\n")
            f.write(f"总共检测到 {len(connections)} 个连接关系\n\n")

            for connection in connections:
                segment_id = connection['segment_id']
                start_connected = connection['start_connected']
                end_connected = connection['end_connected']

                f.write(f"### 连接 {segment_id}\n")

                def obj_desc(obj):
                    if not obj:
                        return "无连接"
                    if obj['type'] == 'component':
                        d = obj['data']
                        return f"元件: {d['category']}, 坐标: {d['bbox']}"
                    else:
                        d = obj['data']
                        return f"文本: '{d['text']}', 坐标: {d['coord']}"

                f.write(f"- 起点连接: {obj_desc(start_connected)}\n")
                f.write(f"- 终点连接: {obj_desc(end_connected)}\n\n")

        print(f"  保存连接关系摘要: {markdown_path}")
