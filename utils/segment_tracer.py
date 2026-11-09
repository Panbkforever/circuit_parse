"""模块说明：segment_tracer相关处理逻辑。"""

import numpy as np
import cv2


class SegmentTracer:
    """生成导线骨架和基础图结构。"""

    # ------------------------------------------------------------------ #
    #  骨架提取                                                            #
    # ------------------------------------------------------------------ #

    def zhang_suen_skeletonize(self, binary):
        """函数zhang_suen_skeletonize：执行对应的数据处理逻辑。"""
        skeleton = binary.copy()
        h, w = skeleton.shape
        changing = True

        while changing:
            changing = False
            to_remove = []

            # 遍历当前数据
            for y in range(1, h - 1):
                for x in range(1, w - 1):
                    if skeleton[y, x] == 0:
                        continue
                    P = [skeleton[y - 1, x], skeleton[y - 1, x + 1],
                         skeleton[y, x + 1], skeleton[y + 1, x + 1],
                         skeleton[y + 1, x], skeleton[y + 1, x - 1],
                         skeleton[y, x - 1], skeleton[y - 1, x - 1]]
                    P = [1 if p > 0 else 0 for p in P]

                    BP = sum(P)
                    AP = 0
                    for i in range(8):
                        if P[i] == 0 and P[(i + 1) % 8] == 1:
                            AP += 1

                    if (BP >= 2 and BP <= 6 and AP == 1 and
                            P[0] * P[2] * P[4] == 0 and
                            P[2] * P[4] * P[6] == 0):
                        to_remove.append((y, x))

            for y, x in to_remove:
                skeleton[y, x] = 0
                changing = changing or True

            to_remove = []

            # 遍历当前数据
            for y in range(1, h - 1):
                for x in range(1, w - 1):
                    if skeleton[y, x] == 0:
                        continue
                    P = [skeleton[y - 1, x], skeleton[y - 1, x + 1],
                         skeleton[y, x + 1], skeleton[y + 1, x + 1],
                         skeleton[y + 1, x], skeleton[y + 1, x - 1],
                         skeleton[y, x - 1], skeleton[y - 1, x - 1]]
                    P = [1 if p > 0 else 0 for p in P]

                    BP = sum(P)
                    AP = 0
                    for i in range(8):
                        if P[i] == 0 and P[(i + 1) % 8] == 1:
                            AP += 1

                    if (BP >= 2 and BP <= 6 and AP == 1 and
                            P[0] * P[2] * P[6] == 0 and
                            P[0] * P[4] * P[6] == 0):
                        to_remove.append((y, x))

            for y, x in to_remove:
                skeleton[y, x] = 0
                changing = changing or True

        return skeleton

    def remove_small_components(self, skeleton, min_size: int = 3):
        """删除骨架中的微小孤立连通域，避免噪点生成虚假端点。"""
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            skeleton, connectivity=8
        )
        cleaned = skeleton.copy()
        for label in range(1, num_labels):
            if stats[label, cv2.CC_STAT_AREA] < min_size:
                cleaned[labels == label] = 0
        return cleaned

    def _evaluate_binary_quality(self, binary):
        """按前景密度、连通性、细长结构和噪声比例评价二值图。"""
        h, w = binary.shape
        foreground_ratio = cv2.countNonZero(binary) / max(h * w, 1)
        if foreground_ratio < 0.01 or foreground_ratio > 0.60:
            return 0.0

        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(
            binary, connectivity=8
        )
        if num_labels <= 1:
            return 0.0

        areas = stats[1:, cv2.CC_STAT_AREA].astype(np.float32)
        widths = stats[1:, cv2.CC_STAT_WIDTH].astype(np.float32)
        heights = stats[1:, cv2.CC_STAT_HEIGHT].astype(np.float32)
        if len(areas) == 0:
            return 0.0

        small_mask = areas < 10
        line_mask = (areas >= 10) & (areas < 500)
        large_mask = areas >= 500
        component_count = float(len(areas))
        noise_ratio = float(np.sum(small_mask)) / component_count
        line_ratio = float(np.sum(line_mask)) / component_count

        ratio_score = max(0.0, 1.0 - abs(foreground_ratio - 0.20) * 4.0)
        continuity_score = line_ratio * 0.7 + (1.0 - noise_ratio) * 0.3
        if np.sum(large_mask) > component_count * 0.3:
            continuity_score *= 0.5

        if np.any(line_mask):
            aspect_ratios = (
                np.maximum(widths, heights) /
                (np.minimum(widths, heights) + 1e-6)
            )
            average_aspect = float(np.mean(aspect_ratios[line_mask]))
            shape_score = max(0.0, 1.0 - abs(average_aspect - 5.0) / 5.0)
        else:
            shape_score = 0.5

        return (
            ratio_score * 0.25 +
            continuity_score * 0.40 +
            shape_score * 0.25 +
            (1.0 - noise_ratio) * 0.10
        )

    def _auto_threshold(self, image):
        """在固定阈值和自适应阈值之间选择质量更可靠的结果。"""
        _, global_binary = cv2.threshold(
            image, 127, 255, cv2.THRESH_BINARY_INV
        )
        adaptive_binary = cv2.adaptiveThreshold(
            image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, 11, 2
        )

        global_score = self._evaluate_binary_quality(global_binary)
        adaptive_score = self._evaluate_binary_quality(adaptive_binary)
        use_adaptive = (
            (adaptive_score > 0.66 and adaptive_score - global_score > 0.24) or
            (adaptive_score > 0.50 and adaptive_score - global_score > 0.34) or
            (global_score == 0.0 and adaptive_score >= 0.50)
        )
        return adaptive_binary if use_adaptive else global_binary

    # ------------------------------------------------------------------ #
    #  图像预处理                                                          #
    # ------------------------------------------------------------------ #

    def preprocess_image(self, image_path):
        """图像预处理：读取、二值化、骨架提取"""
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError(f"无法读取图像: {image_path}")

        # 细线先判前景再骨架化，避免 3×3 模糊把一个像素宽的深色线变亮。
        # 使用原始各通道最小值保留蓝/红等彩色线；局部阈值用于背景变化。
        color = cv2.imread(image_path, cv2.IMREAD_COLOR)
        signal = np.min(color, axis=2).astype(np.uint8) if color is not None else img
        binary = self._auto_threshold(signal)

        # 骨架提取并保留两像素短引线。
        binary_betti = self.compute_betti_numbers(binary)
        skeleton = self.zhang_suen_skeletonize(binary)
        # 两像素短引线也可能连接脚号框和近邻端口；单像素噪点才移除。
        skeleton = self.remove_small_components(skeleton, min_size=2)
        skeleton_betti = self.compute_betti_numbers(skeleton)
        self.last_preprocess_diagnostics = {
            "binary_betti": binary_betti,
            "skeleton_betti": skeleton_betti,
            "topology_preserved": binary_betti == skeleton_betti,
        }

        return img, binary, skeleton

    @staticmethod
    def compute_betti_numbers(binary):
        """函数compute_betti_numbers：执行对应的数据处理逻辑。"""
        foreground = (binary > 0).astype(np.uint8)
        fg_labels, _ = cv2.connectedComponents(foreground, connectivity=8)
        beta0 = max(0, int(fg_labels) - 1)

        background = (foreground == 0).astype(np.uint8)
        bg_labels, label_map = cv2.connectedComponents(background, connectivity=4)
        border_labels = set(label_map[0, :].tolist())
        border_labels.update(label_map[-1, :].tolist())
        border_labels.update(label_map[:, 0].tolist())
        border_labels.update(label_map[:, -1].tolist())
        beta1 = sum(
            1 for label in range(1, int(bg_labels))
            if label not in border_labels
        )
        return {"beta0": beta0, "beta1": int(beta1)}

    @staticmethod
    def _crossing_number(skeleton, x, y):
        neighborhood = (
            skeleton[y - 1:y + 2, x - 1:x + 2] > 0
        ).astype(np.uint8)
        ring = [
            neighborhood[0, 0], neighborhood[0, 1],
            neighborhood[0, 2], neighborhood[1, 2],
            neighborhood[2, 2], neighborhood[2, 1],
            neighborhood[2, 0], neighborhood[1, 0],
        ]
        return sum(
            1 for index in range(8)
            if ring[index] == 0 and ring[(index + 1) % 8] == 1
        )

    @staticmethod
    def _path_tangent(path, from_start=True, sample_size=7):
        """用端部多个路径点的主方向估计稳定切向。"""
        if not path or len(path) < 2:
            return (0.0, 0.0)
        sample = path[:sample_size] if from_start else list(reversed(path[-sample_size:]))
        points = np.asarray(sample, dtype=np.float32)
        centered = points - points.mean(axis=0, keepdims=True)
        if len(points) >= 3 and np.any(centered):
            _, _, vectors = np.linalg.svd(centered, full_matrices=False)
            direction = vectors[0]
        else:
            direction = points[-1] - points[0]
        forward = points[-1] - points[0]
        if float(np.dot(direction, forward)) < 0:
            direction = -direction
        norm = float(np.linalg.norm(direction))
        if norm <= 1e-6:
            return (0.0, 0.0)
        return (float(direction[0] / norm), float(direction[1] / norm))

    @staticmethod
    def _path_corners(path, epsilon=2.0, min_turn_degrees=30.0):
        """函数_path_corners：执行对应的数据处理逻辑。"""
        if len(path) < 5:
            return []
        contour = np.asarray(path, dtype=np.int32).reshape(-1, 1, 2)
        simplified = cv2.approxPolyDP(contour, epsilon, False).reshape(-1, 2)
        corners = []
        for index in range(1, len(simplified) - 1):
            incoming = simplified[index] - simplified[index - 1]
            outgoing = simplified[index + 1] - simplified[index]
            denominator = float(np.linalg.norm(incoming) * np.linalg.norm(outgoing))
            if denominator <= 1e-8:
                continue
            cosine = float(np.clip(np.dot(incoming, outgoing) / denominator, -1.0, 1.0))
            turn = float(np.degrees(np.arccos(cosine)))
            if turn >= min_turn_degrees:
                corners.append(tuple(map(int, simplified[index])))
        return corners

    def build_primitive_graph(self, skeleton):
        """将骨架压缩为节点区域和连续分支，完整保留开链、闭环与自环。

        输入为单像素骨架；输出记录节点、分支及像素覆盖诊断。对角边只有
        在两个正交过渡像素均为空时才保留，避免拐角/端帽产生三角捷径。
        度为二的像素仅压缩，不作电气判断；纯环添加一个几何锚点。
        """
        foreground = skeleton > 0
        h, w = foreground.shape
        pixels = {(int(x), int(y)) for y, x in np.argwhere(foreground)}
        directions = [(-1,-1),(0,-1),(1,-1),(-1,0),(1,0),(-1,1),(0,1),(1,1)]
        adjacency = {}
        for x, y in sorted(pixels, key=lambda p: (p[1], p[0])):
            neighbors = []
            for dx, dy in directions:
                point = (x + dx, y + dy)
                if point not in pixels:
                    continue
                if dx and dy and ((x + dx, y) in pixels or (x, y + dy) in pixels):
                    continue
                neighbors.append(point)
            adjacency[(x, y)] = neighbors

        nodes, pixel_to_node = [], {}
        def add_node(region, kind):
            region = sorted(region, key=lambda p: (p[1], p[0]))
            center_mean = np.mean(region, axis=0)
            center = min(region, key=lambda p: float(np.linalg.norm(np.asarray(p)-center_mean)))
            node_id = len(nodes)
            nodes.append(dict(id=node_id, kind=kind, center=center, region=region, half_edges=[]))
            for point in region:
                pixel_to_node[point] = node_id
            return node_id

        # 只聚类相邻的高阶像素，不把端点或窄支路膨胀吞入交点区域。
        pending = {p for p, neighbors in adjacency.items() if len(neighbors) > 2}
        while pending:
            seed = min(pending, key=lambda p: (p[1], p[0]))
            region, stack = set(), [seed]
            pending.remove(seed)
            while stack:
                point = stack.pop(); region.add(point)
                for neighbor in adjacency[point]:
                    if neighbor in pending:
                        pending.remove(neighbor); stack.append(neighbor)
            add_node(region, 'junction_candidate')
        for point, neighbors in adjacency.items():
            if len(neighbors) <= 1 and point not in pixel_to_node:
                add_node([point], 'terminal_candidate')

        # 全度二连通分量没有自然端点：加入落在真实骨架上的闭环锚点。
        pending = set(pixels)
        while pending:
            seed = min(pending, key=lambda p: (p[1], p[0]))
            component, stack = set(), [seed]; pending.remove(seed)
            while stack:
                point = stack.pop(); component.add(point)
                for neighbor in adjacency[point]:
                    if neighbor in pending:
                        pending.remove(neighbor); stack.append(neighbor)
            if not any(p in pixel_to_node for p in component):
                add_node([min(component, key=lambda p: (p[1], p[0]))], 'cycle_anchor')

        def edge_key(first, second):
            return tuple(sorted((first, second)))
        visited, branches = set(), []
        for node in nodes:
            region = set(node['region'])
            for inside in node['region']:
                for first in adjacency[inside]:
                    if first in region or edge_key(inside, first) in visited:
                        continue
                    path = [inside, first]; visited.add(edge_key(inside, first))
                    previous, current = inside, first
                    while current not in pixel_to_node:
                        candidates = [p for p in adjacency[current] if p != previous]
                        if len(candidates) != 1:
                            # 异常像素提升为真实位置的节点，保留已走过的链而非丢弃。
                            add_node([current], 'terminal_candidate' if not candidates else 'junction_candidate')
                            break
                        following = candidates[0]
                        visited.add(edge_key(current, following))
                        path.append(following); previous, current = current, following
                    end_node = pixel_to_node[current]
                    branch_id = len(branches)
                    branches.append(dict(id=branch_id, start_node=node['id'], end_node=end_node,
                                         path=path, start_tangent=self._path_tangent(path, True),
                                         end_tangent=self._path_tangent(path, False),
                                         corners=self._path_corners(path), closed=node['id']==end_node))
                    nodes[node['id']]['half_edges'].append(branch_id)
                    nodes[end_node]['half_edges'].append(branch_id)
        covered = set(pixel_to_node)
        for branch in branches:
            covered.update(branch['path'])
        missing = sorted(pixels-covered, key=lambda p: (p[1],p[0]))
        if missing:
            raise RuntimeError(f'骨架建图遗漏 {len(missing)} 个像素')
        diagnostics = dict(getattr(self, 'last_preprocess_diagnostics', {}))
        diagnostics['primitive_coverage'] = dict(skeleton_pixels=len(pixels),
                                               covered_pixels=len(covered), missing_pixels=len(missing),
                                               closed_branches=sum(b['closed'] for b in branches))
        feature_points = [('endpoint' if len(n['half_edges']) <= 1 else 'junction', n['center']) for n in nodes]
        for branch in branches:
            feature_points.extend(('corner', point) for point in branch['corners'])
        return dict(nodes=nodes, branches=branches, feature_points=feature_points,
                    diagnostics=diagnostics, shape=(h,w))

    # ------------------------------------------------------------------ #
    #  特征点检测                                                          #
    # ------------------------------------------------------------------ #
