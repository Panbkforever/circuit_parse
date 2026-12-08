"""模块说明：line_connection_detector相关处理逻辑。"""

import json
import cv2
from pathlib import Path

from .topology_input import build_topology_input
from .segment_tracer import SegmentTracer
from .segment_visualizer import SegmentVisualizer
from .pegt_reasoner import (
    EvidenceGuidedSkeletonRefiner, JunctionTopologyReasoner, PinBoundaryAssigner,
    TopologyConsistencyFeedback,
)
from .result_json_generator import generate_result_json


class LineConnectionDetector:
    """从骨架图重建电气网络，并将网络端点分配到元件边界。"""

    def __init__(self, repair_config=None, enable_local_repair=True,
                 enable_gap_repair=True, topology_reasoner=None):
        # 默认参数保持完整方法；单项消融仅替换修复或推理，反馈复用同一推理器。
        self._enable_gap_repair = enable_gap_repair
        self._tracer = SegmentTracer()
        self._visualizer = SegmentVisualizer()
        self._evidence_refiner = EvidenceGuidedSkeletonRefiner(
            local_repair=enable_local_repair, repair_config=repair_config,
            enable_gap_repair=enable_gap_repair)
        self._topology_reasoner = topology_reasoner if topology_reasoner is not None else JunctionTopologyReasoner()
        self._pin_assigner = PinBoundaryAssigner()
        self._consistency_feedback = TopologyConsistencyFeedback(
            reasoner=self._topology_reasoner, assigner=self._pin_assigner)

    # ------------------------------------------------------------------
    # 主流程
    # ------------------------------------------------------------------

    def detect_line_connections(
        self,
        image_path: str,
        output_dir: str,
        image_filename: str,
        components=None,
        texts=None,
        original_image=None,
        source_image=None,
        chip_resolution=None,
        topology_texts=None,
    ):
        """函数detect_line_connections：执行对应的数据处理逻辑。"""
        try:
            # ── 1. 图像预处理（骨架提取）──────────────────────────────
            evidence_image = source_image if source_image is not None else original_image
            from .faint_wire_evidence import normalize_faint_wires
            evidence_image, faint_mask, faint_records = normalize_faint_wires(
                evidence_image, components, topology_texts if topology_texts is not None else texts)
            masked_input=cv2.imread(image_path)
            if faint_mask is not None and masked_input is not None:
                # Retain the frozen erasures; only already visible original
                # gray pixels are normalized in the independent wire input.
                signal=masked_input.min(axis=2) if masked_input.ndim==3 else masked_input
                masked_input[(faint_mask>0)&(signal<230)]=0
            topology_input, input_diagnostics = build_topology_input(
                masked_input, evidence_image, components=components,
                texts=topology_texts if topology_texts is not None else texts,
                chip_resolution=chip_resolution,
                enable_gap_repair=self._enable_gap_repair,
            )
            input_diagnostics['faint_wire_normalization']=faint_records
            from .faint_wire_evidence import normalize_cleaned_wire_input
            topology_input,cleaned_faint_records=normalize_cleaned_wire_input(
                topology_input,evidence_image,components)
            input_diagnostics['restored_wire_contrast_normalization']=cleaned_faint_records
            topology_input_path = Path(output_dir) / 'topology_input.png'
            topology_input_path.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(topology_input_path), topology_input):
                raise IOError('独立导线输入保存失败')
            img, _, skeleton = self._tracer.preprocess_image(str(topology_input_path))
            from .inline_zigzag_isolation import find_inline_zigzags
            alternating_symbols = find_inline_zigzags(skeleton,
                self._tracer.build_primitive_graph(skeleton), evidence_image,
                components, topology_texts if topology_texts is not None else texts,
                [*input_diagnostics.get('removed_pin_pad_rectangles', []),
                 *input_diagnostics.get('isolated_inline_symbols', [])])
            for record in alternating_symbols:
                x1,y1,x2,y2=record['bbox']
                skeleton[y1:y2+1,x1:x2+1]=0
                topology_input[y1:y2+1,x1:x2+1]=255
                img[y1:y2+1,x1:x2+1]=255
            input_diagnostics['isolated_alternating_symbols']=alternating_symbols
            if alternating_symbols:
                cv2.imwrite(str(topology_input_path), topology_input)
            skeleton, evidence_diagnostics = self._evidence_refiner.refine(
                skeleton, source_image=evidence_image,
                components=components or [],
                # 风险区必须与擦除阶段一致，不能只用已排除芯片文本的下游子集。
                texts=topology_texts if topology_texts is not None else (texts or []),
                protected_regions=[*input_diagnostics.get("protected_unresolved_symbol_regions", []),
                                   *alternating_symbols,
                                   *input_diagnostics.get('isolated_inline_symbols', [])],
                repair_exclusions=[*input_diagnostics.get('removed_pin_pad_rectangles', []),
                                   *alternating_symbols,
                                   *input_diagnostics.get('isolated_inline_symbols', []),
                                   *input_diagnostics.get('excluded_drawing_annotations', [])],
                verified_pin_pad_leads=input_diagnostics.get('removed_pin_pad_rectangles', []),
            )

            # 4a. 计算每条线段的宽度统计
            primitive_graph = self._tracer.build_primitive_graph(skeleton)
            primitive_graph['verified_gapped_crossings']=input_diagnostics.get('restored_gapped_crossings',[])
            topology = self._topology_reasoner.reconstruct(
                primitive_graph,
                source_image=evidence_image,
                components=components or [],
            )
            topology["input_diagnostics"] = input_diagnostics
            topology["pin_relations"] = (chip_resolution or {}).get("pairs", [])
            # 验证过的入口归属是修复路径的依赖，不允许随后被邻近假对象抢占。
            local_repair=evidence_diagnostics.get('local_repair',{})
            topology['verified_repair_contacts']=[]
            for candidate in local_repair.get('accepted',[]):
                for pi in candidate.get('port_ids',[]):
                    port=local_repair['ports'][pi]
                    c=(components or [])[port['component_index']]
                    topology['verified_repair_contacts'].append(
                        dict(point=port['point'],side=port['side'],component_bbox=c['bbox'],
                             category=c['category'],candidate_id=candidate['id']))
            feature_points = topology["feature_points"]
            segments = topology["segments"]
            final_segments = segments

            state_counts = {}
            for node in topology["nodes"]:
                state = node.get("state", "unknown")
                state_counts[state] = state_counts.get(state, 0) + 1
            print(f"PEGT primitive branches: {len(topology['branches'])}")
            print(f"PEGT node states: {state_counts}")
            print(f"PEGT electrical nets: {len(topology['nets'])}")

            # 4b. 长宽比 + 均匀性过滤（第一层）
            connection_graph = topology["logical_graph"]
            connections = []
            if components is not None:
                connections = self._pin_assigner.assign(topology, components, source_image=evidence_image)
            connections, consistency_issues = self._consistency_feedback.correct(
                topology, connections, components=components or [], source_image=evidence_image
            )
            from .drawing_ports import attach_drawing_ports
            attach_drawing_ports(topology, components or [], evidence_image,
                                 topology_texts if topology_texts is not None else texts)
            from .no_connect_evidence import observe_no_connects, observe_unlocated_open_ports
            observe_no_connects(topology, source_image, topology_texts if topology_texts is not None else texts, components=components)
            observe_unlocated_open_ports(topology, source_image, components, topology_texts if topology_texts is not None else texts)
            state_counts = {}
            for node in topology['nodes']:
                if node.get('half_edges'):
                    state_counts[node.get('state','unknown')] = state_counts.get(node.get('state','unknown'),0)+1
            feature_points = topology["feature_points"]
            final_segments = topology["segments"]
            connection_graph = topology["logical_graph"]
            print(
                f"PEGT terminal assignments: "
                f"{sum(bool(c['start_connected']) + bool(c['end_connected']) for c in connections)}"
            )
            assignment_values = list(topology.get("terminal_assignments", {}).values())
            audit = {
                "algorithm": "PEGT",
                "preprocess": self._tracer.last_preprocess_diagnostics,
                "topology_input": input_diagnostics,
                "primitive_coverage": topology.get("diagnostics", {}).get("primitive_coverage", {}),
                "evidence_refinement": evidence_diagnostics,
                "consistency_issues": consistency_issues,
                "primitive_branch_count": len(topology["branches"]),
                "corner_count": sum(len(branch.get("corners", [])) for branch in topology["branches"]),
                "electrical_net_count": len(topology["nets"]),
                "node_state_counts": state_counts,
                "junctions": [
                    {
                        "id": node["id"],
                        "center": node["center"],
                        "degree": len(node.get("half_edges", [])),
                        "state": node.get("state"),
                        "confidence": node.get("confidence"),
                        "partition": node.get("partition"),
                        "evidence": node.get("evidence"),
                    }
                    for node in topology["nodes"]
                    if node.get("state") not in {"terminal", "corner"}
                ],
                "nets": topology["nets"],
                "terminal_assignment": {
                    "total": len(assignment_values),
                    "assigned": sum(item is not None for item in assignment_values),
                    "floating": sum(item is None for item in assignment_values),
                    "mask_boundary": sum(
                        bool(item) and item.get("boundary_source") == "mask"
                        for item in assignment_values
                    ),
                    "bbox_fallback": sum(
                        bool(item) and item.get("boundary_source") == "bbox_fallback"
                        for item in assignment_values
                    ),
                },
            }
            # 完整保存网络、端点及分配来源；运行时 NetworkX 对象不写入 JSON。
            from .new_netlist_generator import _plain
            topology_json_path = Path(output_dir) / 'topology_full.json'
            topology_json_path.parent.mkdir(parents=True, exist_ok=True)
            topology_json_path.write_text(
                json.dumps(_plain(topology), ensure_ascii=False, indent=2), encoding='utf-8'
            )
            audit_path = Path(output_dir) / f"{image_filename}_pegt_audit.json"
            audit_path.parent.mkdir(parents=True, exist_ok=True)
            with open(audit_path, "w", encoding="utf-8") as audit_file:
                json.dump(audit, audit_file, ensure_ascii=False, indent=2,
                          default=lambda value: value.tolist() if hasattr(value, "tolist") else str(value))
            # 修复证据独立输出，不扩张正式网表；接受和拒绝候选均可追溯。
            repair = evidence_diagnostics.get('local_repair', {})
            (Path(output_dir) / 'pegt_repair_debug.json').write_text(
                json.dumps(_plain(repair), ensure_ascii=False, indent=2), encoding='utf-8')
            if evidence_image is not None:
                preview = evidence_image.copy()
                for candidate in repair.get('accepted', []):
                    points = candidate.get('path', [])
                    if len(points) >= 2:
                        import numpy as np
                        cv2.polylines(preview, [np.asarray(points, np.int32)], False, (255, 0, 0), 2)
                    cv2.putText(preview, candidate['type'], tuple(candidate['start']),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)
                if not cv2.imwrite(str(Path(output_dir) / 'pegt_repair_visualization.png'), preview):
                    raise IOError('修复可视化保存失败')

            # ── 7. 保存可视化结果 ──────────────────────────────────────
            skeleton_path, result_path = self._visualizer.visualize_results(
                img, skeleton, feature_points, final_segments, output_dir, image_filename)
            topology_image = source_image if source_image is not None else original_image
            topology_path = None
            if topology_image is not None:
                topology_path = self._visualizer.visualize_topology(
                    topology, topology_image, connections, output_dir, image_filename
                )

            # ── 8. 生成详细连接可视化 ──────────────────────────────────
            visualization_image = original_image if original_image is not None else img
            if connections and visualization_image is not None:
                self._visualizer.generate_detailed_visualizations(
                    connections, visualization_image, output_dir, image_filename)
                self._visualizer.generate_connection_markdown(
                    connections, output_dir, image_filename)

            # 4c. 文本接触关系过滤（第二层，优化版：保护长线段）
            json_path = None
            if components is not None:
                json_path = generate_result_json(
                    components=components,
                    connections=connections,
                    output_dir=output_dir,
                    filename="result.json"
                )
            
            return {
                'feature_points': feature_points,
                'segments': final_segments,
                'topology': topology,
                'topology_path': topology_path,
                'topology_audit_path': audit_path,
                'topology_json_path': topology_json_path,
                'preprocess_diagnostics': self._tracer.last_preprocess_diagnostics,
                'topology_input_diagnostics': input_diagnostics,
                'topology_input_path': topology_input_path,
                'evidence_diagnostics': evidence_diagnostics,
                'connection_graph': connection_graph,
                'connections': connections,
                'skeleton_path': skeleton_path,
                'result_path': result_path,
                'json_path': json_path,  # 降低AR阈值（原10）
            }

        except Exception as e:
            print(f"线连接检测出错：{e}")
            import traceback
            traceback.print_exc()
            return None
