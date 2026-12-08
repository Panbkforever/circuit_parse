"""用只读 VLM 判断纠正 arrow 候选，程序只同步修改类别名称及类别编号。"""

import base64
import json
import math
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
import urllib.error
import urllib.parse
import urllib.request

import cv2


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "arrow_ground_vlm.json"
DEFAULT_REFERENCES = PROJECT_ROOT / "configs" / "arrow_ground_vlm_references"
TARGET_SHAPES = {"hollow_down_triangle", "filled_small_arrow"}

SYSTEM_PROMPT = """你是电路原理图符号的只读复核助手。输入是 YOLO 标为 arrow 的一个实例裁剪。
你没有工具，也不能修改器件信息、坐标、掩膜或置信度；只能按下述格式输出判断。

本任务只处理参考图展示的两种容易混淆的图形：
1. ground：参考图 ground_1 和 ground_2。由封闭的空心倒三角形组成，三角形内部是背景色；
   上边是一条近似水平的直线，两条斜边汇聚到下方尖端，通常有连接线从上边中点向上延伸。
   三角形相对连接线较宽，整体像一个大的空心倒三角。这是接地符号，不是方向箭头。
2. arrow：参考图 arrow_1 和 arrow_2。一根细长的杆或导线，末端带较小的实心箭头头部。
   箭头头部通常是填黑的尖角或楔形，指示方向；参考图分别向右和向上。
   方向本身不能决定类别，向下的细杆实心小箭头也可以是 arrow。

必须结合是否空心、是否形成封闭倒三角、杆与头部的结构判断。
头部大小仅作为辅助；不要因为有尖端、朝下或像箭头就把空心倒三角 ground 判为 arrow。
不要依据附近文字、器件名、YOLO 分数来推断类别。
多横线接地、机壳接地、其它箭头样式、其它器件、多个无法区分的符号、裁剪不完整或看不清，
均不适用本次纠正：返回 applicable=false、target_shape="other"、category="arrow"，保留原类别。
只有清晰符合参考图1/2的空心倒三角接地符号，才返回 ground。
符合参考图3/4的细杆实心小箭头则返回 arrow，不属于上述目标样式的不要强行二选一。

严格输出一个 JSON 对象，不要 Markdown、代码块或额外段落：
{"instance_id":"请求提供的编号", "applicable":true,
 "target_shape":"hollow_down_triangle", "category":"ground", "reason":"简短中文图形依据"}
字段限制：applicable 必须是布尔值；target_shape 只能是 hollow_down_triangle、filled_small_arrow、other；
category 只能是 arrow 或 ground。filled_small_arrow 只能对应 arrow；other 必须对应 applicable=false 和 arrow。
instance_id 必须原样返回请求中的编号，禁止输出坐标、框或其它修改建议。
"""


def parse_decision(content, instance_id):
    """严格校验模型只读输出，拒绝串号、额外修改字段和目标范围外的 ground 判断。"""
    if not isinstance(content, str):
        raise ValueError("模型文本响应类型不合法")
    decision = json.loads(content)
    expected_keys = {"instance_id", "applicable", "target_shape", "category", "reason"}
    if not isinstance(decision, dict) or set(decision) != expected_keys:
        raise ValueError("模型 JSON 字段不符合约定")
    if decision["instance_id"] != instance_id or type(decision["applicable"]) is not bool:
        raise ValueError("模型实例编号或适用性字段不合法")
    shape, category = decision["target_shape"], decision["category"]
    if shape not in TARGET_SHAPES | {"other"} or category not in {"arrow", "ground"}:
        raise ValueError("模型图形或类别不合法")
    if not isinstance(decision["reason"], str):
        raise ValueError("模型判断原因不是文本")
    if not decision["applicable"]:
        if shape != "other" or category != "arrow":
            raise ValueError("不适用的结果必须保持 arrow")
    elif shape == "other" or (shape == "filled_small_arrow" and category != "arrow"):
        raise ValueError("模型判断不符合限定图形范围")
    decision["reason"] = decision["reason"][:500]
    return decision


def crop_original_instance(image, bbox, padding_ratio, min_padding):
    """从原图按检测框加边距裁剪，截断越界部分，不回写任何检测坐标。"""
    if bbox is None or len(bbox) != 4:
        raise ValueError("检测框格式不合法")
    x1, y1, x2, y2 = map(float, bbox)
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)) or x2 <= x1 or y2 <= y1:
        raise ValueError("检测框为空或坐标不合法")
    height, width = image.shape[:2]
    # 原检测框本身必须和图片相交，不能用扩展边距挽救完全越界的框。
    if x2 <= 0 or y2 <= 0 or x1 >= width or y1 >= height:
        raise ValueError("检测框位于图片之外")
    px = max(min_padding, math.ceil((x2 - x1) * padding_ratio))
    py = max(min_padding, math.ceil((y2 - y1) * padding_ratio))
    bounds = (max(0, math.floor(x1) - px), max(0, math.floor(y1) - py),
              min(width, math.ceil(x2) + px), min(height, math.ceil(y2) + py))
    a, b, c, d = bounds
    crop = image[b:d, a:c].copy()
    if crop.size == 0:
        raise ValueError("裁剪结果为空")
    return crop, bounds


class ArrowGroundVLMReviewer:
    """逐实例调用兼容 Chat Completions 的视觉接口；异常时保留原类别。"""

    def __init__(self, config_path=None, config=None, reference_dir=None):
        self.config_error = ""
        self.reference_dir = Path(reference_dir or DEFAULT_REFERENCES)
        if config is None:
            try:
                config = json.loads(Path(config_path or DEFAULT_CONFIG).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                config = {}
                self.config_error = "无法读取 VLM 配置"
        if not isinstance(config, dict):
            config = {}
            self.config_error = "VLM 配置必须是 JSON 对象"
        self.config = dict(config)
        self.api_key = str(config.get("api_key", "xxx")).strip()
        self.model = str(config.get("model", "xxx")).strip()
        self.url = str(config.get("url", "xxx")).strip()
        self.configured = all(v and v.lower() != "xxx" for v in (self.api_key, self.model, self.url))
        if self.configured:
            parsed = urllib.parse.urlparse(self.url)
            if parsed.scheme not in {"http", "https"} or not parsed.netloc:
                self.configured = False
                self.config_error = "VLM URL 必须是完整的 HTTP/HTTPS 接口地址"
        try:
            self.padding = float(config.get("crop_padding_ratio", 0.10))
            self.min_padding = int(config.get("min_padding_px", 2))
            self.timeout = float(config.get("timeout_seconds", 45))
            self.min_image_side = int(config.get("min_image_side", 256))
            self.max_image_side = int(config.get("max_image_side", 768))
            if (not math.isfinite(self.padding) or not 0 <= self.padding <= 1
                    or self.min_padding < 0 or not math.isfinite(self.timeout) or self.timeout <= 0
                    or not 16 <= self.min_image_side <= self.max_image_side <= 4096):
                raise ValueError("配置数值越界")
        except (TypeError, ValueError, OverflowError):
            self.configured = False
            self.config_error = "VLM 裁剪或请求参数不合法"
            self.padding, self.min_padding, self.timeout = 0.10, 2, 45
            self.min_image_side, self.max_image_side = 256, 768
        self._reference_content = None

    @staticmethod
    def _image_content(data):
        """把 PNG 字节转为视觉接口图片消息。"""
        return {"type": "image_url", "image_url": {
            "url": "data:image/png;base64," + base64.b64encode(data).decode("ascii")}}

    def _references(self):
        """复用用户提供的四张参考图，不向模型暴露全图或其它器件。"""
        if self._reference_content is None:
            contents = []
            for name, label in (("ground_1.png", "ground 参考图1：空心倒三角接地"),
                                ("ground_2.png", "ground 参考图2：空心倒三角接地"),
                                ("arrow_1.png", "arrow 参考图3：向右细杆实心小箭头"),
                                ("arrow_2.png", "arrow 参考图4：向上细杆实心小箭头")):
                contents.append({"type": "text", "text": label})
                contents.append(self._image_content((self.reference_dir / name).read_bytes()))
            self._reference_content = contents
        return self._reference_content

    def _safe_log_text(self, value):
        """隐藏日志中可能出现的真实密钥，保留其余原始信息。"""
        text = str(value)
        return text.replace(self.api_key, "[已隐藏]") if self.api_key else text

    def _save_api_call(self, record):
        """逐请求保存完整报文，并追加不含大段图片数据的调用摘要。"""
        log_dir = getattr(self, "_api_log_dir", None)
        if log_dir is None:
            return None
        try:
            calls_dir = log_dir / "api_calls"
            calls_dir.mkdir(parents=True, exist_ok=True)
            path = calls_dir / (record["call_id"] + ".json")
            path.write_text(self._safe_log_text(json.dumps(
                record, ensure_ascii=False, indent=2)), encoding="utf-8")
            summary = {key: value for key, value in record.items()
                       if key not in {"request", "response", "input"}}
            summary["detail_file"] = str(path)
            response = record.get("response", {})
            body = response.get("json") or {}
            if isinstance(body, dict):
                summary["request_id"] = body.get("request_id") or body.get("id")
                summary["usage"] = body.get("usage")
            with (log_dir / "api_calls.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(self._safe_log_text(json.dumps(summary, ensure_ascii=False)) + "\n")
            return path
        except OSError as exc:
            # 写日志失败不改变模型判断及器件处理流程，但明确打印原因。
            print("  VLM 调用日志保存失败：" + self._safe_log_text(exc))
            return None

    def _finish_api_call(self, row):
        """补充程序校验结果和实际类别修改结果，区分接口成功与结果可用。"""
        path = getattr(self, "_last_api_call_path", None)
        if path is None:
            return
        row["api_call_log"] = str(path)
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            record["processing"] = {key: row[key] for key in (
                "status", "before_category", "after_category", "changed", "decision",
                "error_type", "error_message") if key in row}
            path.write_text(self._safe_log_text(json.dumps(
                record, ensure_ascii=False, indent=2)), encoding="utf-8")
        except (OSError, ValueError) as exc:
            print("  VLM 判断结果日志保存失败：" + self._safe_log_text(exc))

    def _request_vlm(self, crop, instance_id):
        """发送五张图片并完整记录请求、原始响应、接口错误和耗时。"""
        self._last_api_call_path = None
        started = time.perf_counter()
        record = {
            "call_id": instance_id + "_" + uuid.uuid4().hex,
            "instance_id": instance_id,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "model": self.model, "url": self.url, "method": "POST",
            "timeout_seconds": self.timeout,
            "input": dict(getattr(self, "_request_context", {})),
            "request": {"headers": {"Content-Type": "application/json",
                                      "Authorization": "Bearer [已隐藏]"}},
            "status": "preparing", "request_sent": False,
        }
        try:
            height, width = crop.shape[:2]
            record["input"]["original_crop_size"] = [width, height]
            longest = max(height, width)
            target = max(self.min_image_side, min(longest, self.max_image_side))
            if target != longest:
                ratio = target / longest
                crop = cv2.resize(crop, (max(1, round(width * ratio)), max(1, round(height * ratio))),
                                  interpolation=cv2.INTER_CUBIC if ratio > 1 else cv2.INTER_AREA)
            record["input"]["sent_crop_size"] = [crop.shape[1], crop.shape[0]]
            record["input"]["reference_files"] = [str(self.reference_dir / name) for name in (
                "ground_1.png", "ground_2.png", "arrow_1.png", "arrow_2.png")]
            success, encoded = cv2.imencode(".png", crop)
            if not success:
                raise ValueError("裁剪图片编码失败")
            content = list(self._references()) + [
                {"type": "text", "text": f"下面是待复核实例，instance_id={instance_id}。只判断这个实例。"},
                self._image_content(encoded.tobytes()),
            ]
            payload = {"model": self.model, "temperature": 0,
                       "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                                    {"role": "user", "content": content}]}
            # 包括完整提示词和五张图片的 Base64 数据，可还原真实发送内容。
            record["request"]["body"] = payload
            request = urllib.request.Request(
                self.url, data=json.dumps(payload).encode("utf-8"), method="POST",
                headers={"Content-Type": "application/json", "Authorization": "Bearer " + self.api_key},
            )
            record["status"] = "requesting"
            record["request_sent"] = True
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                status = getattr(response, "status", None)
                record["http_status"] = status if isinstance(status, int) else None
                headers = dict(response.headers.items())
                headers = {key: ("[已隐藏]" if key.lower() in {
                    "set-cookie", "authorization", "proxy-authorization"} else value)
                           for key, value in headers.items()}
                raw = response.read().decode("utf-8", errors="replace")
                record["response"] = {"headers": headers, "raw_body": raw}
            data = json.loads(raw)
            record["response"]["json"] = data
            output = data["choices"][0]["message"]["content"]
            record["status"] = "success"
            return output
        except urllib.error.HTTPError as exc:
            record["status"] = "http_error"
            record["http_status"] = exc.code
            raw = exc.read().decode("utf-8", errors="replace")
            headers = dict(exc.headers.items()) if exc.headers else {}
            headers = {key: ("[已隐藏]" if key.lower() in {
                "set-cookie", "authorization", "proxy-authorization"} else value)
                       for key, value in headers.items()}
            record["response"] = {"headers": headers, "raw_body": raw}
            try:
                record["response"]["json"] = json.loads(raw)
            except ValueError:
                pass
            record["error"] = {"type": type(exc).__name__, "message": str(exc)}
            raise
        except Exception as exc:
            record["status"] = "error"
            record["error"] = {"type": type(exc).__name__, "message": str(exc)}
            raise
        finally:
            record["finished_at"] = datetime.now(timezone.utc).isoformat()
            record["elapsed_seconds"] = round(time.perf_counter() - started, 6)
            self._last_api_call_path = self._save_api_call(record)

    def review(self, original_image, components, output_dir):
        """程序校验模型判断后只改两个类别字段；其它实例字段和顺序全部保持。"""
        output_dir = Path(output_dir) / "arrow_ground_vlm"
        crops_dir = output_dir / "crops"
        crops_dir.mkdir(parents=True, exist_ok=True)
        self._api_log_dir = output_dir
        (output_dir / "api_calls.jsonl").touch(exist_ok=True)
        rows = []
        for index, component in enumerate(components, 1):
            if component.get("class_name") != "arrow":
                continue
            instance_id = f"seg_{index:04d}"
            row = {"instance_id": instance_id, "component_index": index - 1,
                   "bbox": list(component.get("bbox_coords") or []),
                   "before_category": "arrow", "after_category": "arrow",
                   "changed": False, "status": "pending"}
            rows.append(row)
            self._last_api_call_path = None
            try:
                crop, bounds = crop_original_instance(
                    original_image, component.get("bbox_coords"), self.padding, self.min_padding)
                row["crop_bbox"] = list(bounds)
                crop_path = crops_dir / (instance_id + ".png")
                if not cv2.imwrite(str(crop_path), crop):
                    raise OSError("保存裁剪失败")
                row["crop_file"] = str(crop_path)
                if not self.configured:
                    row["status"] = "skipped_config"
                    row["reason"] = self.config_error or "API key、模型名称或 URL 仍未填写"
                    continue
                self._last_api_call_path = None
                self._request_context = {"bbox": row["bbox"], "crop_bbox": list(bounds),
                                         "crop_file": str(crop_path)}
                content = self._request_vlm(crop, instance_id)
                row["model_output"] = content if isinstance(content, str) else None
                decision = parse_decision(content, instance_id)
                row["decision"] = decision
                if not decision["applicable"]:
                    row["status"] = "skipped_other_shape"
                elif decision["category"] == "ground":
                    # 同步类别编号及名称，不修改框、掩膜、置信度，也不重新套用 ground 阈值。
                    component["class_name"] = "ground"
                    component["class_id"] = 3
                    row.update(after_category="ground", changed=True, status="changed")
                else:
                    row["status"] = "kept_arrow"
            except Exception as exc:
                # 不记录请求头或 API key；任何失败均保留原类别并继续后续流程。
                row["status"] = "failed_kept_arrow"
                row["error_type"] = type(exc).__name__
                row["error_message"] = self._safe_log_text(exc)
                if isinstance(exc, urllib.error.HTTPError):
                    row["http_status"] = exc.code
            finally:
                self._finish_api_call(row)
        report = {"configured": self.configured, "config_error": self.config_error,
                  "model": self.model, "arrow_candidates": len(rows),
                  "changed_count": sum(row["changed"] for row in rows), "instances": rows}
        (output_dir / "review.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        lines = [f"arrow 候选数量：{len(rows)}；arrow→ground：{report['changed_count']}"]
        for row in rows:
            reason = (row.get("decision") or {}).get("reason", row.get("reason", row.get("error_type", "")))
            lines.append(f"{row['instance_id']}：arrow → {row['after_category']}；"
                         f"状态：{row['status']}；原因：{reason}")
        (output_dir / "review.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        from .segmentation_fusion import draw_final_components
        cv2.imwrite(str(output_dir / "after_review.png"), draw_final_components(original_image, components))
        print(f"  arrow/ground VLM 后验：候选 {len(rows)}，修正 {report['changed_count']}；"
              + ("配置已填写" if self.configured else "配置未填写，保留原类别"))
        return report
