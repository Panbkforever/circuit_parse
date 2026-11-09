"""绘制已有芯片引脚解析结果；不重新分类，也不重新匹配 OCR 文本。"""

import math
from collections import OrderedDict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def _bbox(value):
    """跳过缺失、非有限值或退化坐标，不为缺失 OCR 生成虚构来源框。"""
    try:
        if value is None or len(value) != 4:
            return None
        box = tuple(float(v) for v in value)
        if not all(math.isfinite(v) for v in box):
            return None
        return box if box[2] > box[0] and box[3] > box[1] else None
    except (TypeError, ValueError, OverflowError):
        return None


def _font(size):
    """按像素字号加载 Linux/macOS 字体；缺失时使用 Pillow 的默认字体。"""
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
    ):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    return ImageFont.load_default()


def render_pin_match_visualization(image_path, resolution):
    """返回当前结果的 RGB 叠加图，不修改解析输入。

    蓝框表示观测到的编号，绿框表示名称及来源片段；
    橙线表示编号—名称关系，紫框表示已确认的芯片型号。
    自动分配的顺序编号只显示标签，不生成编号框。
    """
    with Image.open(image_path) as source:
        original = source.convert("RGB")
    # 字号约为图像宽度的 1/70，限制在 12～32 像素，兼顾小图可读性与大图密度。
    font_size = max(12, min(32, original.width // 70))
    # 顶部至少留 48 像素，容纳标题及型号两行；字号较大时自动增加高度。
    header = max(48, 2 * (font_size + 5) + 8)
    canvas = Image.new("RGB", (original.width, original.height + header), "white")
    canvas.paste(original, (0, header))
    draw = ImageDraw.Draw(canvas)
    font = _font(font_size)
    model = resolution.get("model") or {}
    draw.text((6, 5), "PIN MATCHING", font=font, fill="black")
    draw.text((6, font_size + 12),
              "model: " + str(model.get("primary_model") or "unknown"),
              font=font, fill="purple")

    def shifted(box):
        return (box[0], box[1] + header, box[2], box[3] + header)

    pairs = resolution.get("pairs") or []
    # 先画关联线，再画文本框，避免线条覆盖框的边缘。
    for pair in pairs:
        number_box = _bbox(pair.get("pin_no_bbox"))
        name_box = _bbox(pair.get("pin_name_bbox"))
        if number_box and name_box and number_box != name_box:
            draw.line(((number_box[0] + number_box[2]) / 2,
                       (number_box[1] + number_box[3]) / 2 + header,
                       (name_box[0] + name_box[2]) / 2,
                       (name_box[1] + name_box[3]) / 2 + header),
                      fill="orange", width=2)

    labels = OrderedDict()
    for pair in pairs:
        number_box = _bbox(pair.get("pin_no_bbox"))
        name_box = _bbox(pair.get("pin_name_bbox"))
        if number_box:
            draw.rectangle(shifted(number_box), outline="blue", width=2)
        if not name_box:
            continue
        draw.rectangle(shifted(name_box), outline="green", width=2)
        for source_box in pair.get("pin_name_source_bboxes") or []:
            source_box = _bbox(source_box)
            if source_box:
                draw.rectangle(shifted(source_box), outline="green", width=1)
        name = str(pair.get("pin_name", ""))
        method = pair.get("method", "")
        # 同一个真实框可对应多条编号/名称关系；先按框归组，再按名称汇总编号。
        # 不同名称在同一位置逐次画字会互相覆盖，因此合并成一个可读标签。
        key = (name_box, method)
        numbers = labels.setdefault(key, OrderedDict()).setdefault(name, [])
        number = str(pair.get("pin_no", "?"))
        if number not in numbers:
            numbers.append(number)

    for box in model.get("source_bboxes") or []:
        box = _bbox(box)
        if box:
            draw.rectangle(shifted(box), outline="purple", width=2)

    for (box, method), names in labels.items():
        suffix = " [auto]" if method == "auto" else (
            " [declared]" if method == "declared" else "")
        label = "; ".join(",".join(numbers) + ":" + name for name,numbers in names.items()) + suffix
        bounds = draw.textbbox((0, 0), label, font=font)
        label_width = bounds[2] - bounds[0]
        label_height = bounds[3] - bounds[1]
        x = max(0, min(box[0], canvas.width - label_width - 2))
        y = max(header, min(box[3] + header + 1,
                            canvas.height - label_height - bounds[1] - 2))
        draw.text((x, y), label, font=font, fill="red")
    return canvas


def save_pin_match_visualization(image_path, resolution, output_dir):
    """在每张图的 match 目录保存可视化；空结果也输出原图概览。"""
    destination = Path(output_dir) / "match" / "pin_match_visualization.png"
    destination.parent.mkdir(parents=True, exist_ok=True)
    canvas = render_pin_match_visualization(image_path, resolution)
    try:
        canvas.save(destination, format="PNG")
    finally:
        canvas.close()
    return destination
