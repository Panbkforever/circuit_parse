import json
import os
import csv
import yaml
from collections import defaultdict

# ===================== 配置 =====================
json_dir = r"D:\python\pcb_test_baokun\runs\yolo_all_data\val\json"
out_label_dir = r"D:\python\pcb_test_baokun\runs\yolo_all_data\val\labels"
csv_stat_path = r"D:\python\pcb_test_baokun\runs\yolo_all_data\val\class_stat.csv"
train_yaml_path = r"D:\python\pcb_test_baokun\runs\yolo_all_data\train\auto_train.yaml" # 你的主yaml
os.makedirs(out_label_dir, exist_ok=True)
# ================================================

# 读取主yaml，加载类别映射
with open(train_yaml_path, "r", encoding="utf-8") as f:
    train_yaml_data = yaml.safe_load(f)

names_dict = train_yaml_data["names"]
# yaml里names是 {0:name, 1:name...}，转成 name -> id
class_map = {name: int(idx) for idx, name in names_dict.items()}
# 按id排序得到完整类别列表
CLASS_LIST = [names_dict[i] for i in range(len(names_dict))]

class_count = defaultdict(int)
json_files = []

# 第一遍扫描统计 + 检查非法标签
for fname in os.listdir(json_dir):
    if not fname.lower().endswith(".json"):
        continue
    json_path = os.path.join(json_dir, fname)
    json_files.append(json_path)
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    for shape in data["shapes"]:
        lab = shape["label"]
        if lab in class_map:
            class_count[lab] += 1
        else:
            print(f"⚠️ 警告：发现未知标签【{lab}】，不在train yaml类别中！")

# 转换json → YOLO seg txt
for json_path in json_files:
    fname = os.path.basename(json_path)
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    img_w = data["imageWidth"]
    img_h = data["imageHeight"]
    shapes = data["shapes"]
    txt_name = os.path.splitext(fname)[0] + ".txt"
    txt_path = os.path.join(out_label_dir, txt_name)
    lines = []
    for shape in shapes:
        label = shape["label"]
        if label not in class_map:
            print(f"跳过未知标签 {label} in {fname}")
            continue
        cls_id = class_map[label]
        points = shape["points"]
        norm_pts = []
        for x, y in points:
            nx = max(0.0, min(1.0, x / img_w))
            ny = max(0.0, min(1.0, y / img_h))
            norm_pts.append(f"{nx:.6f} {ny:.6f}")
        line = f"{cls_id} {' '.join(norm_pts)}"
        lines.append(line)
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"✅ {fname} → {txt_name}")

# 输出csv统计表，顺序和yaml保持一致
with open(csv_stat_path, "w", encoding="utf-8-sig", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["类别名", "类别数"])
    for cls_name in CLASS_LIST:
        writer.writerow([cls_name, class_count.get(cls_name, 0)])

print(f"\n🎉 val标签转换完成！")
print(f"读取的主yaml：{train_yaml_path}")
print(f"类别统计csv：{csv_stat_path}")
print("\n===== val集统计预览（只显示有样本的） =====")
for cls_name in CLASS_LIST:
    cnt = class_count.get(cls_name, 0)
    if cnt > 0:
        print(f"{cls_name} : {cnt}")