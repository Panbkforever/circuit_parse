# 完整流程器件分割测评

脚本位置：`evaluate/evaluate_component_seg.py`。

默认只读取已经完成 VLM 校验和项目后处理的分割结果，不加载模型、不重新调用 VLM，也不运行 OCR、文本绑定或网表生成。只评价 arrow、capacitor、chip、ground、motor、resistor、zener_diode、mov、fuse、inductor 十类，不评价端点、连接点、T-shape。

## 执行命令

```bash
cd /root/autodl-tmp/pcb_extract_copy
OMP_NUM_THREADS=1 DISABLE_MODEL_SOURCE_CHECK=True \
/root/autodl-tmp/conda-envs/pcb312/bin/python3.12 evaluate/evaluate_component_seg.py \
  --gt Final/Final_Data/Data_gt/component_seg \
  --pred-root Final/Final_experiment \
  --output Final/Final_experiment_evaluation/component_seg_full_20261013_v1
```

每次 `--output` 必须是不存在的新目录；再次运行请改为 v2、v3 等，不覆盖旧实验。该命令只做已有结果的 CPU 评测，无需 CUDA 库路径修补。

预测读取逐图 `match/text_binding_result.json` 的 `components[*].component`，使用最终类别、分割多边形、框及原有 `conf`。不使用文本绑定结果来判定器件是否正确，也不读取精简网表。GT 使用 `component_seg/labelme/*.json` 的最新多边形；图片清单、尺寸和 SHA256 从 `annotation_manifest.json` 验证。

## 五项主指标

五项均使用上述完整流程保存结果和同一 GT：

- Precision、Recall、F1：原图 Mask IoU≥0.5，同类别一对一匹配，最大匹配数量优先，再最大化 IoU；跨图累计 micro 指标。
- Mask mAP50：各类按实际保存的置信度降序，一对一、置信度优先匹配，IoU≥0.5；使用 101 个召回点的插值 AP，再对有 GT 的类别宏平均。
- Mask mAP50–95：IoU 从 0.50 到 0.95、步长 0.05，取十个阈值的 AP 平均，再对有 GT 的类别宏平均。

AP 不重复施加分数过滤或 max_det 截断。已被完整流程过滤的预测不恢复，仍然缺失的 GT 计入召回分母；不能把召回曲线重新归一化到 1 来掩盖漏检。类别修改后仍使用保存的原始检测置信度，而不是虚构 VLM 概率。缺失或非法置信度直接报错，不统一填为 1。

这里的 mAP 是最终系统输出的 AP，不是原始模型低阈值验证的 mAP。采用原图多边形栅格化、全部最终预测与 101 点插值，不宣称与 Ultralytics 的掩码分辨率或 COCO 的面积分组、maxDet 设置完全一致。固定输出计数的 P/R/F1 与 AP 分数排序使用不同匹配策略，报告中明确记录。

额外保留 Mask F1@75、Box F1@50、逐类指标、完整图片比例和轮廓质量指标。完整图片是所有十类实例均正确匹配、无漏检误检，不是网表复原率。

## 结果文件

- `report.md`：五项主指标、逐类指标、错误较多的图片及口径说明。
- `summary.json`：全部指标；完整流程 AP 位于各数据范围的 `pipeline_mask_ap`。
- `per_class.csv`：逐类 P/R/F1、Mask AP50、Mask AP50–95。
- `per_image.csv` / `per_image.json`：逐图 TP/FP/FN、匹配关系和自动诊断线索。
- `input_audit.json`：预测文件哈希、运行版本、无效轮廓记录。
- `visualizations/`：左 GT、右预测；绿色 TP、橙色 FN、红色 FP。

默认缺少预测文件即报错。显式 `--allow-missing` 时，缺失图片全部 GT 按漏检计入，不丢弃图片。错误归因仅为自动几何线索，不能把类别错造成的 FN、FP 当作两个独立器件错误。

## 数据限制与原始模型可选入口

默认输出全集以及 GT 所附的候选清单子集。候选集只排除已知逐字节训练重复并批内去重，未排除缩放、裁剪等近重复。GT 参考预测预标注后视觉核查，部分轮廓仍可能有预测偏倚；MOV、保险丝等小样本类不具有稳定统计意义。

原有 `--run-model` 入口仍保留，仅显式启用时额外进行原始模型验证，结果单独保存在 `raw_model/` 和 `raw_model_metrics.json`；不属于本次命令，也不会替代完整流程的 AP。该可选 GPU 验证须另行核对当前环境的 CUDA/cuDNN 库加载路径。

新增 `--model-only` 可以仅评测原始模型，完全不读取完整流程结果，与 `--run-model` 互斥。下列库路径在当前 AutoDL 主环境验证过；只为该进程设置，不修改全局环境。更换机器时须重新核验。

原始模型验证已固定为 `conf=0.15`、`NMS IoU=0.45`，与当前流程默认基础推理阈值对齐；`max_det=300` 不变。`--model-only` 和 `--run-model` 共用此配置，不应用逐类别过滤或 VLM。置信度低于 0.15 的候选不进入 AP 曲线，不能与此前 conf=0.001 的模型验证视为同一结果；需重新运行并保存到新目录。

```bash
cd /root/autodl-tmp/pcb_extract_copy
LD_LIBRARY_PATH=/root/autodl-tmp/conda-envs/pcb312/lib/python3.12/site-packages/nvidia/cu13/lib:/root/autodl-tmp/conda-envs/pcb312/lib/python3.12/site-packages/nvidia/cublas/lib:/root/autodl-tmp/conda-envs/pcb312/lib/python3.12/site-packages/nvidia/cudnn/lib \
OMP_NUM_THREADS=1 DISABLE_MODEL_SOURCE_CHECK=True \
/root/autodl-tmp/conda-envs/pcb312/bin/python3.12 evaluate/evaluate_component_seg.py \
  --model-only \
  --gt Final/Final_Data/Data_gt/component_seg \
  --model runs/yolo11_seg/stage1_960_clean318/weights/best.pt \
  --imgsz 960 --batch 8 --device 0 \
  --output "Ablation study/component seg/raw_model_conf015_iou045"
```

原始模型标准验证的 P/R/F1 为类别宏平均和验证器最佳 F1 工作点，F1 先按类计算再平均；该口径与完整流程 micro 工作点指标不同，不能直接声称严格消融收益。该模式生成独立 `report.md`、`raw_model_metrics.json` 和验证器可视化结果，不输出完整流程表格。

核心回归测试：

```bash
/root/autodl-tmp/conda-envs/pcb312/bin/python3.12 \
  -m unittest discover -s tests -p test_evaluate_component_seg.py -v
```
