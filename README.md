# 电路图解析

项目从电路图中识别器件、文字、引脚和导线拓扑，生成项目网表并转换为目标网表格式。主入口为 `main.py`，单图流程由 `utils/image_processor.py` 组织；网表转换说明见 `tools/netlist_conversion_README.md`。

仓库仅保存代码与必要配置。训练权重、数据集、实验结果以及 `baseline`、`Comparison_study`、`Ablation_study` 不包含在仓库中。普通流程和相关实验的运行环境、模型权重仍需另行准备；被排除的消融和对照模块不可在该副本中直接运行。

当前默认器件分割模型为 YOLO26m-seg，使用最新 79 类标注训练的 `runs/new_yolo/yolo26m_seg_79_latest/weights/best.pt`。普通流程读取全部模型类别：数字细分后缀（含下划线数字）按总类别执行内部逻辑，阈值继承旧总类别；新总类别默认 0.45。源网表与目标网表中的芯片统一输出 `chip`，其他器件保留细分类。arrow/ground VLM 后验证目前已暂停。

该仓库从当前代码建立全新的 Git 历史。权重、数据、环境、推理结果及包含凭据的本机配置不提交。模型与数据需在部署机器上准备；79 类训练脚本和配置快照位于 `runs/new_yolo/training/yolo26_79/`，使用前按部署目录核对其中路径。
