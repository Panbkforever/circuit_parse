# 电路图解析

项目从电路图中识别器件、文字、引脚和导线拓扑，生成项目网表并转换为目标网表格式。主入口为 `main.py`，单图流程由 `utils/image_processor.py` 组织；网表转换说明见 `tools/netlist_conversion_README.md`。

仓库仅保存代码与必要配置。训练权重、数据集、实验结果以及 `baseline`、`Comparison_study`、`Ablation_study` 不包含在仓库中。普通流程和相关实验的运行环境、模型权重仍需另行准备；被排除的消融和对照模块不可在该副本中直接运行。

可选的 arrow/ground 视觉复核读取 `configs/arrow_ground_vlm.json`。该文件包含本机凭据，不纳入 Git；可参照 `configs/arrow_ground_vlm.example.json` 在各机器上单独配置，切勿将密钥写入仓库。四张参考图属于该功能的必要输入，随代码保存。
