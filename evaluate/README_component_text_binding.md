# 文本—器件绑定评测入口

项目根目录下的 `evaluate` 统一保存绑定评测和固定输入复演脚本。

| 脚本 | 用途 |
|---|---|
| `evaluate_component_text_binding.py` | 固定 OCR/器件输入下的归属、说明文本、角色和器件文本集合评测；支持 `--strict-roles` 历史严格角色口径 |
| `evaluate_with_chip_scope.py` | 根据人工裁定清单过滤芯片范围外文本后评测；加载同目录的核心评测器 |
| `evaluate_star_flow.py` | AVNE 45样本的旧版普通器件绑定评测 |
| `run_star_flow_fixed_candidates.py` | 在冻结45样本输入上运行绑定，供旧版评测使用 |
| `replay_star_joint.py` | 在显式冻结输入上复演联合模型与旧流模型 |
| `replay_binding_review.py` | 修改前后算法及严格/等价角色口径的固定输入回评 |

## 常用命令

从项目根目录运行：

```bash
PYTHON=/autodl-tmp/conda-envs/pcb312/bin/python

"$PYTHON" evaluate/evaluate_component_text_binding.py \
  --root experiment/text_component_match \
  --batches 30 45 \
  --output experiment/text_component_match/evaluation_component_text/new_run

"$PYTHON" evaluate/evaluate_with_chip_scope.py \
  --root experiment/text_component_match \
  --scope-ledger experiment/text_component_match/chip_scope_exclusions.json \
  --output experiment/text_component_match/evaluation_component_text/new_chip_scope_run

"$PYTHON" evaluate/replay_star_joint.py \
  --inputs /absolute/path/fixed_inputs.json \
  --output /absolute/path/new_replay_directory

"$PYTHON" evaluate/replay_binding_review.py \
  --project /absolute/path/frozen_review_inputs \
  --before /absolute/path/previous_project_snapshot \
  --output /absolute/path/new_review_directory
```

核心评测器沿用 `<batch>images_gt` 与 `ALL_testResults<batch>/<image>/match` 的数据布局；`--batches` 可指定其他同布局批次。`Final/Final_experiment` 等不同数据布局应沿用已有的输入快照/复演流程，不能直接当作 `--root` 下的默认30/45批次。

核心评测器和旧版评测器的默认数据路径相对于项目根目录解析；显式传入的相对路径仍相对于当前工作目录解析。其余脚本参数见各自的 `--help`。

历史评测结果目录内的脚本副本用于记录当时的版本；迁移清单只针对上表中的运行入口。GT、预测和历史评测结果仍使用原来的数据目录。
