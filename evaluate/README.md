# PEGT 测评

当前 PEGT 测评代码集中在项目根目录的 `evaluate/`，入口同时运行已有 F1 指标和新增 NED，再生成中文报告。

## 运行 41 张测评

在 `pcb_extract_copy` 项目根目录执行：

```bash
bash evaluate/run_41images_evaluation.sh
```

也可以在任意工作目录使用脚本的绝对路径；脚本按自身位置查找项目和数据目录。Python 默认使用本机 `pcb312` 环境，可通过 `PEGT_PYTHON` 指定其他包含 SciPy、NumPy、NetworkX 的 Python。`PEGT_NED_TIME_LIMIT` 控制每个图的求解时限（默认 300 秒），`PEGT_NED_WORKERS` 控制并发数（默认 2）。

## 文件职责

| 文件 | 用途 |
|---|---|
| `run_41images_evaluation.sh` | 本轮 41 张一键测评入口 |
| `evaluate_pegt_gt.py` | 已审核连接关系的测评入口 |
| `evaluate_pegt_connectivity_v4.py` | 物理/语义连通 F1、网络分区及悬空指标 |
| `pegt_ned.py` | 网表图构造、GED 求解和 NED 汇总 |
| `add_pegt_ned.py` | 校验冻结输入，给 F1 JSON 加入逐图 NED |
| `build_pegt_evaluation_report.py` | F1 与 NED 完整报告入口 |
| `build_pegt_evaluation_report_v4.py` | 原有 F1 报告生成器 |
| `build_pegt_ned_report.py` | NED 定义、逐图分数和编辑操作报告 |
| `tests/` | 已有连通性与 NED 单元测试 |

## 数据和报告

数据与审核清单继续位于 `experiment/pegt/`：原图 `45images/`、GT `45images_gt/`、冻结预测 `pegt_45imagesOUTPUT/`。评测依赖 `pegt_41_reviewed_identity_manifest_20261010.json` 锁定的原图、GT、预测及上游文件，输入变化后需要重新审核身份映射。

运行后的报告也写入 `experiment/pegt/`：

- `pegt_41_eval_report_20261010.json`：原有 F1 指标。
- `pegt_41_eval_with_ned_20261010.json`：包含 F1、NED 和逐图编辑路径。
- `pegt_41_eval_report_20261010.md`：完整中文报告。
- `pegt_41_ned_report_20261010.md`：NED 专项报告。

目录迁移不改变评分规则。历史 v3 和冻结重放诊断脚本属于旧实验工具，当前入口使用 v4。

## 单元测试

```bash
cd evaluate
/root/autodl-tmp/conda-envs/pcb312/bin/python3.12 -m unittest discover -s tests -v
```
# 26 张数据入口

在 `/root/autodl-tmp/pcb_extract_copy` 执行：

```bash
bash evaluate/run_26images_evaluation.sh
```

使用 `experiment/pegt/30images_gt` 的 26 张 GT、`30images` 原图和
`pegt_30imagesOUTPUT` 冻结结果，复用下方相同 F1/NED 评分模块。
用户指定缺少 GT 的 `ADPD188BI-ACEZR7 V3` 不统计；脚本只显式排除这一张，
其他额外样本、哈希失配或非法 GT 仍报错。

26 张 GT 已按原图修正为 revision 6；来源映射由
`experiment/pegt/pegt_26_reviewed_identity_manifest_20261010.json` 锁定。
修改记录见 `pegt_26_gt_revision_audit_20261010.json`。完整 GT 保留真实电池、
接地符号及单端有线网络；无符号自由线端与文字不建立额外器件。

输出均在 `experiment/pegt/`：

- `pegt_26_eval_report_20261010.json`：F1、网络分区和 open 状态。
- `pegt_26_eval_with_ned_20261010.json`：追加完整/本轮 NED 及编辑认证。
- `pegt_26_eval_report_20261010.md`：汇总与逐图 F1/NED。
- `pegt_26_ned_report_20261010.md`：逐图 NED 和编辑成本明细。



## 2026-10-11 用户指定评分规则

- 电池、电池包、独立电压/电流源等电源本体不统计，漏检和误检均接受。通过GT的已审核器件引用排除被误识别成其他类别的电源；额外预测的电源本体也排除。
- 只移除电源本体及其端点，不移除同一net中的其他真实器件端点。VCC/VDD等供电端的T-shape、箭头、圆端仍计分。
- 单横杠加竖线按T-shape标注；不要自动归入ground。
- 文本上横线有无均接受，F1语义匹配与NED端口标签使用同一归一化规则。
- 星号在PEGT导线输入阶段清除，包括OCR漏掉的紧凑独立星号；不复原为导线或端口文字。

本次仅更新规则、相关GT和问题备注，未重新统计数据集。此前生成的评估JSON、数字及整图标记属于旧口径；再次评估时应使用修订后的GT身份锁，不复用旧NED结果。


## 正式评分仅保留五项（2026-10-11）

| 指标 | 定义 |
|---|---|
| Net Topology F1（连通 F1） | 同网端点对的micro F1，2TP/(2TP+FP+FN) |
| 整网 F1 | 整个net端点成员集合完全匹配的micro F1 |
| 严格拓扑全对率 | 全部网络分区、端点保留、开路状态及重复归属检查通过的图片数/参评图片数 |
| NED | 每图GED/(GT器件+GT net+GT已连接端口数)，再取逐图算术平均 |
| 完整复原率 | 计分范围内人工核查为✅的图片数/全部参评图片数，包含有前置错误的图片 |

前三项采用 `physical_scoped`，NED采用 `scoped`。不再在正式评分表另列语义版本、上游子集、Precision/Recall、端点召回、开路比例或NED=0比例。原始评分JSON保留底层计数和其他视图，供错误追踪；它是计算证据，正式五项输出为 `pegt_41_eval_report_20261010.metrics.json` 或 `pegt_26_eval_report_20261010.metrics.json`，与同名Markdown报告一同生成。

连接全对或NED=0不能推导完整复原全对。人工结论缺失、未重判、规则版本不一致、原图/GT/预测/上游哈希不一致时，完整复原率显示N/A/待核查，不只对已完成的人工子集求全批比例。

运行命令保持不变。通过 `PEGT_MANUAL_REVIEW_JSON=/绝对路径/人工核查.json bash evaluate/run_41images_evaluation.sh`（或26张入口）提供人工核查；默认尝试已有对应批次的manual_review JSON。人工文件应包含 `evaluation_policy` 和 `samples` 数组；每张包含 `sample_id`、`reviewed: true`、`mark`（✅/❌❌/❌）以及与本次原始评分JSON完全一致的 `input_hashes`。只有人工确认过本次输入才能填写reviewed，不能直接为旧结论复制新哈希。可选 `marker_status` 仅接受 `reviewed`，可选 `result` 保存逐图原因。

没有重新运行连接或NED评分时，不改写历史评估JSON。仅转换报告格式可执行：

```bash
python evaluate/build_pegt_evaluation_report.py --report-json /绝对路径/原始评分.json --output /绝对路径/五指标报告.md
```

这会同时生成五指标报告.metrics.json；历史来源的规则版本显示为历史评分，不声称按当前GT重新测评。
