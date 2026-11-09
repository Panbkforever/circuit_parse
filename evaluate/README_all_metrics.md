# 全流程消融统一测评

入口 `evaluate/evaluate_all_metrics.py`。读取已经完成的整套推理输出，不加载模型、不重新推理。每组计算相同24项指标，沿用现有评分器、固定候选器件文本绑定，以及PEGT的physical_scoped/semantic_scoped/scoped口径。当前24项定义与公式见 `EVALUATION_METRICS.md`。

## 评测现有两组153张结果

```bash
cd /root/autodl-tmp/pcb_extract_copy
PYTHON=/root/autodl-tmp/conda-envs/pcb312/bin/python

"$PYTHON" evaluate/evaluate_all_metrics.py \
  --data-root Final/Final_Data \
  --run full=Final/pin_match_full \
  --run wo_pin_match=Final/pin_match_ablation \
  --expected-samples 153 \
  --output-dir "Final/all_metrics_$(date +%Y%m%d_%H%M%S)" \
  --ned-time-limit 60 --ned-workers 2
```

输出目录必须不存在，不能位于GT、原图、预测或evaluate源码目录内。同一预测目录不能重复声明为两组。先检查输入可加 `--check-only`，仍需一个新输出目录；检查报告明确标注未计算分数。

## 比较Full与五组单模块消融

支持组名：`full`、`wo_seg`、`wo_ocr`、`wo_pin_match`、`wo_component_text_match`、`wo_pegt`。每个目录都必须包含从原图运行至PEGT网表的完整结果，不能提供只有单个模块输出的目录。

可重复使用 `--run 组名=预测目录`，或建立JSON配置：

```json
{
  "schema": "all_metrics_runs.v1",
  "runs": {
    "full": "/绝对路径/完整组结果",
    "wo_seg": "/绝对路径/seg消融完整结果",
    "wo_ocr": "/绝对路径/ocr消融完整结果",
    "wo_pin_match": "/绝对路径/引脚消融完整结果",
    "wo_component_text_match": "/绝对路径/绑定消融完整结果",
    "wo_pegt": "/绝对路径/PEGT消融完整结果"
  }
}
```

将占位路径换为真实结果目录，保存为 `runs.json` 后运行：

```bash
"$PYTHON" evaluate/evaluate_all_metrics.py \
  --config runs.json --expected-samples 153 \
  --output-dir "Final/all_six_metrics_$(date +%Y%m%d_%H%M%S)"
```

配置中的相对预测路径相对配置文件目录；命令行相对路径相对当前工作目录。可以只测一组或当前已有的若干组。没有full时输出各组分数，相对full差值为空。

## 24项指标

| 模块 | 指标 | 数量 |
|---|---|---:|
| seg | Mask Precision/Recall/F1@0.50、Mask mAP50、Mask mAP50–95 | 5 |
| ocr | 文本字段Precision/Recall/F1、CER | 4 |
| pin_match | 全部图片统一引脚匹配Precision/Recall/F1 | 3 |
| component_text_match | 绑定Precision/Recall/F1、归属准确率、正确绑定的角色准确率、整图归属全对率、有文本器件集合全对率 | 7 |
| PEGT | Net Topology F1、语义连通F1、整网F1、严格拓扑全对率、NED | 5 |

分割六组都使用最终保留实例的同一系统评分器，不能混入原始模型验证器的宏平均最佳F1工作点。OCR使用 `--content-only --stages final`，忽略大小写、空白、下划线，保留条目重复次数。

引脚匹配沿用当前统一口径：全部参评图片累计TP/FP/FN后计算三项指标，各编号类型仅保留诊断。角色准确率的分母是归属正确的有归属文本；默认Circle/T-shape的value与terminal_name等价。有文本器件集合全对率的分母是可评测的有文本器件，属于器件级比例。

新增语义连通F1的字段为 `pegt_semantic_connectivity_f1`，读取原始PEGT结果的 `aggregate.semantic_scoped.pair_micro`，按全部参评图片累计的TP、FP、FN计算，分母为 `2TP+FP+FN`。芯片在已对齐器件内优先按GT印刷编号匹配引脚；无明确编号时按名称匹配，缺失或不唯一的身份不强行匹配。该项沿用既有排除范围，不采用仅前置正确的子集，也不使用逐图F1平均。编号匹配时名称差异仅诊断；普通标签、器件参数和型号不作本项的全面文本评价。

新指标同时进入 `report.md`、`summary.json`、`metrics.csv`、`comparison.csv` 和 `metric_definitions.json`；逐图计数与身份诊断见 `runs/组名/pegt/results/connectivity_ned.json`。汇总文件schema更新为 `all_24_metrics.v1`，现有运行命令不变。

器件文本绑定已确认沿用固定候选口径：文本原文相同、框差≤2px才能对齐；无法对齐的新预测仅进入审计，不计绑定FP。chip、line_connector、excluded/pending文本及不完整器件文本集合沿用原评分器的排除规则。

NED取逐图数值的算术平均：精确求解的样本取精确归一化GED；达到时限仍未证明最优的样本，取 `(NED下界 + NED上界) / 2`。含中点估计时标记为估计值，同时保留平均上下界、精确数量和未精确样本；估计值不表示已证明最优。缺少求解结果或有效上下界时仍为N/A。

### PEGT 对齐口径（2026-10-14）

总入口与之前153张评测统一使用 `pegt_previous153_alignment.v2`。器件按图中位置全局一对一匹配，中心距离阈值30px；已核查的对应器件框重叠IoU>0.2也允许匹配，合格候选的距离加尺寸代价上限为40。芯片内部端点按GT指定方向投影到同侧边界（最多45px），同一器件的端点再以28px阈值全局一对一匹配。

未检测到所属器件时，GT端点仍可对应实际存在的无主导线端点；这只用于物理连通评价，器件缺失仍由NED和人工完整复原核查记录。没有物理接触点的引脚，仅在已核查的上游来源关系完全一致时恢复引脚身份，不生成导线。

`pegt_alignment_reference.json` 保存153张已核查样本的图像空间器件框和观测引脚来源关系，不保存预测内部C/P/T编号或预测网络。当前输出必须重新通过位置和来源关系对齐；参考文件中的GT身份签名不一致时不复用该参考。预测编号和列表顺序变化不应影响分数，预测网络不参与对齐选择。原GT和预测均只读，参考文件也加入输入哈希审计。

## 图片范围与输入核查

默认以 `Data` 中的原图确定参评名单，所有模块和实验组使用相同名单；不按“成功输出”缩小分母。当前153张之外的9份历史引脚/绑定GT记录为范围外GT，名单写入审计，不参与当前153张结果。

使用 `--samples "图片主干1" "图片主干2"` 可明确评测子集，报告保留实际样本名单和数量，不冒充全集。`--expected-samples`可核验数量。范围内缺GT、缺必需输出、绑定GT无效、分割与当前原图像素不一致等均失败退出。

锁定评分源码、原图、GT和实际预测的SHA256；也锁定可选评分文件的缺失状态。输入或原图名单在测评期间改变，则保存failure.json并返回非零退出码，不发布有效总分。记录现有pin_matcher/ablation_module标记并检查矛盾；组名是调用者声明的实验配置，结果文件本身不能证明其它四个模块完全固定。

## 输出

```text
输出目录/
  report.md                 24行各组分数和相对Full差值
  summary.json              定义、分数、分母、组配置、NED诊断
  metrics.csv               长表，每组24行；值为原始比例或距离
  comparison.csv            宽表及本组减Full差值
  input_audit.json           样本清单、输入哈希、缺失状态、范围外GT
  metric_definitions.json   24项定义、公式、单位和方向
  command.json              实际调用
  adapters/                 仅在新报告目录中创建GT子集及符号链接
  runs/组名/模块/results/    原评分器逐图结果、错误及日志
  partial_results.json      完成组的结果；失败时保留以便诊断
  failure.json              仅失败时生成，measurement_valid=false
```

退出码0表示调用成功。NED超时且有上下界时输出中点估计，指标状态为 `estimated`；若所有指标都有数值，`all_values_available=true`，但不表示GED全部精确。`--check-only`只表示输入通过，不表示完成正式评分。退出码2表示失败，不应使用该次跨组比较。

回归测试：

```bash
"$PYTHON" -m unittest discover -s evaluate/tests -p test_evaluate_all_metrics.py -v
```
