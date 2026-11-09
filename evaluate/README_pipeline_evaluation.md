# 完整流程与引脚匹配消融统一测评

入口是 `evaluate/evaluate_pipeline.py`。只读取已完成的推理输出，不重新加载模型，不修改主推理流程、GT 或预测文件。

## 一条命令比较两组PEGT

```bash
cd /root/autodl-tmp/pcb_extract_copy

/root/autodl-tmp/conda-envs/pcb312/bin/python3.12 evaluate/evaluate_pipeline.py \
  --modules pegt \
  --data-root /root/autodl-tmp/pcb_extract_copy/Final/Final_Data \
  --full-root /root/autodl-tmp/pcb_extract_copy/Final/pin_match_full \
  --ablation-root /root/autodl-tmp/pcb_extract_copy/Final/pin_match_ablation \
  --output-dir "/root/autodl-tmp/pcb_extract_copy/Final/pin_match_evaluation_$(date +%Y%m%d_%H%M%S)"
```

两组都要先完成推理。如果只提供一个预测目录，则只汇总这一组，差值显示 N/A。输出目录必须不存在，避免覆盖历史实验。

不加 `--modules pegt` 时沿用默认的全模块测评，各模块仍要求自己的GT范围内输出完整。当前这台机器完整组、消融组各有153张；旧引脚与绑定GT中的另外9张没有对应输出，全模块入口会按原规则报缺失，不会静默缩小分母。仅测PEGT使用上面的命令，不依赖其他模块的旧GT清单。

## 指标与输入

| 模块 | 预测文件 | GT | 主要指标 |
|---|---|---|---|
| 器件检测分割 | 每张图的 match/text_binding_result.json 中保存的最终器件及轮廓 | Data_gt/component_seg | Mask P/R/F1@0.50、Mask mAP50、Mask mAP50–95、整图器件全对率 |
| OCR | 每张图的 ocr/ocr_results.json → final_results | Data_gt/ocr | 文本条目 P/R/F1、CER、整图内容全对率 |
| 引脚匹配 | 每张图的 match/pin_match.txt，缺少时沿用原脚本的 chip_pin_binding.txt 回退 | Data_gt/PIN_MATCH_gt | 配对 P/R/F1、整图配对全对率 |
| 文本器件绑定 | match/text_binding_result.json、text_binding_diagnostics.json | Data_gt/COMPONENT-TEXT_MATCH_gt | 绑定 P/R/F1、说明文本 P/R/F1、归属及角色准确率、器件文本集合全对率等 |
| 最终网表引脚配对 | new_netlist.json 的 chip.pins，number_kind 为 upstream/organization | Data_gt/PIN_MATCH_gt | 与引脚匹配阶段相同口径的 P/R/F1、整图配对全对率 |
| PEGT | new_netlist_debug.json；以当前原图几何重新对齐 | 固定 PEGT_gt | Net Topology F1、整网 F1、严格拓扑全对率、NED、完整复原率 |

现有标注覆盖：器件分割和 OCR 各 153 张，引脚与文本绑定各 142 张。两组在同一个模块中使用完全相同的 GT，报告逐指标记录图片分母。不同模块的指标不平均为一个总分。

OCR 沿用内容测评口径：不比较框，忽略大小写、空白和下划线，重复文本按出现次数计数。CER 使用无序文本条目最小字符编辑距离，漏检、多检均计入，分母为全部非忽略 GT 字符。

引脚匹配和网表配对都沿用现有引脚评测脚本；GT 的 pin_no=0 匹配任意正整数。引脚匹配的文字规范化与 OCR 不完全相同，不擅自变更旧规则。网表的 contact_only 无编号接触点不当作语义配对，也不从其他文件补回网表缺失的名称。

文本绑定沿用固定 OCR 候选的 GT 对齐和 valid/excluded/pending 规则，默认框容差 2px，chip 与 line_connector 排除。该指标不是完全独立于 OCR 的端到端文字绑定评分；未覆盖的预测文本仍按原脚本审计口径记录，不能将角色准确率解释为文本属性分类准确率。现有 GT 没有独立的最终文本属性标注，该分类模块会明确显示无法计分。

## PEGT 新预测的对齐与评分

默认使用 --pegt-mode geometry，无需提供身份核查清单，也无需重做GT。以 Data 目录中的原图确定参评名单；不把GT目录中没有对应原图的其他标注混入分母。每张新预测先根据GT器件框、端点坐标及方向进行一对一匹配，然后调用原有连接评分和GED/NED公式。

GT中的 frozen_component_id、frozen_pin_id、frozen_terminal_id 和旧预测哈希仅作历史记录，不参与新预测的匹配选择。自动对应记录只写到输出目录：原GT、原预测均保持不变。器件候选距离30px，端点距离28px；芯片框内标注点可沿同侧投影到新芯片边界，最多45px。完全等距的几何歧义不按内部编号猜测；匹配不读取预测网络，也不根据连接分数选择对应关系。

匹配失败、漏检和多检进入错误计数。PEGT独立入口缺失预测时按空预测保留分母；统一入口中其他模块仍沿用它们原有的缺失输入报错规则。原图SHA256不一致且没有独立核查过的图片对应、GT结构错误或测评过程中输入改变时报告无效，不能静默接受。哈希锁定本轮测评输入，不要求新预测与旧冻结预测哈希一致。GT图片名称允许保留历史名称，但图片内容必须通过校验。已有3张历史JPEG与当前PNG图片的对应关系保存在 pegt_image_aliases.json，锁定两端SHA256、尺寸及既有人工坐标核查；不能把它改成通配跳过校验。其他编码变化只有原标注图片SHA256正确且解码RGB像素完全一致时才自动接受，可通过 --pegt-reference-images 提供原标注图片目录。

Net Topology F1、整网F1、严格拓扑全对率和NED自动计算。最严格的完整复原率仍需本次输入的人工核查，参数为 --pegt-manual-full、--pegt-manual-ablation。不提供有效核查时，仅该指标标为待人工核查；不会再因为缺少旧身份清单跳过所有PEGT指标。各组PEGT结果目录生成 manual_review_template.json，模板 reviewed=false，填写核查结论后再评分；不能自动继承旧✅。

NED默认每图求解上限60秒、2个工作进程，可通过 --ned-time-limit、--ned-workers调整。精确求解的图取精确NED；超时未证明最优的图取NED上下界的中点，数据集再取逐图算术平均。含中点时标记为估计值，并保留上下界、精确数量及未精确样本名单。

单独评估PEGT：

`ash
python evaluate/evaluate_pegt_aligned.py \
  --gt-root Final/Final_Data/Data_gt/PEGT_gt \
  --images Final/Final_Data/Data \
  --pred-root Final/pin_match_full \
  --output-dir Final/pegt_full_evaluation \
  --time-limit 120 --workers 2
`

输出目录必须不存在；可将 pred-root 换成消融组。逐图JSON包含匹配距离、匹配对象、未匹配端点及当前输入哈希。使用上面的统一命令时自动接入相同逻辑，完整组与消融组必须使用相同真值和参评图片。

需要复现旧冻结身份评分时，可显式指定 --pegt-mode frozen，并提供对应组的 --pegt-manifest-full、--pegt-manifest-ablation。该兼容模式继续严格验证旧身份清单，不允许仅改哈希接纳新预测。

## 输出与输入保护

- report.md：所有模块指标的完整、消融、消融减完整对比表，附口径和未计分原因。
- summary.csv / summary.json：汇总结果和分组数据。
- full/、ablation/：各模块原测评脚本产生的逐图结果、错误明细、日志、实际命令及退出码。
- input_audit.json：GT、原图、预测和测评脚本的哈希，以及各模块图片名单。
- 各组 adapters/：只在报告目录内生成的兼容输入或符号链接；原 GT、预测文件不修改。

预测缺失、组别错误、GT 结构错误、原图哈希不一致或评测中输入发生变化时明确报错，不能静默删掉失败图片后计算更好的指标。运行失败时，已有模块输出仍保留，同时写 failure.json，标明本次比较无效。
