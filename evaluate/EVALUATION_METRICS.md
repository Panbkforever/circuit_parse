# 全流程消融评测指标定义与公式

本协议用于电路原理图解析项目的完整方法与五组单模块消融比较。每组从原图运行至最终网表，统一计算24项数值；各组采用相同图片、GT和评分口径。本文依据服务器当前evaluate实现整理，并记录已确认的计分规则。

项目位置 /root/autodl-tmp/pcb_extract_copy。统一入口 evaluate/evaluate_all_metrics.py。版本日期 2026年10月15日。

### 指标清单

| 模块 | 指标 | 数量 |

|---|---|---:|

| seg | Mask P R F1；mAP50；mAP50–95 | 5 |

| ocr | 文本字段P R F1；CER | 4 |

| pin match | 全部图片统一引脚匹配P R F1 | 3 |

| component text match | 绑定P R F1；归属与角色准确率；整图归属全对；有文本器件集合全对 | 7 |

| PEGT | 连通F1；语义连通F1；整网F1；严格拓扑全对率；NED | 5 |

### 通用计数公式

TP表示正确预测，FP表示多检或错误预测，FN表示漏检或未恢复的GT。各模块具体计分单位在下文定义。计数型指标先汇总各图TP FP FN，再计算micro结果。

$$
P=\frac{TP}{TP+FP}
$$

$$
R=\frac{TP}{TP+FN}
$$

$$
F_1=\frac{2TP}{2TP+FP+FN}
$$

六组为Full、去seg、去ocr、去pin match、去component text match、去PEGT。差值统一为本组减Full，比例指标用百分点表示；CER与NED越低越好。不同模块的分数不平均成总分。

## 器件实例分割指标

seg共5项，只评价arrow、capacitor、chip、ground、motor、resistor、zener diode、mov、fuse、inductor十类器件。端点、T shape、连接点不进入该模块。预测来自最终保留的器件实例与原图坐标掩码。

### Precision Recall F1

$$
IoU=\frac{|M\cap G|}{|M\cup G|}
$$

M与G分别为预测和GT掩码。只有类别相同且Mask IoU不小于0.50才可匹配；每个预测和GT最多匹配一次。工作点匹配先最大化TP数量，再最大化IoU总和。TP为成功匹配实例数，FP为预测数减TP，FN为GT数减TP；代入通用P R F1公式。

### Mask mAP50 和 Mask mAP50至95

每个类别按保存的conf从高到低排列预测。每张图和每个IoU阈值独立进行置信度优先的一对一匹配，取尚未使用且IoU最大的同类GT。工作点P R F1与AP的匹配策略不同。

$$
AP_{c,t}=\frac{1}{101}\sum_{j=0}^{100}\max_{r\ge j/100}p_{c,t}(r)
$$

c为类别，t为IoU阈值，r为召回率；达不到的召回采样点取0。C为有GT类别数，无GT类别不参与平均，有GT但无预测的类别AP为0。

$$
mAP_{50}=\frac{1}{C}\sum_{c=1}^{C}AP_{c,0.50}
$$

$$
mAP_{50:95}=\frac{1}{10C}\sum_{c=1}^{C}\sum_{k=0}^{9}AP_{c,0.50+0.05k}
$$

已确认原清单中的Mask mAP95指上述mAP50–95。六组全部使用同一最终输出评分器；不混用原始YOLO验证器的类别宏平均最佳F1工作点。

源码依据 evaluate_component_seg.py中的match_instances、pipeline_mask_ap与aggregate。

## OCR文本内容指标

ocr共4项，读取每张图ocr_results.json的final_results，以纯文字内容评分。文字条目是计分单位；不比较框和阅读顺序，但保留同一文字的重复次数。

### 文本字段 Precision Recall F1

先对文字进行NFKC规范化，统一微符号和负号，忽略大小写、空白和下划线；不把O与0、uF与μF等误识别按语义自动纠正。GT中ignore为true的条目不进入GT分母。

$$
TP_{text}=\sum_{i=1}^{N}\sum_s\min(g_{i,s},p_{i,s})
$$

g与p表示同一图中规范化文本s的GT和预测出现次数。FP等于预测条目总数减TP，FN等于GT条目总数减TP，再代入通用P R F1公式。跨条目的拆分或合并不会自动算成相同文本。

### 字符错误率 CER

先匹配完全相同的条目，其余条目使用最小总字符编辑代价对齐。S D I分别为替换、删除和插入字符数；漏条目按删除，多条目按插入。L为全部有效规范化GT字符数。

$$
CER=\frac{\sum_{i=1}^{N}(S_i+D_i+I_i)}{\sum_{i=1}^{N}L_i}
$$

CER为总编辑数除以总GT字符数，不取逐图CER平均。它是无序文本条目对齐后的字符错误率，多余字符较多时可以超过1。

统一入口使用content only和final阶段；单独OCR评分器还支持框评测，该模式不属于本清单。源码依据evaluate_ocr.py中的evaluate_content_rows、content_cer与aggregate_content。

## 芯片引脚编号名称配对指标

pin match共3项。预测来自match/pin_match.txt，缺少该文件时沿用chip_pin_binding.txt回退。计分单位为编号与名称配对，采用最大一对一匹配。名称执行NFKC、负号统一、忽略空白和大小写；下划线保留。

当前总入口不区分编号类型，累计全部参评图片的TP、FP、FN，再代入通用Precision、Recall、F1公式。明确编号必须编号与名称都相同；GT编号为0时仍允许匹配任意正整数，但名称必须正确。各编号类型的明细仍作为原始诊断保留，不再各自占用总表指标。

源码依据evaluate_pin_matching.py中的can_match、maximum_matching、evaluate_one与evaluate。

## 器件文本绑定指标

component text match共7项，沿用已确认的固定候选评分。只评价valid文本；excluded与pending不进入分数，chip与line connector属于归属排除范围。文本须原文相同且框差不超过2px才能对齐，器件按类别与同样框容差对齐。无法对齐的新预测仅写审计记录，不计绑定FP。

### 绑定 Precision Recall F1

计分单位为文本到器件的归属边。TPb为归属边正确数量，FPb为预测绑定边数减TPb，FNb为GT有归属边数减TPb；三项代入通用P R F1公式。错绑产生FP与FN，角色错误不改变绑定TP。若同时绑定正确与错误器件，正确边为TP、多余边为FP，归属准确率另判失败。

### 归属与角色准确率

$$
Acc_{owner}=\frac{N_{owner正确}}{N_{valid文本}}
$$

预测归属集合必须恰好等于GT归属集合。GT为空归属时必须显式预测为空；缺失输出不当作正确空归属。

$$
Acc_{role}=\frac{N_{角色正确且归属正确}}{N_{归属正确的有归属文本}}
$$

角色准确率是条件准确率，分母只包含已正确绑定的有归属文本。默认Circle与T shape的value和terminal name等价；其它角色集合严格比较，arrow仅允许terminal name。

### 整图与器件集合全对

$$
Acc_{image}=\frac{N_{整图归属全对}}{N_{参评图片}}
$$

图内至少有一条valid文本且全部valid文本归属正确才通过。只检查归属，不要求角色全部正确。

$$
Acc_{set}=\frac{N_{有文本器件集合全对}}{N_{可评测有文本器件}}
$$

GT至少有一条valid文本且文本集合标注完整的器件进入分母。预测文本ID集合必须与GT完全相同；incomplete或pending及受pending候选影响的器件排除。该指标是器件级比例，不检查角色。

源码依据evaluate_component_text_binding.py中的evaluate_image、roles_match与summarize。

## PEGT电气拓扑指标

PEGT共5项。物理连接评分使用physical_scoped，语义连通F1使用semantic_scoped，NED使用scoped，沿用既有人工确认的排除范围。读取new_netlist_debug.json的physical nets，并用当前原图几何对齐GT。不同位置的同名地不会自动合成一个物理net。

### Net Topology F1和整网F1

每个物理net展开为全部无序端点对。三端点网贡献三对，而非只计算骨架相邻边。GT与预测端点对交集为TPpair，预测多出的对为FPpair，缺失的GT对为FNpair。

$$
F_{1,pair}=\frac{2TP_{pair}}{2TP_{pair}+FP_{pair}+FN_{pair}}
$$

整网匹配要求完整端点成员集合完全一致，包含单端网。部分成员正确的网不算TPnet。两项F1均跨图片累计计数后计算micro结果。

$$
F_{1,net}=\frac{2TP_{net}}{2TP_{net}+FP_{net}+FN_{net}}
$$

### 语义连通 F1

在已对应的器件内，芯片有明确GT印刷编号时按编号确认引脚身份；没有明确编号时按规范化名称确认，缺失或存在多个候选时不强行匹配。非芯片器件沿用既有物理端点对应，已声明的非印刷角色名称不作为OCR要求。确认身份后，将同一net中的端点展开成无序连接对。

$$
F_{1,semantic}=\frac{2TP_{semantic}}{2TP_{semantic}+FP_{semantic}+FN_{semantic}}
$$

TP为正确连接对，FP为多出或错误连接对，FN为遗漏GT连接对。按全部参评图累计计数后计算micro F1；使用semantic_scoped的完整参评范围，不采用semantic_fixed_upstream子集，也不取逐图F1均值。范围内评分输入无效时不发布局部有效图片的分数。

总入口字段为pegt_semantic_connectivity_f1，原始来源为aggregate.semantic_scoped.pair_micro。明确编号匹配时名称差异仅记诊断，因此此项主要评价引脚身份与连接，不全面评价普通标签、器件参数和芯片型号。原物理连通F1、整网F1和严格拓扑全对率继续使用原口径。

### 严格拓扑全对率

$$
Acc_{strict}=\frac{N_{严格拓扑通过}}{N}
$$

网络分区一致，开路端点没有误接且身份保留，有线端点未丢失，端点没有重复属于多个net，才通过；仍有GT歧义的图不通过。端点对F1为1不足以保证严格拓扑全对。

### 归一化图编辑距离 NED

$$
NED_i=\frac{GED_i}{D_i+B_i+E_i}
$$

$$
NED=\frac{1}{N}\sum_{i=1}^{N}NED_i
$$

D B E分别为GT器件、GT net和GT已连接端口数量。器件与net是有类型节点，已连接端口是有类型边；节点与边的插入、删除、类型替换代价均为1，相同类型替换代价为0。普通对称端口可互换，芯片观察到的编号、名称和焊盘角色保留类型差异。器件参数和型号文字不作图类型。

GED求解不由内部ID或像素位置限定。上下界相等才是精确值；超时未证明最优的图取NED上下界中点，再与精确样本一起取逐图平均，保留估计标记、平均上下界和未精确样本。缺少结果或有效上下界时仍为N/A。源码依据evaluate_pegt_connectivity_v4.py、pegt_five_metrics.py与pegt_ned.py。

## 统一测评使用方法与输出

统一脚本读取完成至网表阶段的结果目录，不运行模型。默认以Final/Final_Data/Data中的图片确定名单；范围内缺GT或输出会报错。当前范围外的9份历史引脚与绑定GT保留并列入审计，所有组按同一范围评分。

### 现有两组的运行示例

```bash

cd /root/autodl-tmp/pcb_extract_copy

PYTHON=/root/autodl-tmp/conda-envs/pcb312/bin/python

"$PYTHON" evaluate/evaluate_all_metrics.py \

  --run full=Final/pin_match_full \

  --run wo_pin_match=Final/pin_match_ablation \

  --expected-samples 153 \

  --output-dir "Final/all_metrics_$(date +%Y%m%d_%H%M%S)"

```

六组可使用重复的run参数，也可用JSON配置中的runs对象。允许组名为full、wo_seg、wo_ocr、wo_pin_match、wo_component_text_match、wo_pegt。配置路径须指向实际完整结果；详细示例见evaluate/README_all_metrics.md。

### 结果文件

| 文件 | 用途 |

|---|---|

| report.md | 24行分数及相对Full差值 |

| summary.json | 分数、公式、实际分母、组配置和NED诊断 |

| metrics.csv | 长表，每组24行，值使用原始比例或距离 |

| comparison.csv | 宽表与本组减Full差值 |

| input_audit.json | 样本清单、哈希、缺失状态与范围外GT |

| runs 目录 | 逐模块逐图结果、错误、实际命令与日志 |

### 有效性与空值

必须使用新输出目录；脚本锁定评分源码、原图、GT和预测哈希。输入或原图名单变化时保存failure.json并以非零状态退出，不发布有效总表。check only仅检查输入，不计算分数；samples仅用于明确指定的统一子集。

GED单图默认求解上限60秒、2个工作进程，可配置。N/A不能视为0，NED超时取上下界中点并保留估计状态与上下界。空分母沿用原评分器：seg及绑定通常为N/A，OCR及引脚计数为0；必须结合实际分母与组图片数解释。

组名是调用者声明的实验配置，脚本核对已有pin matcher及ablation module记录；仅凭预测文件不能证明其它四个模块完全固定。当前引脚两组存在三处VLM类别差异，实验解释应结合前置一致性核查。

版本约定：Mask mAP50–95与固定候选绑定评分已经确认。24项清单不包含人工完整复原率、文本属性分类准确率或跨模块总分。
