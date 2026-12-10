# 网表转换模块

本文依据 AutoDL 项目 `/root/autodl-tmp/pcb_extract_copy/tools/convert_existing_netlist.py` 编写。类别输出兼容映射更新于2026-12-10；规则版本为 `20261210.v13_category_compat`。算法、几何和接线规则沿用原实现。

## 职责与输入

转换器读取同一图片的 `new_netlist.json` 和 `new_netlist_debug.json`，将已经识别和复原的对象及物理连接映射为接收方格式。正式网表必须为 `new_netlist.v2`，缺少同期调试文件或使用其他版本会报错。转换器使用 Python 标准库，不加载模型，不修改两个输入文件，也不重做 OCR、器件识别或拓扑修复；转换前后以 SHA-256 检查输入是否变化。

转换不按同名文字或接地符号自行合并物理网络，也不为自由端、交叉分区或闭环凭空生成连接节点。当前版本允许在已确认的源顶点处按下文规则补充短几何衔接；这些衔接是转换阶段新增的几何线段，不写回源网表。已有终端标注可以依据源结果中的连接证据生成相应目标对象；不能把这类映射理解成重新识别。

## 主流程与独立调用

`utils/image_processor.py` 在保存两份源 JSON 后调用 `export_netlist()`，在该图片的输出目录生成转换结果。核查未通过或转换异常会向主流程抛错。

独立转换单张已有结果：

```bash
cd /root/autodl-tmp/pcb_extract_copy
/root/autodl-tmp/conda-envs/pcb312/bin/python3.12 tools/convert_existing_netlist.py \
  --input /path/to/image_result \
  --output /path/to/new_conversion_output \
  --svg
```

批量转换时改用 `--input-root /path/to/results`。程序递归寻找 `new_netlist.json`，保留相对目录结构，并生成 `conversion_summary.json`。`--input` 与 `--input-root` 二选一；独立命令要求输出目录不存在，且不能位于任一单图输入目录中。示例路径须替换为本次实际路径。

主流程调用与独立命令的输出保护不同：`export_netlist()` 在指定的单图输出目录中，会先删除本转换器的旧 `netlist.json`、`netlist.needs_review.json`、`conversion_audit.json`、`conversion_error.json` 和 `route_preview.svg`，然后重新生成；它不会覆盖两个源 JSON。处理已有结果前必须使用独立输出目录，避免覆盖原转换产物。

## 对象、文本和引脚

- 源器件按类别映射为目标 `components`，保留对应关系于审计记录。普通器件优先使用已绑定的位号；无位号时生成组织用编号。
- Circle 与 T-shape 都按已绑定文本的完整关键词或电压格式映射为电源、地或网络名称；没有文本时默认电源。arrow 保留为箭头。关键词仅用于现有文本分类，不对原文做子串推断。同一端点同时出现电源和接地证据时记录错误并待复核。
- 已有 `terminal_annotations` 须有 `geometry_supported` 状态及有效终端和网络引用，才按已有文字生成目标标签对象；不凭空连接说明文本。
- 电源和地使用 `#PWR` 序列，单引脚编号为 `1`。网络名称保留文本作为 `ref` 和 `value`，没有引脚。重复名称以独立 `id` 区分，连接优先引用 `id` 或 `id.number`，不据同名自动合网。
- 已绑定参数和型号写入 `value`；已存在的 DNI 统一表达为末尾 `(DNI)`。仅当源绑定中已有 DNI 时才会输出，转换器不会恢复上游丢失的标记。
- 明确印刷的上游引脚号保留在 `number` 和 `sequence`；缺号分配未占用的组织编号，`sequence` 留空。固定单脚或双脚类别缺脚时可补空属性的占位脚，不虚构坐标或接线；源脚数超出类别要求时待复核。
- 芯片引脚可使用冻结接触或文本框投射到器件边框，生成显示 `x_y` 和按侧排列的 `position`。接地及 Circle、T-shape 电源可根据源接触点填写 `direction`（`H`/`V`），具体见下文。其他普通器件的引脚坐标一般留空。芯片显示坐标与线路锚点可能不同，不能直接视为同一个坐标。

### 端点类型与方向

T-shape 和 Circle 使用相同判类规则：电源关键词或电压格式对应电源；接地关键词对应接地；其他已有文本对应网络名称；没有文本默认电源。例如 `T-shape + VDDIO` 转为电源，`Circle + GND` 转为接地，`T-shape + SDA` 转为网络名称。源类别 `ground` 仍映射接地。已有连接证据的独立终端标注仍按其文本判类。

接地符号以及源 Circle、T-shape 转换的电源，要求源对象具有唯一引脚和唯一接触点。当接触点距原符号框中心的横向和纵向原图像素偏移均不超过 4 像素（含等于）时，使用该接触点所属源导线的切向判断侧别；核对正式网表及调试终端的器件、引脚和物理网络归属，并确认线段属于该物理网络。切向横向对应 `H`，纵向对应 `V`；切向朝向确定引脚侧别。不使用临近对象的导线，不改变连接。任一方向偏移超过 4 像素时，沿用原符号框中心与接触点的归一化偏移判断。单引脚保存侧别 `position` 和原接触坐标 `x_y`；方向依据和证据不足的原因保存在方向审计 `basis` 中。

接触点缺失、存在歧义，或所需导线切向缺失、互相冲突或无法确认所属分支时，方向保持 `NULL`；这本身不使整图转换失败。网络名称和独立终端标注继续沿用原有处理，不能保证有方向；本次只调整具有源符号框与唯一接触点的电源和接地对象。因此，目前实现尚未满足所有电源、接地和网络名称必须有方向的要求。此规则不修改源网表和导线拓扑。

## 连接点、路径和几何边界

- 源 `topology_objects` 中已有的连接点逐一映射为目标 `JD`；不能唯一对应源分区时保留孤立对象并记录警告。直通交叉不额外生成 JD。
- 根据冻结半边分区和已有分支组织连接；可沿无对象的中间顶点拼接路径，并按以下条件增加短衔接。无可引用对象的自由线迹、独立闭环等无法表达部分，记录在审计信息中。
- 正式 `connections` 每条只包含 `start`、`end`、`route`。`route` 用 `right`、`left`、`up`、`down` 相对指令表示，斜段编码为正交阶梯。
- 对同一冻结半边分区或已验证源顶点的片段和锚点间隙，欧氏距离不超过 **5 像素**时，代码尝试两种最短正交折线；若候选与该分区以外的任何已接受分支相交则拒绝。该检查只覆盖冻结结果中的已接受分支，不保证覆盖原图中未保存的像素；新增衔接记录在 `source_gap_bridges`，策略记录在 `source_gap_bridge_policy`。
- 间隙超限、候选与其他分支相交、缺少锚点或源顶点/物理网络不一致等情况，保留起终点引用并输出空 `route`，原片段与拒绝原因写入 `semantic_route_geometry`。同位引用也可能使用空路径。因此空路径不能一律解释为无电气连接，也不代表接收端一定可以画线。
- 转换后的路径点列和起点放在 `conversion_audit.json` 的 `connection_geometry`，不放在正式连接中；点列可能包含新增短衔接，并非始终是纯原始线迹。`--svg` 使用该点列绘制预览；对于置空路径，应另外检查 `semantic_route_geometry` 中保存的源片段。
- 当前已停用删除 1 像素指令的逻辑，正式 `route` 保留这些指令。`route_filter` 记录停用状态和零删除数；现有路径回放核查针对实际输出的指令。审计字段 `axis_route_endpoint_preserved_before_filter` 保留历史名称，当前没有启用后续过滤。

## 输出与审计

| 文件 | 含义 |
|---|---|
| `netlist.json` | 核查状态为 `passed` 的目标网表。 |
| `netlist.needs_review.json` | 发现核查错误时的候选网表，不作为正式结果。 |
| `conversion_audit.json` | 输入哈希、映射关系、端点/路径证据、警告、错误、统计与检查结果。 |
| `conversion_error.json` | 转换异常时的错误类型和说明。 |
| `route_preview.svg` | 可选预览，使用审计记录中的路径点，不等同于接收端实际绘图效果。 |
| `conversion_summary.json` | 独立命令的逐图状态汇总。 |

审计检查包括源对象及连接点对应、物理连通分区、端点引用、锚点和路径回放。`geometry_coverage` 和 `checks.all_geometry_in_target_connections` 说明目标连接是否承载了全部源几何；`source_gap_bridge_status` 记录是否存在无法安全衔接的路径，`route_geometry_status` 还考虑其他未表达线迹。总体 `status` 由错误列表决定，几何子状态为 `needs_review` 时总体仍可能为 `passed`。因此总体 `passed` **不等于所有源线迹均在目标文件中，也不证明接收端绘图或电路识别正确**。

查看问题时应区分：源网表已有错误、转换造成的字段或几何差异、以及接收端如何解释目标格式。当前脚本及本说明未验证接收端实际绘图行为。

## YOLO26 79类输出兼容（2026-12-10）

中文类型以用户提供的 class_stat.xlsx 为依据。默认位号前缀是序列化时的组织编号，不用于推断器件功能；已有绑定位号仍优先保留。原有类型映射保持不变。无位号才使用前缀生成编号，共用前缀时沿用现有防冲突逻辑。

本次补齐42个总类别的类型与前缀，共覆盖79个模型类别中的73个；另外6个类别属于暂缓处理的两个系列：`ntc_voltage_resistor`、`ntc_voltage_resistor1`，以及 `pulse_transformer`、`pulse_transformer1`、`pulse_transformer_1`、`pulse_transformer_2`。它们维持此前行为，不按文字区分压敏/热敏，也不合并变压器部件。

芯片 category 统一为 chip；其他已映射的普通器件明确输出原始细分类别，包括没有数字后缀的 nmos、speaker 等。Circle/T-shape 的已有语义转换规则不变。

本次仅修改类型名称、缺失位号的编号前缀和类别字段的保存。检测、阈值、OCR、文字绑定、引脚匹配、导线拓扑、固定脚数集合以及连接路径规则不变。NMOS等器件只导出现有源引脚，不补G/D/S；connector_ point/connector_jumper只增加名称映射，不改变其上游拓扑身份。

|内部总类别|输出type|缺少位号时的前缀|
|---|---|---|
|`Circle`|电源符号|`#PWR`|
|`T-shape`|电源符号|`#PWR`|
|`ac_voltage`|交流电压源|`V`|
|`antenna`|天线|`ANT`|
|`arrow`|箭头|`AR`|
|`battery`|电池|`BT`|
|`brace`|大括号|`BR`|
|`breakdown_diode`|单向击穿二极管|`D`|
|`bridge_rectifier`|桥式整流器|`BR`|
|`brushed_motor`|直流有刷电机|`M`|
|`buzzer`|蜂鸣器|`BZ`|
|`capacitor`|电容|`C`|
|`chip`|IC芯片(核心器件)|`U`|
|`coax_connector`|同轴射频连接器|`J`|
|`coaxial_choke_inductor`|磁芯同轴扼流圈|`L`|
|`connector_ point`|连接点|`J`|
|`connector_jumper`|跳线|`JP`|
|`cored_inductor`|带磁芯电感|`L`|
|`crystal`|晶振|`Y`|
|`dc_motor`|直流电机|`M`|
|`dc_voltage`|直流电源|`V`|
|`diac_diode`|双向击穿二极管|`D`|
|`diode`|二极管|`D`|
|`diode_bridge`|整流桥|`BR`|
|`double_arrow`|双向箭头|`AR`|
|`dpdt_switch`|双刀开关|`SW`|
|`drmos`|集成功率模块|`U`|
|`emi_filter`|电源滤波器|`FL`|
|`fuse`|保险丝|`F`|
|`ground`|接地符号|`#PWR`|
|`inductor`|电感|`L`|
|`inverter`|反相器|`U`|
|`li_battery`|锂电池|`BT`|
|`light_diode`|发光二极管|`D`|
|`motor`|马达|`M`|
|`mov`|压敏电阻|`RV`|
|`nmos`|N沟道MOS管|`Q`|
|`npn_transistor`|NPN型三极管|`Q`|
|`opamp`|运算放大器|`U`|
|`optocoupler`|光耦|`U`|
|`oscillator`|振荡器|`Y`|
|`photo-diode`|光电二极管|`D`|
|`pmos`|P沟道MOS管|`Q`|
|`pnp_transistor`|PNP型三极管|`Q`|
|`polarized_capacitor`|极性电容|`C`|
|`potentiometer`|可变电阻|`RV`|
|`resistor`|电阻|`R`|
|`speaker`|扬声器|`LS`|
|`spst_switch`|单刀开关|`SW`|
|`three_connector`|三连接器|`J`|
|`transmission_line`|传输线|`TL`|
|`tunnel_diode`|隧道二极管|`D`|
|`two_connector`|两连接器|`J`|
|`variable_capacitor`|可变电容|`C`|
|`zener_diode`|齐纳二极管|`D`|
