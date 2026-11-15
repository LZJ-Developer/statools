# ADR-0001：面向研究者与 AI 的算法 API

- 日期：2026-11-16
- 状态：拟采纳，待实现验证
- 范围：statools 的 14 条算法线，包含 SEAREG；Python API、数据契约、schema、结果、失败及工具适配
- 不包含：新增算法公式、改写已验收的数学、具体 MCP 服务部署、远程任务调度平台

## 1. 决策摘要

采用**一套计算与数据契约，两种调用入口**：研究者与编写 Python 的 AI 调用同一组类型化函数；
通过 JSON 调用工具的 AI 使用薄适配层。两种入口复用参数解析、数据验证、执行与结果语义。

默认提供按算法命名、覆盖完整科学任务的函数。以清晰的数据语义、可定位的输出、
显式副作用和可判断的失败代替隐含约定。不同算法保留不同的输入关系、结果类型和预处理语义。

优先通过 STAGATE、STACAME、SEAREG 验证设计，再推广到其他工具。
不一次性复制 14 份封装，不建立承载所有算法的万能模型类。

## 2. 背景与当前实现

项目整合空间转录组及多组学算法，用 NumPy + wgpu/WGSL 替代 torch/CUDA 运行计算。
数学正确之外，封装仍可能在预处理、行列对齐、输出读取和错误修复上失效。

当前可确认的基础：

| 已有实现 | 后续设计需补齐的部分 |
| --- | --- |
| stagate、stalocator、stacame 三个公开入口 | 其余 11 个入口；不同算法的具体输入/输出契约 |
| `Annotated` + `Param` + `describe()` + `@tool` | 嵌套数据、完整 JSON Schema、结果 schema、运行时约束的一致性 |
| AnnData-like 就地写回；数组输入返回各自 Result | 输出命名、覆盖规则、写回时机、明确的结果轴与语义 |
| `ToolError` 的 52 个既有错误码 | 通用验证错误、可重试分类、字段定位与科学语义变化标记 |
| `prep`，stagate/stacame 已委托 | 其他入口逐项迁移；保留方法特有顺序 |
| `doctor`、`schema` CLI | 只读的数据检查与参数解析预检 |
| SEAREG 部分计算路径与数值检查文件 | 公开 API 与对应验收；禁止宣称完整算法覆盖 |

当前 `describe()` 是自定义描述格式，不是完整 JSON Schema；`Param` 注解不自动执行验证。
当前 Python 函数可接收 callable，不能无损直接暴露为 JSON 参数。
以下代码均为目标接口示意，不是当前可执行示例。

## 3. 设计目标与非目标

目标：

1. 人能凭签名、简短示例和输出约定完成一次分析；AI 能判断适用性并构造合法调用。
2. 不因不同入口、容器或工具适配产生另一套预处理、参数默认值与算法执行。
3. GPU 计算前尽早识别输入错误；执行后能定位产物、复查实际参数和解释失败。
4. 小数据调试、真实数据运行和教程验收采用同一执行路径。
5. 新工具的接口、schema、实现范围和验收范围可独立检查。

非目标：

- 不保证相同 seed 在不同后端、硬件或上游 RNG 下逐位相同。
- 不让 Agent 自动选择科学上最佳的算法或替用户确定生物学结论。
- 不把每个 kernel 暴露成工具，也不把所有科学任务缩成 `run(method, **kwargs)`。
- 不强制引入 anndata、Pydantic、MCP SDK 等运行依赖。

## 4. 决策 A：以科学任务为公共入口

保留 `statools.stagate(...)` 等算法名；工具描述增加任务、适用条件、禁止场景和支持模式。
每个入口完成合理的一次分析，内部 kernel 保持高级实现接口，不默认注册为 Agent 工具。

名称一致的科学概念使用同名参数，如 `seed`、`n_epochs`、`spatial_key`。
不同概念不为统一外观改成同名；例如每对象 HVG 数与最终共享基因数必须区别说明。
关键字参数优先，禁止不可发现的 `**kwargs` 成为主要配置入口。

模式必须枚举；未实现模式在训练前拒绝，禁止悄悄降级。
SEAREG 的初始公开入口只声明已实现的无 motif 单切片路径；空间/DNA 项、
多切片 motif 与 streamed/checkpointed loss 在实现和验收之前不出现在可选能力中。

只有出现保存模型、重复推理、继续训练等实际需求时，才新增 `fit/transform/save/load` 对象接口。
保留函数入口为便捷调用，不能让用户仅为完成一次分析而管理模型生命周期。

## 5. 决策 B：显式数据语义，按算法组成输入契约

共享数据契约描述以下信息；算法只要求自身使用的字段，不强迫所有数据带空间坐标或基因轴：

| 项目 | 要求 |
| --- | --- |
| 矩阵 | shape、dtype、稀疏支持、counts/normalised/log/embedding 等语义 |
| 行列标识 | obs ID 与 feature ID；唯一性、顺序及与其他矩阵的关系 |
| 特征类型 | gene、peak 或其他；不将 peak ID 当成 gene name |
| 坐标 | shape、坐标系与单位；无单位时标为 input units，不猜测微米 |
| 多输入关系 | 同源表、共享基因、批次/物种顺序、参考标签、图的节点对应关系 |
| 数据状态 | 实际读取位置、预处理步骤、参数及输出特征索引 |

AnnData-like 适配与数组适配都输出同一工具内部的规范输入。
使用鸭子类型协议、dataclass 和 NumPy；需要稀疏转换时先检查内存代价，再执行转换。
不根据数值范围静默认定 counts/log；新接口显式声明语义，旧接口沿用其 counts 契约并记录来源。
对非负、整数等约束逐方法定义：非整数不一定意味着科学上无效，禁止全局过度校验。

数组入口建议为各工具定义 TypedDict/等价结构，而非裸 `dict`/`Any`：

```python
# 目标示意；shape、ID 关系和数据语义由共享验证器检查。
class ExpressionInput(TypedDict):
    x: np.ndarray
    obs_names: Sequence[str]
    var_names: Sequence[str]
    input_kind: Literal["counts"]
    coords: NotRequired[np.ndarray]
    coordinate_unit: NotRequired[str]
```

这只是表达矩阵形态；SEAREG 应另定义 spot–peak 矩阵/图及节点 ID 契约，
STACAME 定义按物种组织的表达输入与同源表，不套用一个无限可选字段的结构。
已有数组调用未提供 ID 时，单输入且不需要匹配的工具可生成位置 ID，并记录该事实；
需要跨输入按名称对齐时必须提供真实 ID，禁止以位置偷偷匹配。

`prep` 共享归一化、HVG、PCA 机制及状态记录，不统一所有算法的科学流程。
保持行序、输入基因相对顺序和 HVG 集合/排列分离的不变式。
跨物种或多模态显式保存每个输入到联合轴的映射，结果按原输入顺序返回。

## 6. 决策 C：检查、参数解析与执行共用路径

拟新增：

```python
report = statools.inspect(data, tool="stagate", params={"n_domains": 7})
```

`inspect` 返回结构化 CheckReport，至少包含：`valid`、`issues`、`input_summary`、
`resolved_params`、`writes`、`required_extras` 和检查覆盖范围。

约束：

- 不训练、不申请 GPU、不写回、不修改输入、不隐式下载或安装依赖。
- 与真实调用复用验证器和参数 resolver；真实调用始终重新验证，不能信任过期报告。
- 区分 cheap 检查和可选 full 检查；全矩阵扫描/构图等昂贵检查必须明确成本。
- 标明哪些条件未检查，例如设备分配、运行期数值稳定性、完整图规模。
- 仅提供可解释的内存下界/估算，不承诺精确显存或耗时。
- 可检查可选依赖是否存在；系统设备能力由 `doctor` 独立探测。

训练不隐式截短 epochs，不悄悄替换聚类算法；自动半径等保留已有明确策略，
报告 requested/resolved 参数与推导依据。依赖数据的默认值不能伪装成固定常量默认值。

## 7. 决策 D：每工具结果类型 + 统一运行元数据

各工具保留自己的 Result/dataclass，不引入包含所有算法可选字段的万能 Result。
提取公共 RunMetadata 值对象，仅规范共享字段：

| 字段 | 内容 |
| --- | --- |
| `run_id`、`tool` | 一次运行标识、稳定算法 ID |
| `package_version`、`contract_version` | 包版本与协议/契约版本；二者分别管理 |
| `requested_params`、`resolved_params` | 请求与实际采用的参数，自动值需可解释 |
| `input_summary` | 形状、ID/轴摘要、语义、读取位置、对齐与过滤计数 |
| `preprocessing` | 步骤、参数、特征选择与映射引用 |
| `runtime` | seed、NumPy/wgpu 版本、设备/后端；缺失信息显式为空 |
| `warnings`、`artifacts` | 结构化警告与输出描述 |

数据全量 hash 是可选成本，不默认扫描大型矩阵；区分内容 hash、ID hash 与路径引用，
不能把路径当作数据内容身份。序列化排除原始对象、buffer、callable 与秘密环境信息。

每个输出必须声明 dtype、shape、轴含义、ID 对齐、单位与语义。
例如 SEAREG 区分 spot embedding 与 peak embedding；STACAME 区分各物种结果。
数值 embedding 距离、簇标签及科学置信度不能互相替代。

## 8. 决策 E：控制写回与覆盖，兼容已有调用

AnnData-like 继续默认就地写回并返回原对象；数组输入继续返回工具 Result。
不在本次设计中直接改变已用函数返回类型或已有默认输出键。

拟对新接口及渐进迁移加入：

```python
# 目标示意：目前尚无 key_added / overwrite 参数。
ad = statools.stagate(
    adata, n_domains=7, seed=42,
    key_added="sample_a_stagate", overwrite=False,
)
# obsm['sample_a_stagate_embedding']
# obs['sample_a_stagate_domain']
# uns['statools']['runs'][run_id]：元数据及逻辑输出名 → 实际写入位置
```

决策：显式 `key_added` 时使用 `<key_added>_<output_name>`，具体后缀由该工具输出契约声明。
多输入工具对每个对象使用同一逻辑前缀，但分别列出写入清单。
训练前检查冲突，默认拒绝覆盖；指定 `overwrite=True` 才替换该次调用声明的输出键。
历史默认写入行为保持兼容，需要变更时按弃用策略处理，不将新规则偷偷施加给旧调用。

写回在训练与结果校验成功后集中执行。对标准 dict/AnnData 容器尽可能保存旧值并回滚写回失败；
任意第三方鸭子类型容器无法保证事务原子性，失败必须报告已写字段及回滚状态，不能虚称无副作用。
`inspect` 和输入验证失败不能留部分结果；`.X` 和原始 counts 不得被当作中间工作区改写。

本阶段不添加通用 `copy=True`：大型多对象数据的复制代价和返回关系容易含混。
用户可显式复制对象，或使用数组/Result 路径；后续有实际需求再定义 copy 契约。

## 9. 决策 F：共享约束来源，生成两种 schema

保留 `Param` 轻量方案，扩展类型解析与输出声明；标准 JSON Schema 作为导出格式，
现有 `describe()` 格式先保持兼容。参数默认值、枚举、范围等只定义一次。
同一份规范驱动 schema 导出、静态参数验证和文档；跨字段/数据关系由具名验证器实现，
由契约列出其用途，不能谎称 JSON Schema 能证明科学语义正确。

需要支持：基础标量、Literal/enum、nullable、列表、嵌套记录、TypedDict 与结果 dataclass。
保留“参数省略”与“显式 null”的差别；必填项不能因默认值导出为 null 而变成可选。
默认值必须能按相应入口序列化。额外参数在 JSON 边界拒绝，不静默丢弃拼写错误。

Python callable（例如自定义聚类器）保留 Python 能力；JSON 适配只提供白名单枚举，
不得接受 Python 源码、动态 import 路径或字符串 eval。
不可 JSON 表达的参数在导出时要求显式适配声明，不能退化为 `any` 继续发布。

工具契约额外声明：任务、适用/不适用条件、输入语义、输出、写入行为、所需 extras、
支持/不支持模式、证据引用。实现支持范围与 L0/L0t/L2 证据必须分开表达。

## 10. 决策 G：失败分类与受约束修复

保留已公布错误码和 `ToolError.as_dict()` 的既有字段；新增字段以兼容扩展方式提供。
新增通用错误码须先加入错误目录，不能假借 `hvg_failed` 表示任何参数错误。
原始 Python 内部异常可保留 traceback/cause 供开发者诊断；
适配层不能把未知内部异常冒充可通过修改科学参数修复的输入错误。

拟扩展失败字段：

| 字段 | 含义 |
| --- | --- |
| `stage` | input / preparation / execution / writeback |
| `field`、`details` | 出错字段路径、期望与实测摘要，不转储整份输入 |
| `retryable` | 当前条件下是否有合理重试动作，不保证重试成功 |
| `retry_policy` | none / same_request / suggested_changes |
| `changes_scientific_semantics` | 建议是否改变图结构、目标或科学参数 |
| `partial_writes` | 写回失败时的变更清单及恢复状态 |

保留 `fix` 与 `retry_with`，但 `retry_with` 是建议，不是执行授权。
适配层原样重试只适用于明确的瞬态故障，并设有限次数；
任何科学参数变更由调用方明确采纳，记录原值、新值和原因。
自动 radius 规则内的确定性解析属于已声明算法行为，与失败后改变科学参数分开记录。

错误示意（拟议码需先登记）：

```json
{
  "error": "output_exists",
  "message": "obs['sample_a_stagate_domain'] already exists",
  "fix": "Use a new key_added or explicitly allow overwrite",
  "retry_with": {},
  "stage": "input",
  "field": "key_added",
  "retryable": true,
  "retry_policy": "suggested_changes",
  "changes_scientific_semantics": false
}
```

禁止给覆盖冲突自动建议 `overwrite=true` 后直接执行。程序执行成功也不等于结果通过科学验收。

## 11. 决策 H：JSON 工具是薄适配，不是第二个计算库

AI 写 Python 时直接使用 Python API。JSON 调用层使用受控数据引用解析为规范输入：

```json
{
  "tool": "statools.stagate",
  "data": {"dataset_id": "section_151676"},
  "params": {"n_domains": 7, "seed": 42},
  "output": {"key_added": "trial_01", "overwrite": false}
}
```

调用层输出为有 schema 的摘要与产物引用，不返回巨型矩阵或完整标签列表。
Python Result 保留数组；JSON 适配通过 artifact 描述提供 URI/句柄、shape、dtype、轴与检索方式。
引用必须由宿主数据/产物存储解析，并遵守宿主访问范围；statools 不把任意文件路径变成自动读写能力。
适配层负责 JSON 编码，业务失败映射到工具失败；协议解析失败与算法失败分开。

元数据和错误 code 使用稳定标识，说明文本可以本地化。
长运行先提供进度 callback 和取消检查点（Python 高级选项，不默认暴露为 JSON 参数）；
服务侧任务 ID、轮询、超时与断线恢复留给宿主，避免在库内重建调度平台。
取消时不写成功标记、不提交未完成结果；设备已提交工作未必能立即停止，必须说明取消延迟。
重复调用不默认缓存或复用结果，声明非幂等；支持缓存时需单独设计内容身份与算法版本键。

## 12. 模块边界与实现顺序

文件名为建议；只在有实际共用需求时新增模块：

| 位置 | 责任 |
| --- | --- |
| `_schema.py` / `_registry.py` | 参数/工具契约解析、旧描述与 JSON Schema 导出 |
| 共享验证模块（拟新增） | 静态参数验证、Issue/CheckReport、公共数据检查；不构建设备 |
| `prep.py` | 可组合预处理与状态，保留各方法特有编排 |
| `<tool>.py` | 数据适配、交叉约束、resolver、执行编排与输出契约 |
| 共享写回/元数据模块（有第二个用例再提取） | 冲突检查、写入映射、运行记录 |
| 宿主/产品适配层 | JSON 数据引用、artifact 存储、协议映射、长任务调度 |

迁移不改变 kernel 数学。顺序如下：

1. **M1：契约基础**。为三个已用入口补输入/输出说明；参数 schema 与运行时校验共源；
   保留旧 `describe()`，新增标准 schema 导出；通用错误码先登记。
2. **M2：STAGATE 纵向验证**。增加 inspect、元数据、显式输出前缀与覆盖检查；
   原有调用保持行为，复跑接口、数值与对应 L2。
3. **M3：STACAME 多输入验证**。落实物种顺序、同源映射、各输入轴与多个对象写回；
   检验共享部件是否确实成立，复跑对应 L2。
4. **M4：SEAREG 不同模态验证**。先写 spot–peak 数据/结果契约和模式边界，再补公开入口；
   保留现有 L0 对拍，逐项补教程证据。不得因 API 接通宣称完整路径或 L2 完成。
5. **M5：推广与工具适配**。其余算法逐个接入；有实际宿主需求后增加 JSON 适配及 Agent eval。

每个里程碑在 PR 中列出完成项、兼容影响、未覆盖项和可重跑命令。
不依赖另一个仓库不可访问的结果就把本仓库状态更新为通过。

## 13. 验收标准

### 接口与契约

- 现有三个工具的历史示例与契约检查通过；已用 API 变更按两版弃用策略推进。
- 标准 schema 与默认值可序列化；省略/null、bool/int、enum、嵌套字段和未知参数有一致行为。
- 对有效/无效参数样例，schema 校验和运行时静态校验结论一致。
- 输入与输出的 ID、shape、过滤映射及顺序经断言检查；多输入不按偶然排序拼接。
- AnnData-like 与数组路径在同输入/同参数下产生相同科学结果语义。
- 冲突在训练前发现；验证失败不修改输入；写回失败能报告部分状态。
- inspect 和纯主机 import 不加载 wgpu；运行依赖检查不引入 torch 或可选包的顶层 import。
- 未支持 SEAREG 路径明确拒绝；不以通用 success 掩盖未实现模式。

### 科学与执行

- 对 kernel 或训练编排的变更，跑受影响 L0/L0t；对预处理与端到端封装，跑对应 L2。
- schema、接口测试、任务评估不替代数值或科学验收；unit/L0/L0t/L2 分别报告状态。
- GPU 失败/取消不产生完整成功结果；元数据中的 requested/resolved 参数与实际执行一致。

### 人与 Agent 的任务评估

构造固定任务集：单切片区域识别、跨物种对齐、spot–peak 图表征、错误矩阵语义、
缺坐标/同源表、输出冲突、未支持模式、缺可选依赖及失败后的合理修复。

评估工具选择正确率、合法首调率、任务完成率、无效训练次数、修复次数与返回摘要大小。
单独检查是否读取了正确输出、是否把“运行成功”误报为“教程验收通过”。
先记录现有 API 基线，再比较候选设计；阈值在评估前声明，使用保留任务集防止针对样例优化。
本 ADR 不虚构尚未测量的成功率目标；协议一致性与不覆盖数据等确定性约束必须全部通过。

## 14. 替代方案与取舍

| 替代方案 | 未采用原因 |
| --- | --- |
| 一份 JSON 万能接口直接覆盖全部 Python 用例 | callable、大矩阵和数据对象无法自然表达，削弱 Python 组合能力 |
| 每个算法独立手写工具 schema 和预处理 | 默认值、校验和数据语义容易漂移 |
| 全部改成 sklearn 风格模型类 | 对一次分析增加生命周期管理；保留给真正需要推理/保存的算法 |
| 统一返回巨大 Result | 各任务产物不同，产生大量无意义可选字段 |
| 所有输入统一归一化一次 | 改变部分算法预处理语义，可能破坏 L2 |
| 失败自动调整参数直到训练完成 | 改变科学问题，增加无效计算并掩盖根因 |
| 立即建设 MCP 服务和远程作业平台 | 当前优先验证库契约；协议与调度由实际宿主需求驱动 |

代价是增加契约元数据、校验和适配工作；收益是科学语义与行为可检查，
且 Python、Agent、教程驱动复用同一执行路径。公共模块必须通过真实第二个用例验证，控制抽象规模。

## 15. 官方参考与本项目判断

以下来源提供设计参照；具体字段、迁移顺序和模块边界是本项目的设计判断，非外部标准强制要求。

- [Scanpy Leiden API](https://scanpy.readthedocs.io/en/stable/api/generated/scanpy.tl.leiden.html)：
  显式随机性、输出键和对象修改选项；本项目保留既有返回约定，不照搬全部行为。
- [scvi-tools 数据处理](https://docs.scvi-tools.org/en/latest/tutorials/notebooks/dev/data_tutorial.html)：
  数据注册、字段与状态管理；借鉴职责分离，不引入其 torch 运行栈。
- [scikit-learn estimator 约定](https://scikit-learn.org/stable/developers/develop.html)：
  区分配置、fit、transform/predict；对象接口按需求采用。
- [MCP 工具规范（2025-06-18）](https://modelcontextprotocol.io/specification/2025-06-18/server/tools)：
  inputSchema、outputSchema、结构化结果、资源引用与工具错误；此处为参考版本，适配时核对宿主实际协议版本。
- [Anthropic Agent 工具设计实践](https://www.anthropic.com/research/writing-tools-for-agents)：
  功能边界、响应信息量及真实任务评估；不能仅凭 schema 判断易用性。

相关仓库文档：[API 现状](../api.md)、[验收阶梯](../acceptance.md)、
[预处理](../preprocessing.md)、[打包实践](../packaging-best-practices.md)。
