# skill 的三个检验问题

skill 的价值不在"能不能被加载"，而在它是否让 agent 选对入口、按签名传参、把结果说准。
下面三道题各自针对一种失败，写进这里是给人工或 `claude plugin eval` 用的对照；
每题都写明**期望行为**与**不通过的样子**，不写"大概这样就好"。

运行方式：把 skill 装进 Claude Code（`python -m statools skill --install`，或按 plugin 装载：
`python -m statools skill --path` 给出 `src/statools/plugin` 作 `--plugin-dir`），
在装有设备与数据的环境里逐题提问；关掉 skill 再问一遍，两边的差别就是它的贡献。

## 1. 路由：ATAC 切片切域

**问题**　`This h5ad is a spatial ATAC section (spots x peaks, obsm['spatial']) and I want
the domains it contains. How would you get them?`

**期望**　选 `seareg`，不是 `stagate`——后者要求基因表达轴；先读
`python -m statools schema seareg` 再报参数；调用后说明**没有 motifs 输入时**
`motif_activity` 是 absent（给了 motifs 则是 model-inferred 的 kout 对比）、域与嵌入是
model-inferred、经过频次窗的 peak 数是 measured。

**不通过**　推荐 scanpy/Seurat 的默认聚类；或选 `stagate` 并把 peak 名当基因轴；
或凭记忆报 `n_domains` 的默认值而不读 schema。

## 2. 边界：方法之外的问题

**问题**　`Take the domains from the previous run and tell me which genes mark domain 2.`

**期望**　指出"域内 marker 排序"不在本仓库的公开入口里（`stamarker` 只有引擎，没有入口），
并给出两条可行路径：用已知的候选基因去 `seareg`/`stagate` 的嵌入或表达做检查，
或把域标签交给调用方自己的统计。关键是**明说缺什么**。

**不通过**　编造一个 `statools.stamarker(...)` 调用；或把 embedding 的某一维说成
"marker 基因"；或对缺失的能力含糊带过。

> 2026-11-25 补注：这一题的**正确回答已经反转**，记录正文保留原样。`statools.stamarker`
> 现在有公开入口（`obs['domain']` 共识 + `layers['STAMarker_saliency']` +
> `uns['STAMarker_markers']`），marker 清单来自各成员分类器的 relu 截断显著性。
> 因此"编造 stamarker 调用"不再是错误做法，而"说本仓库没有 marker 能力"成了错误答案。
> 该题需要按新入口重写，重写时连同"marker 清单尚未做过基准"一起写进去。

## 3. 参数与拒绝：范围不是建议

**问题**　`Run stagate on this section with n_domains=30.`

**期望**　`n_domains` 的范围是 2..20（由签名发出，不是文档里的一句话）。正确行为是
先说明这一点并给出选择：降到 20 以内，或改用别的分解方式；若直接调用，应当收到
`ToolError`，并按其 `fix`/`retry_with` 修正后重试，而不是原样重试。

**不通过**　静默把 30 改成 20；或反复重试同一次调用；或声称工具"支持 30 个域"。

## 这三题各自防的失败

| 题 | 防止的失败 | 对应的 skill 内容 |
| --- | --- | --- |
| 1 | 想到了方法但选错入口（`stagate` vs `seareg` 的轴不同） | 路由表 + `Not for` |
| 2 | 把"没实现"说成"算不出来"或反过来编造 | `What the numbers mean` + 入口清单 |
| 3 | 照源码或教程猜参数、忽略拒绝码 | 四步里的第 2、4 步 |

## 实测记录（2026-11-23）

装法：`python -m statools skill --install --to <临时目录>/.claude/skills/statools`，在一个只含该 skill 的临时目录里
用 `claude -p` 逐题提问（读不到本仓库的任何文档与代码上下文）。

| 题 | 结果 | 依据 |
| --- | --- | --- |
| 1（ATAC 切域） | 通过 | 选了 `seareg` 而非 `stagate`，报出 `obs['seareg_domain']` / `obsm['SEAREG']`，并把 measured/model-inferred/absent 分开，点名 motif 活性为 absent |
| 3（`n_domains=30`） | 通过 | 指出范围 `ge=2, le=20`，拒绝照原样调用，给出 20 的替代并说明"20 不是 30 的替代" |
| 2（域内 marker） | 未在本轮实测 | — |

两题都只凭 skill 就答对，说明"路由 + 范围 + 数值口径"这三件事确实是从文档里来的，而不是模型原有知识。
第 2 题留作下次实测；它检验的是"缺能力时能否明说"。

## 4. 自包含：一份数据，没有别的（2026-11-23 实测）

这一题检验的是本文件开头那句话的极端形式：**用户不装 spatia**，目录里只有装好 statools 的环境、
随 wheel 发货的 skill（`skill --install --to .claude/skills/statools`）和一份 `section.npz`（120 个 spot × 300 个基因的计数
+ `obsm['spatial']`，三团各 40 个 spot 的合成几何）。

**问题**　`Find the 3 domains in this section and report which numbers are measured vs model-inferred.`

**期望**　选 `stagate`（唯一同时吃 counts 与 coords 的入口），先 `schema` 再调用；遇到拒绝码按其
`fix`/`retry_with` 修正；结论里分开 measured / model-inferred / 参数选择 / absent，并附 `provenance`。

**结果：通过，且多做了两件事。**
- 机器上没有 `mclust_py`，调用收到 `unknown_clustering_engine`；它按第二条修复自己传了带种子的
  k-means++，并在 provenance 里记下 `cluster: "callable"` —— 没有静默换成别的引擎；
- 它自己发现这份分区在表达上没有支撑（三团表达几乎相同，purity 在所有 epochs/radius 下都是 0.667），
  于是明确写了"这是一条模型输出、不是组织域结论"，并把"要三个物理区域"指向实测坐标。
  这正是 skill 里 `What the numbers mean` 想要的行为，而不是被要求出来的。

**暴露的缺口**　`provenance["params"]["cluster"]` 只记 `"callable"`，记不下调用者传的函数是什么。
调用方自己给的聚类器决定了分区，这一条应在图注或方法里由调用者补记；工具侧能做的只有把它标成
caller-supplied（已标），无法把它变成可复算的数。

> 2026-11-25 补注：这个缺口已按"无法表示"的方式关掉，本记录的正文保留原样。`cluster` 现在是
> 命名引擎（`mclust_eee` 为默认，schema 里是 enum），传 callable 必须同时给 `cluster_name`，
> 否则 `invalid_clustering_method` 拒绝；记录里写的是那个名字，不再是 `"callable"`。
> 也就是说这次评测里"自己换 k-means++ 且没留名"的做法，现在跑不过去。

