# 封装契约：一个工具什么时候算"封装完"

> 预发布计划文档，中文。对外发布时按 CI 规则补英文权威版与镜像。

五个部件，缺一不算完。前四件让 agent 能选对、调对、错了能改；第五件给人看。

| # | 部件 | 要求 | 现状 |
| --- | --- | --- | --- |
| 1 | **typed 函数** | 关键字参数、`Annotated[..., Param(ge=, le=, choices=, description=)]`、默认值与卡片一致 | `stagate`（模板）/ `stalocator` / `stacame`，其余 10 个未包装 |
| 2 | **`describe()`** | 由签名生成，不接受手写副本；`python -m statools schema --json` 可读 | 已实现，3 个工具在册 |
| 3 | **`ToolError`** | 52 个既有 slug，带 `fix` 与 `retry_with`；未知码在构造时就报错 | 已实现 |
| 4 | **叙述层** | docstring 首行是摘要；含 Use when / Not for / Writes | 随 1 一起 |
| 5 | **可执行示例** | docstring 里的 doctest，秒级完成 | 随 1 一起 |

`python -m statools doctor` 不在五件套里，但它决定第一印象：没有 Vulkan 适配器时
必须报一个带 fix 的失败，而不是一个空列表。

## 输入与返回

两种输入形态，一种返回：

```python
ad = statools.stagate(adata, n_domains=7)      # 有 .obs/.obsm/.layers：就地写回，返回同一个对象
res = statools.stagate({"x": x, "coords": xy})  # 纯数组：返回 Result(embedding, denoised, labels, summary, provenance)
```

不 import anndata：只往传入的对象里写，不从零构造。所以 anndata 不是依赖，
装了它的人得到熟悉的对象，没装的人拿到 `Result`。

## 找入口：search 与 list_tools

14 个入口的签名不要求先背下来。`statools.search(query, k=5)` 按关键词对每张工具卡打分，
卡片由注册表（签名、摘要、docstring）与 `_cards` 的路由拼成，因此命中不会指向一个 skill
里没有的工具；`statools.list_tools(category=None)` 列出全表或某一类
（`domains` / `integration` / `mapping` / `reconstruction` / `dynamics`）。

- 排序是确定性的单词命中加权（id 8、路由问题 4、摘要 4、类别 3、docstring 1），不用嵌入
  模型：14 张卡不需要，且确定性排名可以被单元测试钉住。
- 没有命中时返回 `[]`，不回退到"最像的一个"；调用方改用 `list_tools()`。
- 类别是算法本身的事实，只写在 `_catalog.CATEGORIES` 一处；漏登记或多登记会让
  `tests/quick/test_catalog.py` 失败。
- 每个命中带 `cost`：两个都回答问题的方法之间，agent 取舍的是代价，不是措辞。

## 卡片：签名回答不了的两件事

签名能说参数、范围和默认值，说不了"输入得带什么"、"算错会长什么样"、"这一次要花多少"。
这三项写在 `_cards.CARDS`，每个入口一张卡，进入 `schema <tool>` 的 `card` 字段与
渲染出的 `references/<tool>.md`（"Before you run this"）；`search` 的命中带 `cost`，
因为两个都回答问题的方法之间，agent 取舍的是代价。

`requires` 每行是"输入必须携带的东西 + 拒绝它的错误码"，例如 stamapper 的
`a reference with a class column (missing_labels_key)`。错误码必须是 `errors.CODES` 里的真码
（`test_cards.py` 逐个比对），所以这一栏不是愿望清单；没有码可挂的条目写 `None`，明说无人强制。

"什么输入不该用这个入口"不另写一份：每个 docstring 挨着代码就有 `Not for` 一节，
`not_for_of()` 读它，schema 与页面因此引用的是同一句话——第二份拷贝才是会漂移的那份。

- 注册一个没有卡的入口会在 import 时报错；卡片与工具对不上会让 skill 渲染报错。
- `fails_as` 每一条都对应 `docs/usage-errors.md` 里一次真实的"看起来对的错数"。
- `cost` 只写本机能测到的量：有配对墙钟就写墙钟，没有就写"未测"，不拿别处的数字充数。

## 顺序知识在 recipe 里，不在命名空间里

14 条入口是一个步骤上的互斥选择，不是流水线阶段，所以这里没有 `pp`/`tl`/`pl` 那种命名法：
把 stagate、stax、stamarker 排成"先 A 后 B"是错的。先后顺序以每条入口自带的方式发布——
`src/statools/recipes/<tool>.md` 是作者教程的调用序列，渲染时内联进该工具的
`references/<tool>.md`（"The tutorial's path"）。现在 14 条齐备；移植与教程不一致的地方
写在列表末尾，不用"已对齐"盖过去。

## 一次运行在对象上留下什么

```python
adata = statools.stagate(adata)          # 就地写 STAGATE / domain / STAGATE_ReX
adata.uns["statools"]["record"]          # 这一次的 manifest（run.manifest.json 的来源）
adata.uns["statools"]["runs"]["stagate"] # 按工具存的历史记录
```

- 重跑是幂等的：本次不再产出的键（SEAREG 的 `seareg_motif`、STAVAG 的模块表）会被
  删掉，不会留着上一次的测量；共享键（`obs['domain']`）只覆盖、不删除，因为名字不指向
  某个工具。
- 三个工具都往 `obs['domain']` 写，所以顶层 `uns['statools']` 描述的是最近一次运行；
  一个对象上跑过几个工具，各自的记录在 `runs` 里，重跑同一工具时原位替换。
- `run.manifest.json` 写的是顶层 `record`，不把历史塞进 manifest。
- 记录里有 `upstream_runs`：`{工具: 那次记录 JSON 的 sha256}`，指向产出这份输入的运行。
  只存指针，不复制上游记录——链可以一直往回走，体积不随历史增长。
- `--out` 目录里已经有运行产物（`run.manifest.json`、`results.h5ad` 或 `arrays.npz`）时
  **不覆盖**：这一次写进 `<out>/<UTC 时间戳>/` 并在 stderr 说明。没有这些文件的目录照常复用。
- 因此把 `--out` 指到工作台为这次运行建的账本目录（`runs/<run-id>/`）下，这次运行的
  记录就与工作台的账目放在一起：一个运行，两处可查，不需要任何一边认识另一边。

## 冷启动可以被量：`STATOOLS_EVENT_LOG` 与 `tools/ttfsc.py`

```bash
export STATOOLS_EVENT_LOG=$PWD/session.jsonl
python tools/ttfsc.py --write-task /tmp/ttfsc   # 生成任务与导出语句
python tools/ttfsc.py --log session.jsonl       # turns / probes / failed_runs
```

`python -m statools` 的每次调用都追加一行（命令、参数、退出码），TTFSC 定义为**到达
第一次成功 `run` 之前包自己看到的调用次数**，发现调用与失败的运行都算。它读的是包自己
的日志而不是会话转写，因此不依赖 agent 复述自己做了什么——和记录代替自述是同一条理由。

## 失败即接口

```python
raise ToolError("empty_graph", f"median degree {deg} outside [2, 30]",
                fix="raise radius, or leave it None to derive one",
                retry_with={"radius": measured * 2})
```

`retry_with` 是修复本身：给 agent 一个具体可重试的参数，而不是一句"失败了"。
依据是结构化反馈把修复率从 10.9% 提到 28.1% 的那组实验；`fix` 给的是下一步，
`retry_with` 给的是可以直接再调一次的值。

## 不做的事

- **不发 MCP server。** 有了 `describe()`，包一层约 30 行；现在多一个进程边界，
  只有运维成本。
- **不写 `llms.txt` / `AGENTS.md`。** 两项独立研究报告没有正确率收益。
- **不写第二份 JSON Schema。** 手写副本是这套东西里最可能漂移的产物。

## 每工具的完成定义

一个工具算"封装完"= 上面五件齐 + `tests/check_<tool>_api.py` 通过（现有 `check_stagate_api` 54 项、`check_stalocator_api` 79 项、`check_stacame_api` 64 项）。后者至少验证：
schema 与签名一致、每类失败码按契约抛出、一次合成数据端到端跑通、provenance
字段齐全。科学正确性另由 `acceptance.md` 的 L0/L2 保证——**接口测试不替代对拍**。
