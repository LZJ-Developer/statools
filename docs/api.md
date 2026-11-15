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
