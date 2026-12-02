# ADR 0011: 依赖只有一个方向，并由此得到可测性

Status: proposed
日期：2026-11-30

## Context

2026-11-30 用 AST 扫了一遍 `src/statools` 的 import 图。kernel 一侧是干净的：19 个
`kernels/*` 文件没有一个 import 工具模块，只有 `kernels.mnn` 与 `kernels.stavag` 用到
`statools.errors`。工具一侧不是：

| 边 | 实际情况 |
| --- | --- |
| `stamo → stamarker._ari` | `_ari` 在 `stax.py` 与 `stamarker.py` 各有一份**逐字相同**的实现，stamo 取的是 stamarker 的那份 |
| `stacame → stagate._cluster / _radius_edges / _resolve_radius` | 前两个只是 `_clustering.cluster`、`_graph.radius_edges` 的别名；第三个是 `_graph.resolve_radius` 的第二份实现 |
| `stalocator → stagate._nn_spacing / _scanpy_hvg` | `_nn_spacing` 同样是别名；`_scanpy_hvg` 在 stagate 内部**无人使用**，只为 stalocator 存在 |
| `stamarker` / `stamo` 各有一份 `_resolve_radius` | 与 `_graph.resolve_radius` 同规则，只有调用的强制转换不同（stamo 的半径是浮点） |

没有检查会发现新增一条这样的边：`test_import_invariant` 问的是「host 能不能脱离 wgpu
import」，`test_dependency_surface` 问的是「第三方库出现在哪一层」，都不问谁能 import 谁。
四条边都工作正常，正因为正常，它们会一直长下去——一个工具的私有函数就成了另一个工具的
发布约束。

## Decision

三层，单向：

```
kernels/*  ──►  statools.errors         （唯一允许的 host 侧 import）
   ▲
   │  工具与 kernels：单向
工具模块   ──►  kernels.*、共享 host 模块（_*、errors、prep）
   │
共享 host 模块 ──► 彼此、errors       （不指向任何工具）
```

具体做法是把事实挪到它该在的层，而不是在工具之间加适配：

1. `ari` 移到 `_clustering`（分区一致度属于聚类模块），`stax` / `stamarker` / `stamo` 都从
   那里取，两份副本删除。
2. `_graph` 增加 `require_radius`：**规则**只有一个（`resolve_radius`：2× 中位间距、截断
   到 [1, 1000]），**策略**（退化时抛 `implausible_radius`）是第二个函数，不是第二份实现。
   `stagate`、`stacame`、`stamarker` 直接用它；`stamo` 只把推导那一支交给它，因为它允许
   浮点半径（教程的 `rad_cutoff=1.3`）；`stalocator` 只用到 `nn_spacing`，不需要半径。
3. `stagate` 不再导出别名：`_cluster`、`_nn_spacing`、`_radius_edges`、`_mclust_labels`、
   `_scanpy_hvg` 删除，调用方改指 `_clustering` / `_graph`／`prep._seurat_v3`。同时把
   stagate 内部名为 `_graph` 的函数改名为 `_radius_graph`——它此前遮蔽了同名模块，任何
   在函数体里写 `_graph.x` 的代码都会拿到函数对象。
4. `tests/quick/test_layering.py` 用 AST 断言方向：工具不互相 import、共享模块不指向工具、
   kernels 只指向 `kernels.*` 与 `errors`、`errors` 是叶子。测试随 `tests.quick` 每一次运行，
   不依赖 GPU，也不需要有人记得。

## Verification

- `python -m tests.quick layering`：5 项通过；`python -m tests.quick` 全量 413/413。
- 变异检查：往 `stamo.py` 加 `from statools.stagate import …`、往 `_graph.py` 加
  `from statools.stagate import …`、往 `kernels/mnn.py` 加 `from statools._graph import …`，
  三条分别让对应测试变红（报出 `文件:行  边`），改回后 5/5 通过。
- 受影响的入口：`check_stagate_api`、`check_stamarker_api`、`check_stax_api` 通过；
  `check_stacame_api`、`check_stalocator_api`、`check_stamo_api` 见当日运行记录。
- 重扫 import 图：host 层只剩「工具 → 共享叶子」与「`__init__` → 全部工具（注册表）」两种边。

## Consequences

- 新增一个跨工具复用的私有函数时，唯一能通过的写法是把它放进共享模块；测试会拦住别名转发。
- `kernels → errors` 是唯一被允许的 host 依赖，写进测试；再要别的，必须改这条测试并说明理由。
- 工具模块之间的耦合曾经靠「记得别这么写」维持，现在靠结构。
