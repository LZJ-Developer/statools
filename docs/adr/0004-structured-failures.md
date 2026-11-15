# ADR 0004: 可选依赖失败一律结构化

Status: proposed
日期：2026-11-16
审计依据：`docs/packaging-best-practices.md` §2、§5

## Context

`errors.py` 的契约是“每一次失败都是带着稳定 code、fix 与 retry_with 的 ToolError，
traceback 不是工具结果”。当前有四处破口：

1. `kernels/mnn.py:75` 使用 `knn_unavailable`，但该码不在 `errors.CODES`（共 52 个）。
   缺 scikit-learn 时实际抛出的是
   `ValueError: unknown failure code 'knn_unavailable'; add it to CODES`。
2. `stacame` 每次调用都走 `prep.reduce_pca`；`prep.py:163` 是无保护的
   `import scanpy as sc`。干净基础安装调用 `statools.stacame` 会得到裸
   `ModuleNotFoundError`。`pyproject.toml:44` 把 `[prep]` 描述成 `seurat_v3` HVG 的可选能力，
   没有说明 stacame 需要它。
3. `stalocator.py:607-614` 捕获 sklearn 缺失后给出的 fix 是
   `pip install statools[prep] (scikit-learn)`；但 sklearn 在 `pyproject.toml:48` 声明于
   `[knn]`，当前能装上只是因为 scanpy 传递依赖了 sklearn。
4. `kernels/stascan_net.py:121` 直接 `import h5py`。缺 `[keras]` 时抛裸 ImportError；
   虽然当前没有公开工具调用 `keras_conv_weights`，但它仍是包内可调用函数。

这四处的共同问题不是“少装一个包”，而是失败时调用方拿不到可执行的修复动作。

## Decision

1. **规则**：任何可选引擎缺失都抛 `ToolError`，且满足：
   - `code` 已存在于 `errors.CODES`；
   - `fix` 给出精确安装行，例如 `pip install "statools[prep]"`；
   - 只有在改变参数能绕过时才给 `retry_with`，否则留空；
   - 不把 ImportError/ModuleNotFoundError 直接漏给调用方。
2. `knn_unavailable` 加入 `CODES`，并同步 MNN 对应工具的卡片；补一个无 sklearn 的回归测试。
3. `reduce_pca` 的 scanpy 导入包成 `ToolError`。新增 `pca_unavailable` 码（或复用产品卡片中
   已有的同义码），`fix="pip install \"statools[prep]\""`。同步更新 stacame 卡片与 docstring。
4. **stacame 的依赖显式化**：stacame 需要 `[prep]`（scanpy PCA）与 `[knn]`（sklearn MNN）。
   保持在 docstring 的 Use when/前置条件与 `python -m statools schema` 的说明里；不改变
   scanpy 的 arpack 路径，以免破坏与上游的数值对拍。
5. `stalocator._pca` 的 fix 改为 `pip install "statools[knn]"`；不依赖 scanpy 的传递依赖。
6. `keras_conv_weights` 的 h5py 导入包成 `ToolError("missing_vgg16_weights", ...)`，
   `fix="pip install \"statools[keras]\""`；该码已在 `CODES` 中。
7. 测试放在设备无关层：新增 `tests/quick/test_optional_deps.py`，用子进程 + 导入钩子屏蔽
   目标模块，断言 `ToolError.code` 与 `fix`，不要求在开发环境卸载依赖。把模块注册进
   `tests/quick/_runner.py`。

## Consequences

- 基础安装仍然可以 `import statools`，但 stacame/stalocator 的可用性取决于 extras；
  文档和 schema 必须说清楚。
- `CODES` 会增加 `knn_unavailable` 与 `pca_unavailable`；产品侧工具卡片要同步，否则
  “未知码在构造时拒绝”的规则会让新码变成运行期错误。
- 可选依赖测试不再依赖“本机恰好没装”，可以在完整开发环境里稳定运行。
- stacame 的 scanpy 路径保持不变，L2 数值风险最小。

## Verification

```bash
# 基础安装（无 extras）中调用，必须得到 ToolError 而不是 traceback
/tmp/statools-wheel-smoke/bin/python - <<'PY'
from statools import ToolError
from statools.kernels.mnn import kneighbors
try:
    kneighbors([[0.0, 0.0]], [[1.0, 1.0]], k=1)
except ToolError as e:
    assert e.code == "knn_unavailable"
    assert "statools[knn]" in e.fix
    print("ok", e.as_dict())
PY
```

并运行 `python -m tests.quick optional` 检查新增的无依赖测试。

## Out of scope

- GPU 设备缺失、驱动缺失的失败路径：由 ADR 0008 处理。
- 依赖版本兼容性：由 ADR 0006 的锁文件与升级流程处理。
