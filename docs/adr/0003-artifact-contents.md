# ADR 0003: 产物内容与可复现性

Status: proposed
日期：2026-11-16
审计依据：`docs/packaging-best-practices.md` §4

## Context

`pyproject.toml:74-79` 只声明了 wheel 的包目录与一个全局 exclude：

```toml
[tool.hatch.build.targets.wheel]
packages = ["src/statools"]

[tool.hatch.build]
exclude = ["*.png", "dist/", ".venv/"]
```

没有 `[tool.hatch.build.targets.sdist]`。2026-11-16 的干净构建显示，sdist 会把工作区里
所有未被忽略的文件一并收进去，包括：

- `CLAUDE.md`（内部 agent 指令）
- `docs/packaging-best-practices.md`（内部流程文档）
- `src/statools/kernels/seareg.py`、`tests/check_seareg.py`（当时未提交）
- `tools/bpr_bench.py`、`tools/spmm_*.py`（当时未提交）

wheel 也收进了 `src/statools/kernels/seareg.py`，因为 wheel 按包目录整体收集 `.py`。
结果是产物内容无法对应任何一次提交：同一版本号在不同工作区构建会得到不同字节。

`scripts/ci_local.sh` 进入 sdist 后权限从 755 变为 644，文档里的 `./scripts/ci_local.sh`
在解包后不可直接执行。`src/statools/kernels/` 没有 `__init__.py`，目前作为 PEP 420
命名空间包工作正常，暂不构成缺陷。

## Decision

1. **产物只从已提交的工作树构建。** 构建前 `git status --porcelain` 必须为空，或只包含
   发布负责人明确允许的构建产物。产物与 tag/commit 一一对应。
2. **wheel 只包含 `src/statools/**` 的 Python 源码。** 不包含 `tests/`、`tools/`、
   `docs/`、`scripts/`、数据、权重或缓存。shader 继续内嵌在 `.py` 中；将来若拆出
   `.wgsl`，必须显式纳入 wheel 并用 `importlib.resources` 读取。
3. **sdist 使用显式清单**，不再依赖“未被忽略就打包”。建议：

   包含：`pyproject.toml`、`README.md`、`README.zh-CN.md`、`LICENSE`、`CHANGELOG.md`、
   `src/statools/**`、`tests/**`、`tools/**`、`scripts/**`、`docs/acceptance.md`、
   `docs/api.md`、`docs/examples.md`、`docs/preprocessing.md`、`docs/provenance.md`。

   排除：`CLAUDE.md`、`docs/adr/**`、`docs/packaging*.md`、`*.png`、`dist/**`、
   `.venv/**`、缓存目录、`tools/.data_root`、`tools/.spatia_root`。

   ADR 目录随仓库维护，不随源码分发包发布；若要改变，必须在此 ADR 中显式更新。
4. **SEAREG 要么整体提交，要么整体排除。** `kernels/seareg.py`、`tests/check_seareg.py`
   与对应 benchmark 必须在同一次提交中，不能出现“wheel 有内核、sdist 没有测试”或反之。
5. **sdist 必须能自举重建 wheel。** 构建完成后，从 sdist 再构建一次 wheel，并重复 ADR 0002
   的仓库外 smoke。
6. `scripts/ci_local.sh` 保留在 sdist 中，但文档与 CI 统一用 `bash scripts/ci_local.sh`
   调用，不依赖执行位。
7. `kernels/__init__.py` 暂不添加；PEP 420 命名空间包已通过 wheel 安装验证。只有下游工具
   （PyInstaller、某些索引器）要求常规包时再补，并在此记录原因。

## Consequences

- sdist 清单需要维护：新增用户文档、测试夹具或工具脚本时，必须同步第 3 条。
- 未提交文件不再可能悄悄进入产物；但发布前多了一步 `git status` 检查。
- 排除 ADR 与内部流程文档后，sdist 更接近“源码 + 测试 + 工具”，而不是整个工作区。
- 从 sdist 重建 wheel 会暴露缺失文件，代价是每次发布多一次构建。

## Verification

```bash
git status --porcelain            # 必须为空，或只剩允许的构建产物

uv build --no-sources --out-dir /tmp/statools-release-0.1.0
unzip -l /tmp/statools-release-0.1.0/*.whl | grep -E 'tests/|tools/|CLAUDE|docs/'
# 期望：无输出

tar tzf /tmp/statools-release-0.1.0/*.tar.gz | sort > /tmp/statools-sdist.list
grep -E 'CLAUDE|docs/adr|docs/packaging|spmm|seareg' /tmp/statools-sdist.list
# 期望：只出现已提交且被清单允许的 SEAREG 文件

uv build --no-sources --out-dir /tmp/statools-from-sdist \
  /tmp/statools-release-0.1.0/statools-0.1.0.tar.gz
```

失败条件：wheel 含 `tests/`、`tools/`、`docs/` 或 `CLAUDE.md`；sdist 含未提交文件；
sdist 重建 wheel 失败。

## Out of scope

- 发布门禁的执行顺序：见 ADR 0002。
- 发布材料与来源记录：见 ADR 0005。
