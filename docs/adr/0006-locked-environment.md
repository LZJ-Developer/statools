# ADR 0006: 维护环境用锁文件

Status: proposed
日期：2026-11-16
审计依据：`docs/packaging-best-practices.md` §3

## Context

仓库没有 `uv.lock`。`docs/packaging-best-practices.md:50` 给出的流程是：

```bash
uv lock
uv sync --locked --extra prep --extra cluster
uv run --locked --extra prep --extra cluster python -m tests.quick
```

当前执行 `uv sync --locked` 会直接报
`error: Unable to find lockfile at 'uv.lock', but '--locked' was provided.`。
审计环境里 `uv lock` 可以解析 83 个包（约 3.9 s，覆盖 Python 3.11–3.13 与
`pymclustr`、scanpy 1.11/1.12/1.13、wgpu 0.33.0），说明锁文件是可生产的。

`pyproject.toml` 的依赖范围是给使用者看的；锁文件是给维护者与验收环境用的。两者不应混为
一谈，也不应把 `pip freeze` 复制进运行时依赖。

## Decision

1. 提交**审核后的** `uv.lock`。锁文件记录具体解析版本；`pyproject.toml` 继续保留库对外的
   依赖范围，二者职责分离。
2. 维护者环境统一用：

   ```bash
   uv sync --locked --extra check          # 跑对拍所需
   uv sync --locked --extra prep --extra cluster
   uv run --locked --extra check python -m tests.quick
   ```

   extras 按任务传入，不默认全装；`[check]` 是运行 `tests.check_all` 的最小集合。
3. CI 与本地门禁增加 `uv lock --check`，检测 `pyproject.toml` 与锁文件不一致。
4. 依赖升级走单独提交：`uv lock --upgrade` 后审查 diff，运行 `tests.quick`、契约检查与
   受影响的 L0；不把升级和功能改动混在同一次提交。
5. 锁文件**不进入** wheel 的 `Requires-Dist`，也不作为使用者的约束；它是维护与复现记录。
6. 在 `results/<version>/environment.json` 记录锁文件哈希、Python、OS、GPU、驱动、wgpu
   版本，与 ADR 0005 的验收记录放在一起。
7. 不在 uv 管理的项目环境里长期混用手工 `pip install`。上游 torch 对拍继续使用独立环境，
   不把 torch 引入本项目的锁文件。
8. 维护者基线 Python 用 `.python-version` 固定（建议 3.12，与当前验证环境一致）；
   `requires-python >=3.11` 仍是对使用者的声明。3.11 的安装 smoke 在可用环境中单独跑。

## Consequences

- 每次依赖变更都会产生锁文件 diff；审查成本上升，但环境可复现。
- 网络受限的机器需要预热 uv 缓存；首次 `uv sync --locked` 不能离线完成时应记录在验收
  环境说明中。
- `.python-version` 固定维护者解释器；使用者仍可用 3.11+。
- 锁文件与 `pyproject.toml` 不一致时，`uv lock --check` 会失败；这是有意的门禁。

## Verification

```bash
uv lock --check
uv sync --locked --extra check
uv run --locked --extra check python -m tests.quick
uv pip check
```

失败条件：`uv lock --check` 非零；`uv sync --locked` 报找不到锁文件；`pip check` 报冲突。

## Out of scope

- 上游 torch 与教程数据环境：单独维护，不进入本锁文件。
- 发布产物的构建与安装验收：见 ADR 0002。
