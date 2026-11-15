# ADR 0002: 发布以安装产物为验收对象

Status: proposed
日期：2026-11-16
审计依据：`docs/packaging-best-practices.md` §5

## Context

`dist/` 里的 `statools-0.1.0-py3-none-any.whl` 构建于 2026-11-13，早于公开入口与发布元数据的
后续提交。它是磁盘上唯一的发布候选，但内容已经不可用：

- wheel 只有 15 个 `.py`，当前源码有 28 个；
- METADATA 只有 `Provides-Extra: keras`，当前有六个 extras；
- 缺少 `statools/__main__.py`、`errors.py`、`_schema.py`、`_registry.py`、`prep.py`、
  `stagate.py`、`stacame.py`、`stalocator.py` 与多个 kernel；
- 安装后执行 `python -m statools schema` 报
  `No module named statools.__main__; 'statools' is a package and cannot be directly executed`。

同时，`scripts/ci_local.sh` 只验证 editable checkout：ruff → `tests.quick` → 三个契约检查，
`--full` 再加 `tests.check_all`。它没有构建 wheel/sdist，没有在干净环境安装，也没有在仓库外
执行 `import`、`schema` 或 `doctor`。因此“本地全绿”与“发布的包可用”是两件事。

`docs/packaging-best-practices.md` §5 的要求是：验收安装后的产物，而不是仅验证源码目录；
基础安装、可选能力、科学复现应使用三类独立环境。

## Decision

1. `dist/` 不再作为发布候选。删除，或移到仓库外的归档目录；禁止执行
   `uv publish dist/*`、`python -m twine upload dist/*`。
2. 每个候选版本都从**干净、已提交**的 HEAD 构建到版本专属目录：

   ```bash
   uv build --no-sources --out-dir /tmp/statools-release-<version>
   ```

3. 发布门禁必须依次通过，缺一不可：

   - `uvx twine check /tmp/statools-release-<version>/*`；
   - 在仓库外的干净 venv 安装该 wheel；
   - `import statools` 不加载 `torch` 或 `wgpu`；
   - `python -m statools schema` 退出 0，且列出当前公开工具；
   - `python -m statools doctor` 返回结构化结果；无 GPU 时也必须是有 `fix` 的失败，
     不是 traceback；
   - 用该 sdist 重新构建 wheel，并重复上述 smoke。

4. `scripts/ci_local.sh` 增加 `artifact` 阶段，执行第 3 条的构建、安装与 smoke；
   `--full` 仍负责 L0 对拍。发布只从通过该阶段的产物进行。
5. 版本号已在索引上存在时，先确认是新一轮发布还是误操作；不得用同一版本号覆盖上传。
6. `dist/` 继续被 `.gitignore` 忽略；仓库不保存发布候选，只保存构建配方与验收记录。

## Consequences

- 发布变慢：每次候选都要构建两次（wheel 与 sdist 重建）。
- 构建环境需要 `hatchling`；网络受限时使用已缓存的构建依赖，并在验收记录中写明。
- 旧 `dist/` 的清理是不可逆的；如果仍需保留，移到仓库外而不是留在可被误上传的位置。
- “本地能跑”不再足以支撑发布；必须同时展示仓库外安装结果。

## Verification

```bash
rm -rf /tmp/statools-release-0.1.0 /tmp/statools-wheel-smoke
uv build --no-sources --out-dir /tmp/statools-release-0.1.0
uvx twine check /tmp/statools-release-0.1.0/*

uv venv /tmp/statools-wheel-smoke
uv pip install --python /tmp/statools-wheel-smoke/bin/python \
  /tmp/statools-release-0.1.0/statools-0.1.0-py3-none-any.whl
cd /tmp
/tmp/statools-wheel-smoke/bin/python -m statools schema
/tmp/statools-wheel-smoke/bin/python -c \
  'import statools, sys; print(statools.__version__); assert "torch" not in sys.modules; assert "wgpu" not in sys.modules'
```

失败条件：wheel 少于当前源码模块数、`schema` 非零退出、`import statools` 带入 `wgpu`、
或 sdist 不能重建 wheel。

## Out of scope

- 产物里具体包含哪些文件：见 ADR 0003。
- TestPyPI 演练与正式上传流程：见 ADR 0005。
- 锁文件与维护环境：见 ADR 0006。
