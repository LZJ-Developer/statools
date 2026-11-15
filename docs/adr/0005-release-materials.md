# ADR 0005: 发布材料、溯源与演练

Status: proposed
日期：2026-11-16
审计依据：`docs/packaging-best-practices.md` §1、§6、§7

## Context

发布面目前只有代码与 README，缺少让外部读者核对“这是什么、从哪来、验过什么”的材料：

- `pyproject.toml:32-34` 的 Homepage 与 Source 都指向组织首页
  `https://github.com/zhanglabtools`，没有 Issues 与 Documentation。
- README 使用仓库相对链接（`README.md:95`、`:195`、`:221`、`:246`）；在 PyPI 上会解析到
  `pypi.org/project/statools/...` 并 404。`twine check` 不解析链接，因此它的 PASS 不能
  证明 README 可读。
- 仓库没有 `CHANGELOG*`。`README.md:205` 自己把 CHANGELOG 列在“待补齐”。
- `docs/acceptance.md:365` 说每个版本的验收记录写入 `results/`，但该目录不存在；
  `:12` 指向 `docs/tutorials/<tool>.md`，也不存在。L2 只有 STAGATE 有结果记录。
- 上游来源记录在 `spatia` checkout 的 `algorithms/MANIFEST.json`，不在本仓库；本仓库没有
  逐算法的 commit、patch、上游许可与兼容性结论。
- 没有 TestPyPI 演练记录、包名所有权确认或 Trusted Publishing 配置；仓库内没有凭据泄漏。

## Decision

1. **元数据 URL**：`[project.urls]` 至少包含
   `Homepage`、`Source`、`Issues`、`Documentation`、`Changelog`；Source 必须是本仓库，
   不能用组织首页代替。
2. **README 链接**：对外可见的链接改为绝对 URL（或发布后的文档页）。发布前在 TestPyPI
   或本地渲染环境检查一次，不能只依赖 `twine check`。
3. **CHANGELOG**：新增 `CHANGELOG.md`，采用 Keep a Changelog 结构；`0.1.0` 条目写清
   公开入口、引擎范围、已知缺口（L2 未覆盖的工具）。
4. **版本化验收记录**：新增 `results/<version>/`，每次发布至少包含：
   - `quick.txt`、`contracts.txt`、`l0.txt`、`l0t.txt`；
   - `l2-<tool>.txt`，没有跑的工具明确写 `not run`；
   - `environment.json`：Python、OS、GPU、驱动、wgpu、上游 commit、patch 摘要、数据摘要、
     参数与种子；
   - 构建产物的 sha256 与 `uv.lock` 哈希。
5. **来源与许可**：新增 `docs/provenance.md`，一行一个算法，列出上游仓库、commit、patch
   摘要、上游许可证、与本项目 MIT 的兼容结论，并注明对应的发布版本。SEAREG 标为部分覆盖。
6. **L2 文档**：为每个已跑 L2 的工具建立 `docs/tutorials/<tool>.md`（数据、参数、种子、
   指标、设备）；未跑的工具在验收表中写 `not run`，不保留悬空引用。
7. **发布演练**：在 `docs/releases/<version>.md` 记录 TestPyPI 的包名、版本、文件 sha256、
   安装结果与问题；确认包名所有权；优先采用 Trusted Publishing，暂不采用时写明令牌/钥匙串
   策略。正式上传只使用已验收的同一批产物。
8. `scripts/ci_local.sh` 不自动上传；上传是人工步骤，且必须在 ADR 0002 的门禁通过之后。

## Consequences

- 每次发布多出 CHANGELOG、results、provenance、rehearsal 四份记录；这是可审计性的成本。
- 上游 patch 变化时，`docs/provenance.md` 必须同步更新，否则溯源失效。
- README 的绝对链接在仓库迁移或文档重组时需要维护；比相对链接脆弱，但 PyPI 可读。
- TestPyPI 依赖不一定齐全；演练时可能要从正式索引安装依赖，再 `--no-deps` 安装目标包。

## Verification

```bash
grep -n "project.urls" -A8 pyproject.toml
# 期望：Homepage / Source / Issues / Documentation / Changelog 五项齐全

ls results/0.1.0/
# 期望：quick.txt contracts.txt l0.txt l0t.txt environment.json l2-*.txt

grep -n "github.com/zhanglabtools" README.md
# 期望：指向具体仓库，而不是只有组织首页
```

再做一次链接检查：在 TestPyPI 页面或本地 Markdown 渲染中打开 README 的每个链接，
包括 LICENSE、docs/api.md、docs/acceptance.md。

## Out of scope

- 实际上传：本 ADR 只规定演练与记录，不执行发布。
- 科学结果的判定：`results/` 保存证据，不改变 L0/L0t/L2 的判据。
- 产物内容与门禁：见 ADR 0002、0003。
