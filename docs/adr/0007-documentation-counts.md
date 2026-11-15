# ADR 0007: 文档计数只有一个来源

Status: proposed
日期：2026-11-16
审计依据：`docs/packaging-best-practices.md` §1、§7

## Context

同一批数字在不同文档里各说各话，读者无法判断哪一个是当前状态：

| 数字 | 文档中的说法 | 实际（2026-11-16 核对） |
| --- | --- | --- |
| 检查文件 | README 26；`docs/acceptance.md:9` 20；`:182` 21 | `tests/check_*.py` 29 个 |
| L0/诊断 | — | 28 个可运行（`check_all` 不自跑）；减 3 个 `*_api`，共 25 个 |
| unit | `docs/acceptance.md:170` 56 | `tests.quick` 69/69 |
| L0t | 旧 README 13；`docs/acceptance.md:10` 暗示每工具一个 | `tools/torch_diff_*.py` 12 个 |
| 算法数 | README 14；`docs/acceptance.md:5`、`docs/packaging.md:7` 13 | 14 个命名算法，3 个公开入口，其余 11 个 |
| API 契约 | `docs/api.md:51`、`docs/packaging.md:36` 54/79/64 | 54/80/64 |
| `schema --json` | `docs/api.md:10` 说可用 | 实际把 `--json` 当工具名，`KeyError` |
| `tools.run_stagate` | 检查清单说 4 个测试引用 | 实际 6 个（staligner、stamarker、stavelo、stax、stax_steps、scale） |

`docs/packaging.md` 还自相矛盾：`:7` 说两个公开入口，`:32` 又列了三个；`:35` 说
`ci_local.sh` 缺失但脚本已存在；`:47` 写 quick → ruff，实际脚本是 ruff → quick。
`packaging-best-practices.md` 是更新的流程文档，两者并存会让维护者执行错顺序。

## Decision

1. **建立唯一状态页** `docs/status.md`，只放当前计数、生成命令与日期。README、
   `docs/acceptance.md`、`docs/api.md` 需要数字时链接到该页，不再各写一份。
2. 计数定义固定为：
   - `tests/check_*.py`：29 = 1 个 `check_all` 调度器 + 3 个 `*_api` 契约 + 25 个
     L0/诊断检查；
   - `tests.quick`：按运行输出计数；
   - `tools/torch_diff_*.py`：12，STAVAG 走进程内对拍，SEAREG 暂无 torch 差分；
   - 算法：14 条，公开入口 3 个，其余 11 个；
   - API 契约：按实际运行输出计数（当前 54/80/64）。
3. `docs/status.md` 必须包含可复制的命令，例如：

   ```bash
   ls tests/check_*.py | wc -l
   ls tests/check_*_api.py | wc -l
   ls tools/torch_diff_*.py | wc -l
   python -m tests.quick | tail -1
   ```

   每次发布或新增检查后重跑并更新日期。
4. **`schema --json`**：`python -m statools schema` 本身已经输出 JSON，`--json` 是冗余的。
   为兼容已写下的文档，`__main__.main` 接受并忽略 `--json`；在 `docs/api.md` 写清两种形式，
   并把“`schema --json` 当前失败”作为回归测试，避免文档再次漂移。
5. **`docs/packaging.md` 标记为 superseded**：在文件顶部写
   `Status: superseded`，指向 `packaging-best-practices.md` 与 ADR 0002/0005。
   仓库只保留一套发布流程。
6. `tools/run_stagate.graph` 的引用数改为 6。暂不移动夹具：`tools/` 本来就在 checkout 中，
   且 sdist 保留它；如果将来希望测试不依赖 `tools/`，再单独提案。
7. 计数页与工具卡片冲突时，以可复现命令的输出为准；不能以“历史 README”作为证据。

## Consequences

- 新增或删除检查后，需要更新 `docs/status.md` 的日期与数字；这是一次命令运行，不是手工推算。
- 旧文档保留历史内容，但顶部标明 superseded，读者不会误用两套流程。
- 接受 `--json` 是无害的兼容层；不改变默认输出。
- 状态页成为发布记录的入口，与 ADR 0005 的 `results/<version>` 相互引用。

## Verification

```bash
ls tests/check_*.py | wc -l                 # 29
ls tests/check_*_api.py | wc -l             # 3
ls tools/torch_diff_*.py | wc -l            # 12
python -m tests.quick | tail -1             # 69/69
python -m statools schema --json >/dev/null # 退出 0
```

再检查 README、acceptance、api 中出现的每个计数都能在 `docs/status.md` 找到同值，
或直接链接到该页。

## Out of scope

- 验收结果本身：ADR 0005 负责记录，不改变判据。
- 平台与 doctor 字段：ADR 0008。
