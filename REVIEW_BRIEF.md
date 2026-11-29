# Codex 评审单（statools，转公开前）

把这份文件连同仓库一起交给评审者。它写清评审的边界、要看什么、怎么跑、怎么报。

## 你在评审什么

`statools` 把课题组 14 条空间组学算法重写成不依赖 torch/CUDA 的 Python 包：主机侧是 numpy，
计算在 WGSL 里手写（前向、反向、优化器都显式实现，没有 autograd 后备），后端是 wgpu。
仓库已公开（`v0.1.0`，第一轮评审的八条见 issue #1），它的数字会被一篇 Nature Methods 投稿
引用。因此评审要回答三件事：

1. 每个 kernel 的数学与它声称对照的上游实现是否一致；
2. 文档里的每个数字能否追到一条命令或一次运行输出；
3. 仓库作为公开物是否干净（许可、路径、凭据、元数据、链接）。

## 硬约束

- **只读**：不改代码、不提交、不推送、不联网安装。
- 不重写实现；发现缺陷只报，附最小复现思路。
- 不评论代码风格（格式由 `ruff` 管）；只报影响正确性、可复算性或公开性的事。

## 范围：全仓库

按下面的优先级看，不要平均用力。

### P0 正确性：kernel 与上游

`src/statools/kernels/` 是计算层，`src/statools/<tool>.py` 是宿主侧。每条算法都有对应的
float64 参考实现与检查脚本：`tests/check_<tool>.py`（部分在 `tests/quick/` 里）。

要求：
- 对每个 kernel，抽查它的核心公式是否与 `upstream/<tool>/` 中对应文件一致（给出
  `src/...:行` ↔ `upstream/...:行` 的映射）；特别看非平凡的部分：softmax 的行归一化、
  损失的两个归一化分母、梯度里行的缩放顺序、采样/洗牌的顺序。
- 重点复核 2026-11 的两处改动：
  - STAMapper minibatch：`MSK` 行掩码、`sm_lsce` 的两个归一化（行数与类权重和）、
    最优 epoch 保留、早停只在 epoch 500 之后（上游 `train_minibatch`）；
  - SEAREG：`r_dna` 只缩放 peak 半，motif 表梯度不缩放；`kout = k1 + k2`。
- 检查脚本本身能否发现问题：如果 kernel 里把某个梯度算错，对应的 `check_*` 会失败吗？
  找一两个这样的位置，说明它是否真的会报。

### P1 文档数字

`docs/acceptance.md`、`PORTING.md`、`README.md`、模块 docstring 里的每个数：
- 是否带出处（命令、种子、预算、设备）；
- 是否与同文件其他数字矛盾；
- 是否有"已复现"的措辞却没有对应运行。

已知并接受的问题，不要重复报：STAGATE 的两处计时口径不一致；SEAREG 下游分析未移植；
STAMarker 上游仓库缺 LICENSE 文件（组内已确认开源，待上游补齐）。

### P2 公开面

- `upstream/` 里每份第三方代码是否有许可证与版权声明；
- 受跟踪文件里是否有本机绝对路径、凭据、内部仓库名；
- `pyproject.toml` 的元数据（名称、版本、许可、URL、依赖）是否与仓库一致；
- README 的外链在 GitHub 与 PyPI 渲染下是否都能解析。

### P3 API 契约与记录语义

- 从注册表渲染的 skill 页面与函数签名是否同源；
- `statools.run/1` 记录：是否真的没有判决字段；`refused` 与 `failed` 是否分开；
  `unknown`/`not_asked` 是否被误写成通过；确定性字段是否与实际行为一致；
- 卡片是否回答了签名回答不了的问题、是否与 docstring 的 `Not for` 说同一件事
  （`_cards.not_for_of` 从 docstring 读，卡片里没有第二份拷贝）；
- 就地写回是否都走 `_state.publish`：本次不再产出的键是否被删除、同一对象上两个工具的
  记录是否都留在 `uns['statools']['runs']` 里、共享键（`obs['domain']`）是否只覆盖不删。

### P4 可复现

- 干净环境里 `pip install .` 后，`python -m tests.quick` 是否可过（不需要 GPU）；
- GPU 路径：`python -m tests.check_all`（需要 Vulkan/wgpu），以及单个
  `python -m tests.check_stamapper`；
- `bash scripts/ci_local.sh` 覆盖了什么、没覆盖什么。

## 怎么跑

```bash
python -m tests.quick                 # 无 GPU，秒级
python -m tests.check_all             # 全量契约 + kernel 对拍，需要 GPU
python -m tests.check_stamapper       # 单条算法
python -m tests.check_seareg
python -m statools skill --check      # skill 页面与注册表一致
python -m statools schema stagate     # 签名 + 卡片，看清 agent 读到的就是这一份
bash scripts/ci_local.sh
```

冷启动读数（可选，一次真实会话）：

```bash
export STATOOLS_EVENT_LOG=/tmp/ttfsc/session.jsonl
python tools/ttfsc.py --write-task /tmp/ttfsc   # 生成任务描述与导出语句
python tools/ttfsc.py --log /tmp/ttfsc/session.jsonl
```

## 怎么报

按严重度排序，每条一行标题 + 证据：

```text
[P0] <一句话结论>
  where: path/to/file.py:123 (被对照的: upstream/...:45)
  why:   影响什么（论文数字 / 公开合法性 / 运行时错误）
  repro: 复现命令或输入
  fix:   建议方向（不必写实现）
```

最后给一段判决：`可以公开` / `修完这 N 条再公开`，并列出你认为属于"公开阻塞"的条目。
