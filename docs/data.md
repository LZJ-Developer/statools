# 数据集：L2 复现需要什么，从哪里来

`tools/run_l2_*.py` 与 `tests/check_*.py` 里的 L2 检查要读真实的教程数据。这些文件太大，
不进仓库，也不该写死路径。本页说明它们放在哪、需要哪些、从哪里重新下载。

完整的数据集清单（形状、大小、去重记录、缺口）随仓库放了一份快照：
[`docs/datasets/INDEX.md`](datasets/INDEX.md)。下面是本仓库实际用到的那一部分。

## 数据根怎么找

`tools/_data.py` 按顺序解析，两处都不硬编码：

1. 环境变量 `STATOOLS_DATA`（工作台 checkout 用 `STATOOLS_SPATIA`）；
2. `tools/.data_root` 一行文本，gitignored。

```bash
export STATOOLS_DATA=/path/to/viewer-datasets     # 目录下应有 dlpfc/ tutorial/ c3/ …
python tools/run_l2_stagate.py                    # 缺配置时会直接说缺哪一项
```

## 先跑一次自查，再跑驱动

L2 驱动一次只报一个缺失，拷完 9 GB 想知道"到底少了什么"时太慢。用自查：

```bash
python tools/data_check.py              # 只列问题 + 汇总
python tools/data_check.py --all        # 逐项
python tools/data_check.py --only seareg # 路径子串过滤
python tools/data_check.py --root /mnt/ax   # 检查候选目录，先比再拷
```

清单是 `docs/datasets/manifest.json`（141 项：路径、字节数、`X` 形状、来源、被谁用；
矩阵与真值标签、坐标表都在内，跑出来的结果不在）。更新用
`python tools/data_check.py --refresh`：只重读磁盘上的字节数与形状，不动来源分组。
退出码沿用本仓库的四态：`0` 全部核对通过；`77` 有缺失或形状未能验证（**不是通过**）；
`1` 文件在但大小或形状不对；`2` 清单本身有问题。缺 `h5py` 时降级为只核大小，结果计入 77。

清单里有 59 项是符号链接，其中 49 项的主副本在数据根之外——`../dlpfc-bench`、
`../06-stamo`、`../07-camus`、`../08-camus-merfish`、`../09-crc-hd`、`../case-data`、
`../tutorial-data`、`../project/stat-benchmark-data`。**只拷 `viewer-datasets` 会得到一堆断链**，
自查会把它们报成 `missing` 并打印链接本来的目标，照那个清单补齐。

## 本仓库用到的文件

路径相对于 `STATOOLS_DATA`。`→` 表示该文件在数据集目录里是指向别处的符号链接，
主副本在对应项目目录中。

| 路径 | 用在哪 | 原始来源 |
| --- | --- | --- |
| `dlpfc/DLPFC_151507.h5ad` | stagate T1、STARmap 对照 | HF `han-shu/st_datasets` @ `246a042e`，`DLPFC/DLPFC_151507.h5ad` |
| `dlpfc/DLPFC_151676.h5ad` | stagate / stage / stavelo 的 T1 | 同上，`DLPFC/DLPFC_151676.h5ad` |
| `tutorial/stagate/Data/DLPFC_annotations/151507_truth.txt` | stagate L2 的真值 | 教程 Drive 目录 `10lhz5VY7YfvHrtV40MwaqLmWz56U9eBP` |
| `tutorial/stagate/Data/DLPFC_annotations/151673_truth.txt` | 同上 | 同上 |
| `tutorial/stagate/Data/DLPFC_annotations/151676_truth.txt` | stagate T1 打分（ARI 0.60 的那份真值） | 同上 |
| `tutorial/stagate/Data/STARmap/STARmap_20180505_BY3_1k.h5ad` | stagate T9 | 同上 |
| `tutorial/stadiffuser/adata_raw.h5ad` | stadiffuser T1 | Drive 文件 `1Jal1XfMjiUqiiwWp4zraWHW8txff0eUQ` |
| `tutorial/stamapper/MERFISH_hypothalamic_15.h5ad` | stamapper T1 | Drive 目录 `1xP3Fh94AwKu4OsH3khGq-KEw0VCoiRnL` 里的 `MERFISH_hypothalamic.zip` |
| `tutorial/stavelo/DLPFC_151676_velo_in_tissue.h5ad` | stavelo T1 | → `dlpfc-bench/annotated/` |
| `tutorial/stavag/cscc_P2_rep1.h5ad` | stavag Case I | → `tutorial-data/` |
| `tutorial/stacame/`（目录） | stacame T1/T4 | T1 两份 → `case-data/`；T4 MERFISH 皮层来自 Drive 文件 `1C3Ace2tkCJMX2qOVOPlimKMUJDa1fMMy`（`4_Cortex.zip`） |
| `tutorial/stalocator/`（目录） | stalocator T2 | `MTG_scRNAseq_down_1w.h5ad`、`M1_scRNAseq_down_1w.h5ad` → `tutorial-data/` |
| `tutorial/stamo/`（目录） | stamo T1 | P22 RNA + H3K27ac → `06-stamo/data/`；GTF 来自 GENCODE mouse M25 |
| `tutorial/stascan/`（目录） | stascan demo1 | `AbbyWY/STASCAN` 仓库 `Vignettes/Fawkner-Corbett_Intestinal_Slide6/` 五个文件 |

标 `→` 的条目原始出处见 `docs/datasets/INDEX.md` 第 2 节"教程输入"的对应行；那一节同时记了
哪些是 2026-11 重新下载、哪些是项目历史的副本。

## 下载之后先核形状

不要靠文件大小判断对不对，`.h5ad` 里 `X` 的形状是硬指标：

```bash
python - <<'PY'
import h5py, sys
for path in sys.argv[1:]:
    with h5py.File(path) as f:
        x = f["X"]
        shape = x.shape if hasattr(x, "shape") else tuple(x.attrs["shape"])
        print(f"{path}\t{shape}")
PY
```

对照 `docs/datasets/INDEX.md` 每行给的行 × 列。形状对不上说明拿错了切片或版本。

## 不在这里的东西

运行产物（`runs/`、各项目的 `work/` `results/`）、模型权重、库自带的测试数据都不在数据集
目录里，`docs/datasets/INDEX.md` 末尾"不在此索引的东西"一节写了它们各自属于谁。
