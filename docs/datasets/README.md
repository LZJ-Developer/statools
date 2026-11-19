# viewer-datasets：本机 h5ad 的统一入口

一个目录看全所有**输入数据**（不是跑出来的结果）。找数据先看 `INDEX.md`，那里每行写清
形状、来源和被谁用。教程原文（notebook 与网页版教程）在隔壁 `../method-tutorials/`。

## 在 statools 里怎么用

现在这份数据的消费者是 `statools` 的 L2 驱动，所以判据也放在那边：

| 文件 | 作用 |
| --- | --- |
| `statools/docs/datasets/manifest.json` | 机器可读清单：141 项的路径、字节数、`X` 形状、来源组、被谁用 |
| `statools/tools/data_check.py` | 按清单核对本机数据；退出码 0 全过 / 77 缺失或未验证 / 1 不符 |
| 本目录 `INDEX.md` | 人读的全量索引（附录，不作判据） |

```bash
python tools/data_check.py            # 从 statools 根目录跑
python tools/data_check.py --all
python tools/data_check.py --refresh  # 数据换过之后重读字节数与形状
```

**换机器时注意**：本目录 59 项是指向别处的符号链接，其中 49 项的主副本在数据根之外
（`../dlpfc-bench`、`../06-stamo`、`../07-camus`、`../08-camus-merfish`、`../09-crc-hd`、
`../case-data`、`../tutorial-data`、`../project/stat-benchmark-data`）。只拷
`viewer-datasets` 会得到断链，自查会逐条报 `missing` 并打印链接本来指向哪里。

```
viewer-datasets/
  INDEX.md            每份数据一行：形状、大小、来源、对应的教程/案例
  dlpfc/              DLPFC Visium 12 片，文件名 DLPFC_<切片号>.h5ad
  tutorial/<工具>/    13 个工具教程需要的输入（多为指向别处的符号链接）
  tutorial/seareg/    SEAREG 的 6 个教程输入（计数矩阵 + motif 注释，1.06 GB，上游无别处副本）
  bench/              13 个工具做 diff test / ARI 的公共数据与真值标签
  c2/ … c8/           论文案例数据（原有结构，未动）
  3d/                 S11 与鼠胚 E9.5 的体积数据
  stereo/             鼠胚 E7–9h Stereo-seq
  crc-hd/             结直肠癌 8 µm
  camus/              CAMUS scATAC + 配对 scRNA
  DLPFC_151673/       早期的一次性工作区（含 runs/ 输出），保留原样
```

## 为什么有符号链接

同一份数据被多个项目用。`case-data/`、`dlpfc-bench/`、`06-stamo/data/`、`08-camus-merfish/data/`、
`tutorial-data/` 是各项目自己的目录，**有脚本按原路径读写它们**。所以这里做的是
"一处看全"，不是"全部搬走"：

| 标记 | 含义 |
| --- | --- |
| 普通文件 | 数据就在这里，本目录是它的主副本 |
| `->` 符号链接 | 主副本在别处，链接只是入口；删链接不影响数据 |

新下载的文件（`dlpfc/DLPFC_151507..151510`、`DLPFC_151669..151672`、`tutorial/stascan/*`、
`tutorial/stadiffuser/adata_raw.h5ad`）就是普通文件，主副本在这里。

## 命名与内容约定

- **切片文件**：`DLPFC_<4 位或 6 位切片号>.h5ad`，如 `DLPFC_151673.h5ad`。切片号与
  spatialLIBD / 10x 的一致，不要自造别名。
- **`X` 是原始整数计数**，未归一化、未 log、未选 HVG。归一化与 HVG 是调用方的事
  （见 `docs/preprocessing.md` 与 `docs/l2-tutorials.md`）。
- **`obs` 保留原始列**，至少要能回答"这批 spot 来自哪张切片、有没有层注释"：
  `array_row`/`array_col`（或 `x`/`y`）、`in_tissue`、以及数据集自带的注释列
  （DLPFC 是 `layer_guess`，案例数据是 `annotation` / `Ground Truth`）。
- **`obsm['spatial']` 是物理坐标**，单位与数据集一致（Visium 是像素，Stereo-seq 是 µm）。
- 注释列的**来源**写进 `INDEX.md`，不要只写"自带"——参考标签与分析用的先验要分开。

## 怎么加一份新数据

1. 放进对应分类目录（新类别就新建一个短名目录）；
2. 在 `INDEX.md` 加一行：路径、形状、大小、来源 URL（含 commit/版本）、被谁用；
3. 如果原始下载是压缩包或 TSV，把"原始件"放在 `raw/` 子目录，转换脚本也留在旁边；
4. 跑一次形状自检，与 `INDEX.md` 一致再收工：

   ```bash
   python -c "import h5py,sys; f=h5py.File(sys.argv[1]); X=f['X']; \
   print(X.shape if hasattr(X,'shape') else tuple(X.attrs['shape']))" <file>
   ```

   稠密与稀疏两种存储都要能吃；`X` 缺失（如只有 embedding 的 `3d/mouse_E95_demo.h5ad`）
   就在索引里写明"无 X"，不要当成坏文件。

## 不在这里的东西

- **跑出来的结果**：`runs/`、`work/`、`_tracer/`、各项目下的 `results/`。它们是产物不是数据，
  生命周期跟着项目走。本目录里 `DLPFC_151673/runs/`、`c4/runs/`、`c8/runs/` 属于历史遗留，
  已在 `INDEX.md` 末尾单列。
- **模型权重与 checkpoint**：见各项目自己的目录。
- **非空间组学项目的数据**：`01-pbmc*`（scRNA）、`03-scatac*`、`04-hic`、`05-spatial-proteomics`、
  `09-scenic-action` 的数据留在各自项目里——它们不是空间数据，进这个目录只会稀释"找空间数据"的这条入口。
- **大型参考数据**（如 scRNA 参考）如果只被一个项目用，留在项目里，用符号链接进 `tutorial/`。

## 已知缺口

`INDEX.md` 末尾的"缺"一节记着教程还需要、但本机没有的数据。截至 2026-11-13，
`spatia/docs/l2-tutorials.md` 那 15 行教程的输入都齐了；剩下的只有不在复现顺序里的可选教程数据。
补数据前先在整机搜一遍（包括 `_tracer/*/downloads/` 下的压缩包），不要假设它不存在。
