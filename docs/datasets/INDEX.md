> **附录，不是判据。** 本文件是 `viewer-datasets/INDEX.md` 在 2026-11-19 的逐字副本，
> 供没有数据集 checkout 的人离线查阅"有哪些数据、从哪来"。
> **判据是 `docs/datasets/manifest.json` + `python tools/data_check.py`**：它们按磁盘实况
> 记录路径、字节数与 `X` 形状，能回答"这台机器上到底齐不齐"。两者不一致时以自查结果为准，
> 数据集有增删时以 checkout 里的 `viewer-datasets/INDEX.md` 为准，并把本副本同步过来。

# 数据索引

本机所有**输入数据**一行一份。找数据先在这里定位，再去对应目录取。

三列约定：

- **来源**：唯一标识（URL + commit / GEO 号 / 论文附件），不写"网上下载"。项目内既有副本写它的原路径。
- **标记**：`文件` = 主副本在本目录；`→ 路径` = 符号链接，主副本在别处。
- **注释列**：`obs` 里能当参考标签的列名。参考标签与分析用的先验必须分开。

形状自检（对任何一份都能跑）：

```bash
python -c "import h5py,sys; f=h5py.File(sys.argv[1]); X=f['X']; print(X.shape if hasattr(X,'shape') else tuple(X.attrs['shape']))" <file>
```

## 1. DLPFC Visium，12 片

`dlpfc/`。这是所有 DLPFC 教程的公共底料，也是 stax 的 12 片输入（合计 47681 spots）。
`X` 是原始整数计数（float32 存的稀疏 CSR），`obsm['spatial']` 是像素坐标。

| 文件 | 形状 | 大小 | 标记 | 注释列 |
| --- | --: | --: | --- | --- |
| `DLPFC_151507.h5ad` | 4226 × 33538 | 103.6 MB | 文件 | `cluster`（Layer_1–6/WM/nan） |
| `DLPFC_151508.h5ad` | 4384 × 33538 | 97.8 MB | 文件 | 同上 |
| `DLPFC_151509.h5ad` | 4789 × 33538 | 111.0 MB | 文件 | 同上 |
| `DLPFC_151510.h5ad` | 4634 × 33538 | 106.7 MB | 文件 | 同上 |
| `DLPFC_151669.h5ad` | 3661 × 33538 | 108.6 MB | 文件 | 同上 |
| `DLPFC_151670.h5ad` | 3498 × 33538 | 102.8 MB | 文件 | 同上 |
| `DLPFC_151671.h5ad` | 4110 × 33538 | 117.0 MB | 文件 | 同上 |
| `DLPFC_151672.h5ad` | 4015 × 33538 | 112.4 MB | 文件 | 同上 |
| `DLPFC_151673.h5ad` | 3639 × 33538 | 120.1 MB | → `dlpfc-bench/raw/` | 同上（28 个 nan） |
| `DLPFC_151674.h5ad` | 3673 × 33538 | 135.2 MB | → `dlpfc-bench/raw/` | 同上 |
| `DLPFC_151675.h5ad` | 3592 × 33538 | 107.8 MB | → `dlpfc-bench/raw/` | 同上 |
| `DLPFC_151676.h5ad` | 3460 × 33538 | 109.5 MB | → `dlpfc-bench/raw/` | 同上 |

**来源**：<https://huggingface.co/datasets/han-shu/st_datasets> @ `246a042e3f456480b204dc48d4b3262bb4a7d14c`，
路径 `DLPFC/DLPFC_<切片号>.h5ad`。151673–151676 是 2026-10 从同一来源下载的既有副本，未重复下载
（两份字节数一致，见"去重记录"）。

**12 片的层注释真值**单独一份：`tutorial/stagate/Data/DLPFC_annotations/1515xx_truth.txt`，
两列（barcode → `Layer_1`…`Layer_6`/`WM`），与上面 12 个 h5ad 的细胞名对得上，做 ARI 用它，
不要再用 `obs['cluster']` 反推。

同一片另有注释版，留给 stagate / stamarker 直接用：
`DLPFC_151673/h5ad/DLPFC_151673_annotated.h5ad`，3639 × 33538，31.0 MB，→ `dlpfc-bench/annotated/`，
`obs` 带 `layer_guess`（字符串层名，不需要再从 `cluster` 的 categorical 里解）。

**注意**：`obs['cluster']` 就是空间层注释，不是聚类结果；做 ARI 时用它的字符串类别，
而不是 `X`。12 片里只有 151673–151676 属同一批次相邻切片，其余 8 片的切片号表明它们来自别的供体/批次——
跨片比较前先核对 `uns['spatial']` 与层标签分布。

## 2. 教程输入（L2 复现用）

`tutorial/<工具>/`。任务与判据见 `spatia/docs/l2-tutorials.md`；这里只记"文件在哪、够不够"。

| 工具 · 教程 | 本地文件 | 形状 | 标记 | 状态 |
| --- | --- | --: | --- | --- |
| stagate · T1 DLPFC | `stagate/DLPFC_151676.h5ad` | 3460 × 33538 | → `dlpfc/` | 够；3000 HVG 本地算 |
| stagate · AT1 四片 | `staligner/four_slices.h5ad` | 14364 × 33538 | → `c3/h5ad/` | 够 |
| staligner · T1 四片 | `staligner/four_slices.h5ad` | 14364 × 33538 | → `c3/h5ad/` | 够；1125 HVG 本地算 |
| staligner · T2 12 片 | `dlpfc/DLPFC_*.h5ad` ×12 | 47681 × 33538 | 混合 | 够；800 HVG 本地算 |
| stax · 单切片 | `stax/DLPFC_*.h5ad` ×12 | 逐片 | → `dlpfc/` | 够 |
| stacame · T1 DLPFC | `stacame/human_151673_modified.h5ad` | 3611 × 18002 | → `case-data/` | 够（`Ground Truth` / `annotation`） |
| stacame · T1 DLPFC | `stacame/macaque_T127_DLPFC.h5ad` | 18375 × 15096 | → `case-data/` | 够（`annotation` / `region_name`） |
| stacame · T4 MERFISH 皮层 | `stacame/Mouse/MERFISH_Fang2022Conservation_mouse1_modified.h5ad` | 3354 × 234 | 文件 | 够（`cluster_L1`…） |
| stacame · T4 MERFISH 皮层 | `stacame/Human/MERFISH_Fang2022Conservation_human1_modified.h5ad` | 986 × 3907 | 文件 | 够；两片合计 **4340** spots |
| stamarker · 151507 | `stamarker/DLPFC_151507.h5ad` | 4226 × 33538 | → `dlpfc/` | 够 |
| stamapper · T1 MERFISH | `stamapper/MERFISH_hypothalamic_15.h5ad` | 18586 × 161 | 文件 | 够（`celltype`）；`c4/h5ad/merfish.h5ad` 是同一批的**第 8 张**（31340×160），别混用 |
| stamapper · T1 sc 参考 | `stamapper/hypothalamic_sc.h5ad` | 30370 × 20320 | → `08-camus-merfish/data/` | 够（`celltype`） |
| stascan · demo1 肠道 | `stascan/A6.jpg` + `tissue_positions_list.csv` + `*_prelabelling.txt` | 346 spots | 文件 | 够；与 `c5/h5ad/vignette_fawkner.h5ad` 同一切片 |
| stage · T1 恢复 | `stage/DLPFC_151676.h5ad` | 3460 × 33538 | → `dlpfc/` | 够 |
| stalocator · T2 MTG→DLPFC | `stalocator/MTG_scRNAseq_down_1w.h5ad` + `DLPFC_151673.h5ad` | 10000 × 36601 / 3639 × 33538 | → `tutorial-data/`、→ `dlpfc/` | 够 |
| stalocator · T2 M1 参考 | `stalocator/M1_scRNAseq_down_1w.h5ad` | 10000 × 50281 | → `tutorial-data/` | 够 |
| stadiffuser · T1 单切片 | `stadiffuser/adata_raw.h5ad` | 3431 × 3000 | 文件 | 够（已含 3000 HVG：`ground_truth` + 掩膜列） |
| stamo · T1 RNA+H3K27ac | `stamo/P22_H3K27ac_RNA.h5ad` + `stamo/P22_H3K27ac_cuttag.h5ad` | 9370 × 23415 / 9370 × 125158 | → `06-stamo/data/` | 够 |
| stamo · T1 基因坐标 | `stamo/gencode.vM25.chr_patch_hapl_scaff.annotation.gtf.gz` | 28.9 MB | 文件 | 够 |
| stavag · Case I cSCC | `stavag/cscc_P2_rep1.h5ad` | 666 × 17138 | → `tutorial-data/` | 够 |
| stagate · T5 3D | `stagate/Data/3D Hippo/`（表达 + ICP 对齐坐标） | 10909 spots | 文件 | 够 |
| stagate · T6 去噪 | `stagate/Data/DLPFC_annotations/151676_truth.txt` + 上面的 151676 | 3639 spots | 文件 | 够；10x 原始 h5 不在包里，用现有 h5ad（基因集一致） |
| stagate · T9 STARmap | `stagate/Data/STARmap/STARmap_20180505_BY3_1k.h5ad` | 1207 × 1020 | 文件 | 够（`label` 可直接算 ARI） |
| stagate · T3 / T4 / T7 / T8 | 同目录只有 `used_barcodes.txt`；**矩阵其实就在本仓**：`staligner/cross_platform/{Slide-seqV2,Stereo-seq}_MoB.h5ad` 的行与两份清单**逐一相同**（20,139 / 19,109），`obsm['spatial']` 就是教程的坐标 | — | 文件 | **不必去 SCP815**：T4 用 `rad_cutoff=50` 在端口里建图得 144,318 条边 / 7.5524 邻居每格，与教程印刷的完全相同；T3 得 228,300 对 228,288（+12，0.005%，见 `l2-tutorials.md` 的尺寸说明：h5ad 坐标只保留 0.1 精度，离截断 0.01 以内的对有 258 个） |
| staligner · 跨平台 | `staligner/cross_platform/{Slide-seqV2,Stereo-seq}_MoB.h5ad` | 20139 × 21220 / 19109 × 27106 | 文件 | 齐了（2026-11-14 重试下载成功，2.07 GB；`obsm['spatial']` 有，`obs` 本身是空的） |
| stacame · T2/T3 海马 | `stacame/hippocampus/2_Hippocampus.zip` | 386 MB 压缩，**解压 2.43 GB**（17 个文件：人/猕猴/狨猴/鼠） | 文件 | 够；先不展开 |
| stax · 1single | `stax/Data/1single/DLPFC/` ×11 | 4226 × 33538 等 | 文件 | 11/12（151676 限流）；`obs` 带 `Region`、`domain`、`cell_type` |
| staligner · 3D alignment | `staligner/3d/SlideSeq_7pucks_raw_h5ad.zip` | 98 MB 压缩，**解压 12.8 GB**（7 个 Slide-seq puck） | 文件 | 够；先不展开，跑 T3D 时再 `unzip` |
| stavelo · T1 151676 | `stavelo/DLPFC_151676_velo_in_tissue.h5ad` | 3455 × 70116 | → `dlpfc-bench/annotated/` | 够（含剪接层） |
| stavelo · T4 鼠胚 E9.5 | `stavelo/mouse_E95_stereoseq.h5ad` | 6063 × 23881 | → `case-data/stavelo-src/` | 够（`annotation`） |
| seareg · T1 鼠胚 E13（ATAC–RNA） | `seareg/ME13_joint_2187/counts.h5ad` + `motifs.h5` | 2187 × 25475 / 25422 × 848 | 文件 | 够 |
| seareg · T2 鼠胚 E13（ATAC） | `seareg/ME13_ATAC_2275/counts.h5ad` + `motifs.h5` | 2275 × 31285 / 31284 × 852 | 文件 | 够 |
| seareg · T3 鼠脑 P22（ATAC–RNA） | `seareg/P22_ATAC/counts.h5ad` + `motifs.h5` | 9215 × 110596 / 110386 × 852 | 文件 | 够 |
| seareg · T4 鼠脑 P22（H3K27ac） | `seareg/P22_H3K27ac/counts.h5ad` + `motifs.h5` | 9370 × 87043 / 84998 × 854 | 文件 | 够；与 `stamo/P22_H3K27ac_cuttag.h5ad` 同一实验、峰值轴不同 |
| seareg · T5 人扁桃体（ATAC） | `seareg/Tonsil/counts.h5ad` + `motifs.h5` | 2488 × 25362 / 25186 × 849 | 文件 | 够 |
| seareg · T6 鼠脑发育四片 | `seareg/Embryo_multislice/counts.h5ad` + `annotations.tsv` | 7118 × 120380 | 文件 | 够；无 motifs；参考标签 7,037/7,118，**不参与训练** |

**来源**：

- STADiffuser：教程代码内的下载地址
  <https://drive.google.com/uc?export=download&id=1Jal1XfMjiUqiiwWp4zraWHW8txff0eUQ>，文件名 `adata_raw.h5ad`。
- STAMapper：教程用的 Drive 目录 <https://drive.google.com/drive/folders/1xP3Fh94AwKu4OsH3khGq-KEw0VCoiRnL>
  里的 `MERFISH_hypothalamic.zip`（`spatial/MERFISH_hypothalamic_15.h5ad`）。同一个 zip 早先已完整下载在
  `_tracer/camus-merfish/downloads/`，这次是从它解出来的，没有重下 420 MB。
- STACAME T4：教程代码里的 Drive 文件 `4_Cortex.zip`
  （<https://drive.google.com/uc?id=1C3Ace2tkCJMX2qOVOPlimKMUJDa1fMMy>），解出 `Human/` `Mouse/` 两个 h5ad
  与同目录的 `*_region_list.csv`、`Mouse_Human.tsv`。
- STAMO GTF：GENCODE mouse release M25，
  <https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_mouse/release_M25/gencode.vM25.chr_patch_hapl_scaff.annotation.gtf.gz>。
- 2026-11-13 第二批（stagate / staligner / stax 的新模态）：stagate 的
  <https://drive.google.com/drive/folders/10lhz5VY7YfvHrtV40MwaqLmWz56U9eBP>（3D 海马、12 片真值、STARmap、
  Slide-seq/Stereo-seq 的 spot 清单）；staligner 的
  <https://drive.google.com/drive/folders/1Omte1adVFzyRDw7VloOAQYwtv_NjdWcG>（跨平台）；stax 的
  <https://drive.google.com/drive/folders/18tcl-PRdK9j-W59GUPdsKgy_04IJvz05>（全套）。
  Drive 对这些大文件限流，没下完的用 `_tools/fetch_tutorial_data.sh <项>` 重试。
- STASCAN：<https://raw.githubusercontent.com/AbbyWY/STASCAN/master/Vignettes/Fawkner-Corbett_Intestinal_Slide6/>（`A6.jpg`、
  `Simulated_A7.jpg`、`tissue_positions_list.csv`、`Simulated_tissue_positions_list.csv`、`Seurat_prelabelling.txt`、
  `Cell2location_prelabelling.txt`）。
- SEAREG 的六个输入：上游仓库自带，不在别处。
  <https://github.com/xmyjy/SEAREG.git> @ `ebb3a68`（1.0.0，2026-10-29 首发；此前引用的
  `zhanglabtools/SEAREG` 私有镜像已删除），`data/<dataset>/counts.h5ad.gz(.partNNN)` 与
  `motifs.h5.gz`；2026-11-16 按当时的 `data/manifest.json` 逐文件核对，2026-12-02 再按 1.0.0 的
  manifest 复核 11 个文件的字节数与 SHA-256，两次全对。展开脚本不在本目录，记录在
  `tutorial/seareg/README.md`。
- 其余为各项目历史上已下载的副本，原始出处见对应项目 README / `spatia/docs/l2-tutorials.md` 的教程链接。

## 3. 论文案例数据（`c2`–`c8`）

| 文件 | 形状 | 大小 | 标记 | 用它回答什么 |
| --- | --: | --: | --- | --- |
| `c2/h5ad/DLPFC_151674_annotated.h5ad` | 3673 × 33538 | 135.2 MB | 文件 | 单切片注释；`layer_guess` |
| `c3/h5ad/four_slices.h5ad` | 14364 × 33538 | 254.0 MB | 文件 | 四片对齐；`slice`、`z`、`layer_guess` |
| `c4/h5ad/merfish.h5ad` | 31340 × 160 | 26.2 MB | 文件 | MERFISH 细胞级映射；`Animal_ID` |
| `c5/h5ad/vignette_fawkner.h5ad` | 346 × 1 | 0.1 MB | 文件 | STASCAN 输入；只有位置，无表达 |
| `c6/h5ad/P22_H3K27ac_RNA.h5ad` | 9370 × 23415 | 36.2 MB | → `06-stamo/data/` | RNA+ATAC 配对 |
| `c7/h5ad/human_151673_modified.h5ad` | 3611 × 18002 | 118.3 MB | → `case-data/stacame/` | 人-猕猴标签转移；`Ground Truth` |
| `c8/h5ad/adata_us_bin50_anno.h5ad` | 6063 × 23881 | 53.7 MB | 文件 | 鼠胚切片对齐；`annotation` |
| `c8/stavelo_inputs/T4_E10.5_aligned_to_PC.h5ad` | 8773 × 23502 | 136.3 MB | 文件 | 对齐目标参考（E10.5） |

## 4. 基准真值（`bench/`）

13 个工具做 diff test 与 ARI 用的公共数据，主副本在 `stat-benchmark-data/raw/Data/`。

| 文件 | 形状 | 大小 | 说明 |
| --- | --: | --: | --- |
| `dlpfc/dlpfc_reference.h5ad` | 35212 × 30062 | 510.3 MB | sc 参考，`celltype` |
| `dlpfc/dlpfc.h5ad` | 3611 × 33538 | 120.0 MB | 带 `domain`（3611 spots，与 STACAME Human 同片） |
| `dlpfc/dlpfc_slice_1..3.h5ad` | 3635/3566/3431 × 33538 | 134.7/107.7/109.3 MB | `layer` |
| `mouse_brain/mouse_brain.h5ad` | 31982 × 1122 | 146.5 MB | `celltype`、`cell_label` |
| `mouse_brain/mouse_brain_slice_2.h5ad` | 82083 × 1122 | 375.9 MB | 同上 |
| `breast_cancer/breast_cancer.h5ad` | 160286 × 306 | 297.1 MB | `celltype` |
| `breast_cancer/breast_cancer_reference.h5ad` | 26031 × 307 | 11.3 MB | sc 参考 |
| `*_no_celltype.h5ad`（3 份） | 同上 | 同上 | 去掉标签的版本，做无监督对照 |
| `ground_truth/*.csv`（4 份） | — | 0.1–4.3 MB | `dlpfc_layer`、`mouse_brain_celltype`、`mouse_brain_slice_2_celltype`、`breast_cancer_celltype` |

`no_celltype` 与带标签的版本**成对使用**：参考标签来自 `ground_truth/`，不能从 `no_celltype` 反推。

## 5. 其他

| 目录 | 文件 | 形状 | 大小 | 说明 |
| --- | --- | --: | --: | --- |
| `3d/` | `S11_cellbin_demo.h5ad` | 25208 × 1000 | 5.1 MB | 果蝇 S11 体积数据（1000 基因子集）；`slice_ids`、`anno_tissue` |
| | `S11_live_demo.h5ad` | 25208 × 1000 | 5.1 MB | 同上，取数路径不同 |
| | `mouse_E95_demo.h5ad` | 仅 embedding，**无 `X`** | 15.6 MB | 3D viewer 演示：只有 `obsm['spatial']` 与 `mapped_celltype` |
| `stereo/` | `E7-9h_cellbin_tdr_v2.h5ad` | 25921 × 8136 | 513.3 MB | 鼠胚 E7–9h Stereo-seq；`anno_tissue`、`actual_stage` |
| `crc-hd/` | `P1_CRC_8um.h5ad` | 507684 × 18085 | 414.2 MB | 结直肠癌 8 µm；`celltype`、`region` |
| | `P1/P2/P5_CRC_8um_labels.h5ad` | 507684/545913/541968 × 1 | 22–24 MB | 同片的标签表 |
| | `P1_synth.h5ad` | 507684 × 300 | 54.0 MB | 合成表达，`cohort` |
| `camus/` | `atac_peaks.h5ad` | 4816 × 108377 | 80.0 MB | CAMUS scATAC，peaks 矩阵 |
| | `atac_gene_activity.h5ad` | 4816 × 60606 | 88.4 MB | 由 peaks 汇总的基因活性 |
| | `rna_reference.h5ad` | 4815 × 29095 | 23.4 MB | 配对 scRNA；`cell_type` |

## 缺

`spatia/docs/l2-tutorials.md` 里那 15 行教程的输入**都齐了**（2026-11-13 补齐）。原先列的三个缺口
（stamapper 的 `MERFISH_hypothalamic_15.h5ad`、stacame T4 的 MERFISH 皮层、stamo 的 GTF）都已落地；
`c4/h5ad/merfish.h5ad` 是同一批 MERFISH 的第 8 张，不是替代品。

第二批（三维 / 跨平台 / 多片）只差下面这些：

| 缺 | 原因 | 怎么补 |
| --- | --- | --- |
| ~~staligner `Stereo-seq_MoB.h5ad`~~ | **已下（2026-11-14 夜）**：`--folder` 重试成功，两份都在 `staligner/cross_platform/`；同批的 Slide-seqV2 与盘上那份 sha256 相同，没有重复占用 | — |
| ~~stagate T3/T7/T8 的表达矩阵~~ | **不是缺口**：同一个 Olfactory bulb puck 的 h5ad 就在 `staligner/cross_platform/`，行与 `used_barcodes.txt` 逐一相同。T9 另有自己的数据，也已跑出结果 | T4 的图与教程逐条相同、T3 差 12/228,288 条，见上表 |
| staligner embryo 四个时期 | 只给 MOSTA 门户（`db.cngb.org/stomics/mosta`），没有直链 | 门户里选样本导出 |

可选、暂不在复现顺序里的：stagate T2/T4、stacame T2/T5–T10、stavelo T2/T3/T5、stavag Case II–V。
要跑再取。

**STAX 只下了 `1single/DLPFC` 的 11 片**（303 MB）。其余 34 个文件（2Multi、3Cohort、4Completion、
5Co_embedding、63D、MERFISH 等，合计约 1.6 GB）**按需再下**，不在默认重试列表里：

```bash
bash _tools/fetch_tutorial_data.sh stax_all
```

## 去重记录

- `c6/h5ad/P22_H3K27ac_RNA.h5ad`、`c7/h5ad/human_151673_modified.h5ad` 原为独立副本，2026-11-13 改为
  指向 `06-stamo/data/`、`case-data/stacame/` 的符号链接。改前比对 nnz / 元素和 / dtype 完全一致；
  两份旧副本仍留在 `/tmp`（重启即失，未再需要即可不管）。省下约 290 MB。
- `dlpfc/DLPFC_151673..151676.h5ad` 与 `dlpfc-bench/raw/` 下的同名字节数一致，未再下载一份，只做链接。
- `08-camus-merfish/data/merfish.h5ad` 与 `_tracer/camus-merfish/input-check/MERFISH_hypothalamic_8.h5ad`
  是同一份 43 MB 文件的两个副本；`_tracer/` 属求解器工作区，未动。

## 不在此索引的东西

- **运行产物**：`runs/`、各项目 `work/` `results/`、`_tracer/`、`run-archive/`、`bench/runs_*`。
  它们随项目走，不进本目录（`DLPFC_151673/runs/`、`c4/runs/`、`c5/runs/`、`c8/runs/` 是历史遗留，保留原样）。
- **模型权重**：STASCAN 的 VGG16 checkpoint、STAGATE 的 pyG 权重等，见各项目目录。
- **库自带的测试数据**：`scanpy/datasets/10x_pbmc68k_reduced.h5ad` 等，属于依赖包，不归档。
