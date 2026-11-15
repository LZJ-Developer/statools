# 六个示例：选题、工具、数据、判据

> 预发布计划文档，中文。对外发布时按 CI 规则补英文权威版与中文镜像。

六个示例对应组里 2022–2025 的十三条线，每个只回答一个问题。示例的可用性
等于端口的可用性——工具移植没做完的，示例不写。

| # | 主题 | 工具 | 上游手册 | 端口状态 |
| --- | --- | --- | --- | --- |
| 1 | 3D 重建 | STAX（主）/ STAGE / STADiffuser | `stax/6_STAX_generate_high_resolution_3D_point_cloud`、`stage/T5_3d_model`、`stadiffuser/T4-3D-slice-modeling` | STAX、STAGE 整步已通；STADiffuser 采样链、去噪器训练步与自编码器（前向、一步训练、`decode`）已通，缺 host 数据管线（`prepare_dataset` / `NeighborLoader`） |
| 2 | 多组学 | STAMO | `stamo/Tutorial1_RNA_H3K27ac` | 整步与宿主侧已通（两模态编码器 + 双 NB 解码器 + 判别器 + 两次 RMSprop；引导图、小批 collate、`Trainer` 与 `fit` 循环，`check_stamo_loop` 对上游自己代码对拍）；缺的是读数据与 HVG 预处理 |
| 3 | 跨物种 | STACAME | `stacame/Tutorial2_Hippocampus_3species`、`Tutorial6_Embryo_threespecies` | 联合 epoch 已通；MNN 构建已通（`check_mnn` 对拍上游 `create_dictionary_mnn`），缺教程数据 |
| 4 | 跨组织 | STAMapper | `stamapper/Tutorial1`–`Tutorial5` | 整步已通（`check_stamapper`）；缺的是 scRNA + ST 的配对输入 |
| 5 | 跨切片 | STAligner | `staligner/Tutorial_DLPFC_12S`、`Tutorial_embryo` | epoch + 三元组已通；MNN 构建已通（`check_mnn`），缺教程数据 |
| 6 | 空间表观遗传 | STAX | `stax/1_STAX_single_slice`、`2_STAX_multi_slice` | 整步已通 |

## 每个示例要回答的问题

1. **3D 重建**——把连续切片复原成一个三维组织，而不是在二维上分域。
   输入：同一样本的连续切片 + 空间坐标。输出：三维坐标上的 latent 与重建表达。
   判据：相邻切片的域在三维上连续（跨切片边界的域一致性高于随机重排）。

2. **多组学**——RNA 与其表观修饰在同一坐标上被联合建模，单一模态做不到。
   输入：同一区域的 RNA 与 H3K27ac 两套矩阵 + 共享坐标。输出：联合 embedding
   与跨模态的配对/对齐。判据：联合 embedding 上两模态的标记在坐标上共定位，
   而单模态 embedding 不共定位。

3. **跨物种**——不同物种的海马/胚胎切片被放进同一个 latent，细胞类型可比。
   输入：多物种切片 + 细胞类型标签。输出：跨物种对齐后的 embedding。
   判据：同类型跨物种的距离小于同物种不同类型（对齐指标）。

4. **跨组织**——注释从 scRNA（组织 A）迁移到空间切片（组织 B）。
   输入：scRNA + 空间切片 + 标签键。输出：空间切片每个 spot 的细胞类型。
   判据：留给验证的标签上的准确率，与上游同参数同种子结果一致。

5. **跨切片**——同一组织跨条件/平台/发育阶段的切片被对齐到同一坐标。
   输入：多切片 AnnData + batch 键。输出：对齐后的 embedding。
   判据：切片间同类型 spot 的混合程度（iLISI/ARI）不低于上游。

6. **空间表观遗传**——表观信号在组织坐标上的分布被稳定推断，而不是只聚类。
   输入：空间 ATAC（或 CUT&Tag）+ RNA 或多蛋白。输出：latent 与重建信号。
   判据：表观域与已知解剖边界一致，且与单独用 RNA 得到的域不同。

## 数据

统一走 `statools.datasets`：

```python
import statools
p = statools.datasets.fetch("stamo_rna_h3k27ac")   # ~/.cache/statools，校验 sha256
ad = statools.stamo(p)
```

- 清单字段：`name / url / sha256 / bytes / citation / license`；与产品侧
  `provenance.json` 里 `dataset_id {sha256, bytes}` 的口径一致。
- 存放：Zenodo DOI（论文可引用）+ GitHub Release 镜像（日常下载）。DOI 需要
  机构/账号权限，未就绪时先用 Release，DOI 在投稿前补。
- 预算（每个示例）：下载 ≤ 200 MB、spots ≤ 20k、5090 上 ≤ 10 分钟。
  参照物：S11 quad4，5,830 spots × 529 genes、1.47 MB、100 epoch。

## 语言

英文为权威版，中文镜像逐篇对照。CI 规则沿用 `spatia/scripts/check-docs.mjs`：
两版必须互链，**标题数、代码块数、表格数**相同，命令/路径/标识符逐字一致
（只翻译散文）。移植为 `tools/check_docs.py` 后在 CI 里跑。

## 完成顺序

端口先行，示例跟随：

1. STAMapper 模型补齐（跨组织）——**端口已通**，缺的是配对输入
2. ~~STAMO 模型移植（多组学）~~ ——已通，含 trainer 循环与引导图
3. ~~STAligner / STACAME 的 MNN 构建（宿主侧 numpy，不进 GPU 端口）~~ ——已通：
   `kernels/mnn.py`，`check_mnn` 用上游自己的 `create_dictionary_mnn` 对拍，
   字典按 key 顺序、anchor 顺序与伙伴列表顺序逐序比较
4. 3D 重建：STAX 三维点云示例（STADiffuser 的训练半边已补上，只剩 host 数据管线）
5. 空间表观遗传：STAX 单切片 ATAC
6. 跨物种：STACAME 三物种

每一项的完成定义见 `acceptance.md`：L0 数值对拍 + L2 教程复现，两者都要。
