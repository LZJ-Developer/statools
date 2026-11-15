# 宿主预处理层：一份参数表，不是一个框架

> 设计提案（中文）。谈的是这个库自己的公开面：十三个上游实现里"数据侧"的那一类
> ——HVG、空间构图、MNN 锚点。MNN 已单独落地（`kernels/mnn.py` + `tests/check_mnn.py`），
> 本文只处理前两项。**本文不假设任何特定的调用方**：结论只依赖库自身的接口与
> 上游算法的语义，谁来做第一次调用者都一样。

## 结论

**做一个模块、一个函数、一个产物。** `statools.preprocessing.spatial_graph` 把
"坐标 → 边表" 写成**参数化**的一次构建，参数的数量正好等于十三个上游实现彼此不同
的那几个轴；`statools.preprocessing.hvg` / `log_normalize` 是 scanpy 的**唯一调用点**，
不重写算法。缓存放进 AnnData 自己的槽位（`obsp` / `var` / `uns`），与 squidpy 同构，
不另建一层私有缓存。

三条不做：不重实现 scanpy 的 HVG 与 PCA、不建工具配方注册表、不引入自己的
SpatialData 模型。

## 证据：十三个上游实现各自怎么写

按上游代码逐处统计调用点（不含注释）：

| 工具 | 空间构图 | HVG | 归一化 |
| --- | --- | --- | --- |
| stagate | `Cal_Spatial_Net`：Radius（sklearn `radius=`，**无度数上限，距离 `<=`**）或 KNN；自环在 Data 层加（G+I） | 无 | 由调用方 |
| staligner | `Cal_Spatial_Net`：`NearestNeighbors(n_neighbors=max_neigh+1, ball_tree)` 取邻居，Radius 再按 **`Distance < rad_cutoff`** 过滤 → **度数被 max_neigh 截断**；不加自环 | 无 | `log1p` + scale |
| stacame | 同上，且**支持余弦**（对 feature embedding 构图，`algorithm='brute'`）；17 处 HVG 调用集中在 `process.py` | `seurat_v3` | `normalize_total(1e4)` + `log1p` |
| stage | 与 stagate 同一份 `Cal_Spatial_Net` | `seurat_v3` | `normalize_total` + `log1p` |
| stax | 与 stagate 同一份 `process_graph` | `seurat_v3`，带 `n_top_genes` | `normalize_total` + `log1p` |
| stamarker | 与 stagate 同款，**加自环**（零边图也能训） | `seurat_v3` | `normalize_total` + `log1p` |
| stascan | 无空间图（图像网格） | 无 | — |
| stamapper | `NearestNeighbors(n_neighbors=5, ball_tree)` 在 scRNA 坐标上；五关系异构图另建 | `seurat_v3`，可带 `batch_key` | `log1p` |
| stalocator | KNN 分类器定位，不构图 | `seurat_v3`、**按 `highly_variable_rank` 排序取前 N** | `normalize_total(1e4)` + `log1p` |
| stadiffuser | `sc.pp.neighbors`（30） | 无 | — |
| stamo | `sc.pp.neighbors`；邻域另做预计算 | `seurat_v3`（RNA 与 peak 各一次） | `normalize_total(1e4)` + `log1p` |
| stavag | 无（逐轴 LightGBM 提升树） | 无 | — |
| stavelo | 与 stagate 同一份 `Cal_Spatial_Net` | 无 | 上游自算 |

**这张表就是 API 的参数表**，也正是"统一封装"最容易出错的三个地方：

1. **绝对半径 vs 截断半径**。stagate 的 `radius=` 不限制每个点的邻居数；
   staligner / stacame 先取 `max_neigh+1` 个邻居再按距离过滤，**邻居数被封顶**。
   把两者塞进一个 `radius` 参数会让其中一边的图悄悄变掉。
2. **`<` 还是 `<=`**。stagate 用 sklearn 的 `radius_neighbors`（闭区间），
   staligner 用 `Distance < rad_cutoff`（开区间）。差一个边界点，图就会差若干条边。
3. **自环在哪一层**。stagate 在 Data 上 `G+I`；stamarker 建图时加；
   staligner / stacame 明确不加（代码里注释掉了）。端口必须显式参数化，
   不能"默认都加"。

## 三个候选方案

| 方案 | 形态 | 问题 |
| --- | --- | --- |
| A. **参数化自由函数 + AnnData 槽位缓存** | `spatial_graph(coords, ...) -> (src, dst, weight)`；结果写 `obsp`/`uns` | 需要认真设计参数，但无状态、可对拍 |
| B. `Dataset` 对象持有 AnnData 与派生品 | `ds = Prep(adata, ...); ds.graph` | 与本库"吃数组、吐数组"的契约冲突；对象生命周期带来缓存失效问题 |
| C. 声明式管道（阶段 + 配方注册表） | `run(adata, recipe="staligner")` | 注册表 + schema 是本项目明令不做的东西；配方差异被藏进字符串 |

**选 A。** 它把差异留在参数里、把复用留在函数里，且每一项都能用"跑上游自己的构图函数、
比边集"的方式验证——与 `check_mnn.py`、`check_stamo_loop.py` 同一套做法。

## API 草案

```python
# statools/preprocessing/__init__.py   —— 只依赖 numpy（可选 scipy.sparse）
from statools.preprocessing.graph import Graph, spatial_graph, knn_graph
from statools.preprocessing.features import hvg, log_normalize     # 惰性 import scanpy
```

### 构图

```python
def spatial_graph(coords, *,
                  radius=None, k=None, cap=None,       # 规则：半径 / k / 度数上限
                  metric="euclidean",                  # stacame 的余弦
                  inclusive=True,                      # `<` 还是 `<=`
                  self_loops=False,
                  symmetric=True,                      # 上游每个点各自查询 → 双向
                  batch=None,                          # 多切片/多样本，逐批构建后拼接
                  block_size=None) -> Graph: ...
```

- `Graph` 是三元组 `(src, dst, weight, n)`，`src/dst` 为 `uint32`，`weight` 为
  `float32` 或 `None`（二值），**直接可以喂 `kernels`**，不需要再转一次。
- `radius + cap` 的组合即 staligner 的语义（先取 `cap+1` 个邻居，再过滤）；
  `radius` 无 `cap` 即 stagate；`k` 即纯 kNN。三者互斥，构造时校验。
- `batch` 按批构建再偏移，避免跨切片误连——这是多切片算法最容易出错的地方。
- 大坐标（> 10⁵ 点）用 `scipy.spatial.cKDTree`；没有 scipy 时回退到分块 numpy 暴力。

### 特征

```python
def hvg(adata, n_top_genes, *, flavor="seurat_v3", batch_key=None) -> np.ndarray: ...
def log_normalize(adata, target_sum=1e4) -> None: ...
```

这两个是 **scanpy 的唯一调用点**：17 处 `process.py` 的 HVG 与 10 处
`normalize_total+log1p` 收敛到这里。**不重实现**：`seurat_v3` 的核心是对
均值-方差做 loess 拟合（scanpy 内部实现），用 numpy 抄一遍就是"没人验证的第二实现"，
正是本项目一直在避免的东西。

### 缓存：放进 AnnData，不放进模块

```python
# 与 squidpy.gr.spatial_neighbors 的槽位完全一致
adata.obsp["spatial_connectivities"]   # csr，权重
adata.obsp["spatial_distances"]        # csr，距离
adata.uns["spatial"]                   # {"params": {...}, "producer": "statools x.y", "n_edges": N}
```

- 命中条件是 `uns["spatial"]["params"]` 与本次参数**逐项相等**，并且
  `n_obs` 与坐标数组的 `shape`/`dtype` 一致；否则重算并覆盖。
- 为什么不用模块级 `dict` 缓存：ident 作 key 会在 `adata[:, mask].copy()` 后失效，
  内容哈希作 key 又要为 20k×2 的坐标算一次 160 KB 的哈希——不如直接在对象上留痕，
  且调用方/读者能像用 squidpy 一样查看"这个图是怎么来的"。
- 为什么不缓 MNN：它依赖每个 epoch 在变的 embedding，重建是算法的一部分
  （staligner 每 10 个 epoch 重建一次）。

## 为什么不是"SpatialData 适配器"

- 十三个实现的输入都是 AnnData，引 SpatialData 只会多一层转换；
- squidpy 的 `spatial_neighbors` 已经同时接受 `AnnData` 与 `SpatialData`，
  我们只要**对齐它的槽位与参数名**，SpatialData 用户由 squidpy 写进来、由我们读走；
- 真需要多模态图像时，那是 `spatialdata` 包的职责，不是这个层的。

## 每个工具怎么写（五行的配方）

配方**不进注册表**，由调用方在调用点写，参数直接引用上表的结论：

```python
# staligner
g = spatial_graph(coords, radius=rad_cutoff, cap=max_neigh, inclusive=False)
adata.obsp["spatial_connectivities"] = g.csr()

# stagate
g = spatial_graph(coords, radius=rad_cutoff)            # 无 cap，闭区间
g = g.with_self_loops()                                 # Data 层 G+I

# stacame（feature 空间）
g = spatial_graph(emb, radius=r, cap=max_neigh, metric="cosine", inclusive=False)
```

## 验证

每个配方一个 `tests/check_<tool>_graph.py`，判据是**边集完全相等**（组合量，不比浮点）：

1. 同一份坐标，跑上游自己的 `Cal_Spatial_Net`；
2. 跑本库的 `spatial_graph`；
3. 比 `(src, dst)` 多重集与边数，并对 `weight`（距离）逐项比 float32 地板。

三个边界必须各有一例：`cap` 生效时（某点邻居数 > cap）、距离**恰好等于** radius 的点
（`<` 与 `<=` 分岔）、以及多切片 `batch` 下的跨批边为 0。

HVG 的验证不重实现对拍，而是**同参数同输入下比 scanpy 自己的输出**：本库调用它，
所以比的是"我们没有在调用点加法"——一行 `np.array_equal`。真正要守住的是
**调用参数**：`flavor` 与 `n_top_genes` 由调用方传入，不由这层默认。

## 迁移顺序（每步都可独立验收）

1. 把 `src/statools/stagate.py` 里已有的 `_graph` / `_radius_edges` 搬进
   `preprocessing.graph`，现有用到它的检查原样通过——这一步不加新能力，只换位置；
2. 加 `cap` 与 `inclusive`，用 staligner 的 `Cal_Spatial_Net` 对拍（新检查）；
3. 加 `metric="cosine"` 与 `batch`，用 stacame 对拍；
4. `hvg` / `log_normalize` 收敛各工具入口里的重复调用点，每收敛一处删掉一处
   `normalize_total + log1p`，`check_*` 的数字应**逐位不变**。

第 4 步的判据是"数字不变"，这是这个层唯一真正的风险：收敛调用点会顺手改变
参数的默认值。所以每收敛一个工具，先记录收敛前的 ARI / loss，再比。
