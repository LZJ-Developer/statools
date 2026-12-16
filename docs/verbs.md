# 用户层：四个动词与 Link

`statools` 的十四条算法既可以按方法名直接调用，也可以从四个生物学动词进入。推荐研究者和
notebook 使用动词：关系由 `st.link` 登记一次，方法只在关系上运行，结果写到可预测的键，记录
写明读了哪条 Link、用了哪些参数以及写了哪些键。

| 动词 | 生物学问题 | 已接入方法 |
| --- | --- | --- |
| `st.link` | 登记对象上的关系 | `spatial`、`species`、`modality`、`slice`、`reference`、`image`、`learned` |
| `st.domain` | 空间域、空间域上的 marker | `stagate`、`stax`、`stamarker`、`seareg` |
| `st.align` | 跨切片、跨物种、多模态对齐与参考映射 | `staligner`、`stacame`、`stamo`、`stalocator`、`stamapper`、`stascan` |
| `st.dynamics` | 动力学、重建、生成与空间基因模式 | `stavelo`、`stage`、`stadiffuser`、`stavag` |

以上是当前路由概览；机器可读的方法列表、Link 类型和参数合同来自 `MethodSpec` 注册表，用
`python -m statools schema domain`（或 `align` / `dynamics` / `link`）查看。

## 基本用法

```python
import statools as st

# adata 是 AnnData 风格对象：有 obs / obsm / layers / X 即可，不要求 import anndata
st.link(adata, radius=150)
st.domain(adata, method="stagate", n_domains=7)
st.domain(adata, method="stax", n_domains=7)
```

`st.link(adata, radius=150)` 默认只在 `adata.uns["statools"]["links"]["spatial"]` 登记描述符，
不计算或保存 CSR：

```python
adata.uns["statools"]["links"]["spatial"]
# {
#   "key": "spatial",
#   "link_type": "spatial",
#   "source": {"ids": array([...]), "frame": "global", "key": "spatial"},
#   "target": {"same": True},
#   "params": {"radius": 150},
#   "producer": "geometry",
# }
```

- 默认坐标源是 `obsm["spatial"]`；用 `spatial_key=` 指定别的键，用 `key_added=` 给 Link
  另起名字。省略 `radius` 时按切片最近邻间距推一个半径，并写入 `params["radius"]`。
- 同一 key 重复登记相同内容会幂等返回；内容不同返回 `link_key_exists`，需换 key。
- 描述符只含 h5ad 可序列化的 dict / numpy 数组 / 标量；保存并重新读取后仍可解析。
- Link 绑定创建时的 `n_obs`、实体 id（来自 `obs_names`）和坐标帧。对对象取子集、换行或
  改变行身份后，旧 Link 在下次解析时返回 `stale_link`，应重新 `st.link` 或换 `links=`。

两个方法共用同一个 Link 时，空间图由同一个共享构造器按相同坐标和参数生成，所以 STAGATE 与
STAX 在同一 Link 上是同一条关系，结果并列保留而不互相覆盖。

## Link 类型

`st.link` 接受七种 `link_type`：

| `link_type` | 参数 | 存储内容 | 当前消费者 |
| --- | --- | --- | --- |
| `spatial` | `radius`、`spatial_key`、`precompute` | 半径描述符；可选 CSR | 半径图方法（STAGATE、STAX、STAMarker、STAligner、STAVELO、STADiffuser 以及 SEAREG 的 radius） |
| `species` | `homolog_map` | 物种 → 基因列字符串数组 | `stacame` 的 `homolog_map` |
| `modality` | `guidance` | 特征引导边列 `source` / `target` / `weights` / `signs` | `stamo` 的 `guidance` |
| `slice` / `reference` / `image` / `learned` | `edges`、可选 `target_ids` / `target_object` | 显式 pairs 或同对象 CSR | 已可登记、校验、随 h5ad 往返，并由 `_links.edges_for` 返回 CSR；目前没有内建方法直接消费这四种 |

### 空间关系预计算

默认 `spatial` Link 不存边，每次方法调用按需建图。要在同一 Link 上跑多个方法并复用一次构图，
显式传 `precompute=True`：

```python
st.link(adata, radius=150, precompute=True)
st.domain(adata, method="stagate", n_domains=7)
st.domain(adata, method="stax", n_domains=7)
```

此时描述符额外保存 `edges`（CSR）和 `source.coords_digest`（坐标内容指纹）。verb 解析到该
Link 后，方法内部经共享 `_links.spatial_graph` 直接由 CSR 还原同一 `(src, dst, degree,
median_degree)`，不再做半径搜索；若坐标被改写，校验返回 `stale_link`，需重新登记 Link。默认
不存的几何 Link 不计算也不检查坐标摘要。

### 特征关系与显式关系

`species` 与 `modality` 是特征级关系，可登记在单个对象上，也可一次登记到
`对象名 -> AnnData-like` 的 mapping 的每个对象（先校验全部对象再统一写入，失败不会写一半）：

```python
st.link({"human": human, "mouse": mouse}, link_type="species",
        homolog_map={"human": genes, "mouse": genes})

st.link({"RNA": rna, "CT": ct}, link_type="modality",
        guidance=[("RNA:0", "CT:0", 2.0, -1), ("RNA:1", "CT:1", 1.0, 1)])
```

- `homolog_map` 的每个值是基因名序列（列表或一维字符串数组），各列长度相等。
- `guidance` 接受 `(source_label, target_label[, weight[, sign]])` 序列，或列字典
  `{"source": ..., "target": ..., "weights": ..., "signs": ...}`。端点必须是特征标签
  （整数位置请直接传给方法，不进入 Link）；权重有限非负，sign 为 `+1`/`-1`。
- 特征级 Link 的 `source`/`target` 标为 `{"entity": "var"}`，不绑定 `obs_names` 或坐标；
  实际基因/特征是否存在仍由方法输入校验。

`slice`、`reference`、`image`、`learned` 存放不可由参数重建的显式边：

```python
st.link(adata, link_type="reference",
        edges=[("spot_0", "spot_5", 0.8), ("spot_1", "spot_5")])
st.link(adata, link_type="slice",
        edges=[("spot_0", "ref_0"), ("spot_1", 3)],
        target_ids=target_names, target_object="reference")
```

- `edges` 接受 `(source, target[, weight])` 序列或列字典 `{"source": ..., "target": ...,
  "weights": ...}`；端点可以用实体标签或行下标。也接受存储格式 `kind="pairs"` 或同对象
  `kind="csr"`。
- 默认是同对象关系（`target={"same": True}`）。传 `target_ids` 时为跨对象关系，必须同时给
  `target_object` 作为目标对象标识；跨对象边使用 pairs，不接受 CSR。
- 这四种 Link 当前只完成登记、校验、h5ad 往返和 `edges_for` 读取；等有内建方法声明消费它们
  时再接入对应 verb 的 `MethodSpec.optional_links` / `link_inputs`。

### 可选的 Link 输入

`stacame` 的 `homolog_map` 与 `stamo` 的 `guidance` 仍可直接作为方法参数传入；若对象上登记了
对应的 `species` / `modality` Link，verb 会解析它并自动填入，显式参数优先于 Link：

```python
for section in (human, mouse):
    st.link(section, radius=8)
st.link({"human": human, "mouse": mouse}, link_type="species",
        homolog_map=homolog)
st.align({"human": human, "mouse": mouse}, method="stacame")  # 不写 homolog_map
```

- `homolog_map` 是 `stacame` 的必需输入：既没显式传、也没有 `species` Link 时返回
  `missing_link`，`fix` 给出传参或 `st.link` 的方法。
- `guidance` 在 `stamo` 里有默认值（按排名配对）：没有 `modality` Link 且没显式传时继续使用
  默认引导图；若对象上存在 `modality` Link 而没传参数，则消费该 Link。
- 显式参数与 Link 同时存在时，显式参数生效，记录的 `resolution` 不包含该 Link。

## Link 解析

verb 不维护全局“当前 Link”，解析只依赖对象的 links 表和本次参数，优先级固定：

1. 显式 `links=`：字符串 key，或 `{link_type: key}` 映射；
2. 与所需 `link_type` 同名的固定默认键（如 `"spatial"`、`"species"`）；
3. 该类型恰有一个兼容 Link；
4. 有多个兼容 Link 而没有默认键时返回 `ambiguous_link`，候选键列在 `message` 里；
5. 没有兼容 Link 时返回 `missing_link`，`fix` 给出 `st.link(...)`，`retry_with` 给出从
   当前数据推导的默认参数（`spatial_key`、`radius` 等）。

解析结果写入记录，而不是写回任何全局状态：

```python
record = adata.uns["statools"]["runs"]["stagate"]
record["resolution"]
# {"spatial": {"source": "default_key", "key": "spatial",
#              "link_type": "spatial", "params": {"radius": 150}}}
```

## 结果命名与重跑

每个方法在 `MethodSpec.result_roles` 中声明结果角色；默认写入 `<role>_<method>`：

```python
adata.obs["domain_stagate"]        # 主结果
adata.obsm["embedding_stagate"]
adata.layers["denoised_stagate"]
adata.uns["summary_stagate"]
```

- `key_added=` 只重命名主角色（角色表中的第一项），其余角色继续使用默认键。显式指定的键
  属于调用者，不会被下一次默认调用清理。
- 同一 `method` 重跑时，本次未写出的默认角色键会被清理（例如条件输出消失后），不会留下
  上次的结果；不同方法使用不同后缀，可以并存。
- verb 不写低层方法的原始键（如 `obs["domain"]`、`obsm["STAGATE"]`）；直接调用低层入口仍然
  写原始键，两者互不影响。
- 每次 verb 调用向 `adata.uns["statools"]["runs"][method]` 写一条记录，含低层记录的
  `inputs` / `outputs` / `params` / `environment` 等字段，以及 `verb`、`method`、
  `resolution`、`output_keys`。`uns["statools"]["links"]` 会被保留。

## 多对象方法

需要多个对象的方法在 verb 里接收一个 `对象名 -> AnnData-like` 的 mapping，返回同一个 mapping：

- `stacame` / `stamo`（`st.align`）：键是物种名或模态名。每个对象各自登记一条空间 Link；
  各对象的半径相同时合成一个标量传给方法，不同时按对象名传字典。特征关系（`homolog_map` /
  `guidance`）可显式传参，也可按上文用 `st.link(mapping, ...)` 登记为 `species` / `modality`
  Link。其他 Link 输入在各对象上不一致会返回 `invalid_parameter`。每个对象分别写回角色结果、
  清理旧键和写记录。
- `stalocator`（`st.align`）：键固定为 `"ref"` 和 `"section"`。它不要求 Link，坐标键由
  `spatial_key=` 参数给出（默认 `"spatial"`）。`mapping` 写到两个对象的 `obsm`，
  `x_map` / `y_map` / `mapped` 只写到 `ref`。

```python
for section in (human, mouse):
    st.link(section, radius=8)
st.link({"human": human, "mouse": mouse}, link_type="species",
        homolog_map=homolog)
st.align({"human": human, "mouse": mouse}, method="stacame")

st.align({"ref": sc_adata, "section": st_adata}, method="stalocator")
```

`stamapper` 的 `reference` 不是 mapping 的成员，而是 method 参数：

```python
st.link(adata, radius=150)
st.align(adata, method="stamapper", reference=scrna,
         batch_size=8192)
```

`staligner` 的 verb 接收单个 AnnData-like（用 `slice_key=` 指明切片列），不是对象 mapping；
直接入口还可以接收带 `x` / `coords` / `slices` 的数组 dict。

## 命令行

`python -m statools run` 同时支持十四条方法入口和四个动词；动词当前只接收单个 AnnData 输入
（mapping 形式留在 Python API）。

```bash
# 直接方法入口
python -m statools run stagate --in slice.npz --out runs/one \
    --params '{"n_epochs": 100}'

# 登记 Link：--params 可放半径、species/modality/explicit 参数
python -m statools run link --in slice.h5ad --out runs/linked \
    --params '{"radius": 150, "precompute": true}'

# 动词：--method 必填；--links 可为 key 字符串或 JSON 映射
python -m statools run domain --in slice.h5ad --out runs/stagate \
    --method stagate --params '{"n_domains": 7}'
python -m statools run align --in mod.h5ad --out runs/stamo \
    --method stamo --links '{"spatial": "spatial"}'
```

- `--method NAME`（`domain` / `align` / `dynamics` 必填）、`--links KEY` 或 JSON
  `{link_type: key}`、`--key-added NAME`、`--params JSON`。
- `link` 动词用 `--link-type`、`--key-added` 和 `--params JSON`；输出仍是 `results.h5ad` 与
  `summary.json`（列出已登记 Link 的 key），不写运行记录清单。
- 方法/verb 失败时把 `ToolError` 以 JSON（`error`、`message`、`fix`、`retry_with`）打印到
  stderr，退出码 1；命令行参数错误退出码 2。
- 动词输出目录同样写 `results.h5ad`、`summary.json`（来自 `summary_<method>`）和
  `run.manifest.json`（来自该方法的运行记录），已有运行目录不会被覆盖。

## 直接入口的边界

十四条方法入口保持不变，仍然支持两种输入：

```python
import statools

statools.stagate(adata)                      # 就地写回 AnnData-like，返回同一对象
statools.stagate({"x": x, "coords": xy})     # dict of arrays，返回 StagateResult
```

直接入口负责底层实现、`WRITES` 原始键和 `Result`；verb 负责 Link 解析、暂存写入、角色命名、
清理和记录。dict of arrays 输入只属于直接入口，verb 收到 dict 返回 `unsupported_input`。

## 常用错误

| code | 含义 | 修复方向 |
| --- | --- | --- |
| `unsupported_input` | verb 收到非 AnnData-like 输入，或给多对象方法传错 mapping | 检查 `data` 的形态和 mapping 键 |
| `unknown_method` | 该 verb 没有注册这个方法 | 按 `fix` 列出的已注册方法 |
| `invalid_parameter` | 未知参数、类型/范围不对、只有 Link 能提供的参数被直接传入，或 Link 端点/表格不合法 | 按 `fix` 修改；空间参数先放到 `st.link(...)` |
| `missing_link` | 没有可解析的 Link，或必需的方法参数缺少对应的特征 Link | 先 `st.link(adata, ...)`、传 `links=` 或直接传该参数 |
| `ambiguous_link` | 多个兼容 Link 且没有默认键 | 用 `links=<key>` 选择一个 |
| `link_key_exists` | 同 key 已登记且内容不同 | 换 `key_added` / key |
| `stale_link` | Link 与当前对象的行数、id、帧、坐标源或预计算坐标摘要不再匹配 | 重建 Link，或传可用的 `links=` |

## 当前范围

- 七种 Link 类型都可在 `st.link` 构造、校验并随 h5ad 往返；`spatial` 被半径图方法消费，
  `species` / `modality` 分别被 `stacame` / `stamo` 作为可选 Link 消费。`slice` / `reference` /
  `image` / `learned` 还没有内建方法消费（可先用 `_links.edges_for` 读取）。
- 空间 Link 默认不存 CSR；`precompute=True` 显式选择存 CSR，只有这种 Link 校验坐标内容摘要。
- 不自动选择方法；`method=` 必须显式给出，以便同一 Link 上比较。
- 包内随附 `py.typed` 标记；类型检查器可读取内联注解，CI 未把 mypy 当作门禁。
- 命令行支持单个对象的四个动词；多对象 mapping 目前通过 Python API 使用。

## 验证

```bash
python -m tests.quick                 # 主机层：注册、解析、暂存、Link/预计算校验、CLI
python -m tests.check_verbs           # GPU：STAGATE + STAX 同 Link、预计算 CSR、h5ad 往返
python -m tests.check_verbs_methods   # GPU：其余单对象方法逐条对拍
python -m tests.check_verbs_multi     # GPU：stacame / stamo / stalocator 多对象与可选 Link
```
