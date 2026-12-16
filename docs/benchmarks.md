# 算法优化笔记

[14 个方法的决策和进度](adr/0014-algorithm-evolution.md) · [计时、复现和失败记录](../PORTING.md#p0-p1)

## 开源算子与实测选择

2026-12-16。优先复用已有 WGSL 和调度方法。先看数据布局、梯度支持和设备要求，再测整步。跨方法计时及阿姆达估算只维护在[性能对照表](report-2026-12-03.md#五移植前后性能对照)。

| 实现 | 直接可借鉴之处 | 在 statools 中的选择 |
| --- | --- | --- |
| TensorFlow.js WebGPU [小矩阵归约](https://github.com/tensorflow/tfjs/blob/7f5309fef0a47545e34049903dbdae0f97285f7e/tfjs-backend-webgpu/src/matmul_reduce_webgpu.ts)与 [Split-K](https://github.com/tensorflow/tfjs/blob/7f5309fef0a47545e34049903dbdae0f97285f7e/tfjs-backend-webgpu/src/matmul_splitK_webgpu.ts) | 小输出沿内积维并行，分组累加 | STAX、STAVelo 的窄梯度采用 8 行 × 32 路归约，沿行连续加载，组内固定顺序相加。复用本地接口，无新依赖 |
| TensorFlow.js WebGPU [输入梯度](https://github.com/tensorflow/tfjs/blob/7f5309fef0a47545e34049903dbdae0f97285f7e/tfjs-backend-webgpu/src/conv_backprop_mm_webgpu.ts)与[权重梯度](https://github.com/tensorflow/tfjs/blob/7f5309fef0a47545e34049903dbdae0f97285f7e/tfjs-backend-webgpu/src/kernels/Conv2DBackpropFilter.ts) | NHWC 输入梯度映射为矩阵乘法，按形状选工作组和向量化 | STASCAN 已做隐式矩阵乘法。尝试交换加载线程的行与通道映射，保留原有权重梯度分块 |
| [Burn 调优器](https://github.com/tracel-ai/burn/blob/e967b0bb097c920e22d2a2a9f3bcbddff43b655c/crates/burn-cubecl/src/kernel/conv/backward_weight/tune.rs)与 [CubeK 权重梯度](https://github.com/tracel-ai/cubek/blob/0efb609a06eb1928bc171ce1d7708935e5db9077/crates/cubek-convolution/src/kernels/backward_weight/split.rs) | 按设备和形状选算法，隐式展开卷积窗口并拆分归约 | 下一步优先试 STASCAN 逐层选择分块与拆分数。沿用现有着色器，限制临时缓冲区。直接接入需要 Rust 与 CubeCL 运行时 |
| [ONNX Runtime WebGPU](https://github.com/microsoft/onnxruntime/blob/938fb0dc8ba9da5ff52095ce08e5179dbbb394d0/onnxruntime/core/providers/webgpu/nn/conv2d_mm.cc)与 [web-xpu-ops](https://github.com/m96-chan/web-xpu-ops/blob/f65f5212e1c77c9f5bc860ac7e515e5fc2fd39e2/ops/conv/wgsl/conv2d.wgsl) | 前者按布局生成向量化读写，后者提供独立 NCHW 前向 WGSL | 适合作为前向参考。后者需要布局转换，二者所列文件均未提供完整的训练反向 |
| [KataGo WebGPU](https://github.com/saigo-online/katago-webgpu/blob/d5ad1c0423dba989c60a2f06b1848e7eec2b5941/WEBGPU_STATUS.md)与 [ncnn Vulkan](https://github.com/Tencent/ncnn/blob/388f0917d41b934ce084b347cbf273923a570aef/src/layer/vulkan/convolution_vulkan.cpp) | 3×3、步长 1 的 Winograd 路径 | 备选。训练每步更新权重，必须计入权重变换、临时显存、数值误差和反向成本，推理端的权重缓存收益不能照搬 |

### 实验边界

- STADiffuser 的一维卷积权重梯度沿用原四组样本求和及合并顺序，四个线程并行。偏置梯度在至少 256 行时复用 `colsum`。固定 243 个点的首步对比中，316 个梯度张量有 48 个不同，整体相对 L2 误差约 1.01 × 10⁻⁷。原 U-Net、采样器和默认模型均保留。
- STAX 和 STAVelo 仅对 K ≥ 2,048 且输出不超过 16,384 项的指定梯度启用 `tn_grad`。按六步一组、交替顺序、预热两对后再测 16 对，STAX 有 16 对更快，STAVelo 有 10 对更快，后者收益不稳定。STAX 在 151676、seed 0、300 轮的平滑 ARI 从 0.5913 到 0.5931。STAVelo 的 1,000 轮实测拟合余弦仍为 0.660 和 0.942，邻域平滑度由 0.618 变为 0.617。单切片只用于发现退化。
- 共享 `Epoch` 改为[保持原求和顺序的展开内核](../PORTING.md#p0-p1)。试验把 `g_w2`、`g_w3`、`g_a1s`、`g_a1d` 改为并行归约，STAligner 预训练用时下降，但 STAGATE 在 151676、seed 42、1,000 轮的 ARI 从 0.6163 降至 0.5537，恢复原路径后回到 0.6163。后续验证多切片和多个种子。
- STASCAN 在 `_conv2d_dx_block` 两个宽分块中试交换 `ak` 和 `am` 的线程映射。相同输入下 12 层输入梯度字节一致，12 对交替整步计时只有 7 对更快，保留原布局。分析工具现在直接记录并回放 `Device.conv_bwd` 的实际调度，跳过 RGB 输入梯度。

### 复测入口

在仓库根目录使用项目虚拟环境，设置 `PYTHONPATH=src:.`。每个模型单独启动进程。时间戳需要 wgpu-native 支持计算通道内查询，正式计时使用不插桩的基准。

```bash
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for name in stagate stax stacame stascan stage455 staligner staligner_triplet stamarker stamapper stavelo stadiffuser stamo; do
    python -m tools.profile_kernels "$name"
done
for name in stagate staligner staligner_triplet stamarker; do
    python -m tools.profile_kernels "$name" --compare-ordered
done
for seed in 1234 42 7; do
    python tools/run_l2_stavelo.py 1000 1000 --seed="$seed" --checkpoints
done
python -m tools.ablate_stascan --compare-relu
python -m tools.ablate_stascan_bwd
python -m tests.check_dw_gemm
python -m tests.check_stadiffuser
python tools/run_l2_stax.py 151676 300 0
python tools/run_l2_stagate.py 1000
python tools/run_l2_staligner.py 1000 50 500
```
