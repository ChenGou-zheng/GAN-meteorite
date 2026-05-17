# 陨石图像生成 — StyleGAN2-ADA 训练记录

## 硬件环境

| 组件 | 规格 |
|------|------|
| GPU | NVIDIA A30, 24 GB VRAM, Compute Capability 8.0 |
| RAM | ~1 TB |
| CPU | 多核 (nproc TBD) |
| PyTorch | 2.10.0+cu128 |
| CUDA | 12.8 (Driver 580.95.05) |
| cuDNN | 9.1.0 |
| OS | Linux (Docker 环境) |
| Python | 3.12 |

## 项目结构

```
asst3/
├── meteorite/              # 原始图片 (2682张, 尺寸不一, 393MB)
├── meteorite.zip           # 官方预处理的 512×512 训练集 (2GB)
├── meteorite_256/          # 256×256 训练集 (2682张 PNG, 带white pad)
├── meteorite_512/          # 从 zip 解压的 512×512 PNG (2682张, 439MB)
├── meteorite_centered/     # 居中处理后的图片 (2682张 PNG, 256×256)
├── meteorite_offsets.json  # 陨石偏离中心偏移量记录
├── stylegan2-ada-pytorch/  # StyleGAN2-ADA 官方代码 (含自定义 CUDA 扩展)
├── data/              # 生成图片目录
│   ├── generated_pictures_round0_000403/
│   ├── generated_pictures_round0_000604/
│   ├── generated_pictures_round0_000806/
│   ├── generated_pictures_round0_001008/
│   ├── generated_pictures_round1_000604/
│   ├── generated_pictures_round1_000806/
│   ├── generated_pictures_round1_001008/
│   ├── generated_pictures_round2_000400/
│   └── generated_pictures_round2_000600/
├── evaluation_results/     # FID 评估结果
│   ├── round0_000604/fid_metrics.json
│   └── round1_001008/fid_metrics.json
├── DDPM/                   # 实验课 DDPM 实现 (纯 PyTorch, 对照组)
│   ├── models/
│   │   ├── unet.py         # U-Net 架构 (6 层, Flash Attention)
│   │   ├── ddpm_basic.py   # 简单 MLP 版本 (MNIST)
│   │   └── utils.py        # DDPM Scheduler + set_seed
│   └── diffusion_model.ipynb
├── plan.md                 # 任务指南 (目标: 最小化 FID)
├── train_stylegan2.py      # StyleGAN2-ADA 训练封装脚本
├── run_train.sh            # 训练启动脚本 (setsid 分离)
├── run_train_256.sh        # 256×256 训练启动脚本
├── run_resume_256.sh       # 续训脚本
├── run_generation.py       # 图像生成脚本 (自动选最新 checkpoint)
├── run_generation_offset.py # 图像生成脚本 (支持 offset 后处理)
├── center_meteorite.py     # 陨石居中检测 + offset 记录脚本
├── evaluate_fid.py         # FID 评估脚本
├── inception_v3_google-0cc3c7bd.pth  # FID 使用的 Inception 权重
├── training-runs/          # 训练输出目录
│   ├── 00000-meteorite_256-mirror-stylegan2-gamma10-kimg5000-batch48-ada/
│   └── 00001-meteorite_256-mirror-stylegan2-gamma3-kimg2000-batch48-ada-.../
└── training_output.log     # 训练 stdout 日志
```

## 数据集

| 属性 | meteorite/ | meteorite.zip | meteorite_512/ |
|------|-----------|---------------|----------------|
| 图片数 | 2682 | 2682 | 2682 |
| 大小 | 393 MB | 2.0 GB | 439 MB |
| 分辨率 | 不一致 | 512×512 | 512×512 |
| 格式 | JPEG | zip 内 JPEG | PNG (DEFLATE 压缩) |
| 可直接训练 | ❌ (非正方形) | ✅ | ✅ |
| 数据增强 | — | — | — |
| xflip 后有效图片 | — | 5364 | 5364 |

## 已解决的问题

### 1. CUDA 扩展编译失败 → 已修复

**现象：** `bias_act_plugin` 和 `upfirdn2d_plugin` 编译成功但 `importlib.import_module()` 找不到模块，导致 662,409 条 traceback warning 填满 441MB 日志。

**根因：**
1. `custom_ops.py` 调用 `torch.utils.cpp_extension.load()` 编译 `.so` 后，没有将构建目录加入 `sys.path`，导致后续的 `importlib.import_module()` 失败
2. 编译产物缺少 RPATH，运行时找不到 `libc10.so` 等 torch 动态库

**修复：**

```diff
# custom_ops.py 第 113-116 行 (新增)
+ build_dir = torch.utils.cpp_extension._get_build_directory(module_name, verbose=False)
+ if build_dir not in sys.path:
+     sys.path.insert(0, build_dir)
  module = importlib.import_module(module_name)
```

同时设置环境变量：
```bash
export CUDA_HOME=/usr/local/cuda-12.8
export LD_LIBRARY_PATH=/opt/venv/lib/python3.12/site-packages/torch/lib:$LD_LIBRARY_PATH
```

**验证：**
```
Setting up PyTorch plugin "bias_act_plugin"... Done.
Setting up PyTorch plugin "upfirdn2d_plugin"... Done.
```

### 2. GPU 僵尸进程占用显存 → 已解决

**现象：** 其他训练任务 (PID 166184, `03_ps_gpu_trainer.py`) 结束后 GPU 显存未释放，占用 15-20 GB。

**解决：** 进程退出后 GPU 显存自动释放。通过 `nvidia-smi` 确认 0 MiB 占用。

### 3. Shell timeout 误杀训练进程 → 已解决

**现象：** `nohup ... &` 启动的训练进程在 shell timeout 后被 SIGTERM 杀死。

**解决：** 使用 `setsid` 启动，将训练进程移至独立进程组和会话，完全隔离。

```bash
setsid /root/hw/asst3/run_train.sh > training_output.log 2>&1 &
```

### 4. 图片尺寸不一致无法直接使用目录 → 已解决

**现象：** `meteorite/` 目录原始图片尺寸不统一 (400×300 ~ 3264×2448)，`ImageFolderDataset` 报 `AssertionError: image_shape[1] == image_shape[2]`。

**解决：** 从 `meteorite.zip` 解压出已 resize 的 512×512 图片到 `meteorite_512/`，可直接作为 `ImageFolderDataset` 路径使用。

### 5. `--batch-gpu` 参数不存在 → 已确认

**现象：** `plan.md` 建议使用 `--batch-gpu=8`，但此版本 `train.py` 无此参数。

**结论：** 该版本 `train.py` 仅接受 `--batch`，`batch_gpu` 由 `batch // num_gpus` 自动计算（单 GPU 时相等）。

### 6. PyTorch 2.10 betas 类型检查更严格 → 已绕过

**现象：** `betas=(0, 0.99)` 触发 `ValueError: betas must be either both floats or both Tensors`。

**影响：** 仅影响手动 profiling 脚本。`train.py` 中 betas 从 JSON 解析而来（自动为 float），训练本身不受影响。

## 未解决的瓶颈: 训练速度

### 速度基准测试汇总

| 配置 | sec/tick | sec/kimg | K img/sec | ETA (5000 kimg) |
|------|----------|----------|-----------|------------------|
| batch=4 + zip + ada | 383 | 95.7 | 0.013 | ~133h |
| batch=8 + zip + ada | — | — | — | OOM (僵尸进程) |
| batch=16 + zip + ada + workers=3 | 294 | 73.4 | 0.017 | **~117h** |
| batch=16 + dir + ada + workers=2 | 294 | 73.6 | 0.017 | ~117h |
| batch=16 + dir + noaug + workers=0 | 280 | 69.9 | 0.018 | ~117h |
| batch=16 + dir + preloaded + workers=2 | 294 | 73.4 | 0.017 | ~117h |
| batch=24 + dir + ada | 317 | 79.0 | 0.016 | ~143h (VRAM 紧张) |

### 每 batch 耗时分解

| 阶段 | 耗时 (ms/batch) | 占比 |
|------|-----------------|------|
| GPU 计算 (G+D 正反向 + 正则化) | 2.2 | 0.2% |
| 数据加载 (裸测 877 img/s) | ~18 | 1.5% |
| ADA 增强 | 可忽略 (~5% 整体) | — |
| **Python 训练循环开销** | **~1154** | **98.3%** |

### 排除的疑点

| 怀疑点 | 测试方法 | 结论 |
|--------|----------|------|
| JPEG 解码慢 | 预加载 MemoryCachedDataset | ❌ 无改善 |
| 多进程通信开销 | num_workers=0/2/3 | ❌ 无差异 |
| ADA 增强计算 | --aug=noaug 对比 | ❌ 仅 5% 差异 |
| zip 文件 I/O | 目录 vs zip 对比 | ❌ 无差异 |
| batch 太小 | batch=24 | ❌ 更慢 (VRAM 压力) |
| CUDA 插件问题 | 强制 ref 实现 | 测试未完成 (插件编译已修复) |
| pyspng PNG 解码 | 对比 PIL 速度 | ✅ 2.7ms/img, 已自动使用 |

### 速度结论

训练每 batch 耗时约 1174ms，其中 GPU 实际计算仅 2.2ms (0.2%)。**瓶颈不在 GPU、不在 I/O、不在数据解码，而在 PyTorch 2.10 环境下 StyleGAN2-ADA 训练循环的 Python 层开销**（autograd 图构建、optimizer step、CUDA 同步、G_ema 更新等累积开销）。

### torch.compile 加速尝试 ❌

**尝试 1**: `mode="reduce-overhead"` (CUDA graph) + 编译 `G.mapping`, `G.synthesis`, `D`
- 结果: 大规模 recompilation (`recompile_limit=8` 触发)，无法完成一个 tick
- 原因: 自定义 CUDA 扩展 (`bias_act`/`upfirdn2d`) 不可 trace; `style_mixing` 随机 cutoff + `pl_batch_shrink` 触发 shape 变化 → 重编译

**尝试 2**: `mode="default"` + `fullgraph=False` + `dynamic=True` + `recompile_limit=128`
- 结果: 50+ 次重编译，`RuntimeError: One of the differentiated Tensors does not require grad`
- 原因: `torch.autograd.grad()` (路径长度 + R1 正则化) 创建的二阶图与 compile 不兼容

**尝试 3**: 强制纯 PyTorch ref 路径 (`FORCE_REF=True`) + `mode="default"`
- 编译成功：0 次 recompile，warmup 正常，训练顺利
- **速度: 104-105 sec/kimg** (vs 基线 70 → **慢 50%**)
- 结论: ref 路径 ("slow reference") 每操作比手写 CUDA 核慢 3-5x，compile 图融合无法弥补

### 三次 compile 覆盤

| # | 方案 | 编译 | 速度 vs 基线 | 阻塞点 |
|---|------|------|-------------|--------|
| 1 | CUDA 插件 + reduce-overhead | ❌ | — | `autograd.Function` opaque 边界 |
| 2 | CUDA 插件 + default/dynamic | ❌ | — | `autograd.grad` 二阶梯度 |
| 3 | **FORCE_REF + default** | ✅ | **+50% slower** | ref 路径本身慢 |
| — | **CUDA 插件无 compile** | — | **70 sec/kimg** (基线) | Python 循环开销仍在 |

三次 torch.compile 实验中，唯一成功的一次（FORCE_REF + mode=default）验证了关键假设是错误的：

**核心结论**: StyleGAN2-ADA 的 Python 训练循环开销 (~1172ms/batch) **不在自定义 CUDA 扩展中**。手写 CUDA 核本身就是最优实现, 说明 bias_act.cu / upfirdn2d.cu 本身就是高度优化的实现。剩余的 Python overhead (optimizer step、G_ema 更新、CUDA 同步、autograd 图管理) 是 PyTorch 框架级开销，`torch.compile` 无法消除。

|方案	     |sec/kimg	| 编译状态	|结果|
|---------|----------|----------|------|
|CUDA 插件 (基线)	|                  70.0	|-|	最佳|
|FORCE_REF + compile mode=default|	104.5	|✅ |+50% 更慢|
|FORCE_REF + compile batch=16	|     104.3	|✅	|+49% 更慢|



### TF32 + cudnn.benchmark ✅ (+4.5%)

```python
torch.set_float32_matmul_precision('high')
torch.backends.cudnn.benchmark = True
```

| 配置 | sec/tick | sec/kimg | ETA |
|------|----------|----------|-----|
| 无优化 | 294 | 73.4 | 117h |
| **+ TF32/cudnn** | **280** | **70.0** | **111h** |

### 最终 batch 耗时分布

| 阶段 | 耗时 | 占比 |
|------|------|------|
| GPU 计算 | 2.2ms | 0.2% |
| 数据加载 | ~18ms | 1.5% |
| Python 训练循环 | ~1172ms | 98.3% |

### 原有的加速策略

| 方案 | 原理 | 预估 | 风险 |
|------|------|------|------|
| A: 降分辨率到 256 | 像素数 1/4 | 30-40h | 生成图需 upscale, FID 偏高 |
| B: 减少 kimg 到 1500 | 少训练 70% | ~35h | 可能欠拟合 |
| **C: FFHQ 迁移学习** | `--resume=ffhq512` | **4-10h** | 人脸→陨石域差异, 需验证 |
| D: torch.compile() JIT | 消除 Python overhead | 未知 | 代码兼容风险 |

### 384 分辨率 + 加大批次：以 batch 摊薄 Python 开销

**核心洞察**: 降分辨率不是为了减少 GPU 计算（GPU 仅占 0.3%），而是为了在同样 VRAM 内容纳更大的 batch，摊薄 1172ms/batch 的固定 Python overhead。

**重要约束**: StyleGAN2 的 progressive synthesis 要求分辨率必须是 2 的幂 (4, 8, 16, 32, 64, **128**, **256**, 512, 1024)。384 不是 2 的幂 → 不可用。

#### VRAM 估算与实测

| batch | 预估稳态 | 实测峰值 | 结果 |
|-------|---------|---------|------|
| 48 (noaug) | ~14GB | 20.5GB | ✅ 通过, sec/kimg=**44.4** |
| 48 (Ada aug) | ~15GB | **20.8GB** | ✅ 通过, sec/kimg=**45.5** |
| 56 (noaug) | ~16GB | **23.4GB** | ❌ OOM |
| 64 (noaug) | ~18GB | — | ❌ OOM |
| 80 (noaug) | ~22GB | — | ❌ OOM |

**结论**: 256×256, batch=48 是最优配置。固定开销（模型参数 + 优化器 + 缓冲区）约 5-6GB 不随分辨率缩放，实际 per-image VRAM 降低因子仅 ~0.46x（非理论的 0.25x）。

#### 速度对比

| 配置 | sec/kimg | ETA (5000 kimg) | 加速 |
|------|----------|------------------|------|
| 512, batch=16 | 70.0 | 111h | 基准 |
| **256, batch=48** | **45.5** | **63h** | **43% faster** |

batch=56 结论：通过但变慢。

| batch | sec/kimg | per-batch | VRAM   | ETA |
|-------|----------|-----------|--------|-----|
| 48    | 45.5     | 2.17s     | 20.8GB | 63h |
| 56    | 51.6     | 2.87s     | 23.0GB | 72h |

### 实验步骤

Phase 1: meteorite_256/ 数据集创建 (2682×256×256 PNG)
Phase 2: 批量验证 batch=48, 56, 64 (batch=48 最优, 56 以上 OOM)
Phase 3: 正式训练: batch=48 + kimg=5000 + --aug=ada

## 训练配置 (最终)

```bash
run_train_256.sh:
  --outdir=./training-runs
  --data=./meteorite_256      # 256×256 PNG 目录
  --gpus=1
  --cfg=stylegan2
  --aug=ada
  --mirror=1
  --batch=48                  # 最优 (VRAM 20.1GB 稳态)
  --gamma=10
  --kimg=5000
  --snap=50
  --metrics=none
```

环境变量:
```bash
CUDA_HOME=/usr/local/cuda-12.8
LD_LIBRARY_PATH=/opt/venv/lib/python3.12/site-packages/torch/lib
PYTHONUNBUFFERED=1
```

数据集类: `ImageFolderDataset` (默认)
数据加载: num_workers=3, prefetch_factor=2, pin_memory=True
加速优化: TF32 + cudnn.benchmark (training_loop.py 自动启用)

## 训练伪影 (过训练崩溃)

### 现象

训练运行 39h 到达 kimg=3822 后，生成图像出现严重伪影:

| 阶段 | kimg | 现象 |
|------|------|------|
| 黄金期 | 400-1200 | 边缘清晰，纹理真实 ✅ |
| 退化开始 | 1400+ | 石头边缘模糊 ⚠️ |
| 严重伪影 | 2200+ | 蓝色网格 (bias_act 权重爆炸)、黄色光斑 (高频纹理崩溃) |

Loss 趋势:
```
kimg=0:   G=1.31  D=1.47  p=0.000
kimg=4:   G=8.36  D=0.78  p=0.0035  (ADA 启动)
kimg=8:   G=6.89  D=0.28  p=0.0108  (D 过强)
...
kimg=3822: G=0.93  D=1.62  p=0.000  (D 过拟合，augment 已归零)
```

### 根因分析

**不是模式坍缩 (Mode Collapse)**——否则图像会单调重复而非出现规律性网格/光斑。

实际是 **过训练参数饱和 (Over-training Parameter Saturation)**：

1. **数据集只有 2682 张**，每 epoch 约 5364 张 (含 xflip)
2. 训练 3822 kimg = 712 epochs——同等图片被 D 看过 700 次
3. D 早就记住了所有训练图片 → `augment_p` 降到 0 → ADA 不再有效
4. G 在 D 的 "完美判别" 下梯度爆炸 → `bias_act` 权重溢出 → 蓝色网格
5. 路径长度正则化 (PL) + 风格混合在后期加剧参数振荡

### 修复策略

| 参数 | 原值 | 新值 | 原因 |
|------|------|------|------|
| `--gamma` (R1 reg) | 10 | **3** | 降低正则化强度 → 减少高频伪影 |
| `pl_weight` | 2 | **0.5** | 防路径长度正则化导致参数爆炸 |
| `style_mixing_prob` | 0.9 | **0.2** | 减少风格混合 → 稳定纹理生成 |
| `learning_rate` | 0.002 | **0.0005** | 微调阶段降 LR 防过冲 |
| 起手 checkpoint | — | **kimg=1008** | 从最佳质量点续训 |
| 续训量 | — | **1000 kimg** | 只续 1000kimg，避免再次过训练 |

### 可用 checkpoint

```
network-snapshot-000201.pkl  (201 kimg)
network-snapshot-000403.pkl  (403 kimg)
network-snapshot-000604.pkl  (604 kimg)
network-snapshot-000806.pkl  (806 kimg)
network-snapshot-001008.pkl  (1008 kimg) ← 推荐
network-snapshot-001209.pkl  (1209 kimg) ← 备选
network-snapshot-001411.pkl  (1411 kimg) ⚠️ 开始退化
```

### 续训命令

```bash
# 从 1008 kimg checkpoint 续训, 用抗过拟合参数
setsid python -u stylegan2-ada-pytorch/train.py \
    --outdir=./training-runs \
    --data=./meteorite_256 \
    --gpus=1 --cfg=stylegan2 --aug=ada --mirror=1 \
    --batch=48 --gamma=3 --kimg=2000 --snap=50 \
    --resume=training-runs/00000-*/network-snapshot-001008.pkl \
    --metrics=none \
    > training_output_resume.log 2>&1 &
```

`train.py` 中新增的逻辑:
- 若 `--resume` 生效: `pl_weight` → 0.5, `style_mixing_prob` → 0.2, `lr` → 0.0005

## kimg 与 epoch

- **kimg** = kilo(千) images = 模型见过的图片数量 (以千为单位)
- 1 kimg = 1000 张图片经过判别器
- 5000 kimg = 5,000,000 张图片

| kimg | 对应 epoch (xflip 后 5364 张) |
|------|-------------------------------|
| 1000 | 186 |
| 2000 | 373 |
| 3000 | 559 |
| 5000 | **932** |

StyleGAN2-ADA 推荐: 小数据集 (<5k) 5000-10000 kimg; 迁移学习 500-2000 kimg。

## 图片生成 & FID 评估

### 基本生成

```bash
# 生成 1000 张图片 (自动选择最新 checkpoint)
python run_generation.py

# 评估 FID (默认读 data/meteorite/ 和 generated_pictures/)
python evaluate_fid.py
```

### 指定 checkpoint 生成

```bash
python stylegan2-ada-pytorch/generate.py \
    --network=training-runs/00000-.../network-snapshot-001008.pkl \
    --seeds=0-999 --trunc=0.7 \
    --outdir=./generated_pictures_round0_001008
```

### FID 评估命令

```bash
python evaluate_fid.py \
    --real-dir=./meteorite \
    --generated-dir=./generated_pictures_round0_001008 \
    --output-dir=./evaluation_results/round0_001008
```

### 当前 FID 结果

| Round | kimg | FID | 备注 |
|-------|------|-----|------|
| 00000 | 000604 | 90.82 | 首轮训练，gamma=10，早期(欠训练+开始过拟合) |
| 00001 | 001008 | 73.79 | 从 Round 00000 kimg=1008 接续，gamma=3，防过拟合 |

### 陨石居中技术 (Centering Trick)

真实图片中陨石不在图像正中心（offset 均值 `dx=-4.4±20.1 px, dy=-2.3±20.3 px`），而 StyleGAN 倾向于将物体生成在画面中心。这种位置分布不匹配会抬高 FID。

**解决思路：**
1. 将真实图片的陨石统一居中 → `meteorite_centered/`
2. 记录每张图的偏移量 → `meteorite_offsets.json`
3. 生成图片时可选择施加相同的 offset → 分布对齐

#### Step 1: 居中检测 & 记录 offset

```bash
python center_meteorite.py
# 输入: meteorite/ (2682张原始图片)
# 输出: meteorite_centered/ (2682张居中 256×256 PNG)
# 输出: meteorite_offsets.json (每张图的 dx, dy)
```

**检测算法：**
- 将原图 resize 到 256×256 (保持宽高比, white pad, BICUBIC)
- 转灰度 → Otsu 阈值分割 (陨石=暗前景, 背景=亮)
- 形态学开运算 (disk=3) 去噪 → 取最大连通域
- 计算质心 `(cx, cy)` → offset `dx = cx - 128, dy = cy - 128`
- 记录原始分辨率 `orig_width, orig_height` 到 offsets 文件

#### Step 2: 生成图片 + 可选 offset

```bash
# 无 offset (生成图保持居中)
python run_generation_offset.py \
    --network=training-runs/00001-...-fine/network-snapshot-001008.pkl \
    --outdir=./generated_round1_no_offset --seeds=1000 --trunc=0.7

# 应用 offset (生成图模拟真实图的偏离分布)
python run_generation_offset.py \
    --network=training-runs/00001-...-fine/network-snapshot-001008.pkl \
    --outdir=./generated_round1_with_offset --seeds=1000 --trunc=0.7 \
    --offsets-file=./meteorite_offsets.json \
    --offset-mode=sequential
```

`--offset-mode` 选项:
- `sequential`: 按文件名顺序一一对应施加 offset（推荐，保持一致性）
- `random`: 从 offset 分布中随机采样（测试分布统计特征匹配）

#### Step 3: 对比评估

| 实验 | 真实图片 | 生成图片 | 目的 |
|------|----------|----------|------|
| 基线 | `meteorite/` | 无 offset | 原始 FID |
| 居中 | `meteorite_centered/` | 无 offset | 验证居中对 FID 改善 |
| offset 匹配 | `meteorite/` | 有 offset (sequential) | 原始真实图 + offset 模拟 |
| random offset | `meteorite/` | 有 offset (random) | 仅分布统计匹配 |

```bash
# 居中评估
python evaluate_fid.py \
    --real-dir=./meteorite_centered \
    --generated-dir=./generated_round1_no_offset \
    --output-dir=./evaluation_results/centered

# offset 匹配评估
python evaluate_fid.py \
    --real-dir=./meteorite \
    --generated-dir=./generated_round1_with_offset \
    --output-dir=./evaluation_results/with_offset
```

## 代码修改清单 (Patches)

本项目对 `stylegan2-ada-pytorch/` 官方仓库做了以下修改。如需在其他环境复现，须应用这些 patch。

### 已验证的环境依赖

| 组件 | 版本 | 来源 |
|------|------|------|
| PyTorch | 2.10.0+cu128 | `opt/venv` |
| CUDA | 12.8 | 系统 |
| GPU | NVIDIA A30 (24 GB) | — |
| 额外 Python 包 | `wandb, einops, timm` | `pip install` |

### 对 stylegan2-ada-pytorch 的修改

| 文件 | 改动 | 原因 |
|------|------|------|
| `torch_utils/custom_ops.py:9` | 添加 `import sys` | CUDA 扩展编译后找不到模块路径 |
| `torch_utils/custom_ops.py:113-116` | 在 `importlib.import_module()` 前将 `_get_build_directory()` 插入 `sys.path` | 同上 |
| `training/training_loop.py:14` | 添加 `import wandb` | wandb 日志追踪 |
| `training/training_loop.py:121-123` | 签名新增 `use_ada_aug`, `use_ada_aug_data`, `wandb_run_name` | 参数传递 |
| `training/training_loop.py:150-155` | 训练集加载后 `wandb.init()` | wandb 初始化 |
| `training/training_loop.py:371-376` | 每 tick 后 `wandb.log(...)` | 实时上传 loss/speed/VRAM |
| `training/training_loop.py:456-457` | 训练结束 `wandb.finish()` | 正常关闭 wandb |
| `train.py:102-103` | 新增 `args.use_ada_aug` / `use_ada_aug_data` / `wandb_run_name` | 控制变量传入 training_loop |
| `train.py:323-326` | 续训(`--resume`)时自动：`pl_weight=0.5`, `style_mixing_prob=0.2`, `lr=0.0005` | 防止过训练伪影 |
| `training/dataset.py:236-262` | 新增 `MemoryCachedDataset` 类（未使用的实验代码） | 预加载图片到 RAM (2GB) |

### 新增的独立文件

| 文件 | 功能 |
|------|------|
| `run_train.sh` | 训练启动脚本 (512×512 初始版) |
| `run_train_256.sh` | 256×256 正式训练脚本 (batch=48) |
| `run_resume_256.sh` | 从 checkpoint 续训脚本 |
| `center_meteorite.py` | Otsu 前景检测 + 最大连通域质心 + 仿射平移居中 + offset JSON |
| `run_generation_offset.py` | 包装风格生成 + 可选 offset 后处理 |
| `evaluate_fid.py` | FID 评估 (来自作业框架) |

## DDPM (扩散模型) 方案分析

### 代码来源

`./DDPM/` 目录包含实验课的 DDPM 实现，纯 PyTorch，结构如下：

```
DDPM/
├── diffusion_model.ipynb    # Jupyter notebook (MNIST demo)
└── models/
    ├── ddpm_basic.py         # 简单 MLP 版本 (MNIST 28×28)
    ├── unet.py               # U-Net (6 层, 含 Flash Attention)
    └── utils.py              # DDPM Scheduler, set_seed
```

### U-Net 架构细节

```
输入: [B, 3, H, H]
浅层卷积: Conv(3→64)

下采样路径 (3 层):
  Layer1: ResBlock×2 + Conv(64→128, stride=2)    [B, 64,  H,   H  ]
  Layer2: ResBlock×2 + Attention + Conv(128→256)  [B, 128, H/2, H/2]
  Layer3: ResBlock×2 + Conv(256→512)              [B, 256, H/4, H/4]

上采样路径 (3 层):
  Layer4: ConvTranspose(512→256) + ResBlock×2     [B, 512, H/8, H/8] ← bottleneck
  Layer5: ConvTranspose(256→128) + ResBlock×2      [B, 256, H/4, H/4]
  Layer6: ConvTranspose(128→64) + ResBlock×2       [B, 128, H/2, H/2]

输出: Conv→ReLU→Conv → [B, 3, H, H]
```

参数量约 30-50M，使用 `F.scaled_dot_product_attention` (Flash Attention)。**零自定义 CUDA 扩展**，与 `torch.compile` 完全兼容。

### 依赖

```
torch, einops, timm (ModelEmaV3), numpy, tqdm
```

全部纯 Python，`pip install` 即可。

### 512×512 适配分析

#### 可行性矩阵

| 分辨率 | 最深激活图 | 注意力 token 数 | 内存 (batch=4) | 每步时间 | 收敛时间 | 可行? |
|--------|-----------|----------------|---------------|---------|---------|--------|
| 28×28 (MNIST) | 7×7 | 49 | ~0.5 GB | ~0.05s | ~2h | ✅ |
| 64×64 | 16×16 | 256 | ~2 GB | ~0.1s | ~4h | ✅ |
| 128×128 | 32×32 | 1024 | ~6 GB | ~0.3s | ~12h | ✅ |
| 256×256 | 64×64 | 4096 | ~14 GB | ~0.6s | ~48h | ⚠️ 可行 |
| **512×512** | **128×128** | **16384** | **~22 GB** | **~2s** | **~185h** | ❌ 不现实 |

#### 512×512 不可行的三大原因

**1. 注意力 O(n²) 爆炸**

在 Layer2 (128×128 特征图): 16,384² 个 token 对 × 8 注意力头 = **2.1B 次浮点运算** (每层)。512×512 下的 Flash Attention 理论上可处理，但内存碎片和 batch 限制使训练极不稳定。

**2. DDPM 1000 步扩散 = 训练步数膨胀**

```
每 epoch 训练步数 = (2682 张 / batch=4) × 1000 时间步采样
                 = 670 × 1000 需要? 实际不是这样算的

DDPM 训练: 每步随机采 t~U(0,1000), 损失 = ||ε - ε_θ(x_t, t)||²
→ 不限时间步, 而是步数 = epochs × (2682 / batch)
→ 通常需要 500K-1M total steps

估算: 500K steps × 2s/step = 278h ≈ 12 天
```

**3. 批量太小、梯度噪声大**

batch=4 在 512 分辨率下每步 2s。batch=4 在 24GB 内是极限，梯度估计噪声极大，收敛需要更多步。

### 推荐使用方式：路线对比实验

DDPM 适合在 **128×128** 或 **256×256** 分辨率下作为 **对照组**：

| 用途 | 分辨率 | 步骤 |
|------|--------|------|
| **对照组 A** | 128×128 | 训练 DDPM (~12h) → 采样 → 超分到 512 → 评估 FID |
| **对照组 B** | 256×256 | 训练 DDPM (~48h) → 采样 → 超分到 512 → 评估 FID |
| **主方案** | 512×512 | StyleGAN2-ADA (~111h) → 直接生成 → 评估 FID |

### DDPM 128×128 适配清单

需要修改的文件和具体内容:

| 文件 | 修改 | 说明 |
|------|------|------|
| `unet.py:88` | `input_channels=3, output_channels=3` | RGB 图 |
| `unet.py:88` | `Channels=[32,64,128,256,256,128]` | 减半参数，4x 加速 |
| `unet.py:89` | `Attentions=[False,False,False,False,False,False]` | 关闭注意力 (小图不需要) |
| 新建 `dataset.py` | ImageFolder 加载 128×128 图片 | 类似 StyleGAN2-ADA 的数据加载 |
| 新建 `train.py` | 训练循环 + EMA + 保存 checkpoint | 替代 notebook |
| 新建 `sample.py` | 生成 1000 张图片 | DDIM 采样加速 |

## 待办

- [x] 制作 meteorite_256/ 数据集 (2682×256×256 PNG)
- [x] 批量验证 batch=48→56→64 (48 最优, 56 OOM)
- [x] 训练 Round 00000 (256×256, gamma=10, kimg=3822)
- [x] 训练 Round 00001 (续训, gamma=3, 防过拟合, kimg=1112+)
- [x] FID 评估 (round0_000604: 90.82, round1_001008: 73.79)
- [x] 陨石居中检测 + offset 记录 (center_meteorite.py)
- [x] offset 可选生成脚本 (run_generation_offset.py)
- [ ] 居中 + offset 四组对比 FID 评估
- [ ] DDPM 128×128 对照组训练 (~12h)
- [ ] 制作九宫格可视化
- [ ] 撰写 report.pdf (含方法对比分析)

## 训练方式

重启流程：无额外操作
训练中断后重启不需要特殊处理，因为：

- checkpoint 存在且有价值（如 kimg>500 的 .pkl, 用 --resume=<path>.pkl 续训
- 无 checkpoint 或仅初始快照（当前情况）: 当前 network-snapshot-000000.pkl 是 kimg=0 的初始模型（相当于 torch.randn 权重），续训它等于重来。GPU 已清零，代码已回退最优配置，直接启动即可。

# 确认进程存活
ps aux | grep train.py | grep -v grep | awk '{print $2, $10}'
# 查看最新 tick
tail -1 training-runs/00000-*/stats.jsonl | python3 -c "
import sys,json; d=json.load(sys.stdin)
k=d['Progress/kimg']['mean']; h=d['Timing/total_hours']['mean']
print(f'tick={d[\"Progress/tick\"][\"mean\"]:.0f} kimg={k:.1f} s/k={d[\"Timing/sec_per_kimg\"][\"mean\"]:.0f} ETA={5000/k*h:.0f}h VRAM={d[\"Resources/peak_gpu_mem_gb\"][\"mean\"]:.1f}GB')
"

chmod +x run_train_256.sh
source
setsid ./run_train_256.sh > training_output.log 2>&1 &

已修复。加了 PYTORCH_ALLOC_CONF=expandable_segments:True——之前 23.02GB 中 4.93GB 是碎片浪费（"reserved but unallocated"），这个参数让分配器用弹性段替代固定块，消除碎片。

## 新增脚本

### `center_meteorite.py` — 陨石居中检测与 offset 记录

**依赖**: `numpy`, `Pillow`, `scikit-image`, `scipy`, `tqdm`

**算法流程**:
1. `resize_with_white_padding()` — 将原图 resize 到 256×256（`ImageOps.contain` + BICUBIC + 白色画布），与训练数据预处理一致
2. `find_meteorite_offset()` — 灰度 → Otsu 阈值 → `skimage.morphology.opening(disk=3)` 去噪 → `skimage.measure.label` 连通域 → 最大连通域质心 `(cx, cy)` → `dx=cx-128, dy=cy-128`
3. `shift_image()` — PIL `Image.transform(AFFINE)` 平移图像居中，`fillcolor="white"`
4. 保存居中图到 `meteorite_centered/`，记录 offsets 到 `meteorite_offsets.json`

**offset 统计**:
| 指标 | dx (px) | dy (px) |
|------|---------|---------|
| mean | -4.4 | -2.3 |
| std | 20.1 | 20.3 |
| min | -98.8 | -105.0 |
| max | 90.6 | 110.9 |

### `run_generation_offset.py` — 支持 offset 后处理的生成脚本

**流程**:
1. 调用 `stylegan2-ada-pytorch/generate.py` 生成基础图片
2. 若指定 `--offsets-file`，加载 offset 列表，对每张图执行 PIL `Image.transform(AFFINE)` 施加 (dx, dy) 偏移
3. `--offset-mode=sequential` 按序一一对应；`--offset-mode=random` 随机采样

**与 `run_generation.py` 的区别**: `run_generation.py` 自动选最新 checkpoint 且无 offset；`run_generation_offset.py` 需显式指定 `--network`，支持可选 `--offsets-file`。


## 训练方式

重启流程：无额外操作
训练中断后重启不需要特殊处理，因为：

- checkpoint 存在且有价值（如 kimg>500 的 .pkl, 用 --resume=<path>.pkl 续训
- 无 checkpoint 或仅初始快照（当前情况）: 当前 network-snapshot-000000.pkl 是 kimg=0 的初始模型（相当于 torch.randn 权重），续训它等于重来。GPU 已清零，代码已回退最优配置，直接启动即可。

# 确认进程存活
ps aux | grep train.py | grep -v grep | awk '{print $2, $10}'
# 查看最新 tick
tail -1 training-runs/00000-*/stats.jsonl | python3 -c "
import sys,json; d=json.load(sys.stdin)
k=d['Progress/kimg']['mean']; h=d['Timing/total_hours']['mean']
print(f'tick={d[\"Progress/tick\"][\"mean\"]:.0f} kimg={k:.1f} s/k={d[\"Timing/sec_per_kimg\"][\"mean\"]:.0f} ETA={5000/k*h:.0f}h VRAM={d[\"Resources/peak_gpu_mem_gb\"][\"mean\"]:.1f}GB')
"

chmod +x run_train_256.sh
source
setsid ./run_train_256.sh > training_output.log 2>&1 &

已修复。加了 PYTORCH_ALLOC_CONF=expandable_segments:True——之前 23.02GB 中 4.93GB 是碎片浪费（"reserved but unallocated"），这个参数让分配器用弹性段替代固定块，消除碎片。

---

两个 checkpoint 都已存在，使用 stylegan2-ada-pytorch/generate.py 各生成 1000 张图片（seeds 0-999）：
Round 00000, kimg=000604:
python stylegan2-ada-pytorch/generate.py \
    --network=training-runs/00000-meteorite_256-mirror-stylegan2-gamma10-kimg5000-batch48-ada/network-snapshot-000604.pkl \
    --seeds=0-999 \
    --outdir=./generated_pictures_round0_000604 \
    --trunc=0.7
Round 00001, kimg=001008:
python stylegan2-ada-pytorch/generate.py \
    --network=training-runs/00001-meteorite_256-mirror-stylegan2-gamma3-kimg2000-batch48-ada-resumecustom-fine/network-snapshot-001008.pkl \
    --seeds=0-999 \
    --outdir=./generated_pictures_round1_001008 \
    --trunc=0.7
---
Step 2: 评估 FID
用 evaluate_fid.py 分别对两组生成图片与 meteorite/ 真实图片计算 FID：
# Round 00000-000604
python evaluate_fid.py \
    --real-dir=./meteorite \
    --generated-dir=./generated/generated_pictures_round0_000604 \
    --output-dir=./evaluation_results/round0_000604
# Round 00001-001008
python evaluate_fid.py \
    --real-dir=./meteorite \
    --generated-dir=./generated/generated_pictures_round1_001008 \
    --output-dir=./evaluation_results/round1_001008
---
### 输出
结果会保存在：
- `evaluation_results/round0_000604/fid_metrics.json` — FID 值 + 图片数量
- `evaluation_results/round1_001008/fid_metrics.json` — FID 值 + 图片数量
---
注意事项
- 设备默认 auto（有 GPU 用 GPU，无则用 CPU）；如需指定可加 --device cuda
- --trunc=0.7 是生成质量的常用截断值，可按需调整
- 真实图片目录 meteorite/ 有 2682 张，评估脚本默认全用

512 × 512 分辨率下 batch =16 应该好一点? batch = 8 实在是太慢了.


python stylegan2-ada-pytorch/generate.py \
    --network=training-runs/00002-meteorite_512-mirror-stylegan2-gamma10-kimg1000-batch8-ada/network-snapshot-000600.pkl \
    --seeds=0-999 \
    --outdir=./generated/generated_pictures_round2_000600 \
    --trunc=0.7


python evaluate_fid.py \
    --real-dir=./meteorite \
    --generated-dir=./generated/generated_pictures_round2_000400 \
    --output-dir=./evaluation_results/round2_000400


`img.resize((W,H), Image.LANCZOS)` 是 Pillow 库（PIL）提供的高质量**重采样算法**，直接调用即用，底层原理是**计算目标像素在原图的采样位置，通过 Lanczos 插值核（一种 sinc 函数加窗）加权平均周边像素**，从而获得平滑的缩放结果。


python stylegan2-ada-pytorch/dataset_tool.py \
    --source ./meteorite_centered \
    --dest ./data/meteorite_256 \
    --width 256 \
    --height 256 \
    --max-images 2682

应该控制好底层原理.

---

