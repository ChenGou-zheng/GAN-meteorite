# Meteorite StyleGAN FID Optimization — Experiment Journal

## Gamma (R1 Regularization) Theory

### StyleGAN2 Heuristic Formula

```
γ = 0.0002 × (resolution²) / batch_size
```

### Theoretical γ Values by Resolution

| Resolution | Batch=64 (paper256) | Batch=32 | Batch=16 (auto, 1 GPU) |
|-----------|---------------------|----------|------------------------|
| 128×128   | 0.052               | 0.102    | 0.205                  |
| 256×256   | 0.205               | 0.410    | 0.819                  |
| 512×512   | 0.819               | 1.638    | 3.277                  |
| 1024×1024 | 3.277               | 6.554    | 13.107                 |

### Why the Heuristic is Only a Guideline

With only 2682 images (vs FFHQ's 70k), higher γ acts as strong regularization to prevent discriminator memorization. γ scales with O(res²), and small datasets need stronger regularization.

---

## Baseline Training (γ=10, kimg=1500, original run 00001)

| kimg | trunc 0.3 | trunc 0.5 | trunc 0.7 |
|------|-----------|-----------|-----------|
| 201 | 399.4 | 368.3 | 347.5 |
| 403 | 325.7 | 283.2 | 254.1 |
| 604 | 235.4 | 193.8 | 169.2 |
| 806 | 216.0 | 157.1 | 119.7 |
| 1008 | 228.2 | 193.9 | 172.1 |
| 1209 | 144.5 | 104.4 | **79.49** |
| 1411 | 162.1 | 112.3 | 84.0 |

FID peaks at 1209 kimg then overfits.

---

## Fine-Tuning: Gamma Staircase × Batch Size

### A1–A2 (batch=48, from snapshot-806, γ=5→3→3 staircase)

| Experiment | Path | Best FID (trunc=0.7) |
|------------|------|---------------------|
| A1 (γ=5, 300k from 806) | 806→1108 kimg | 77.64 @ +300k |
| A2 (γ=3, 300k from best A1) | 1108→1408+300 kimg | **70.18** @ +300k |

### B1–B2 (batch=64, from snapshot-806, γ=5→3 staircase)

| Experiment | Path | Best FID (trunc=0.7) |
|------------|------|---------------------|
| B1 (γ=5, 300k from 806) | 806→+201 kimg | 79.36 |
| B2 (γ=3, 300k from best B1) | +201→+300 kimg | 75.49 @ +300k |

**Conclusion**: batch=48 > batch=64 at every stage. A2 (batch=48, γ=3) is the best baseline.

---

## A2 Extension: batch=32 vs 48

| Branch | Batch | γ | kimg | Best FID (trunc=0.7) |
|--------|-------|---|------|---------------------|
| A2_ext_48 | 48 | 3 | +300 from A2_300 | 68.61 @ +300k |
| A2_ext_32 | 32 | 3 | +300 from A2_300 | 66.27 @ +300k |

**Conclusion**: batch=32 > batch=48.

---

## A2_ext_32 Deep Extension (γ=3, batch=32, 2000k from 640)

Results at trunc=0.7:

| +kimg | FID | 
|-------|-----|
| +80 | 61.22 |
| +160 | 58.77 |
| +240 | 59.18 |
| +320 | 58.67 |
| +400 | 57.81 |
| +480 | 57.08 |
| +560 | 57.32 |
| +640 | 56.99 |
| +720 | 55.60 |
| +800 | 55.59 |
| +880 | 57.35 |
| +960 | 55.84 |
| +1040 | 56.33 |
| +1120 | 55.88 |
| +1200 | 57.27 |
| +1280 | 57.23 |
| +1360 | 54.92 |
| +1440 | **53.17** |
| +1520 | 54.77 |
| +1600 | 55.09 |
| +1680 | 54.52 |
| +1760 | 53.92 |
| +1840 | 53.29 |
| +1920 | 53.22 |
| +2000 | 54.24 |

Best: **+1440 kimg, FID=53.17**

---

## Gamma=1 Fine-Tuning (from +1440 of γ=3, batch=32)

| +kimg | FID (trunc=0.7) |
|-------|-----------------|
| +80 | 54.41 |
| +160 | 53.38 |
| +240 | 53.37 |
| +320 | 53.57 |
| +400 | 53.40 |
| +480 | 53.35 |
| +560 | 52.89 |
| +640 | 55.00 |
| +720 | 52.36 |
| +800 | 53.79 |
| +880 | 51.95 |
| +960 | 52.23 |
| +1040 | 51.87 |
| +1120 | 52.92 |
| +1200 | 51.80 |
| +1280 | 52.01 |
| +1360 | **51.48** |
| +1440 | 52.75 |
| +1500 | 52.80 |

Best: **+1360 kimg, FID=51.48**

---

## Gamma=2 Fine-Tuning (from 640 checkpoint, 550k, batch=32 vs 64)

Results at trunc=0.9:

| +kimg | batch=32 | batch=64 |
|-------|----------|----------|
| +80 | 54.51 | 58.03 |
| +160 | 54.22 | 53.81 |
| +240 | 54.75 | 54.48 |
| +320 | 51.43 | 53.48 |
| +400 | **50.61** | 53.82 |
| +480 | 53.35 | 53.39 |
| +550 | 50.73 | 51.89 |

Best: **batch=32, +400k, FID=50.61** (vs batch=64 best 51.89)

Full truncation sweep on best (+400k, batch=32):

| trunc | FID |
|-------|-----|
| 0.5 | 79.54 |
| 0.6 | 65.67 |
| 0.7 | 56.58 |
| 0.8 | 51.39 |
| 0.9 | **50.61** |
| 0.95 | 51.61 |
| 1.0 | 53.48 |

---

## Truncation Optimization (γ=1, +1360k)

Full truncation sweep on best γ=1 checkpoint:

| trunc | FID (centered) |
|-------|----------------|
| 0.5 | 74.82 |
| 0.6 | 59.98 |
| 0.7 | 51.48 |
| 0.8 | 46.40 |
| **0.9** | **45.74** |
| 1.0 | 47.73 |

---

## Offset Mechanism

Randomly apply centering bbox offsets (dx, dy) to generated images to match raw meteorite spatial distribution. Offsets sampled from `meteorite_offsets.json` (~2682 entries, std≈20px).

| Method | FID |
|--------|-----|
| γ=1, +1360k, trunc=0.9 (centered) | 45.74 |
| + random offset | 44.59 |
| + sequential offset | 44.60 |

---

## Snapshot Averaging (1280 + 1360 + 1440) + Offset

Averaged G_ema weights from 3 γ=1 checkpoints with truncation sweep and offset:

| trunc | FID (with offset) |
|-------|-------------------|
| 0.8 | 44.93 |
| 0.85 | 44.30 |
| **0.9** | **44.04** |
| 0.95 | 44.67 |
| 1.0 | 45.49 |

---

## Final Best Configuration

**FID = 44.04** (trunc=0.9, with sequential offset, snapshot averaged)

| Component | Setting |
|-----------|---------|
| Checkpoint | Snapshot avg (γ=1, +1280, +1360, +1440) |
| Resolution | 256×256 |
| Batch | 32 |
| Gamma | 1 (fine-tuned from γ=3) |
| Truncation ψ | 0.9 |
| Offset | Sequential from `meteorite_offsets.json` |

---

## Task 2: FID Stability (1k subset vs full meteorite, same distribution)

| seed | FID |
|------|-----|
| 42 | 12.05 |
| 123 | 12.02 |
| 999 | 12.01 |

Mean=12.03, Std=0.02 (very stable).

---

## Task 3: Centering + Crop Impact (vs raw meteorite)

| Label | FID (mean of 3 seeds) | Interpretation |
|-------|----------------------|----------------|
| baseline (same distribution) | 12.03 | Ideal lower bound |
| centered only | 17.71 | Centering adds ~5.7 FID |
| size_1024 | 17.58 | Centering + 1024 resize |
| size_512 | 17.60 | Centering + 512 resize |
| size_256 | 19.08 | Centering + 256 resize (+1.4 vs centered) |
| size_128 | 70.06 | Massive info loss |
| 1-process-1024 (1024→256) | 18.99 | Multi-step vs direct: no difference |
| 1-process-512 (512→256) | 19.02 | Same |
| 2-process-1024 (1024→512→256) | 18.93 | Same |

**Key findings**: Centering is the dominant FID source (~5.7). Lanczos resize at ≥256 adds negligible loss. Multi-step vs single-step downscale makes no difference.

---

## Files Modified/Created

| File | Action | Purpose |
|------|--------|---------|
| `resize.py` | Modified | Clean output to project root directories |
| `resize_all.sh` | Modified | Parallel resize to 4 sizes |
| `run_fid_experiments.sh` | Created | Tasks 2+3 FID experiments |
| `launch_all.py` | Created | Background launcher |
| `staircase_experiment.py` | Created | Gamma staircase × batch size pipeline |
| `gamma2_experiment.py` | Created | Gamma=2 batch=32 vs 64 comparison |
| `gamma05_experiment.py` | Created | Gamma=0.5 queued experiment |
| `avg_and_sweep.py` | Created | Snapshot averaging + truncation sweep |
| `eval_with_offset.py` | Created | Offset mechanism experiment |
| `eval_finetune.py` | Created | Fine-tune checkpoint evaluation |
| `generate_multistep.py` | Created | Multi-step downscale generation |
| `stylegan2-ada-pytorch/training/training_loop.py` | Modified | Removed wandb |
| `stylegan2-ada-pytorch/train.py` | Modified | Removed wandb |
| `./meteorite_{128,256,512,1024}/` | Created | Training datasets |
| `./meteorite-1-process-*/` | Created | Multi-step downscale datasets |

## Best FID Progression

| Step | FID | Improvement |
|------|-----|-------------|
| γ=10 baseline (1209k) | 79.49 | — |
| γ=3 fine-tune (A2) | 70.18 | -9.3 |
| γ=3 + batch=32 (A2_ext_32) | 66.27 | -3.9 |
| γ=3 deep (2000k from 640) | 53.17 | -13.1 |
| γ=1 fine-tune (1360k) | 51.48 | -1.7 |
| γ=1 trunc=sweep | **45.74** | -5.7 |
| + offset | 44.59 | -1.2 |
| + snapshot avg + offset | **44.04** | -0.6 |

+ 你具体如何实现生成模型，包括模型类型、网络结构或使用的预训练模型。
+ 关键训练参数的选择，例如图像分辨率、batch size、训练轮数、学习率、优化器、数据增强方式等。
+ 你的 FID 分数和对生成结果的分析
+ 你为了提升效果做了哪些尝试，例如调整模型结构、训练策略、数据预处理、采样方式或超参数等。
+ 一张 3 x 3 九宫格，展示你认为最好的 9 张生成陨石图像。
+ 对实验结果的思考，例如模型有哪些不足、哪些改动有效、后续还可以如何改

= 模型实现

使用 StyleGAN2-ada-pytorch, 属于 Generation Adversial Netowrk(GAN), 网络结构上由 Generator and Discriminator 两个神经网络博弈优化, 模型是 `torch.nn.Module` 实例, 由 Nvidia 发布, 核心创新在于引入了 adaptive aiscriminator augmentation(ADA), 通过动态监控判别器过拟合程度来调整数据增强的强度, 从而提升小数据集上的训练稳定性和生成质量. 因为本次作业数据集较小, 而且属于陨石图像生成, 对于传统预训练模型的迁移学习效果不佳, 因此选择从头训练. 这一点可以从下图看出: {TODO: 对比一下使用预训练模型权重后的效果对比.}


PYTORCH_ALLOC_CONF=expandable_segments:True 是一个PyTorch 环境变量，专为配置 CUDA 内存分配器行为而设。你需要在 PyTorch 进程启动前对其进行设置，因为该设置仅对新启动的进程生效

PyTorch 环境变量是操作系统传递给 PyTorch 进程的全局配置参数，用于在不修改代码的前提下控制底层行为（如内存分配、并行线程数等）。

简言之：它是“运行前”的开关，优先级高于代码内默认值，但低于显式调用的 CUDA API(直接调用 CUDA 运行时或驱动层的函数)。因为显示调用的是主动控制的硬编码.

环境变量本质上只有进程级这一个执行层级，但按作用范围可分为：系统级（所有用户）、用户级（特定用户登录后生效）、Shell 会话级（临时）、以及进程内（通过 os.environ 动态修改），其中后一级可覆盖前一级。

内存是 RAM 或者 VRAM 靠 context 定义.

总图片数: 2682
唯一尺寸数: 776

尺寸分布:
  (1080, 1440): 517 张 (19.3%)
  (800, 800): 339 张 (12.6%)
  (640, 480): 199 张 (7.4%)
  (800, 600): 168 张 (6.3%)
  (1440, 1080): 117 张 (4.4%)
  (3264, 2448): 69 张 (2.6%)
  (4896, 3672): 65 张 (2.4%)
  (640, 427): 55 张 (2.1%)
  (400, 300): 55 张 (2.1%)
  (1200, 1200): 37 张 (1.4%)
  (2400, 1800): 22 张 (0.8%)
  (600, 450): 21 张 (0.8%)
  (640, 426): 15 张 (0.6%)
  (500, 375): 14 张 (0.5%)
  (365, 275): 13 张 (0.5%)
  (500, 332): 11 张 (0.4%)
  (1080, 1920): 11 张 (0.4%)
  (320, 240): 10 张 (0.4%)
  (600, 800): 10 张 (0.4%)
  (450, 338): 9 张 (0.3%)

宽高比范围: 0.44 ~ 2.52

为了找到最佳结果和最优训练速度, 我需要平衡以下几个因素:
1. 图像分辨率
2. batch size: 这里进行了一系列 OOM 测试, 确定了常见 size 512, 256, 128 的 batch size.
3. 训练轮数: 首先使用 256 进行了一次 5000kimg 的训练, 在 2k 左右开始出现严重的伪影现象, 判定为过拟合或者是模式崩塌, 结合论文的估算数据合理的训练轮数应该在 1k ~ 2k 之间, 因此后续的训练都控制在 1k ~ 2k 之间.
4. 学习率: 这里使用了默认的学习率, 但是在训练过程中发现学习率过大可能会导致训练不稳定, 过小则训练速度过慢, 因此在后续的训练中尝试了调整学习率, 发现在 0.001 ~ 0.0001 之间的学习率能够取得较好的训练效果和速度.
5. 优化器: 这里使用了 Adam 优化器, 因为它在训练 GAN 模型时表现良好, 但是在训练过程中发现 Adam 的 beta 参数对训练稳定性有较大影响, 因此在后续的训练中尝试了调整 Adam 的 beta 参数, 发现在 beta1=0.5, beta2=0.999 的设置下能够取得较好的训练效果和速度.
6. 数据增强方式: 这里使用了 ADA 数据增强, 因为它能够动态调整数据增强的强度, 从而提升小数据集上的训练稳定性和生成质量, 但是在训练过程中发现 ADA 的增强强度对训练效果有较大影响,因此在后续的训练中尝试了调整 ADA 的增强强度, 发现在 0.5 ~ 0.7 之间的增强强度能够取得较好的训练效果和速度.

推理阶段使用 FID 指标作为影响, 考虑到数据集比较小, 所以随机抽取应该会造成比较大的误差:
1. 原始数据抽取 1k 张计算
2. 原始数据 resize 后抽取 1k 张计算, 同时测试了 128, 256, 512, 1024 分辨率. 发现 128 FID = 70. 而剩余分辨率组 FID 为 18 左右, 说明计算 FID 指标的时候压缩到 299 分辨率后只能提取这个尺度以及以上分辨率尺度的信息, 另外出于兴趣, 我找到了这个(分辨率坍塌的点), 256 可能是因为图像维度比较接近所以能保留更多的细节信息.
3. 原始数据 resize + centered 后抽取 1 k 张计算: 考虑 center 引入的噪声. 据称 center 能提升生成质量, 可能是因为统一了图像构图, 但是在推理阶段为了还原测试集, 则需要加入这个 offset. 降低大概 5 分 FID 指标.

同时在 AI 的辅助下我尝试了:
1. CUDA 计算图优化
2. PyTorch 优化
3. (混合精度训练 AMP + paper 256 , 这个时候不知道为什么速度真的快了很多)
4. 弹性空间分配, 增大了事实上的可用内存.

这是因为: 一开始以为主要是 IO 瓶颈, 在读取上做了很多尝试, 但是事实上就是 GPU 计算. 这里的实施方式和 AI 的智能有很大的关系! 由于使用 pytorch 项目, 上下文过长, 要求 AI 添加 wandb 追踪的时候产生大量冲突矛盾, 于是最后选择删除. 对于 Generator Loss 和 Predictor Loss 的追踪使用自建脚本实现. 因为这个 proj 我开了 4 个sessions, 占有 deepseek 共计 100% 的上下文窗口. 史无前例.


题外话: 项目管理在 AI 时代其实是越来越重要, 尤其是对于复杂项目, 需要探索, 思考, 多轮改进的项目. 基本上人类执行者能够确认的一些方案之后交给 AI 遍历执行是速度最快的方式, 但是在方案确认之前的探索和思考阶段, 人类的经验和方法路线的选定是不可替代的, 或者这一步其实也可以交给 AI 执行, 但是必须需要一个比较好的 harness 和项目管理工具. 例如这个 autoresearch 项目. 而且人类执行者在这个过程的学习速度也应该是快速提升的.

训练的一些基本参数真的立大功, 尤其是这个 batch per gpu.