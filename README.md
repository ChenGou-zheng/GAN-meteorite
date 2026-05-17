# Meteorite StyleGAN2-ADA

StyleGAN2-ADA 陨石图像生成项目，目标是在 `./meteorite` 数据集上训练 GAN，生成 1000 张陨石图像并最小化 FID 指标。

**最优 FID: 42.29**（详情见 `report.typ`）

## 环境配置

```bash
uv venv .venv
source .venv/bin/activate
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
uv pip install numpy pillow scipy click tqdm matplotlib scikit-image
```

或使用预配置的虚拟环境：

```bash
source /opt/venv/bin/activate
```

## 数据准备

```bash
# 1. 中心化：检测陨石 bbox 并居中
python scripts/center_meteorite.py
# 输出: ./meteorite_centered/

# 2. 统一放缩到 256×256（LANCZOS）
python scripts/resize.py --source ./meteorite_centered --dest ./meteorite_256 --size 256
```

## 训练

```bash
python stylegan2-ada-pytorch/train.py \
    --outdir=./training-runs \
    --data=./meteorite_256 \
    --cfg=paper256 --gamma=10 --kimg=1500 \
    --aug=ada --mirror=1 --metrics=none --snap=50
```

Gamma 阶梯续训：

```bash
# 从 1209 kimg checkpoint 续训，gamma=3
python stylegan2-ada-pytorch/train.py \
    --outdir=./training-runs --data=./meteorite_256 \
    --cfg=paper256 --gamma=3 --kimg=600 \
    --aug=ada --mirror=1 --metrics=none --snap=20 --batch=32 \
    --resume=<checkpoint.pkl>
```

## 推理

最佳配置生成 1000 张图 + 评估 FID：

```bash
python scripts/inference_strategies.py
```

或手动：

```bash
python stylegan2-ada-pytorch/generate.py \
    --network training-runs/network-snapshot-avg-1280-1360-1440.pkl \
    --seeds 0-999 --trunc 0.9 --noise-mode random --outdir ./generated_pictures

# 应用 offset
python experiments/eval_with_offset.py

# FID 评估
python evaluate_fid.py --generated-dir ./generated_pictures
```

## 项目结构

| 路径 | 说明 |
|------|------|
| `scripts/` | 可复用工具（中心化、放缩、推理策略） |
| `experiments/` | 一次性实验管道（gamma 阶梯、grid search 等） |
| `docs/` | 实验日志、计划、技术笔记 |
| `training-runs/` | 训练 checkpoint（.pkl） |
| `assets/` | 报告用图表 |
| `report.typ` | 最终实验报告（Typst） |
| `eval_FID.tsv` | 全部 175+ 条 FID 记录 |
| `meteorite_offsets.json` | bbox 偏移数据（offset 机制用） |

## 关键优化

1. **Gamma 阶梯**（10→3→1→0.25）：逐步释放正则化
2. **Batch=32**：优于 48/64
3. **Truncation sweep**：psi=0.9 比 0.7 降低 6 FID
4. **Bbox offset**：还原原始空间分布，降 1-2 FID
5. **Snapshot averaging**：权重平均 3 个 EMA checkpoint
6. **Noise-mode=random**：增加纹理多样性，降 0.9 FID
7. **Hierarchical truncation**：split=1, coarse psi=0.85, fine psi=0.9

## 参考

- StyleGAN2-ADA: https://github.com/NVlabs/stylegan2-ada-pytorch
- 评估：`evaluate_fid.py`（官方，不修改）
