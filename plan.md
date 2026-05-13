# 陨石图像生成任务指南 (适用于 Agent)

## 任务概述
使用 `meteorite/` 目录中的约5000张陨石图像（白色背景，已前景提取），训练一个生成模型，并生成 **1000 张新的陨石图像**。最终通过 **FID (Fréchet Inception Distance)** 和 **九宫格可视化** 评估生成质量。目标是 **最小化 FID**。

## 硬件与环境
- **GPU 显存**：24 GB VRAM
- **系统内存**：48 GB RAM
- **Python 环境激活命令**（必须执行）：
  ```bash
  source /opt/venv/bin/activate
  ```

## 推荐方案：StyleGAN2-ADA
基于你的硬件和任务特点（~5k张中等规模数据集，最小化FID），**StyleGAN2-ADA** 是最佳选择。它专为有限数据设计，自适应数据增强防止过拟合，在24GB显存上可高效训练，且生成图像的分布匹配能力优于扩散模型的LoRA微调。

### 为什么不是扩散模型？
- LoRA 微调更适合学习“新概念”（如1-200张特定风格），当数据集代表整个类（陨石）且规模较大时，容易过拟合或生成与真实分布偏差较大的图像。
- 完整微调 Stable Diffusion 3.5 需要大量显存优化技巧，且最终 FID 往往不如精心训练的 GAN。

## 详细实施步骤

### 1. 准备数据
- 确保 `meteorite/` 目录位于当前工作目录下（或可访问路径）。
- 将所有图像调整为统一分辨率，例如 **512×512**。StyleGAN2-ADA 支持正方形输入，建议使用 `512×512` 以保留更多细节（24GB显存可轻松处理）。
- 使用 `dataset_tool.py`（来自 StyleGAN2-ADA 官方仓库）将图像转换为 `.zip` 或 `.tfrecord` 格式：
  ```bash
  python dataset_tool.py --source=./meteorite --dest=./meteorite.zip --resolution=512x512
  ```

### 2. 激活预训练模型

模型在当前目录下: stylegan2-ada-pytorch# 

### 3. 训练模型
执行以下训练命令（已针对24GB显存优化）：
```bash
python train.py \
  --outdir=./training-runs \
  --data=./meteorite.zip \
  --gpus=1 \
  --cfg=stylegan2 \
  --aug=ada \
  --mirror=1 \
  --batch=16 \
  --gamma=10 \
  --batch-gpu=8 \
  --res=512 \
  --kimg=5000
```
#### 关键参数说明
| 参数 | 值 | 说明 |
|------|-----|------|
| `--cfg` | stylegan2 | 使用 StyleGAN2 配置 |
| `--aug` | ada | 自适应数据增强（对小数据集至关重要） |
| `--mirror` | 1 | 随机水平翻转，增加数据多样性 |
| `--batch` | 16 | 总批次大小（梯度累积后） |
| `--batch-gpu` | 8 | 每张GPU的批次大小（24GB显存下8很安全） |
| `--gamma` | 10 | 过拟合惩罚强度（若生成图像过于逼真，可提高到20） |
| `--res` | 512 | 输出分辨率（应与数据集一致） |
| `--kimg` | 5000 | 训练时长（千张图像数），约2-4小时可收敛 |

训练过程中每 **200 kimg** 会自动保存一个 `.pkl` 模型文件。建议持续监控，并在验证 FID 下降趋于平缓时提前停止。

### 4. 生成 1000 张图像
训练完成后，使用 `gen_images.py` 生成固定数量的图像：
```bash
python gen_images.py \
  --network=./training-runs/00000-stylegan2-meteorite-auto1/network-snapshot-XXXX.pkl \
  --seeds=0-999 \
  --outdir=./generated_pictures \
  --truncation-psi=0.7
```
- `--seeds` 决定生成图像数量（0-999 共1000张）。
- `--truncation-psi` 控制生成多样性 vs 质量，推荐 0.7。
- 生成的图像会自动保持训练时的分辨率（512×512），背景为白色（因为训练集中背景已经是白色）。

### 5. 评估 FID
按照任务要求，目录结构应为：
```
assignment3/
├── evaluate_fid.py
├── inception_v3_google-0cc3c7bd.pth
├── meteorite/          # 参考图像
└── generated_pictures/ # 你的1000张生成图像
```
运行评估：
```bash
python evaluate_fid.py
```
结果保存在 `evaluation_results/fid_metrics.json`。记录其中的 `fid` 分数。

### 6. 生成九宫格
从 `generated_pictures/` 中手动挑选 **你最满意的9张** 图像，排列成 3×3 网格。可以使用 Python 的 `PIL` 或 `matplotlib` 拼图。示例代码：
```python
from PIL import Image
import glob

images = [Image.open(f) for f in sorted(glob.glob("./generated_pictures/*.png"))[:9]]
width, height = images[0].size
grid = Image.new('RGB', (width*3, height*3))
for i, img in enumerate(images):
    grid.paste(img, ( (i%3)*width, (i//3)*height ))
grid.save("grid_9.png")
```

## 实验报告要求 (report.pdf)
报告中必须包含以下内容：

1. **模型实现细节**：选择 StyleGAN2-ADA 的理由，网络结构简述（或使用预训练配置）。
2. **关键训练参数**：分辨率(512)、batch size(16, batch-gpu=8)、学习率(默认)、数据增强(ada+mirror)、训练轮数(~5000 kimg)、优化器(Adam)等。
3. **FID 分数**：以数值形式给出，并分析 FID 高低的原因（例如：生成图像是否多样、是否模式坍塌）。
4. **生成结果分析**：展示九宫格，并讨论图像质量、陨石纹理的真实性、偶尔出现的伪影等。
5. **改进尝试**：记录调整 `gamma`、`truncation_psi`、分辨率、数据增强策略等对 FID 的影响。
6. **不足与未来工作**：例如：某些生成图像边缘模糊、背景噪点，后续可尝试 Diffusion 模型或更大分辨率。

## 提交要求
- **报告文件**：`student_id_name_assignment3_report.pdf`（学号姓名替换）
- **代码压缩包**：`student_id_name_assignment3_code.zip`，仅包含训练脚本、配置文件等（不包含数据集、生成图像、模型权重、评估结果）。
- 压缩包内应至少包含：
  - `train_stylegan2.py` 或调用官方 `train.py` 的 shell 脚本
  - `generate.py` 或调用 `gen_images.py` 的脚本
  - 若有自定义数据预处理，也一并包含。

## 常见问题与调试
- **显存不足**：降低 `--batch-gpu` 到 4 或 2，同时降低 `--batch` 相应倍数。
- **训练不收敛**：检查数据集是否全是白色背景？StyleGAN2-ADA 对前景物体效果良好，但若背景占主导，可尝试裁剪更紧的 bounding box。
- **生成图像模糊**：提高分辨率到 512 或 1024（需更多显存），或延长训练时间。
- **FID 很高（>100）**：通常是因为模式坍塌或图像质量差。检查 `--gamma` 是否过低（过拟合）或过高（欠拟合），调整到 5-20 之间。
- **生成的图像与真实陨石差异大**：增加 `--aug` 的强度（ADA 会自动调整，无需手动）。

## 最终检查清单
- [ ] 激活环境：`source /opt/venv/bin/activate`
- [ ] 生成图像目录准确命名为 `generated_pictures/`，内含1000张图片
- [ ] 运行 `evaluate_fid.py` 得到 FID 并记录
- [ ] 九宫格图片清晰且来自生成图像
- [ ] 报告包含所有必需章节
- [ ] 代码压缩包不包含大文件
