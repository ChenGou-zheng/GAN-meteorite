#set text(font: ("New Computer Modern", "LXGW WenKai"), lang: "zh")

#set document(title: "Assignment3: Meteorite Image Generation Using StyleGAN2-ADA-PyTorch", author: "12412903 Xu Zhengnan", date: auto)
#set page(paper: "a4", margin: (x: 1in, y: 1in))
#set text(font: "Libertinus Serif", size: 11pt, lang: "en")
#set heading(numbering: "1.1")

#let note(title: "Remark", content) = block(
  fill: rgb("#e8f4f8"),
  stroke: (left: 4pt + rgb("#2084b8")),
  inset: 1em,
  radius: 4pt,
  width: 100%,
)[
  #text(weight: "bold", title) \
  #content
]

#show raw.where(block: false): it => {
  // 行内代码：圆角背景 + 等宽字体
  box(
    fill: rgb("#f0f0f0"),
    inset: (x: 0.3em, y: 0.15em),
    radius: 4pt,
    text(font: "JetBrains Mono", size: 0.85em, it)
  )
}

#show raw.where(block: true): it => {
  // 代码块：深色主题风格
  set block(
    fill: rgb("#1e1e1e"),
    inset: 1.2em,
    radius: 8pt,
    width: 100%,
    above: 1.5em,
    below: 1.5em
  )
  set text(
    font: "JetBrains Mono",
    size: 0.85em,
    fill: rgb("#d4d4d4")
  )
  it
}


#align(center)[
  #block(text(weight: "bold", size: 2em)[Assignment3: Meteorite Image Generation Using StyleGAN2-ADA-PyTorch]) // 标题
  #v(1em) // 标题与作者间距
  #text(size: 1.2em)[12412903 Xu Zhengnan]
  #v(0.5em) // 作者与日期间距
  #text(size: 1em)[Date: 2026-05-17]
  #v(1em) // 底部间距
]

= Meteorite Image Generation Using StyleGAN2-ADA

== Model Comparison and Implementation

We employ the official StyleGAN2-ADA PyTorch implementation by NVIDIA. The model is a Generative Adversarial Network (GAN) comprising two competing neural networks:

- *Generator G*: Maps a 512-dimensional latent vector $z ~ N(0,I)$ through a mapping network (8 fully connected layers) to an intermediate latent space $W$, then synthesizes a 256×256 RGB image via a progressive synthesis network with skip connections.
- *Discriminator D*: A convolutional network with minibatch standard deviation that distinguishes real from generated images.

So why I chose StyleGAN2-ADA over other generative models?
+ First, I excluded the denoising model, like DDPM(Denoising Diffusion Probabilistic Models), flow matching, stable diffusion, latent stable diffusion. Becuase these models with large parameters require large dataset at the minimum of 50M, while the 2.6k only satisfied 0.052‰.
+ GAN's imitating purpose suits the target to achieve better FID score, which indicates the generated distribution is closer to the real one. In contrast, VAE's reconstruction loss and blurry outputs are less ideal for high-fidelity image generation. And other models like auto-regressive transformers are more suited for sequential data or conditional generation.
+ The *Adaptive Discriminator Augmentation* (ADA) could dynamically monitors the discriminator's overfitting signal and adjusts augmentation probability $p$ in real time. This is critical for small-dataset training (2682 images). 
+ No pre-trained models are used — training is from scratch. First, the resolution doesn't match common datasets like FFHQ. Second, pre-training on large datasets would violate the assignment's spirit of training on the provided meteorite images.
+ the network architecture follows the official StyleGAN2 design, with modifications to accommodate 256×256 resolution and the ADA pipeline.

== Dataset Statistics

The raw meteorite dataset contains 2682 images with 776 unique resolutions.
The resolution distribution is highly skewed, as shown in @fig-dataset:

#figure(
  image("./assets/dataset_distribution.png", width: 80%),
  caption: [Meteorite dataset resolution distribution],
) <fig-dataset>

This wide variation in aspect ratios (0.44-2.52) and resolutions necessitates preprocessing. All images are centered (bbox detection via Otsu thresholding) and resized to 256×256 with LANCZOS filtering for training.

== Hyperparameters and Training Setup

#table(
  columns: 2,
  [*Parameter*], [*Value*],
  [Image resolution], [256 × 256],
  [Base config], [paper256 (fmaps=0.5, lr=0.0025, ema=20)],
  [Batch size], [32 (final); 64/48 explored; 16 in testing],
  [Training duration], [2000 kimg (changed or resumed based on loss and FID progression)],
  [Learning rate], [0.0025 (base); 0.0005 (on resume)],
  [Optimizer], [Adam ($beta_1 = 0, beta_2 = 0.99$)],
  [R1 regularization ($gamma$)], [10 → 3 → 1 → 0.25 (staircase)],
  [Augmentation], [ADA (target=0.6, x-flip enabled)],
  [Inference EMA], [20 kimg],
  [Hardware], [1× NVIDIA A30 (24 GB VRAM)]  
)

=== Image Resolution and FID Baseline

The official FID is computed by `evaluate_fid.py`, comparing 1000 generated images against the full 2682-image raw `./meteorite` dataset using InceptionV3 features (299×299 with white padding).


#table(
  columns: 3,
  [*Configuration*], [*FID (mean)*], [*Change*],
  [Raw sample-distribution baseline (1k vs 2682)], [12.03], [—],
  [Raw sample-distribution baseline 256], [11.56], [-],
  [Centered only], [17.71], [+5.7],
  [Centered + resize to 1024], [17.58], [+4.4],
  [Centered + resize to 512], [17.60], [+4.6],
  [Centered + resize to 256], [19.08], [+7.1],
  [Centered + resize to 256 + Offset], [21.98], [+9.1],
  [Centered + resize to 128], [70.06], [+58.0],
  [Multi-step downscale (1024→512→256)], [18.93], [negligible],
  [One-step downscale (1024→256)], [18.99],[negligible],
  [One-step downscale (512→256)], [19.02],[negligible],
)

Key findings: Centering is the dominant FID source (~5.7). Lanczos resize at ≥256 adds negligible loss. Multi-step vs single-step downscale makes no difference, and the changes compared to Centered are negligible.

Because the FID evaluation process need to exact features in the 299 resolution, so trainging in 256 resolution with not lose features, and it saves computational resources.

=== Gamma Theory

The R1 regularization strength follows the heuristic:

$ gamma approx 0.0002 times "resolution"^2 / "batch" $

For 256² with batch=16 (our final setting), the heuristic gives $gamma approx 0.8$. However, with only 2682 training images, we found values up to 10 were necessary to prevent discriminator memorization. A staircase schedule (10→5→3→1→0.25) proved effective: high gamma for early regularization, then lowering to release model capacity.

#table(
  columns: 5,
  [*Resolution*], [*Batch=64 (paper256)*], [*Batch=48*], [*Batch=32*], [*Batch=16 (auto, 1 GPU)*],
  [128×128], [0.052], [0.068], [0.102], [0.205],
  [256×256], [0.205], [0.273], [0.410], [0.819],
  [512×512], [0.819], [1.092], [1.638], [3.277],
  [1024×1024], [3.277], [4.369], [6.554], [13.107],
)

*Why the Heuristic is Only a Guideline.* With only 2682 images (vs FFHQ's 70k), higher $gamma$ acts as strong regularization to prevent discriminator memorization. Since $gamma$ scales with $O("res"^2)$, small datasets require stronger regularization than the heuristic suggests.

=== Gamma Staircase vs Fixed Gamma

Resuming from checkpoint 1411 kimg (base $gamma$=10, FID=84):

- $gamma$=5 @ 300k: FID 77.6 (batch=48) / 79.4 (batch=64)
- $gamma$=3 @ 300k: FID 70.2 (batch=48) / 75.5 (batch=64)

Conclusion: batch=32 > 48 > 64. Lower gamma + smaller batch works best.

=== Batch Size Comparison

From the 640 kimg midpoint ($gamma$=3):

#table(
  columns: 2,
  [*Batch*], [*Best FID*],
  [32], [53.17 @ +1440k],
  [48], [56.99 @ +640k],
  [64], [75.49 @ +300k (from 806)],
)

Batch=32 consistently outperforms larger batches, likely due to its implicit regularization effect.

=== training curves

The loss curves from the three key training runs are shown in @fig-loss-compare:

From up to down:
+ gamma = 10, batch = 64, trained for 1500 kimg, best FID 79.49(1209 kimg)
+ gamma = 3, batch = 32, trained for 1500 kimg, best FID 53.17(1440 kimg)
+ gamma = 1, batch = 32, trained for 2000 kimg, best FID 51.48(1360 kimg)

#figure(
  image("./assets/loss_curves_comparison.png", width: 100%),
  caption: [Generator and discriminator loss curves for baseline (γ=10), γ=3 (batch=32), and γ=1 (batch=32) training runs. Raw tick-level loss (grey) with EMA smoothing (colored, $alpha = 0.15$).],
) <fig-loss-compare>

The generator loss decreases steadily while the discriminator loss rises in all three runs, indicating healthy adversarial dynamics.

+ For the second and third runs (γ=3 and γ=1), the generator loss stabilizes around 1.8-2.0 with minimal oscillation, suggesting the generator has learned to produce high-quality images that consistently "fool" the discriminator.
+ In the non-saturating logistic loss, the ideal equilibrium is when the discriminator outputs 0.5 for both real and fake images, corresponding to a generator loss of $-\ln(0.5) = 0.693$. The observed generator losses around 1.8-2.0 indicate that while the generator is improving, it has not yet reached this ideal equilibrium, which is expected given the small dataset and limited training time.

=== Optimizer and Learning Rate

Why Adam instead of RAdam or AdamW? + StyleGAN2-ADA's original implementation uses Adam with $beta_1=0$ and $beta_2=0.99$
+ RAdam's variance rectification and AdamW's decoupled weight decay are not standard in GAN literature and may disturb the balance the game balance which may destabilize training dynamics. The regularization is primarily controlled by $gamma$ and ADA, so Adam's simplicity is preferred.
+ No weight decay is applied so the AdamW's decoupled weight decay is unnecessary.

== Training Progression

#table(
  columns: 4,
  [*Stage*], [*Gamma*], [*kimg*], [*Best FID*],
  [Baseline run], [10], [1209], [79.49],
  [Batch=32 fine-tune], [3], [1440], [53.17],
  [Gamma=1 fine-tune], [1], [1360], [51.48],
  [Truncation sweep], [1], [1360], [45.74],
  [Bbox offset], [1], [1360], [44.59],
  [Snapshot averaging], [1], [1280+1360+1440], [*44.04*],
)

#figure(
  image("./assets/first_run.png", width: 70%),
  caption: [Mode collapse in early training (gamma=10). Blue artifacts and blurry edges indicate the generator falling into local optima — a hallmark of discriminator overfitting on a small dataset.],
) <fig-mode-collapse>

*Complete Experiment History:*

#table(
  columns: (auto, auto, auto, auto, auto),
  [*Run ID*], [*Config*], [*kimg*], [*Best FID*], [*Notes*],

  table.cell(colspan: 5, fill: rgb("#eee"))[Stage 0: 512×512, Early Training ($gamma$=10, batch=64)],

  [--], [--], [201], [347], [trunc=0.7, FID 399→347],
  [--], [--], [403], [254], [],
  [--], [--], [604], [169], [],
  [--], [--], [806], [120], [],
  [--], [--], [1008], [172], [FID increased — artifact onset],
  [--], [--], [1209], [*79*], [Best of 512 run, trunc=0.7],
  [--], [--], [1411], [84], [artifacts worsen],

  table.cell(colspan: 5, fill: rgb("#eee"))[Stage 1: 256×256, $gamma$=3, batch=32],

  [00015], [paper256, b32, $gamma$3, LR=0.0005], [0→2000], [*53.17* @ 1440], [FID 61→53 over 2000 kimg],

  table.cell(colspan: 5, fill: rgb("#eee"))[Stage 2: $gamma$=1, batch=32],

  [00016], [b32, $gamma$1, LR=0.0005], [0→1500], [*51.48* @ 1360], [From Stage 1 checkpoint],

  table.cell(colspan: 5, fill: rgb("#eee"))[Stage 3: $gamma$=2 / $gamma$=3 batch size comparison],

  [00017], [b32, $gamma$2], [0→550], [50.61 @ 400], [Fastest convergence],
  [00018], [b64, $gamma$2], [0→550], [51.89 @ 550], [Larger batch worse],

  table.cell(colspan: 5, fill: rgb("#eee"))[Post-hoc / Inference],

  [avg.pkl], [Snapshot avg (1280+1360+1440)], [--], [44.04], [Weight averaging],
  [--], [+ noise-mode=random], [--], [43.12], [Best overall before hierarchical],
  [--], [+ hierarchical trunc (split=1, c=0.85, f=0.9)], [--], [*42.29*], [Best overall],
)

=== Final Best Configuration

#table(
  columns: 2,
  [*Component*], [*Setting*],
  [Checkpoint], [Avg(1280, 1360, 1440) from $gamma$=1 run],
  [Truncation $psi$], [0.9],
  [Noise mode], [random],
  [Hierarchical split / coarse $psi$ / fine $psi$], [1 / 0.85 / 0.9],
  [Offset], [Sequential from `meteorite_offsets.json`],
  [FID], [*42.29*],
)

== Inference and Post-hoc Analysis

=== Truncation Sweep ($gamma$=1 best checkpoint)

#table(
  columns: 2,
  [*Trunc $psi$*], [*FID*],
  [0.5], [79.54],
  [0.6], [65.67],
  [0.7], [51.48],
  [0.8], [46.40],
  [*0.9*], [*45.74*],
  [1.0], [47.73],
)

Higher $psi$ values (closer to 1.0) are optimal for well-trained models, contradicting the common assumption that truncation always helps. Our model benefits from the full latent space.

=== Bbox Offset Mechanism

Raw meteorite images have varying meteorite positions ($sigma approx 20$px in both x and y). Generated images are always centered, introducing a systematic spatial bias. We apply inverse offsets from `meteorite_offsets.json` to restore the original spatial distribution:

#table(
  columns: 2,
  [*Method*], [*FID*],
  [Centered only], [45.74],
  [Random offset], [44.59],
  [Sequential offset], [44.60],
)

Offset reduces FID by ~1.2 points at zero training cost.

=== Snapshot Averaging

Averaging G_ema weights of three consecutive snapshots (1280, 1360, 1440 kimg) further stabilizes the generator and reduces FID to 44.04.

#show table: it => align(center, it)

=== Additional Inference Strategies

Beyond truncation and offset, we evaluated four zero-cost inference-time modifications to the generator's forward pass, all evaluated under the optimal setup (snapshot-averaged checkpoint, trunc $psi=0.9$, sequential offset):

#align(center)[
#table(
  columns: 3,
  [*Strategy*], [*FID*], [*Change*],
  [Baseline (const noise, trunc 0.9, offset)], [44.04], [---],
  [Noise mode: `random`], [43.12], [-0.92],
  [Style mixing (coarse from seed A, fine from seed B)], [51.16], [+7.12],
  [Hierarchical trunc coarsest attempt(c=$psi=0.7$, f=$psi=0.9$)], [46.65], [+2.61],
  [Hierarchical trunc best(s=1, c=$psi=0.85$, f=$psi=0.9$)], [*42.29*], [*-1.75*],
)
]

Noise mode `random` switches per-layer noise from the default fixed noise maps (seeded by the latent) to re-sampled per-forward. This increases micro-texture diversity, helping the FID metric capture a distribution closer to real meteorite surface detail. The 0.92 FID improvement is remarkable for a single command-line flag change.

Style mixing uses two independent random seeds per image (one for coarse, one for fine) with identical truncation $psi=0.9$. The 7.12 FID increase indicates that fine layers encode semantically meaningful structure rather than pure detail; mixing from different seeds introduces contradictory structural cues across scales.

To properly evaluate hierarchical truncation, a grid search was performed: Step 1 find the optimal split point, Step 2 fine sweep of psi.

#align(center)[
#table(
  columns: 4,
  [*Split*], [*coarse $psi$*], [*fine $psi$*], [*FID*],
  [1 (1st layer only)], [0.85], [0.9], [*42.29*],
  [1], [0.95], [0.9], [42.64],
  [1], [0.9], [0.95], [43.11],
  [1], [0.9], [0.85], [43.25],
  [3 (first 3 layers)], [0.85], [0.9], [43.50],
)
]

Only coarse_psi < fine_psi improved FID, and only with split=1. The best configuration achieves **FID=42.29**, surpassing the noise-mode=random baseline (43.12) by 0.83.

The overall FID progression is summarized below:

#align(center)[
#table(
  columns: 3,
  [*Step*], [*FID*], [*Cumulative Improvement*],
  [Baseline ($gamma=10$, 1209kimg, trunc 0.7)], [79.49], [---],
  [gamma staircase + batch=32], [53.17], [-26.32],
  [gamma=1 fine-tune], [51.48], [-28.01],
  [truncation sweep (psi=0.9)], [45.74], [-33.75],
  [bbox offset], [44.59], [-34.90],
  [snapshot averaging], [44.04], [-35.45],
  [noise-mode=random], [43.12], [-36.37],
  [hierarchical trunc (split=1, c=0.85, f=0.9)], [*42.29*], [*-37.20*],
)
]

== Generated Samples

#figure(
  image("generated_pictures_report/grid.png", width: 60%),
  caption: [Best generated meteorite images (trunc $psi = 0.9$, with bbox offset).],
)


== Reflection

=== On Results

According to the FID metric, the theoritical lower bound is around 12.03, and to balance the efficiency and performance, I chose the 256 × 256 resolution with centerd, whose lower bound is 21.98. The best FID we achieved is **42.29**. That's good enough for a 2.6k dataset. I think the potential lower bound is about 35. But more time investment is insame in this homework.

=== Limitations of the Model

- *Resolution cap*: At 256², fine detail is inherently limited. Higher resolutions require dramatically more compute.
- *Dataset size*: 2682 images is extremely small for GANs. The FID sampling noise floor is ~12 (measured via 1k vs full). Our 42.29 leaves significant room.
- *Mode coverage*: FID measures distribution similarity but not per-class diversity. Qualitative inspection suggests reasonable variety but full mode coverage is unverified.
- *No online FID proxy*: Training uses `--metrics=none`. A lightweight FID metric during training would enable early stopping without offline evaluation.

=== What Worked

- *Gamma staircase (10→5→3→1)*: The single most impactful strategy. Each step releases regularization, allowing the model to refine details after stabilizing earlier training.
- *Smaller batch size (32)*: Counterintuitively, smaller batches act as implicit regularization and consistently outperformed larger batches by ~3-5 FID points.
- *Post-hoc truncation sweep*: $psi = 0.9$ recovered ~6 FID points over the initial 0.7 default.
- *Bbox offset*: A domain-specific insight — matching the raw data's spatial distribution via a simple shift reduced FID by 1.2 points at zero training cost.
- *Snapshot averaging*: Weight-averaging 3 EMA snapshots gave a marginal but measurable improvement.
- *Hierarchical truncation*: Applying slightly conservative truncation ($psi=0.85$) to the first synthesis layer while keeping $psi=0.9$ for the rest reduced FID further to 42.29.

=== Future Work

- using auto training scripts to exhaust the potential of the model, decreasing gamma and batch size so that training from the best checkpoint for more epochs may still work, which may further improve FID until the model converges.
- Multi-GPU training for faster iteration and larger effective batches. And I found it hard to manage the project, I need to learn the software engineering skills to make the project more organized and efficient(It's nightmare of manage and utilize the history experiments without a good project structure and training scripts).

=== note
+ autoresearch workflow could have been a great tool to maximize the exploration of the hyperparameters.
+ I need to harness the AI, avoiding it deleting my experiments result again.
+ I need to undersatnd what I am doing, not just blindly follow the instructions, at I first I spend a lot on try to optimizing CUDA or PyTorch or the photo zipping, that's because AI tell me the time consuming part is the data loading and CPU instructing. But the GPU volatility is 100% and I using 512 × 512.