#!/usr/bin/env python3
"""Two-step grid search for hierarchical truncation, using inline FID evaluation."""
import sys, os, json, numpy as np, shutil, random
sys.path.insert(0, 'stylegan2-ada-pytorch')
os.chdir('/root/hw/asst3')

import torch, pickle, dnnlib
from PIL import Image
from pathlib import Path

CKPT = './training-runs/network-snapshot-avg-1280-1360-1440.pkl'
NUM = 1000
BS = 16

with open('meteorite_offsets.json') as f:
    raw = json.load(f)
ordered_offsets = [(raw[k]['dx'], raw[k]['dy']) for k in sorted(k for k in raw if 'dx' in raw[k])]

def run_fid_inline(gen_dir, out_dir):
    # Use subprocess to avoid GPU memory contention with G
    subprocess.run([VENV, 'evaluate_fid.py', '--generated-dir', gen_dir,
        '--output-dir', out_dir, '--num-workers', '2'],
        capture_output=True, timeout=600)
    jp = Path(out_dir) / 'fid_metrics.json'
    if jp.is_file():
        return json.load(open(jp))['fid']
    return None

def apply_offset(gen_dir, out_dir):
    files = sorted(f for f in os.listdir(gen_dir) if f.endswith('.png'))
    os.makedirs(out_dir, exist_ok=True)
    for i, fname in enumerate(files):
        if i >= len(ordered_offsets): break
        dx, dy = ordered_offsets[i]
        img = Image.open(os.path.join(gen_dir, fname)).convert('RGB')
        arr = np.array(img)
        ix, iy = -int(round(dx)), -int(round(dy))
        canvas = np.full((256, 256, 3), 255, dtype=np.uint8)
        sx, sy = max(0, ix), max(0, iy)
        ex, ey = min(256, 256+ix), min(256, 256+iy)
        csx, csy = max(0, -ix), max(0, -iy)
        cex, cey = min(256, 256-ix), min(256, 256-iy)
        if sx < ex and sy < ey and csx < cex and csy < cey:
            canvas[sy:ey, sx:ex] = arr[csy:cey, csx:cex]
        Image.fromarray(canvas).save(os.path.join(out_dir, fname))

def run_one(split, c_psi, f_psi):
    tag = f'hg_s{split}_c{c_psi}_f{f_psi}'
    gen_dir = f'./generated_{tag}'
    off_dir = f'{gen_dir}_offset'
    evl_dir = f'./evaluation_{tag}'

    if os.path.isfile(os.path.join(evl_dir, 'fid_metrics.json')):
        with open(os.path.join(evl_dir, 'fid_metrics.json')) as f:
            return tag, json.load(f)['fid']

    os.makedirs(gen_dir, exist_ok=True)
    for b_start in range(0, NUM, BS):
        b_end = min(b_start + BS, NUM)
        bs = b_end - b_start
        z = torch.randn(bs, G.z_dim, device=device)
        w_c = G.mapping(z, c=None, truncation_psi=c_psi)
        w_f = G.mapping(z, c=None, truncation_psi=f_psi)
        ws = torch.cat([w_c[:, :split], w_f[:, split:]], dim=1)
        imgs = G.synthesis(ws, noise_mode='random')
        for i in range(bs):
            arr = (imgs[i].permute(1,2,0).cpu().numpy() * 127.5 + 128).clip(0,255).astype(np.uint8)
            Image.fromarray(arr).save(os.path.join(gen_dir, f'seed{b_start+i:04d}.png'))
    torch.cuda.empty_cache()

    apply_offset(gen_dir, off_dir)
    fid = run_fid_inline(off_dir, evl_dir)
    if fid is not None:
        return tag, fid
    return tag, None

device = torch.device('cuda')
with dnnlib.util.open_url(CKPT) as f:
    G = pickle.load(f)['G_ema'].to(device).eval().requires_grad_(False)

# Step 1: Find best split
print('='*60)
print('Step 1: Find best split (1, 3, 5)')
print('='*60)
splits = [1, 3, 5]
candidates = [(0.85, 0.9), (0.9, 0.85), (0.9, 0.95), (0.95, 0.9)]
step1 = []
for s in splits:
    for c_psi, f_psi in candidates:
        tag, fid = run_one(s, c_psi, f_psi)
        fstr = f'{fid:.4f}' if fid is not None else 'FAIL'
        print(f'  split={s} c={c_psi} f={f_psi} -> FID={fstr}')
        if fid is not None:
            step1.append((s, c_psi, f_psi, fid))

best_s1 = min(step1, key=lambda x: x[3])
best_split = best_s1[0]
print(f'\nBest split: {best_split}')
print(f'Best step1: split={best_s1[0]} c={best_s1[1]} f={best_s1[2]} FID={best_s1[3]:.4f}')

# Step 2: Fine sweep
print('\n' + '='*60)
print(f'Step 2: Fine psi sweep with split={best_split}')
print('='*60)
psi_vals = [round(0.7 + i*0.05, 2) for i in range(7)]
step2 = []
done = {(s, c, f) for s, c, f, _ in step1}
for c_psi in psi_vals:
    for f_psi in psi_vals:
        if (best_split, c_psi, f_psi) in done:
            continue
        tag, fid = run_one(best_split, c_psi, f_psi)
        if fid is not None:
            step2.append((best_split, c_psi, f_psi, fid))
            print(f'  split={best_split} c={c_psi} f={f_psi} -> FID={fid:.4f}')

# Summary
all_res = step1 + step2
best = min(all_res, key=lambda x: x[3])
print('\n' + '='*60)
print('HIERARCHICAL TRUNCATION RESULTS')
print('(noise_mode=random, sequential offset)')
print('='*60)
print(f'  Baseline (single psi=0.9, noise=random, offset): 43.12')
for r in sorted(all_res, key=lambda x: x[3]):
    m = ' ← BEST' if r == best else ''
    print(f'  split={r[0]} c_psi={r[1]} f_psi={r[2]} -> FID={r[3]:.4f}{m}')
print(f'\nBest: split={best[0]} coarse_psi={best[1]} fine_psi={best[2]} FID={best[3]:.4f}')
