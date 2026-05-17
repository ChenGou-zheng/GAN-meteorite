#!/usr/bin/env python3
"""Run remaining grid search combos: split=3 (3 combos) + split=5 (4 combos)."""
import sys, os, json, numpy as np, subprocess, shutil
sys.path.insert(0, 'stylegan2-ada-pytorch')
os.chdir('/root/hw/asst3')

import torch, pickle, dnnlib
from PIL import Image
from pathlib import Path

CKPT = './training-runs/network-snapshot-avg-1280-1360-1440.pkl'
VENV = '/opt/venv/bin/python'
NUM = 1000
BS = 16

with open('meteorite_offsets.json') as f:
    raw = json.load(f)
ordered_offsets = [(raw[k]['dx'], raw[k]['dy']) for k in sorted(k for k in raw if 'dx' in raw[k])]

def run_one(s, c_psi, f_psi):
    tag = f'hr_{s}_{c_psi}_{f_psi}'
    gen_dir = f'./generated_{tag}'
    off_dir = f'{gen_dir}_offset'
    evl_dir = f'./evaluation_{tag}'
    if os.path.isfile(os.path.join(evl_dir, 'fid_metrics.json')):
        return json.load(open(os.path.join(evl_dir, 'fid_metrics.json')))['fid']

    # Fresh G per call
    device = torch.device('cuda')
    G = pickle.load(dnnlib.util.open_url(CKPT))['G_ema'].to(device).eval().requires_grad_(False)

    os.makedirs(gen_dir, exist_ok=True)
    for b_start in range(0, NUM, BS):
        b_end = min(b_start + BS, NUM)
        bs = b_end - b_start
        z = torch.randn(bs, G.z_dim, device=device)
        w_c = G.mapping(z, c=None, truncation_psi=c_psi)
        w_f = G.mapping(z, c=None, truncation_psi=f_psi)
        ws = torch.cat([w_c[:, :s], w_f[:, s:]], dim=1)
        imgs = G.synthesis(ws, noise_mode='random')
        for i in range(bs):
            arr = (imgs[i].permute(1,2,0).cpu().numpy() * 127.5 + 128).clip(0,255).astype(np.uint8)
            Image.fromarray(arr).save(os.path.join(gen_dir, f'seed{b_start+i:04d}.png'))
    del G; torch.cuda.empty_cache()

    # Apply offset
    files = sorted(f for f in os.listdir(gen_dir) if f.endswith('.png'))
    os.makedirs(off_dir, exist_ok=True)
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
        Image.fromarray(canvas).save(os.path.join(off_dir, fname))

    subprocess.run([VENV, 'evaluate_fid.py', '--generated-dir', off_dir,
        '--output-dir', evl_dir, '--num-workers', '2'],
        capture_output=True, timeout=600)
    jp = os.path.join(evl_dir, 'fid_metrics.json')
    if os.path.isfile(jp):
        return json.load(open(jp))['fid']
    return None

# Remaining combos
combos = [
    (3, 0.9, 0.85), (3, 0.9, 0.95), (3, 0.95, 0.9),
    (5, 0.85, 0.9), (5, 0.9, 0.85), (5, 0.9, 0.95), (5, 0.95, 0.9),
]
for s, c, f in combos:
    fid = run_one(s, c, f)
    print(f'split={s} c={c} f={f} -> FID={fid:.4f}' if fid else f'split={s} c={c} f={f} -> FAIL')
