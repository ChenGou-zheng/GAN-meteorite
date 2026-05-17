#!/usr/bin/env python3
"""Snapshot averaging + truncation sweep with offset."""
import sys, os, json, pickle, copy
sys.path.insert(0, 'stylegan2-ada-pytorch')
os.chdir('/root/hw/asst3')

import torch
import numpy as np
from PIL import Image
import subprocess

VENV = '/opt/venv/bin/python'
BASE_DIR = 'training-runs/00016-meteorite_256-mirror-paper256-gamma1-kimg1500-batch32-ada-resumecustom-fine'

# Phase 1: Snapshot Averaging
print("="*60)
print("Phase 1: Averaging snapshots 1280 + 1360 + 1440")
print("="*60)

ckpts = [
    f'{BASE_DIR}/network-snapshot-001280.pkl',
    f'{BASE_DIR}/network-snapshot-001360.pkl',
    f'{BASE_DIR}/network-snapshot-001440.pkl',
]

ckpt_data = []
for ckpt_path in ckpts:
    with open(ckpt_path, 'rb') as f:
        ckpt_data.append(pickle.load(f))

# Average G_ema weights
sd_avg = {}
for key in ckpt_data[0]['G_ema'].state_dict().keys():
    sd_avg[key] = torch.stack([cd['G_ema'].state_dict()[key] for cd in ckpt_data]).mean(dim=0)
    print(f"  Averaging {key}")

# Create averaged checkpoint
avg_data = copy.deepcopy(ckpt_data[0])
avg_data['G_ema'].load_state_dict(sd_avg)

avg_path = './training-runs/network-snapshot-avg-1280-1360-1440.pkl'
with open(avg_path, 'wb') as f:
    pickle.dump(avg_data, f)
print(f"\nSaved averaged checkpoint to {avg_path}")
print(f"Size: {os.path.getsize(avg_path) / 1e6:.1f} MB")

# Also average D and G for completeness
for key in ['G', 'D']:
    sd = {}
    for k in ckpt_data[0][key].state_dict().keys():
        sd[k] = torch.stack([cd[key].state_dict()[k] for cd in ckpt_data]).mean(dim=0)
    avg_data[key].load_state_dict(sd)

avg_path_all = './training-runs/network-snapshot-avg-all.pkl'
with open(avg_path_all, 'wb') as f:
    pickle.dump(avg_data, f)
print(f"Saved full averaged checkpoint to {avg_path_all}")

# Phase 2: Generate + Offset + Eval at various truncations
print("\n" + "="*60)
print("Phase 2: Truncation sweep with offset on averaged checkpoint")
print("="*60)

# Load offsets
with open('meteorite_offsets.json') as f:
    raw_offsets = json.load(f)
ordered_offsets = [(raw_offsets[k]['dx'], raw_offsets[k]['dy'])
                    for k in sorted(k for k in raw_offsets if 'dx' in raw_offsets[k])]

sweep_results = {}
for trunc in [0.8, 0.85, 0.9, 0.95, 1.0]:
    gen_dir = f'./generated_pictures_avg_trunc{trunc}'
    out_dir = f'./evaluation_results_avg_trunc{trunc}'

    os.makedirs(gen_dir, exist_ok=True)
    print(f"\n  trunc={trunc}: generating...")
    r = subprocess.run([VENV, 'stylegan2-ada-pytorch/generate.py',
        '--network', avg_path, '--seeds', '0-999',
        '--trunc', str(trunc), '--outdir', gen_dir],
        capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        print(f"    generate failed: {r.stderr[-200:]}")
        continue

    print(f"  trunc={trunc}: applying offset...")
    for i, fname in enumerate(sorted(f for f in os.listdir(gen_dir) if f.endswith('.png') and f != 'generated_grid.png')):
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
        Image.fromarray(canvas).save(os.path.join(gen_dir, fname))

    print(f"  trunc={trunc}: evaluating FID...")
    r = subprocess.run([VENV, 'evaluate_fid.py',
        '--generated-dir', gen_dir, '--output-dir', out_dir, '--num-workers', '2'],
        capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        print(f"    eval failed")
        continue

    jp = os.path.join(out_dir, 'fid_metrics.json')
    if os.path.isfile(jp):
        with open(jp) as f:
            fid = json.load(f)['fid']
        sweep_results[trunc] = fid
        print(f"  >> trunc={trunc}: FID={fid:.4f}")

print("\n" + "="*60)
print("RESULTS SUMMARY")
print("="*60)
print("Snapshot averaged: 1280 + 1360 + 1440")
for t in sorted(sweep_results):
    print(f"  trunc={t}: FID={sweep_results[t]:.4f} (with offset)")
if sweep_results:
    best = min(sweep_results, key=sweep_results.get)
    print(f"  Best: trunc={best} FID={sweep_results[best]:.4f}")
