#!/usr/bin/env python3
"""Compare three inference strategies: noise-mode=random, hierarchical truncation, style mixing."""
import sys, os, json, numpy as np
sys.path.insert(0, 'stylegan2-ada-pytorch')
os.chdir('/root/hw/asst3')

import pickle, torch, copy
from PIL import Image
import subprocess

VENV = '/opt/venv/bin/python'
CKPT = './training-runs/network-snapshot-avg-1280-1360-1440.pkl'
TRUNC = 0.9
NUM = 1000

# Offsets
with open('meteorite_offsets.json') as f:
    raw = json.load(f)
ordered_offsets = [(raw[k]['dx'], raw[k]['dy']) for k in sorted(k for k in raw if 'dx' in raw[k])]

def apply_offset(gen_dir, dest_dir):
    files = sorted(f for f in os.listdir(gen_dir) if f.endswith('.png'))
    os.makedirs(dest_dir, exist_ok=True)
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
        Image.fromarray(canvas).save(os.path.join(dest_dir, fname))
    return dest_dir

def run_fid(gen_dir, out_dir):
    subprocess.run([VENV, 'evaluate_fid.py', '--generated-dir', gen_dir, '--output-dir', out_dir, '--num-workers', '2'],
                   capture_output=True, timeout=600)
    jp = os.path.join(out_dir, 'fid_metrics.json')
    if os.path.isfile(jp):
        return json.load(open(jp))['fid']
    return None

results = {}

# === Strategy 1: noise-mode random ===
print('='*60)
print('Strategy 1: --noise-mode random')
print('='*60)
gen_rnd = './generated_pictures_nm_random'
os.makedirs(gen_rnd, exist_ok=True)
subprocess.run([VENV, 'stylegan2-ada-pytorch/generate.py',
    '--network', CKPT, '--seeds', '0-999', '--trunc', str(TRUNC),
    '--noise-mode', 'random', '--outdir', gen_rnd],
    capture_output=True, timeout=600)
out_rnd = './evaluation_results_nm_random'
off_rnd = apply_offset(gen_rnd, gen_rnd + '_offset')
fid_rnd = run_fid(off_rnd, out_rnd)
results['noise-mode=random'] = fid_rnd
print(f'  FID = {fid_rnd:.4f}')

# === Strategy 2: hierarchical truncation ===
print()
print('='*60)
print('Strategy 2: Hierarchical truncation (coarse ψ=0.7, fine ψ=0.9)')
print('='*60)

import legacy
import dnnlib

device = torch.device('cuda')
with dnnlib.util.open_url(CKPT) as f:
    G = pickle.load(f)['G_ema'].to(device)

num_layers = G.synthesis.num_ws
split = 3  # coarse = 3 layers (4x4, 8x8 conv0, 8x8 conv1)

gen_hier = './generated_pictures_hier'
os.makedirs(gen_hier, exist_ok=True)

batch_size = 16
all_imgs_list = []
for b_start in range(0, NUM, batch_size):
    b_end = min(b_start + batch_size, NUM)
    bs = b_end - b_start
    z = torch.randn(bs, G.z_dim, device=device)
    w_coarse = G.mapping(z, c=None, truncation_psi=0.7)
    w_fine   = G.mapping(z, c=None, truncation_psi=0.9)
    ws = torch.cat([w_coarse[:, :split], w_fine[:, split:]], dim=1)
    imgs = G.synthesis(ws, noise_mode='const')
    for i in range(bs):
        img = (imgs[i].permute(1,2,0).cpu().numpy() * 127.5 + 128).clip(0,255).astype(np.uint8)
        Image.fromarray(img).save(os.path.join(gen_hier, f'seed{b_start+i:04d}.png'))
    if (b_start // batch_size) % 5 == 0:
        print(f'  Hierarchical: {b_end}/{NUM}')
del G
torch.cuda.empty_cache()

out_hier = './evaluation_results_hier'
off_hier = apply_offset(gen_hier, gen_hier + '_offset')
fid_hier = run_fid(off_hier, out_hier)
results['hierarchical truncation'] = fid_hier
print(f'  FID = {fid_hier:.4f}')

# === Strategy 3: style mixing ===
print()
print('='*60)
print('Strategy 3: Style mixing (coarse from seed A, fine from seed B)')
print('='*60)

with dnnlib.util.open_url(CKPT) as f:
    G = pickle.load(f)['G_ema'].to(device)

gen_mix = './generated_pictures_mix'
os.makedirs(gen_mix, exist_ok=True)

torch.manual_seed(0)
for b_start in range(0, NUM, batch_size):
    b_end = min(b_start + batch_size, NUM)
    bs = b_end - b_start
    z_a = torch.randn(bs, G.z_dim, device=device)
    z_b = torch.randn(bs, G.z_dim, device=device)
    w_coarse = G.mapping(z_a, c=None, truncation_psi=TRUNC)
    w_fine   = G.mapping(z_b, c=None, truncation_psi=TRUNC)
    ws = torch.cat([w_coarse[:, :split], w_fine[:, split:]], dim=1)
    imgs = G.synthesis(ws, noise_mode='const')
    for i in range(bs):
        img = (imgs[i].permute(1,2,0).cpu().numpy() * 127.5 + 128).clip(0,255).astype(np.uint8)
        Image.fromarray(img).save(os.path.join(gen_mix, f'seed{b_start+i:04d}.png'))
    if (b_start // batch_size) % 5 == 0:
        print(f'  Style mixing: {b_end}/{NUM}')

out_mix = './evaluation_results_mix'
off_mix = apply_offset(gen_mix, gen_mix + '_offset')
fid_mix = run_fid(off_mix, out_mix)
results['style mixing'] = fid_mix
print(f'  FID = {fid_mix:.4f}')

# === Summary ===
print()
print('='*60)
print('RESULTS COMPARISON')
print('='*60)
baseline = 44.04
print(f'  Baseline (const, trunc=0.9, offset):               {baseline:.4f}')
for name, fid in sorted(results.items()):
    delta = fid - baseline
    sign = '+' if delta > 0 else '-'
    arrow = '↓' if delta < 0 else '↑'
    print(f'  {name:35s}: {fid:.4f}  ({arrow}{abs(delta):.2f})')
best_name = min(results, key=results.get)
print(f'\n  Best: {best_name} FID={results[best_name]:.4f}')
