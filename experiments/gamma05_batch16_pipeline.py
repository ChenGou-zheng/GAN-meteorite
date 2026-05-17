#!/usr/bin/env python3
"""Gamma=0.25, batch=16, 2000k from snapshot-averaged best checkpoint.
Strategy:
  1. Train 2000 kimg (gamma=0.25, batch=16)
  2. Eval all checkpoints at trunc=0.9
  3. Best checkpoint → full trunc sweep + offset
"""
import subprocess, os, json, glob, sys

os.chdir("/root/hw/asst3")
VENV = "/opt/venv/bin/python"
CKPT = "./training-runs/network-snapshot-avg-1280-1360-1440.pkl"
LOG = "./tmp/gamma025_batch16.log"

def log(msg):
    print(f"[{__import__('time').strftime('%H:%M')}] {msg}")

# === Phase 1: Training ===
log("Starting gamma=0.25, batch=16, 2000k")
with open(LOG, "w") as f:
    subprocess.run([VENV, "stylegan2-ada-pytorch/train.py",
        "--outdir=./training-runs", "--data=./meteorite_256",
        "--cfg=paper256", "--gamma=0.25", "--kimg=2000",
        "--aug=ada", "--mirror=1", "--metrics=none", "--snap=20",
        "--batch=16", "--resume", CKPT],
        stdout=f, stderr=subprocess.STDOUT, env=os.environ)
log("Training done")

# Find run dir
run_dir = sorted(glob.glob("training-runs/*gamma0.25*kimg2000*batch16*"))
if not run_dir:
    run_dir = sorted(glob.glob("training-runs/*gamma0.5*"))
if not run_dir:
    log("ERROR: no run dir found")
    sys.exit(1)
run_dir = run_dir[-1]
log(f"Run dir: {run_dir}")

# Eval all at trunc=0.9 → sweep → offset

# Helper: generate + eval + offset at given trunc on given checkpoint
def eval_checkpoint(pkl, tag, trunc, apply_offset=False):
    gen_dir = f"./generated_g025b16_{tag}"
    out_dir = f"./evaluation_g025b16_{tag}"
    subprocess.run([VENV, "stylegan2-ada-pytorch/generate.py",
        "--network", pkl, "--seeds", "0-999", "--trunc", str(trunc), "--outdir", gen_dir],
        capture_output=True, text=True, timeout=600)
    
    if apply_offset:
        with open("meteorite_offsets.json") as f:
            raw = json.load(f)
        ordered = [(raw[k]["dx"], raw[k]["dy"]) for k in sorted(k for k in raw if "dx" in raw[k])]
        import numpy as np
        from PIL import Image
        files = sorted(f for f in os.listdir(gen_dir) if f.endswith(".png") and f != "generated_grid.png")
        for i, fname in enumerate(files):
            if i >= len(ordered): break
            dx, dy = ordered[i]
            img = Image.open(os.path.join(gen_dir, fname)).convert("RGB")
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

    subprocess.run([VENV, "evaluate_fid.py",
        "--generated-dir", gen_dir, "--output-dir", out_dir, "--num-workers", "2"],
        capture_output=True, text=True, timeout=600)
    jp = os.path.join(out_dir, "fid_metrics.json")
    if os.path.isfile(jp):
        return json.load(open(jp))["fid"]
    return None

# === Phase 2: Eval all at trunc=0.9 ===
log("Evaluating all checkpoints at trunc=0.9")
results = {}
for pkl in sorted(glob.glob(f"{run_dir}/network-snapshot-*.pkl")):
    basename = os.path.basename(pkl).replace(".pkl", "")
    kimg = int(basename.split("-")[-1])
    if kimg == 0: continue
    fid = eval_checkpoint(pkl, f"{kimg}", 0.9, apply_offset=False)
    if fid is not None:
        results[kimg] = fid
        log(f"  +{kimg:>5}: FID={fid:.4f}")

best_tr09 = min(results, key=results.get) if results else None
log(f"Best at trunc=0.9: +{best_tr09}k FID={results[best_tr09]:.4f}")

# === Phase 3: Truncation sweep on best checkpoint ===
best_pkl = os.path.join(run_dir, f"network-snapshot-{best_tr09:06d}.pkl")
log("Truncation sweep on best checkpoint")
sweep = {}
for t in range(70, 105, 5):
    trunc = t / 100
    fid = eval_checkpoint(best_pkl, f"best_trunc{trunc:.2f}", trunc, apply_offset=False)
    if fid is not None:
        sweep[trunc] = fid
        log(f"  trunc={trunc:.2f}: FID={fid:.4f}")

best_trunc = min(sweep, key=sweep.get) if sweep else None

# === Phase 4: Offset on best trunc ===
if best_trunc is not None:
    log(f"Applying offset with trunc={best_trunc:.2f}")
    fid = eval_checkpoint(best_pkl, f"offset_trunc{best_trunc:.2f}", best_trunc, apply_offset=True)
    if fid is not None:
        log(f"  With offset: FID={fid:.4f}")
    offset_fid = fid

# === Summary ===
print("\n" + "="*60)
print("GAMMA=0.25, BATCH=16 RESULTS")
print("="*60)
for k in sorted(results):
    m = " ← best" if k == best_tr09 else ""
    print(f"  +{k:>5}: FID={results[k]:.4f}{m}")
if best_trunc:
    print(f"\nTruncation sweep on +{best_tr09}k:")
    for t in sorted(sweep):
        m = " ← best" if t == best_trunc else ""
        print(f"  trunc={t:.2f}: FID={sweep[t]:.4f}{m}")
    print(f"Best overall: trunc={best_trunc:.2f}")
    try:
        print(f"  + offset: FID={offset_fid:.4f}")
    except: pass
