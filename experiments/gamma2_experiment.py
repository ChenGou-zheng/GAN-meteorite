#!/usr/bin/env python3
"""Gamma=2 experiment: batch=32 vs batch=64, 550k each from A2_ext_32_640.

Pipeline:
  1. Train gamma=2, batch=32, 550k, snap=20
  2. Train gamma=2, batch=64, 550k, snap=20
  3. Evaluate all non-zero checkpoints from both runs (trunc=0.9)
  4. Summary
"""
import subprocess, os, json, glob, time

os.chdir("/root/hw/asst3")
VENV = "/opt/venv/bin/python"
BASE_CKPT = "training-runs/00014-meteorite_256-mirror-paper256-gamma3-kimg800-batch32-ada-resumecustom-fine/network-snapshot-000640.pkl"

def train(tag, batch, logfile):
    print(f"[{tag}] training gamma=2 batch={batch} 550k...")
    with open(logfile, "w") as f:
        r = subprocess.run([VENV, "stylegan2-ada-pytorch/train.py",
            "--outdir=./training-runs", "--data=./meteorite_256",
            "--cfg=paper256", "--gamma=2", "--kimg=550",
            "--aug=ada", "--mirror=1", "--metrics=none", "--snap=20",
            f"--batch={batch}", "--resume", BASE_CKPT],
            stdout=f, stderr=subprocess.STDOUT, env=os.environ)
    print(f"[{tag}] training done (exit={r.returncode})")

def eval_checkpoints(tag, run_dir):
    results = {}
    for pkl in sorted(glob.glob(f"{run_dir}/network-snapshot-*.pkl")):
        basename = os.path.basename(pkl).replace(".pkl", "")
        kimg = int(basename.split("-")[-1])
        if kimg == 0: continue
        gen_dir = f"./generated_g2_{tag}_{kimg}"
        out_dir = f"./evaluation_g2_{tag}_{kimg}"
        print(f"  [{tag} {kimg}] generating...")
        r = subprocess.run([VENV, "stylegan2-ada-pytorch/generate.py",
            "--network", pkl, "--seeds", "0-999", "--trunc", "0.9", "--outdir", gen_dir],
            capture_output=True, text=True, timeout=600)
        if r.returncode != 0: print(f"    gen fail"); continue
        print(f"  [{tag} {kimg}] evaluating...")
        r = subprocess.run([VENV, "evaluate_fid.py",
            "--generated-dir", gen_dir, "--output-dir", out_dir, "--num-workers", "2"],
            capture_output=True, text=True, timeout=600)
        if r.returncode != 0: print(f"    eval fail"); continue
        jp = os.path.join(out_dir, "fid_metrics.json")
        if os.path.isfile(jp):
            fid = json.load(open(jp))["fid"]
            results[kimg] = fid
            print(f"    FID={fid:.4f}")
    return results

def latest_run_dir(pattern):
    dirs = sorted(glob.glob(pattern))
    return dirs[-1] if dirs else None

# === Phase 1: batch=32 ===
print("="*60)
print("PHASE 1: gamma=2, batch=32, 550k")
print("="*60)
train("b32", 32, "./tmp/gamma2_b32.log")
d32 = latest_run_dir("training-runs/0001*-gamma2*kimg550*batch32*")
if not d32: d32 = latest_run_dir("training-runs/0001*-gamma2*kimg550*")
print(f"  dir={d32}")
r32 = eval_checkpoints("b32", d32)

# === Phase 2: batch=64 ===
print()
print("="*60)
print("PHASE 2: gamma=2, batch=64, 550k")
print("="*60)
train("b64", 64, "./tmp/gamma2_b64.log")
d64 = latest_run_dir("training-runs/0001*-gamma2*kimg550*batch64*")
if not d64: d64 = latest_run_dir("training-runs/0001*-gamma2*kimg550*")
print(f"  dir={d64}")
r64 = eval_checkpoints("b64", d64)

# === Summary ===
print()
print("="*60)
print("GAMMA=2 EXPERIMENT RESULTS (trunc=0.9)")
print("="*60)
for tag, res in [("batch=32", r32), ("batch=64", r64)]:
    if not res: continue
    best = min(res, key=res.get)
    print(f"  {tag}: best=+{best}k FID={res[best]:.4f}")
    for k in sorted(res):
        print(f"      +{k:>4}: FID={res[k]:.4f}")

best_all = None
for tag, res in [("b32", r32), ("b64", r64)]:
    if not res: continue
    k = min(res, key=res.get)
    if best_all is None or res[k] < best_all[2]:
        best_all = (tag, k, res[k])
if best_all:
    print(f"\n  Best overall: {best_all[0]} +{best_all[1]}k FID={best_all[2]:.4f}")
