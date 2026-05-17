#!/usr/bin/env python3
"""Gamma=0.5 x batch=32 queued experiment.

Runs after current gamma2 experiment (PID 771450) finishes.
Two branches from key checkpoints:
  A: run 00014/snapshot-640 (FID=59.2 → gamma=0.5, 800k)
  B: run 00015/snapshot-1440 (FID=53.17 → gamma=0.5, 800k)
Auto-evaluates with truncation sweep [0.7, 0.8, 0.9, 1.0].
"""
import subprocess, os, json, glob, time, sys

os.chdir("/root/hw/asst3")
VENV = "/opt/venv/bin/python"
LOG_DIR = "./tmp"

CKPT_A = "training-runs/00014-meteorite_256-mirror-paper256-gamma3-kimg800-batch32-ada-resumecustom-fine/network-snapshot-000640.pkl"
CKPT_B = "training-runs/00015-meteorite_256-mirror-paper256-gamma3-kimg2000-batch32-ada-resumecustom-fine/network-snapshot-001440.pkl"

def wait_for_pid(pid):
    print(f"Waiting for PID {pid} to finish...")
    while True:
        try:
            os.kill(pid, 0)
            time.sleep(30)
        except OSError:
            print(f"PID {pid} finished.")
            break

def train(tag, ckpt, logfile):
    print(f"\n{'='*60}")
    print(f"{tag}: gamma=0.5, batch=32, 800k from {ckpt}")
    print(f"{'='*60}")
    with open(logfile, "w") as f:
        r = subprocess.run([VENV, "stylegan2-ada-pytorch/train.py",
            "--outdir=./training-runs", "--data=./meteorite_256",
            "--cfg=paper256", "--gamma=0.5", "--kimg=800",
            "--aug=ada", "--mirror=1", "--metrics=none", "--snap=20",
            "--batch=32", "--resume", ckpt],
            stdout=f, stderr=subprocess.STDOUT, env=os.environ)
    print(f"{tag} done (exit={r.returncode})")

def eval_with_sweep(tag, run_dir):
    """Evaluate all checkpoints, sweep trunc for the best."""
    # Step 1: Find all checkpoints, evaluate at trunc=0.7
    best_trunc07 = None
    best_kimg = None
    checkpoints = []

    for pkl in sorted(glob.glob(f"{run_dir}/network-snapshot-*.pkl")):
        basename = os.path.basename(pkl).replace(".pkl", "")
        kimg = int(basename.split("-")[-1])
        if kimg == 0: continue
        checkpoints.append((kimg, pkl))

    if not checkpoints:
        print(f"  [{tag}] no checkpoints found")
        return

    # Step 2: Eval all at trunc=0.7 to find best kimg
    for kimg, pkl in checkpoints:
        gen_dir = f"./generated_g05_{tag}_{kimg}"
        out_dir = f"./evaluation_g05_{tag}_{kimg}"
        print(f"  [{tag} {kimg}] eval (trunc=0.7)...")
        subprocess.run([VENV, "stylegan2-ada-pytorch/generate.py",
            "--network", pkl, "--seeds", "0-999", "--trunc", "0.7", "--outdir", gen_dir],
            capture_output=True, text=True, timeout=600)
        r = subprocess.run([VENV, "evaluate_fid.py",
            "--generated-dir", gen_dir, "--output-dir", out_dir, "--num-workers", "2"],
            capture_output=True, text=True, timeout=600)
        if r.returncode != 0: continue
        jp = os.path.join(out_dir, "fid_metrics.json")
        if os.path.isfile(jp):
            fid = json.load(open(jp))["fid"]
            print(f"    FID={fid:.4f}")
            if best_trunc07 is None or fid < best_trunc07:
                best_trunc07 = fid
                best_kimg = kimg

    # Step 3: Sweep trunc on best
    if best_kimg is None:
        print(f"  [{tag}] all evals failed")
        return

    best_pkl = [p for k, p in checkpoints if k == best_kimg][0]
    print(f"\n  [{tag}] Best at trunc=0.7: +{best_kimg}k FID={best_trunc07:.4f}")
    print(f"  [{tag}] Sweeping trunc on +{best_kimg}k...")

    sweep_results = {}
    for trunc in [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
        gen_dir = f"./generated_g05_{tag}_{best_kimg}_trunc{trunc}"
        out_dir = f"./evaluation_g05_{tag}_{best_kimg}_trunc{trunc}"
        subprocess.run([VENV, "stylegan2-ada-pytorch/generate.py",
            "--network", best_pkl, "--seeds", "0-999",
            "--trunc", str(trunc), "--outdir", gen_dir],
            capture_output=True, text=True, timeout=600)
        r = subprocess.run([VENV, "evaluate_fid.py",
            "--generated-dir", gen_dir, "--output-dir", out_dir, "--num-workers", "2"],
            capture_output=True, text=True, timeout=600)
        if r.returncode != 0: continue
        jp = os.path.join(out_dir, "fid_metrics.json")
        if os.path.isfile(jp):
            fid = json.load(open(jp))["fid"]
            sweep_results[trunc] = fid
            print(f"      trunc={trunc}: FID={fid:.4f}")

    return {"kimg": best_kimg, "trunc07": best_trunc07, "sweep": sweep_results}


# === Queue: wait for gamma2 experiment ===
print("Gamma2 results collected. Starting gamma=0.5 experiment...")

def find_latest_run(prefix=""):
    dirs = sorted(glob.glob(f"training-runs/{prefix}*-*"))
    return dirs[-1] if dirs else None

# === Phase A: from 640 checkpoint ===
train("A-640", CKPT_A, os.path.join(LOG_DIR, "g05_A_640.log"))
dirA = find_latest_run()
resA = eval_with_sweep("A-640", dirA) if dirA else None

# === Phase B: from 1440 checkpoint ===
train("B-1440", CKPT_B, os.path.join(LOG_DIR, "g05_B_1440.log"))
dirB = find_latest_run()
resB = eval_with_sweep("B-1440", dirB) if dirB else None

# === Summary ===
print()
print("="*60)
print("GAMMA=0.5 RESULTS")
print("="*60)
for tag, res in [("A-640 (from 640)", resA), ("B-1440 (from 1440)", resB)]:
    if not res: continue
    print(f"\n{tag}:")
    print(f"  Best kimg: +{res['kimg']}k")
    print(f"  FID@trunc=0.7: {res['trunc07']:.4f}")
    if res['sweep']:
        best_t = min(res['sweep'], key=res['sweep'].get)
        print(f"  Truncation sweep:")
        for t in sorted(res['sweep']):
            marker = " ← best" if t == best_t else ""
            print(f"    trunc={t}: FID={res['sweep'][t]:.4f}{marker}")
        print(f"  Best overall: trunc={best_t} FID={res['sweep'][best_t]:.4f}")
