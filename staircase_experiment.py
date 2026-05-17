#!/usr/bin/env python3
"""Gamma staircase × batch size comparison: A1→A2→B1→B2 sequential.

A: batch=48, B: batch=64
Stage 1: gamma=5, 300 kimg from snapshot-001411
Stage 2: gamma=3, 300 kimg from best Stage 1 checkpoint
"""
import subprocess, os, json, glob, time

os.chdir("/root/hw/asst3")
VENV = "/opt/venv/bin/python"
BASE_CKPT = "training-runs/00001-meteorite_256-mirror-paper256-gamma10-kimg1500-ada/network-snapshot-001411.pkl"

def run_cmd(cmd, logfile):
    with open(logfile, "w") as f:
        return subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=os.environ)

def eval_ckpts(run_dir, label_prefix):
    """Evaluate all network-snapshot-*.pkl at trunc=0.7, return dict {kimg: fid}."""
    results = {}
    for pkl in sorted(glob.glob(f"{run_dir}/network-snapshot-*.pkl")):
        basename = os.path.basename(pkl).replace(".pkl", "")
        kimg = int(basename.split("-")[-1])
        if kimg == 0:
            continue  # skip initial save
        gen_dir = f"./generated_pictures_stair_{label_prefix}_{kimg}"
        out_dir = f"./evaluation_results_stair_{label_prefix}_{kimg}"

        print(f"  Generating images from {basename}...")
        r = run_cmd([VENV, "stylegan2-ada-pytorch/generate.py",
            "--network", pkl, "--seeds", "0-999", "--trunc", "0.7", "--outdir", gen_dir],
            f"./tmp/stair_gen_{label_prefix}_{kimg}.log")
        if r.returncode != 0:
            print(f"    GEN FAILED")
            continue

        print(f"  Evaluating FID...")
        r = run_cmd([VENV, "evaluate_fid.py",
            "--generated-dir", gen_dir, "--output-dir", out_dir, "--num-workers", "2"],
            f"./tmp/stair_eval_{label_prefix}_{kimg}.log")
        if r.returncode != 0:
            print(f"    EVAL FAILED")
            continue

        jpath = os.path.join(out_dir, "fid_metrics.json")
        if os.path.isfile(jpath):
            with open(jpath) as f:
                fid = json.load(f)["fid"]
            results[basename] = fid
            print(f"    FID = {fid:.4f}")
    return results

def best_ckpt(run_dir, results):
    """Return path to best checkpoint."""
    best_name = min(results, key=results.get)
    return os.path.join(run_dir, best_name + ".pkl"), results[best_name]

# =============================================================
# A1: batch=48, gamma=5, 300k from 1411
# =============================================================
print("="*60)
print("A1: batch=48, gamma=5, 300 kimg from 1411")
print("="*60)
run_cmd([VENV, "stylegan2-ada-pytorch/train.py",
    "--outdir=./training-runs", "--data=./meteorite_256",
    "--cfg=paper256", "--gamma=5", "--kimg=300",
    "--aug=ada", "--mirror=1", "--metrics=none", "--snap=25",
    "--batch=48", "--resume", BASE_CKPT],
    "./tmp/stair_A1.log")
print("A1 training done.")

# Find A1 run dir
a1_dirs = sorted(glob.glob("training-runs/*gamma5*kimg300*batch48*"))
a1_dir = a1_dirs[-1] if a1_dirs else None
if not a1_dir:
    print("ERROR: A1 run dir not found")
    exit(1)
print(f"A1 dir: {a1_dir}")

# Evaluate A1 checkpoints
print("Evaluating A1 checkpoints...")
a1_results = eval_ckpts(a1_dir, "A1")
print(f"A1 results: {a1_results}")

# =============================================================
# A2: batch=48, gamma=3, 300k from best A1
# =============================================================
best_a1_path, best_a1_fid = best_ckpt(a1_dir, a1_results)
print(f"\nBest A1: {best_a1_path} FID={best_a1_fid:.4f}")

print("="*60)
print("A2: batch=48, gamma=3, 300 kimg from best A1")
print("="*60)
run_cmd([VENV, "stylegan2-ada-pytorch/train.py",
    "--outdir=./training-runs", "--data=./meteorite_256",
    "--cfg=paper256", "--gamma=3", "--kimg=300",
    "--aug=ada", "--mirror=1", "--metrics=none", "--snap=25",
    "--batch=48", "--resume", best_a1_path],
    "./tmp/stair_A2.log")
print("A2 training done.")

a2_dirs = sorted(glob.glob("training-runs/*gamma3*kimg300*batch48*"))
a2_dir = a2_dirs[-1] if a2_dirs else None
if not a2_dir:
    print("ERROR: A2 run dir not found")
    exit(1)
print(f"A2 dir: {a2_dir}")

print("Evaluating A2 checkpoints...")
a2_results = eval_ckpts(a2_dir, "A2")
print(f"A2 results: {a2_results}")

# =============================================================
# B1: batch=64, gamma=5, 300k from 1411
# =============================================================
print("="*60)
print("B1: batch=64, gamma=5, 300 kimg from 1411")
print("="*60)
run_cmd([VENV, "stylegan2-ada-pytorch/train.py",
    "--outdir=./training-runs", "--data=./meteorite_256",
    "--cfg=paper256", "--gamma=5", "--kimg=300",
    "--aug=ada", "--mirror=1", "--metrics=none", "--snap=25",
    "--batch=64", "--resume", BASE_CKPT],
    "./tmp/stair_B1.log")
print("B1 training done.")

b1_dirs = sorted(glob.glob("training-runs/*gamma5*kimg300*"))
# Exclude batch48
b1_dirs = [d for d in b1_dirs if "batch48" not in d]
b1_dir = b1_dirs[-1] if b1_dirs else None
if not b1_dir:
    print("ERROR: B1 run dir not found")
    exit(1)
print(f"B1 dir: {b1_dir}")

print("Evaluating B1 checkpoints...")
b1_results = eval_ckpts(b1_dir, "B1")
print(f"B1 results: {b1_results}")

# =============================================================
# B2: batch=64, gamma=3, 300k from best B1
# =============================================================
best_b1_path, best_b1_fid = best_ckpt(b1_dir, b1_results)
print(f"\nBest B1: {best_b1_path} FID={best_b1_fid:.4f}")

print("="*60)
print("B2: batch=64, gamma=3, 300 kimg from best B1")
print("="*60)
run_cmd([VENV, "stylegan2-ada-pytorch/train.py",
    "--outdir=./training-runs", "--data=./meteorite_256",
    "--cfg=paper256", "--gamma=3", "--kimg=300",
    "--aug=ada", "--mirror=1", "--metrics=none", "--snap=25",
    "--batch=64", "--resume", best_b1_path],
    "./tmp/stair_B2.log")
print("B2 training done.")

b2_dirs = sorted(glob.glob("training-runs/*gamma3*kimg300*"))
b2_dirs = [d for d in b2_dirs if "batch48" not in d]
b2_dir = b2_dirs[-1] if b2_dirs else None
if not b2_dir:
    print("ERROR: B2 run dir not found")
    exit(1)
print(f"B2 dir: {b2_dir}")

print("Evaluating B2 checkpoints...")
b2_results = eval_ckpts(b2_dir, "B2")
print(f"B2 results: {b2_results}")

# =============================================================
# Final Summary
# =============================================================
print("\n" + "="*60)
print("FINAL SUMMARY: Gamma Staircase × Batch Size")
print("="*60)
print(f"{'Experiment':>15}  {'Ckpt':>25}  {'FID':>10}")
print("-"*55)
all_results = {
    "A1": a1_results, "A2": a2_results,
    "B1": b1_results, "B2": b2_results,
}
best_overall = None
for exp, res in all_results.items():
    if res:
        best_name = min(res, key=res.get)
        print(f"{exp:>15}  {best_name:>25}  {res[best_name]:>10.4f}")
        if best_overall is None or res[best_name] < best_overall[1]:
            best_overall = (f"{exp}/{best_name}", res[best_name])

if best_overall:
    print(f"\n=== Best overall: {best_overall[0]} FID={best_overall[1]:.4f} ===")
