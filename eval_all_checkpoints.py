#!/usr/bin/env python3
"""Evaluate all checkpoints from the 256 training run.
Generates 1000 images per checkpoint, evaluates FID against ./meteorite.
"""
import subprocess
import os
import sys
import json

os.chdir("/root/hw/asst3")
venv_python = "/opt/venv/bin/python"

checkpoints = [
    ("snapshot-000201", "training-runs/00001-meteorite_256-mirror-paper256-gamma10-kimg1500-ada/network-snapshot-000201.pkl", 201),
    ("snapshot-000403", "training-runs/00001-meteorite_256-mirror-paper256-gamma10-kimg1500-ada/network-snapshot-000403.pkl", 403),
    ("snapshot-000604", "training-runs/00001-meteorite_256-mirror-paper256-gamma10-kimg1500-ada/network-snapshot-000604.pkl", 604),
    ("snapshot-000806", "training-runs/00001-meteorite_256-mirror-paper256-gamma10-kimg1500-ada/network-snapshot-000806.pkl", 806),
    ("snapshot-001008", "training-runs/00001-meteorite_256-mirror-paper256-gamma10-kimg1500-ada/network-snapshot-001008.pkl", 1008),
    ("snapshot-001209", "training-runs/00001-meteorite_256-mirror-paper256-gamma10-kimg1500-ada/network-snapshot-001209.pkl", 1209),
    ("snapshot-001411", "training-runs/00001-meteorite_256-mirror-paper256-gamma10-kimg1500-ada/network-snapshot-001411.pkl", 1411),
]

trunc_values = [0.3, 0.5, 0.7]

results = []

for label, pkl_path, kimg in checkpoints:
    for trunc in trunc_values:
        gen_dir = f"./generated_pictures_{label}_trunc{trunc}"
        out_dir = f"./evaluation_results_{label}_trunc{trunc}"

        print(f"\n{'='*60}")
        print(f"[{label}] kimg={kimg} trunc={trunc}")
        print(f"{'='*60}")

        # Step 1: Generate images
        print(f"  Generating 1000 images to {gen_dir}...")
        os.makedirs(gen_dir, exist_ok=True)
        r = subprocess.run(
            [venv_python, "stylegan2-ada-pytorch/generate.py",
             "--network", pkl_path,
             "--seeds", "0-999",
             "--trunc", str(trunc),
             "--outdir", gen_dir],
            capture_output=True, text=True
        )
        if r.returncode != 0:
            print(f"  GENERATE FAILED: {r.stderr[-500:]}")
            results.append((kimg, trunc, None, "gen_failed"))
            continue

        # Step 2: Evaluate FID
        print(f"  Evaluating FID -> {out_dir}...")
        r = subprocess.run(
            [venv_python, "evaluate_fid.py",
             "--generated-dir", gen_dir,
             "--output-dir", out_dir],
            capture_output=True, text=True
        )
        if r.returncode != 0:
            print(f"  EVAL FAILED: {r.stderr[-500:]}")
            results.append((kimg, trunc, None, "eval_failed"))
            continue

        # Step 3: Read FID
        json_path = os.path.join(out_dir, "fid_metrics.json")
        fid = None
        if os.path.isfile(json_path):
            with open(json_path) as f:
                d = json.load(f)
                fid = d.get("fid")
            print(f"  FID = {fid:.4f}")
        else:
            print(f"  WARNING: no fid_metrics.json found")

        results.append((kimg, trunc, fid, "ok"))

# Summary
print("\n\n" + "="*60)
print("FID EVALUATION SUMMARY")
print("="*60)
print(f"{'kimg':>6}  {'trunc':>5}  {'FID':>10}  status")
print("-"*40)
for kimg, trunc, fid, status in results:
    fid_str = f"{fid:.4f}" if fid is not None else "N/A"
    print(f"{kimg:>6}  {trunc:>5}  {fid_str:>10}  {status}")

# Best
ok_results = [(k,t,f) for k,t,f,s in results if s=="ok"]
if ok_results:
    best = min(ok_results, key=lambda x: x[2])
    print(f"\nBest: kimg={best[0]} trunc={best[1]} FID={best[2]:.4f}")
