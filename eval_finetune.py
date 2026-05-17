#!/usr/bin/env python3
"""Evaluate all fine-tune checkpoints (run1 + run2) at trunc=0.7."""
import subprocess, os, json

os.chdir("/root/hw/asst3")
venv_python = "/opt/venv/bin/python"

# (label, pkl_path, kimg_approx)
# Skip snapshot-000000 (initial resume = pre-existing checkpoint)
checkpoints = [
    # Run1: resume from 806, gamma=5, 600 kimg
    ("R1_000100", "training-runs/00003-meteorite_256-mirror-paper256-gamma5-kimg600-ada-resumecustom-fine/network-snapshot-000100.pkl", 906),
    ("R1_000201", "training-runs/00003-meteorite_256-mirror-paper256-gamma5-kimg600-ada-resumecustom-fine/network-snapshot-000201.pkl", 1007),
    ("R1_000302", "training-runs/00003-meteorite_256-mirror-paper256-gamma5-kimg600-ada-resumecustom-fine/network-snapshot-000302.pkl", 1108),
    ("R1_000403", "training-runs/00003-meteorite_256-mirror-paper256-gamma5-kimg600-ada-resumecustom-fine/network-snapshot-000403.pkl", 1209),
    ("R1_000504", "training-runs/00003-meteorite_256-mirror-paper256-gamma5-kimg600-ada-resumecustom-fine/network-snapshot-000504.pkl", 1310),
    # Run2: resume from 1008, gamma=3, 420 kimg
    ("R2_000100", "training-runs/00005-meteorite_256-mirror-paper256-gamma3-kimg420-ada-resumecustom-fine/network-snapshot-000100.pkl", 1108),
    ("R2_000201", "training-runs/00005-meteorite_256-mirror-paper256-gamma3-kimg420-ada-resumecustom-fine/network-snapshot-000201.pkl", 1209),
    ("R2_000302", "training-runs/00005-meteorite_256-mirror-paper256-gamma3-kimg420-ada-resumecustom-fine/network-snapshot-000302.pkl", 1310),
    ("R2_000403", "training-runs/00005-meteorite_256-mirror-paper256-gamma3-kimg420-ada-resumecustom-fine/network-snapshot-000403.pkl", 1411),
    ("R2_000420", "training-runs/00005-meteorite_256-mirror-paper256-gamma3-kimg420-ada-resumecustom-fine/network-snapshot-000420.pkl", 1428),
]

results = []
for label, pkl, kimg in checkpoints:
    gen_dir = f"./generated_pictures_finetune_{label}"
    out_dir = f"./evaluation_results_finetune_{label}"

    print(f"\n[{label}] kimg≈{kimg} trunc=0.7")
    # Generate
    os.makedirs(gen_dir, exist_ok=True)
    r = subprocess.run(
        [venv_python, "stylegan2-ada-pytorch/generate.py",
         "--network", pkl, "--seeds", "0-999", "--trunc", "0.7", "--outdir", gen_dir],
        capture_output=True, text=True
    )
    if r.returncode != 0:
        print(f"  GENERATE FAILED")
        results.append((label, kimg, None, "gen_failed"))
        continue

    # Evaluate
    r = subprocess.run(
        [venv_python, "evaluate_fid.py",
         "--generated-dir", gen_dir, "--output-dir", out_dir],
        capture_output=True, text=True
    )
    if r.returncode != 0:
        print(f"  EVAL FAILED")
        results.append((label, kimg, None, "eval_failed"))
        continue

    # Read FID
    json_path = os.path.join(out_dir, "fid_metrics.json")
    with open(json_path) as f:
        fid = json.load(f)["fid"]
    print(f"  FID = {fid:.4f}")
    results.append((label, kimg, fid, "ok"))

# Summary
print("\n" + "="*55)
print("FINE-TUNE FID SUMMARY (trunc=0.7)")
print("="*55)
print(f"{'Label':>10}  {'kimg':>6}  {'FID':>10}")
print("-"*35)
for label, kimg, fid, status in results:
    s = f"{fid:.4f}" if fid else "N/A"
    print(f"{label:>10}  {kimg:>6}  {s:>10}  {status}")

ok = [(l,k,f) for l,k,f,s in results if s=="ok"]
if ok:
    best = min(ok, key=lambda x: x[2])
    print(f"\nBest: {best[0]} kimg≈{best[1]} FID={best[2]:.4f}")
