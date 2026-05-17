#!/usr/bin/env python3
"""Generate multi-step datasets then launch FID experiments."""
import subprocess, os, sys

os.chdir("/root/hw/asst3")
venv_python = "/opt/venv/bin/python"
env = os.environ.copy()

# Step 1: Generate multi-step datasets
print("[+] Generating multi-step datasets...")
with open("./tmp/generate_multistep.log", "w") as f:
    p = subprocess.run(
        [venv_python, "generate_multistep.py"],
        stdout=f, stderr=subprocess.STDOUT, env=env
    )
print(f"    Done, exit code={p.returncode}")

# Step 2: Launch FID experiments
print("[+] Launching FID experiments...")
with open("./tmp/fid_experiments_output.log", "w") as f:
    fid_proc = subprocess.Popen(
        ["/bin/bash", "run_fid_experiments.sh"],
        stdout=f, stderr=subprocess.STDOUT, env=env
    )
print(f"    FID PID={fid_proc.pid}")
print("[+] Waiting for FID experiments...")
fid_proc.wait()
print("[+] FID experiments done.")
