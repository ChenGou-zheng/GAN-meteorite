#!/usr/bin/env python3
"""Launch FID experiments and 256 training in background subprocesses."""
import subprocess, os, sys

os.chdir("/root/hw/asst3")
env = os.environ.copy()
venv_python = "/opt/venv/bin/python"

def launch(name, cmd, logfile):
    with open(logfile, "w") as f:
        proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
    print(f"[+] {name} PID={proc.pid} log={logfile}")
    return proc

# Task 2+3: FID experiments
fid_proc = launch(
    "FID-experiments",
    ["/bin/bash", "run_fid_experiments.sh"],
    "./tmp/fid_experiments_output.log",
)

# Task 4: 256 training
train_proc = launch(
    "Train-256",
    [venv_python, "stylegan2-ada-pytorch/train.py",
     "--outdir=./training-runs", "--data=./meteorite_256",
     "--cfg=paper256", "--gamma=10", "--kimg=1500",
     "--aug=ada", "--mirror=1", "--metrics=none", "--snap=50"],
    "./tmp/training_256_output.log",
)

print(f"\nBoth launched. FID: {fid_proc.pid}, Train: {train_proc.pid}")
print(f"Logs: ./tmp/fid_experiments_output.log ./tmp/training_256_output.log")
sys.exit(0)
