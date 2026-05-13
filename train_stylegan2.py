import subprocess
import sys
import os
import torch

def main():
    torch_lib = os.path.join(os.path.dirname(torch.__file__), 'lib')
    env = os.environ.copy()
    env["CUDA_HOME"] = "/usr/local/cuda-12.8"
    env["LD_LIBRARY_PATH"] = f"{torch_lib}:{env.get('LD_LIBRARY_PATH', '')}"

    cmd = [
        "/opt/venv/bin/python",
        "stylegan2-ada-pytorch/train.py",
        "--outdir=./training-runs",
        "--data=./meteorite.zip",
        "--gpus=1",
        "--cfg=stylegan2",
        "--aug=ada",
        "--mirror=1",
        "--batch=4",
        "--gamma=10",
        "--kimg=5000",
        "--snap=50",
    ]

    print("Starting StyleGAN2-ADA training with command:")
    print(" ".join(cmd))
    print(f"CUDA_HOME={env['CUDA_HOME']}")
    print(f"LD_LIBRARY_PATH={env['LD_LIBRARY_PATH']}")

    process = subprocess.Popen(cmd, env=env)
    process.communicate()

    if process.returncode != 0:
        print(f"Training failed with return code {process.returncode}")
        sys.exit(process.returncode)
    else:
        print("Training completed successfully!")

if __name__ == "__main__":
    main()

if __name__ == "__main__":
    main()
