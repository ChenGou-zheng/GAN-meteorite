import subprocess
import sys
import glob
import os

def main():
    # Find the most recently modified snapshot pkl file
    runs_dir = "./training-runs"
    pkl_files = glob.glob(os.path.join(runs_dir, "*", "network-snapshot-*.pkl"))
    
    if not pkl_files:
        print("Error: No network snapshot found in ./training-runs")
        sys.exit(1)
        
    latest_pkl = max(pkl_files, key=os.path.getctime)
    print(f"Using latest network pickle: {latest_pkl}")
    
    cmd = [
        "/opt/venv/bin/python",
        "stylegan2-ada-pytorch/generate.py",
        f"--network={latest_pkl}",
        "--seeds=0-999",
        "--outdir=./generated_pictures",
        "--trunc=0.7"
    ]
    
    print("Starting generation with command:")
    print(" ".join(cmd))
    
    process = subprocess.Popen(cmd, stdout=sys.stdout, stderr=sys.stderr)
    process.communicate()
    
    if process.returncode != 0:
        print(f"Generation failed with return code {process.returncode}")
        sys.exit(process.returncode)
    else:
        print("Generation completed successfully!")

if __name__ == "__main__":
    main()
