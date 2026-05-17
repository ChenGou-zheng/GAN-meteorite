# Meteorite Generation

This project is to generate meteorite pictures and get a low FID score.
Your task is to optimize the FID score, fine tuning the parameter of StyleGAN2-ada-pytorch

# Files

- `meteorite/`: Raw images.
- `evaluate_fid.py`: Official script to evaluate FID, don't modify.
- `inception_v3_*`: Pretrained Inception V3 model to compute FID, don't modify..

# rules

- using venv: source /opt/venv/bin/activate
- ask for permission for every danger operation. e.g. `rm`