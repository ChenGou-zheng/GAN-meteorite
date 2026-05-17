RES=${1:-256}  # 默认256，使用时传参如 ./script.sh 512
source /opt/venv/bin/activate && python -c "
import zipfile, io, os
from PIL import Image
z = zipfile.ZipFile('meteorite.zip')
os.makedirs('data/meteorite_$RES', exist_ok=True)
files = [n for n in z.namelist() if n.endswith(('.jpg','.png','.jpeg'))]
for i, name in enumerate(files):
    img = Image.open(io.BytesIO(z.read(name)))
    img = img.resize(($RES,$RES), Image.LANCZOS)
    img.save(f'data/meteorite_$RES/img{i:08d}.png','PNG')
    if i % 500 == 0: print(f'  {i}/{len(files)}')
print(f'Done: {len(files)} images')
"
