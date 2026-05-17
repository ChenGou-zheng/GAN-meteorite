#!/bin/bash
cd "$(dirname "$0")/.."  # 切换到项目根目录, 这个只有在单级目录结构下才有效

source /opt/venv/bin/activate
exec python -u stylegan2-ada-pytorch/dataset_tool.py \
    --source=./meteorite \          # 输入：原始图片文件夹
    --dest=./meteorite_256.zip \    # 输出：1024×1024 的 zip
    --transform=center-crop \       # 中心裁剪为正方形
    --width=1024 --height=256        # 目标分辨率