#!/bin/bash

# 并行执行 4 个脚本
./scripts/image_resize.sh 128 &
./scripts/image_resize.sh 256 &
./scripts/image_resize.sh 512 &
./scripts/image_resize.sh 1024 &

# 等待所有后台任务完成
wait

echo "所有脚本执行完毕"