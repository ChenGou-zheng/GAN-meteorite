#!/usr/bin/env bash
# Parallel resize meteorite images to 1024, 512, 256, 128 at project root
# Usage: bash resize_all.sh

set -euo pipefail

SOURCE="./meteorite_centered"
VENV="source /opt/venv/bin/activate"

echo "=== Parallel resize meteorite images ==="
echo "Source: ${SOURCE}"
echo "Output: ./meteorite_1024, ./meteorite_512, ./meteorite_256, ./meteorite_128"
echo ""

${VENV}

python resize.py --source "${SOURCE}" --dest ./meteorite_1024 --size 1024 &
pid1024=$!

python resize.py --source "${SOURCE}" --dest ./meteorite_512  --size 512 &
pid512=$!

python resize.py --source "${SOURCE}" --dest ./meteorite_256  --size 256 &
pid256=$!

python resize.py --source "${SOURCE}" --dest ./meteorite_128  --size 128 &
pid128=$!

echo "Waiting for all resize jobs to finish..."
wait ${pid1024} ${pid512} ${pid256} ${pid128}

echo ""
echo "=== All resize jobs completed ==="
