#!/bin/sh
# Slice 6b: build cpp/wm_infer against ONNX Runtime 1.30.0 and run it 3 times on one pinned core.
# Usage: ORT_DIR=<headers root> [ORT_LIB=<dir with libonnxruntime>] scripts/slice6_cpp.sh  -> runs/slice6_cpp.json
set -e
cd "$(dirname "$0")/.."
cmake -S cpp -B cpp/build -DORT_DIR="$ORT_DIR" -DORT_LIB="${ORT_LIB:-$ORT_DIR/lib}" > /dev/null
cmake --build cpp/build -j 2 > /dev/null
for i in 1 2 3; do taskset -c 0 cpp/build/wm_infer runs/wm_real_mlp.onnx runs/slice6_ref.bin; done > runs/slice6_cpp.jsonl
python3 -c "
import json, platform
runs = [json.loads(l) for l in open('runs/slice6_cpp.jsonl')]
cpu = next((l.split(':', 1)[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name')), '?')
json.dump({'runs': runs, 'cpu': cpu, 'threads': 1, 'ort': '1.30.0'}, open('runs/slice6_cpp.json', 'w'), indent=1)
print(runs)"
rm runs/slice6_cpp.jsonl
