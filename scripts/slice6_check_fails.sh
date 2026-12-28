#!/bin/sh
# After slice6_cpp.sh: wm_infer must exit 1 when one reference value is off by 1 deg, and when one is NaN.
set -e
cd "$(dirname "$0")/.."
tmp=$(mktemp -d); trap 'rm -r "$tmp"' EXIT
for bad in 1 nan; do
  python3 -c "
import array, sys
ref = array.array('f', open('runs/slice6_ref.bin', 'rb').read())
ref[7 * 18 + 12] += float(sys.argv[1])     # row 7, first predicted joint
open(sys.argv[2], 'wb').write(ref.tobytes())" "$bad" "$tmp/ref.bin"
  rc=0; "${WM_INFER:-cpp/build/wm_infer}" runs/wm_real_mlp.onnx "$tmp/ref.bin" || rc=$?
  [ "$rc" = 1 ] || { echo "reference off by $bad: exit $rc, expected 1"; exit 1; }
done
