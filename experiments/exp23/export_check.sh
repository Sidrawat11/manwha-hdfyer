#!/usr/bin/env bash
# Exp 23: a QAT checkpoint through HDFyer-Mobile's exact INT8 path (the steps 1-3 of its bench/qat_after.sh), and the
# check that it is whole on the NPU: 74/74 ops, 1 partition, at all three app shapes. Laptop only, no tablet.
#
#   experiments/exp23/export_check.sh outputs/exp23/smoke/final/qat_best.pt [name=hdfyer-2x-s-qatfin-smoke]
#
# The name keeps these files apart from the shipped QAT models (hdfyer-2x-s-qat_*, which HDFyer Reader bundles):
# 1. v2raw FP32 at 384 x 720/800/876 from the folded QAT weights      (export/export_tflite.py --folded-state)
# 2. static INT8, calibrated on the same 100 training pages as M4/M5  (export/quantize_int8.py --variant v2raw)
# 3. AOT compile for MT6989                                            (export/compile_npu.py)
# Logs go to outputs/exp23/export/<name>/.
set -euo pipefail
ckpt="$(realpath "${1:?the qat_best.pt}")"; name="${2:-hdfyer-2x-s-qatfin-smoke}"
here="$(cd "$(dirname "$0")" && pwd)"; repo="$(cd "$here/../.." && pwd)"
mobile="${HDFYER_MOBILE:-$HOME/HDFyer-Mobile}"
[ "$name" != "hdfyer-2x-s-qat" ] || { echo "refusing to overwrite the shipped QAT models (hdfyer-2x-s-qat)" >&2; exit 2; }
py="$mobile/venv/bin/python"; shapes=(384x720 384x800 384x876)
logs="$repo/outputs/exp23/export/$name"; mkdir -p "$logs"
cd "$mobile"
echo "[1/3] export v2raw FP32 (${shapes[*]})"
(ulimit -v 64000000; "$py" export/export_tflite.py --variants v2raw --shapes "${shapes[@]}" --folded-state "$ckpt" --name "$name") 2>&1 \
  | grep -E "^(loaded|  hdfyer|wrote|Traceback|.*Error)" | tee "$logs/export.log"
echo "[2/3] static INT8 (100 training pages)"
(ulimit -v 64000000; "$py" export/quantize_int8.py --variant v2raw --name "$name" --pages 100 --shapes "${shapes[@]}") 2>&1 \
  | tr '\r' '\n' | grep -E "MB in|pages from|Traceback|Error" | tee "$logs/quantize.log"
echo "[3/3] AOT compile for MT6989"
(ulimit -v 64000000; "$py" export/compile_npu.py --variant v2raw --name "$name" --shapes "${shapes[@]}") 2>&1 \
  | tr '\r' '\n' | grep -E "OK in|FAILED|->|compiled|failed|Error" | tee "$logs/compile.log"
whole=$(grep -cE "fully compiled:[[:space:]]+74 / 74 ops offloaded to 1 partitions" "$logs/compile.log" || true)
[ "$whole" = 3 ] || { echo "NOT WHOLE ON THE NPU ($whole of 3 shapes): see $logs/compile.log" >&2; exit 1; }
echo "whole on the NPU at all 3 shapes: 74/74 ops, 1 partition (logs: $logs)"
