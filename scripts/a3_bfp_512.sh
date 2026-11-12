#!/usr/bin/env bash
# A3 shared-exponent INT8 program (bfp) for the true-512 final student:
# PTQ export, distillation QAT, full-split acceptance, tests.
# See docs/results/a3_bfp_int8_512.md.  Run from the repo root:
#
#   bash scripts/a3_bfp_512.sh            # frame_bits=16 (accepted)
#   FRAME_BITS=8 bash scripts/a3_bfp_512.sh   # single-byte FrameNet variant
#
set -euo pipefail
PY=${PY:-.venv/Scripts/python.exe}
FB=${FRAME_BITS:-16}
FLOAT=runs/a2p_512_final/best.pth
PTQ=runs/a2p_512_bfp_ptq_f${FB}
QAT=runs/a2p_512_bfp_qat_f${FB}_C

# --- PTQ (calibration: train clips minus the 5 % hold-out) -----------------
$PY -m nru.bfp --checkpoint $FLOAT --out $PTQ \
  --data-root data/pool512 --resolution 512 --frame-bits $FB --g-in 8 --g-hid 16

# --- QAT: pure float-teacher distillation, scales frozen from the float model
$PY -m nru.bfp_qat --checkpoint $FLOAT --out $QAT \
  --data-root data/pool512 --resolution 512 --frame-bits $FB --g-in 8 --g-hid 16 \
  --steps 1500 --lr 1e-4 --batch-size 8 --val-frames 64 --val-every 100 --log-every 100 \
  --scope decoder tables frame --lr-mult tables=10 --mix 0.5

# --- full-split acceptance (same protocol as scripts/a3_512_export.sh) ------
for art in $QAT/int8_best $PTQ; do
  for split in combo_test mocap_test; do
    if [ "$split" = combo_test ]; then frames=1200; else frames=600; fi
    $PY -m nru.evaluate_int --int8 $art --float-checkpoint $FLOAT \
      --split "$split" --data-root data/pool512 --resolution 512 \
      --max-samples "$frames" --ssim-samples 128 --compare-frames 8 --num-grids 0 \
      --batch-size 4 --device cuda --int-device cuda \
      --out "$art/eval_${split}_${frames}"
  done
done

$PY -m pytest -q
