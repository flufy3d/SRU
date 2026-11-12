#!/usr/bin/env bash
# A3 stage-2 reproduction for the true-512 final student.
#
# Accepted artifact: decoder+FiLM QAT with a pure float-teacher distillation
# (800 steps, val-best checkpoint exported).  Scales are frozen; the export is
# the same mixed-precision INT8-weight / INT16-activation program as the PTQ
# artifact.  Run from the repo root:
#
#   bash scripts/a3_512_export.sh
#
set -euo pipefail
PY=.venv/Scripts/python.exe

# --- accepted QAT run -------------------------------------------------------
$PY -m nru.qat \
  --checkpoint runs/a2p_512_final/best.pth \
  --out runs/a2p_512_qat2_distill/qat_model.pth \
  --data-root data/pool512 --resolution 512 \
  --steps 800 --batch-size 8 --lr 5e-4 --min-lr-ratio 0.05 \
  --distill-weight 1.0 --mse-weight 0 --l1-weight 0 --bce-weight 0 \
  --act-per-channel char scene feat film --table-per-channel char scene \
  --dyn-table-dynamic --renderer-int16 --train-scope decoder \
  --val-frames 192 --val-every 200 --log-every 100 --device cuda

# Export the val-selected (best) checkpoint through the frozen-scale path.
$PY -c "from nru.qat import export_qat_checkpoint; \
export_qat_checkpoint('runs/a2p_512_qat2_distill/qat_best.pth', \
'runs/a2p_512_qat2_distill/int8_qat_best', resolution=(512, 512))"

# --- full-split acceptance --------------------------------------------------
for split in combo_test mocap_test; do
  if [ "$split" = combo_test ]; then frames=1200; else frames=600; fi
  $PY -m nru.evaluate_int \
    --int8 runs/a2p_512_qat2_distill/int8_qat_best \
    --float-checkpoint runs/a2p_512_final/best.pth \
    --split "$split" --data-root data/pool512 --resolution 512 \
    --max-samples "$frames" --ssim-samples 128 \
    --compare-frames 8 --num-grids 0 \
    --device cuda --int-device cuda \
    --out "runs/a2p_512_qat2_distill/int8_qat_best/eval_${split}"
done

$PY -m pytest -q

# --- pure-INT8 / PTQ reference (optional) ----------------------------------
# Replace the QAT block above with:
# $PY -m nru.quantize --checkpoint runs/a2p_512_final/best.pth \
#   --out runs/a2p_512_qat_final/int8 --data-root data/pool512 --resolution 512 \
#   --calib-split train --calib-samples 256 --calib-batch-size 8 \
#   --calib-sample-mode random --calib-percentile 99.99 \
#   --act-per-channel char scene feat film --table-per-channel char scene \
#   --dyn-table-dynamic --renderer-int16 --device cuda
