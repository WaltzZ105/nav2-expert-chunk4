#!/usr/bin/env bash
set -euo pipefail
: "${NAV2_DATA:?set to the extracted archive directory}"
: "${NAV2_MODEL:?set to the local Qwen3.5-4B model directory}"
: "${NAV2_RUN:?set to a dedicated run directory}"
base=$(cd "$(dirname "$0")" && pwd)
release=$(cd "$NAV2_DATA/expert_reference_action_balanced_20261211" && pwd)
export EGG_MODEL=$(cd "$NAV2_MODEL" && pwd)
mkdir -p "$NAV2_RUN"
cd "$NAV2_RUN"
export PYTHONPATH="$base/src:$base/vendor${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
export NAV2_SIM_CONFIG="$base/eval/vln_r2r.yaml"
export NAV2_SIM_PYTHONPATH=${NAV2_SIM_PYTHONPATH:-}
export NAV2_SIM_LD_LIBRARY_PATH=${NAV2_SIM_LD_LIBRARY_PATH:-${LD_LIBRARY_PATH:-}}
: "${NAV2_SIM_PYTHON:?set to Habitat environment python}"
: "${NAV2_EVAL_SCENES:?set to licensed scene_datasets directory}"
: "${NAV2_EVAL_EPISODES:?set to VLN-CE R2R val_unseen.json.gz}"
test -x "$NAV2_SIM_PYTHON" && test -d "$NAV2_EVAL_SCENES" && test -s "$NAV2_EVAL_EPISODES" || exit 2
python -c 'import torch; assert torch.cuda.device_count()==2, "Expose exactly two GPUs"'
mkdir -p published logs
if [[ ! -s cache/READY.json ]]; then python "$base/src/egg4_prepare.py" "$release" cache; fi
cp "$base/config/"{episode_band.npy,probe-?.json} .
for micro in 128 64 32 16 8; do
  while true; do
    if [[ -s eval-ready.json ]]; then
      step=$(python -c 'import json;print(json.load(open("eval-ready.json"))["update"])')
      out=$(printf 'published/eval-%06d' "$step")
      python "$base/eval/run_h100.py" --checkpoint resume.pt --update "$step" --out "$out"
      if [[ -s published/COMPLETE.json ]]; then exit 0; fi
    fi
    log="logs/train-$(date +%s)-$micro.log"
    if python -m torch.distributed.run --standalone --nproc-per-node=2 "$base/src/train.py" \
        --work "$PWD" --release "$release" --model "$EGG_MODEL" --publish "$PWD/published" \
        --workers 4 --split "$micro" --yield-for-eval --eval-every 200 >"$log" 2>&1; then continue; fi
    tail -40 "$log"
    grep -Eiq 'CUDA out of memory|OutOfMemoryError|CUBLAS_STATUS_ALLOC_FAILED' "$log" || exit 1
    break
  done
done
exit 1
