#!/usr/bin/env bash
# Run one documented HierText stage from any checkout of this repository.
set -euo pipefail

if [[ $# != 3 ]]; then
  echo "Usage: bash tools/reproduce_hiertext.sh STAGE CHECKPOINT NEW_OUTPUT" >&2
  echo "Stages: train-td06-6k, train-supervised-6k, train-td06-20k, train-supervised-20k, train-ratio12, eval" >&2
  exit 2
fi

stage=$1
checkpoint=$(realpath -e -- "$2")
output=$(realpath -m -- "$3")
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd -- "$repo"
python_bin=${SEMIETS_PYTHON:-python}
config_dir=configs/R_50/HierText/SemiETS
flags=()
overrides=()

case "$stage" in
  train-td06-6k)
    config=tile_aware_td06
    overrides=(SSL.SPLIT_BACKWARD True SSL.CLEAR_CUDA_CACHE_AT_WARMUP True)
    ;;
  train-supervised-6k) config=tile_aware_supervised ;;
  train-td06-20k) config=tile_aware_td06_20k_resume; flags=(--resume) ;;
  train-supervised-20k) config=tile_aware_supervised_20k_resume; flags=(--resume) ;;
  train-ratio12) config=tile_aware_td06_ratio12_20k_resume; flags=(--resume) ;;
  eval) config=tile_aware_td06_ratio12_20k_resume; flags=(--eval-only) ;;
  *) echo "Unknown stage: $stage" >&2; exit 2 ;;
esac

if [[ ! -f "$checkpoint" || -e "$output" || -L "$output" ]]; then
  echo "Expected a checkpoint file and a new output directory" >&2
  exit 1
fi
sha256sum --check docs/semiets_hiertext/METADATA.sha256
"$python_bin" -c 'import torch; x = torch.ones(1, device="cuda"); torch.cuda.synchronize(); assert x.item() == 1'
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-max_split_size_mb:128}

if [[ "$stage" == train* ]]; then
  overrides+=(DATASETS.TEST '()')
fi

mkdir -p -- "$(dirname -- "$output")"
mkdir -- "$output"
if [[ "${flags[*]}" == --resume ]]; then
  # Detectron2 restores optimizer, scheduler and nominal iteration from this marker.
  printf '%s\n' "$checkpoint" > "$output/last_checkpoint"
fi

"$python_bin" -u tools/train_semi.py \
  --config-file "$config_dir/SemiETS_0.5s_${config}.yaml" \
  --num-gpus 1 "${flags[@]}" \
  MODEL.WEIGHTS "$checkpoint" OUTPUT_DIR "$output" "${overrides[@]}" \
  2>&1 | tee "$output/console.log"
