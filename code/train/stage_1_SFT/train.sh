#!/usr/bin/env bash
# Train the student on the public Main training split.
set -euo pipefail
base=$(realpath "${1:?Usage: train.sh LOCAL_BACKBONE WORK_DIRECTORY}")
work=$(realpath "${2:?Supply the directory containing prepared/}")
here=$(cd "$(dirname "$0")" && pwd)
if [[ -e "$work/sft-merged" ]]; then echo "Export already exists: $work/sft-merged" >&2; exit 1; fi
llamafactory-cli train "$here/../supervised.yaml" "model_name_or_path=$base" \
  "dataset_dir=$work/prepared" dataset=sft "output_dir=$work/sft-adapter" \
  learning_rate=1e-4 gradient_accumulation_steps=16 resize_vocab=true \
  init_special_tokens=desc_init "new_special_tokens_config=$here/special_tokens.yaml"
python "$here/merge.py" "$base" "$work/sft-adapter" "$work/sft-merged"
