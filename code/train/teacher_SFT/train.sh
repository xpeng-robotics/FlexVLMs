#!/usr/bin/env bash
# Fine-tune a copy of the Stage 1 student on the privileged teacher examples.
set -euo pipefail
work=$(realpath "${1:?Usage: train.sh WORK_DIRECTORY}")
here=$(cd "$(dirname "$0")" && pwd)
if [[ -e "$work/teacher-merged" ]]; then echo "Export already exists: $work/teacher-merged" >&2; exit 1; fi
if [[ ! -f "$work/prepared/teacher.json" ]]; then
  echo "Teacher training needs teacher.json. Prepare the data with --teacher-file." >&2
  exit 1
fi
llamafactory-cli train "$here/../supervised.yaml" "model_name_or_path=$work/sft-merged" \
  "dataset_dir=$work/prepared" dataset=teacher "output_dir=$work/teacher-adapter" \
  learning_rate=5e-5 gradient_accumulation_steps=32
python "$here/merge.py" "$work/sft-merged" "$work/teacher-adapter" "$work/teacher-merged"
