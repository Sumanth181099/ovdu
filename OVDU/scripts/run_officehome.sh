#!/usr/bin/env bash
set -euo pipefail

if (( $# < 2 )); then
    echo "Usage: bash $0 DATA_ROOT OUTPUT_DIR [additional Python options]" >&2
    exit 2
fi
data_root=$1
output_dir=$2
shift 2
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

for domain in art clipart product real_world; do
    "${PYTHON:-python}" "$script_dir/../preference_unlearning.py" \
        --data-root "$data_root" --output-dir "$output_dir" \
        --dataset officehome --model ViT-B-16-quickgelu --shots 8 --epochs 10 \
        --batch-size 64 --lr 1e-5 --weight-decay 0.01 \
        --forget-domain "$domain" --class-fraction 0.25 0.5 0.75 1.0 "$@"
done
