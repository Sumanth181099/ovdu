#!/usr/bin/env bash
set -euo pipefail

if (( $# < 1 )); then
    echo "Usage: bash $0 OUTPUT_DIR [additional Python options]" >&2
    exit 2
fi
output_dir=$1
shift
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

for domain in art_painting cartoon photo sketch; do
    "${PYTHON:-python}" "$script_dir/../preference_unlearning.py" \
        --output-dir "$output_dir" \
        --dataset pacs --model ViT-B-16-quickgelu --shots 8 --epochs 10 \
        --batch-size 64 --lr 1e-5 --weight-decay 0.01 \
        --forget-domain "$domain" --class-fraction 0.25 0.5 0.75 1.0 "$@"
done
