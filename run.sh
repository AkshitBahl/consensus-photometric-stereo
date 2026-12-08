#!/usr/bin/env bash
# Reproduce every result with one command:  bash run.sh
# Optional: bash run.sh --quick   (small sizes, ~1 minute smoke test)
set -e
cd "$(dirname "$0")"
python3 -m pip install -q -r requirements.txt
bash data/prepare_data.sh || echo "DiLiGenT not prepared: real-data experiments will be skipped."
python3 code/main.py "$@"
