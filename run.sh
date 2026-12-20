#!/usr/bin/env bash
# Reproduce every result with one command:  bash run.sh
# Optional: bash run.sh --quick   (small sizes, ~1 minute smoke test)
# Windows (no bash): run.bat   or   py run.py
# run.py makes a private Python environment in .venv/, installs requirements.txt,
# unpacks data/DiLiGenT.zip if present, then runs code/main.py with your options.
# Outputs: results/full/ (or results/quick/). The submitted results in
# results/metrics.csv and results/figures/ are never overwritten.
set -e
cd "$(dirname "$0")"
python3 run.py "$@"
