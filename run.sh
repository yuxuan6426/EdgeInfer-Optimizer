#!/usr/bin/env bash
# Run in a clean, isolated remote Linux CPU environment with requirements installed.
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
export TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=6426 PYTHONUNBUFFERED=1
export HF_HUB_DISABLE_TELEMETRY=1 OLIVE_DISABLE_TELEMETRY=1
timeout 40s python smoke.py
timeout 90s python replay.py
timeout 40s python regression.py
timeout 60s python search.py
timeout 300s python sources.py
for task in image text; do
    echo "Building and screening $task"
    timeout 160s python models.py "$task"
    timeout 600s python screen.py "$task"
    timeout 780s python confirm.py "$task"
done
timeout 40s python review.py
timeout 40s python evidence.py
timeout 40s python report.py
timeout 10s python tools/summary.py
