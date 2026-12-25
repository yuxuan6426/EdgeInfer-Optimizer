#!/usr/bin/env bash
# Short batch-job preflight for hosted Python 3.10 or 3.11 Linux containers.
# Supply the expected Git revision if the host preserves .git.
set -euo pipefail
export PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1
test -d /data
if [[ -d .git ]]; then
    test -n "${1:-}"
    test "$(git rev-parse HEAD)" = "$1"
fi
# Also verify the individual program in hosts which export a source snapshot.
python - <<'PY'
from pathlib import Path
import hashlib
import platform
data = Path("smoke.py").read_bytes()
assert hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() == "51f4cedd88536b50d991e0af5c60ceb11a8f2563"
print("Source verified", platform.python_version(), platform.machine())
PY
deps="$(mktemp -d)"
timeout 145s python -m pip install --quiet --target "$deps" --only-binary=:all: --retries 1 --timeout 20 numpy==1.26.4 onnxruntime==1.23.2
PYTHONPATH="$deps" timeout 30s python smoke.py
target="/data/edgeinfer/smoke-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$target"
cp smoke.json "$target/smoke.json"
cmp smoke.json "$target/smoke.json"
printf 'Verified output in %s\n' "$target"
