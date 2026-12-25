"""Emit allowlisted evidence only. No pickle, traces, model data or environment dumps."""
from hashlib import sha256
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import platform
import re
import subprocess

from sources import OUT

PUBLIC = ["environment", "manifest", "audit", "replay"] + [
    task + "-" + part for task in ("image", "text")
    for part in ("graphs", "screen", "selection", "holdout")
]


def processor_name():
    # Linux on arm64 may expose implementer and part but no "model name".
    lines = Path("/proc/cpuinfo").read_text().splitlines()
    fields = {}
    for line in lines:
        k, sep, v = line.partition(":")
        if sep and v.strip():
            fields.setdefault(k.strip(), v.strip())
    if fields.get("model name"):
        return fields["model name"]
    try:
        out = subprocess.check_output(["lscpu"], text=True, timeout=5,
                                      env={**os.environ, "LC_ALL": "C"})
        for line in out.splitlines():
            k, _, v = line.partition(":")
            if k.strip() == "Model name" and v.strip() not in ("", "-"):
                return v.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    parts = [k + " " + fields[k] for k in ("CPU implementer", "CPU part") if k in fields]
    return platform.machine() + " " + (", ".join(parts) or "(model unavailable)")


def environment():
    cpu = processor_name()
    packages = ["numpy", "onnx", "onnxruntime", "olive-ai", "opentelemetry-sdk", "torch",
                "tokenizers", "transformers", "pyarrow"]
    versions = {name: metadata.version(name) for name in packages}
    info = dict(schema=1, arch=platform.machine(), cpu=cpu, logical=os.cpu_count(),
                affinity_count=len(os.sched_getaffinity(0)), kernel=platform.release(),
                python=platform.python_version(), dependencies=versions,
                revision=os.getenv("GITHUB_SHA", ""), run=os.getenv("GITHUB_RUN_ID", ""),
                attempt=os.getenv("GITHUB_RUN_ATTEMPT", ""),
                lock_sha256=sha256(Path("requirements-cpu.lock").read_bytes()).hexdigest())
    assert re.fullmatch(r"[a-f0-9]{40}|", info["revision"])
    assert all(not v or v.isdigit() for v in (info["run"], info["attempt"]))
    (OUT / "environment.json").write_text(json.dumps(info) + "\n")
    (OUT / "replay.json").write_bytes(Path("replay.json").read_bytes())
    print("ENVIRONMENT", json.dumps(info))


def export():
    # JSON only. The connector transports the records verbatim, with hashes
    # for a second remote worker to verify after publication.
    for name in PUBLIC:
        obj = json.loads((OUT / (name + ".json")).read_text())
        raw = json.dumps(obj, separators=(",", ":"), allow_nan=False)
        if re.search(r"(?i)authorization|/home/|/data/|secret|bearer |https?://|\S@\S|[?]token", raw):
            raise ValueError("unexpected field in " + name)
        (OUT / (name + ".json")).write_text(raw + "\n")
        if os.getenv("GITHUB_ACTIONS") == "true":
            for index in range(0, len(raw), 2200):
                print(f"PUBLIC {name} {index} {raw[index:index + 2200]}")
            print("SEALED", name, len(raw), sha256((raw + "\n").encode()).hexdigest())


if __name__ == "__main__":
    environment()
    export()
