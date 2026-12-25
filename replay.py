"""Replay pinned, public measurements without executing third-party project code."""
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np

BATCHES = (
    "johnquevedo/cpu-gpu-inference-tuning/71d7c3fafe424ca12ab68cbcffd0eff83ab4d793"
    "/benchmarks/final-evidence.json"
)
PRECISIONS = (
    "JafarBanar/mini-ai-deploy-pipeline/d41db345240af25d5eac5d8fd4259dc9b10c0a9e"
    "/artifacts/precision_matrix.json"
)


def fetch(path, oid):
    with urlopen("https://raw.githubusercontent.com/" + path, timeout=25) as response:
        raw = response.read(16 << 20)
    identity = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
    if identity != oid:
        raise ValueError("Unexpected source blob for " + path)
    return json.loads(raw)


def replay():
    data = fetch(BATCHES, "ef2abae682cb7204455d5d93ef7121850e5ca7c4")
    batch = data["comparisons"][0]["baseline"]
    times = batch["batch_timings_ms"]
    reported = batch["p95_batch_latency_ms"]
    methods = ("linear", "nearest", "higher", "lower", "midpoint")
    p95 = {m: float(np.percentile(times, 95, method=m)) for m in methods}
    matches = [k for k, v in p95.items() if abs(v - reported) < 1e-8]
    print("BATCH", len(times), batch["config"]["batch_size"], reported, p95, flush=True)
    assert batch["config"]["batch_size"] == 1 and matches
    table = fetch(PRECISIONS, "71ae3a20af373c98befbfcb7ad3ef1498a3dec39")
    cells = {c["precision"]: c for c in table["cells"] if c["available"]}
    fp, q = cells["fp32"], cells["int8-static"]
    loss = 100 * (fp["accuracy"]["onnx_acc"] - q["accuracy"]["onnx_acc"])
    assert q["model_size_bytes"] < fp["model_size_bytes"]
    assert loss > 1 and q["latency_ms"]["p95"] > fp["latency_ms"]["p95"]
    # The rank rule in ORT v1.24.4 perftest and NumPy linear can disagree.
    example = [9.] * 190 + [15.] * 10
    linear = float(np.percentile(example, 95, method="linear"))
    rank = sorted(example)[int(.95 * len(example))]
    assert linear < .95 * 10 < rank
    return {
        "source_batch": {"file": BATCHES, "n": len(times), "batch": 1,
                         "reported_ms": reported, "matching_methods": matches,
                         "linear_ms": p95["linear"], "eligible_for_release": False},
        "source_matrix": {"file": PRECISIONS, "dataset": table["dataset"],
                          "top1_loss_pp": loss, "static_p95_ms": q["latency_ms"]["p95"],
                          "fp32_p95_ms": fp["latency_ms"]["p95"], "decision": "keep_fp32"},
        "constructed": {"baseline_ms": 10, "n": 200, "linear_ms": linear,
                        "ort_rank_ms": rank, "decision": "collect_more"},
    }


if __name__ == "__main__":
    results = json.dumps(replay(), sort_keys=True, allow_nan=False)
    print("REPLAY", results)
    Path("replay.json").write_text(results + "\n", encoding="utf-8")
