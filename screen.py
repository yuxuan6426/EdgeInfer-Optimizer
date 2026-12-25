"""Rank a frozen grid three ways; keep full measurements and explicit rejection reasons."""
import json
import subprocess
import sys

import numpy as np
from onnxruntime.transformers.benchmark_helper import get_latency_result

from models import TOLERANCE
from native import olive_reference
from policy import p95, quality
from search import configurations, olive_metrics
from sources import CPU, OUT, feed, fingerprint, rows
from worker import BASE, device_status, key, model_path, session


def predict(kind, cfg, samples):
    sess = session(kind, cfg)
    values = [feed(kind, sess, x) for _, x, _ in samples]
    logits = np.vstack([sess.run(None, x)[0] for x in values])
    if logits.shape != (len(samples), 10 if kind == "image" else 2) or not np.isfinite(logits).all():
        raise ValueError("invalid classifier output")
    truth = [y for _, _, y in samples]
    hits = "".join("1" if good else "0" for good in (logits.argmax(1) == truth))
    return logits, hits, values[0]


def screen(kind):
    search = rows(kind)["search"]
    manifest = json.loads((OUT / "manifest.json").read_text())
    assert fingerprint(search) == manifest["splits"][kind]["search"]["sha256"]
    ref, ref_hits, _ = predict(kind, BASE, search)
    results = {}
    grid = list(configurations(["fp32", "rewrite", "int8"]))
    for cfg in grid:
        path = model_path(kind, cfg["variant"])
        logits, hits, first = predict(kind, cfg, search)
        equivalent = None
        if cfg["variant"] != "int8":
            np.testing.assert_allclose(logits, ref, **TOLERANCE[kind])
            equivalent = float(np.max(np.abs(logits - ref)))
        status = quality(ref_hits, hits)
        entry = results[key(cfg)] = dict(config=cfg, hits=hits, max_abs=equivalent,
                                         accuracy=hits.count("1") / len(hits), status=status)
        if status != "pass":
            print("REJECT", kind, key(cfg), entry["accuracy"], flush=True)
            continue
        # B1 is the native one-input average used by the tuning pass.
        # Save a second mean using the exact same timing stream as P95.
        native = olive_reference(kind, path, first, cfg, CPU)
        out = subprocess.check_output(
            [sys.executable, "worker.py", kind, json.dumps(cfg)], text=True, timeout=90)
        timing = json.loads(out.strip().splitlines()[-1])
        samples = timing["raw_ns"]
        tools = get_latency_result([n / 1e9 for n in samples], batch_size=1)
        metrics = olive_metrics(samples)
        assert abs(metrics["p95_ms"] - p95(samples) / 1e6) <= .0000051
        entry.update(status=device_status(timing), native_mean_ms=native, olive=metrics,
                     ort=tools, p95_ns=p95(samples), timing=timing)
        print("SCREEN", kind, key(cfg), entry["status"], hits.count("1"), len(hits),
              native, metrics, "rss_kib", timing["peak_rss_kib"], flush=True)
    eligible = [k for k, v in results.items() if v["status"] == "pass"]
    assert key(BASE) in eligible and len(eligible) >= 4
    ranking = sorted(eligible, key=lambda k: results[k]["p95_ns"])
    native = sorted(eligible, key=lambda k: results[k]["native_mean_ms"])
    means = sorted(eligible, key=lambda k: results[k]["olive"]["mean_ms"])
    finalists = [k for k in ranking if k != key(BASE)][:3]
    print("RANK", kind, "native_mean", native[0], "same_trace_mean", means[0],
          "p95", ranking[0], "finalists", finalists, flush=True)
    record = dict(task=kind, baseline=key(BASE), candidates=results, finalists=finalists,
                  by_native_mean=native, by_same_trace_mean=means, by_p95=ranking,
                  tolerance=TOLERANCE[kind])
    (OUT / f"{kind}-screen.json").write_text(json.dumps(record, allow_nan=False) + "\n")


if __name__ == "__main__":
    screen(sys.argv[1])
