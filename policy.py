"""The preregistered CPU decision rule. No model loading or search."""
from statistics import median

import numpy as np

WARMUP, N, ROUND_COUNT = 20, 200, 3
MIN_GAIN = .05


def p95(ts):
    return float(np.percentile(ts, 95, method="linear"))


def ort_rank(ts):
    return sorted(ts)[int(.95 * len(ts))]


def gains(rounds, quantile=p95, order=None):
    out = []
    for r in rounds:
        def take(key):
            return [t for t, first in zip(r[key], r["order"]) if order is None or first == order]
        a, b = quantile(take("a")), quantile(take("b"))
        out.append((a - b) / a)
    return out


def fast(g):
    return min(g) > 0 and median(g) >= MIN_GAIN


def paired_decision(aa, ab):
    """A single attempt. An uncertain attempt warrants a fresh, larger attempt."""
    for group in (aa, ab):
        if not group or len(group) != ROUND_COUNT:
            return "insufficient", "round-count"
        for r in group:
            if (r.get("warmup", 0) < WARMUP or len(r["a"]) < N
                    or len(r["a"]) != len(r["b"]) or len(r["a"]) != len(r["order"])
                    or r["order"].count("a") != len(r["a"]) // 2
                    or r["order"].count("b") != len(r["a"]) // 2
                    or any(not np.isfinite(t) or t <= 0 for t in r["a"] + r["b"])):
                return "insufficient", "invalid-pair"
    score = gains(ab)
    if fast(score) != fast(gains(ab, ort_rank)):
        return "insufficient", "percentile-conflict"
    if not fast(score):
        return "keep_fp32", "p95"
    if abs(median(gains(aa))) >= median(score):
        return "insufficient", "control-drift"
    if min(median(gains(ab, order=o)) for o in ("a", "b")) <= 0:
        return "insufficient", "order-reversal"
    return "recommend", "stable-p95"


def quality(ref, candidate):
    if not ref or not candidate or len(ref) != len(candidate):
        return "insufficient"
    if set(ref + candidate) - {"0", "1"}:
        return "insufficient"
    # Compare integers so a loss of exactly one percentage point passes.
    if 100 * (ref.count("1") - candidate.count("1")) > len(ref):
        return "keep_fp32"
    return "pass"
