"""Fresh sessions for paired tail tests. Freeze selection before using holdout labels."""
import json
import random
import sys

import numpy as np
from onnxruntime.transformers.benchmark_helper import get_latency_result
from statistics import median

from models import TOLERANCE
from policy import N, ROUND_COUNT, WARMUP, gains, paired_decision, quality
from screen import predict
from search import olive_metrics
from sources import OUT, SEED, feed, fingerprint, rows
from worker import BASE, forward, key, session


def timings(kind, cfg, data, n):
    rounds = []
    for i in range(ROUND_COUNT):
        # Same input and order schedule for every configuration and its control.
        seed = SEED + n + i
        rng = random.Random(seed)
        sessions = {"a": session(kind, BASE), "b": session(kind, cfg)}
        ids = rng.sample(range(len(data)), n + WARMUP)
        inputs = [feed(kind, sessions["a"], data[j][1]) for j in ids]
        order = ["a", "b"] * (n // 2)
        rng.shuffle(order)
        record = dict(seed=seed, order="".join(order), warmup=WARMUP, a=[], b=[])
        for sample in inputs[:WARMUP]:
            for sess in sessions.values():
                sess.run(None, sample)
        del sess
        for first, sample in zip(order, inputs[WARMUP:]):
            for side in ("ab" if first == "a" else "ba"):
                elapsed, _ = forward(sessions[side], sample)
                record[side].append(elapsed)
        del sessions
        for side in "ab":
            t = record[side]
            record[side + "_olive"] = olive_metrics(t)
            record[side + "_ort"] = get_latency_result([x / 1e9 for x in t], 1)
        rounds.append(record)
    return rounds


def paired(kind, results, search):
    controls, tested = {}, {}
    for name in results["finalists"]:
        cfg = results["candidates"][name]["config"]
        attempts = []
        for n in (N, 2 * N):
            if n not in controls:
                controls[n] = timings(kind, BASE, search, n)
                print("CONTROL", kind, n, gains(controls[n]), flush=True)
            trials = timings(kind, cfg, search, n)
            status, reason = paired_decision(controls[n], trials)
            effect = gains(trials)
            attempts.append(dict(count=n, rounds=trials, decision=status,
                                 reason=reason, gains=effect))
            print("PAIR", kind, name, n, status, reason, effect, flush=True)
            if status != "insufficient":
                break
        tested[name] = attempts
    eligible = [k for k, v in tested.items() if v[-1]["decision"] == "recommend"]
    pick = max(eligible, key=lambda k: median(tested[k][-1]["gains"]), default=key(BASE))
    return dict(controls=controls, tested=tested, frozen=pick)


def check_holdout(kind, results, choice, samples):
    # Reference precision checks are always reported, even if FP32 wins.
    # Observations made here never feed back into the grid or the ranking.
    canonical = [key({**BASE, "variant": v}) for v in ("fp32", "rewrite", "int8")]
    ref, ref_hits, _ = predict(kind, BASE, samples)
    checked = {}
    for name in dict.fromkeys(canonical + [choice]):
        cfg = results["candidates"][name]["config"]
        outputs, hits, _ = predict(kind, cfg, samples)
        if cfg["variant"] != "int8":
            np.testing.assert_allclose(outputs, ref, **TOLERANCE[kind])
        checked[name] = dict(hits=hits, correct=hits.count("1"), n=len(samples),
                             quality=quality(ref_hits, hits),
                             max_abs=float(np.max(np.abs(outputs - ref))))
        print("HOLDOUT", kind, name, checked[name]["correct"], len(samples),
              checked[name]["quality"], flush=True)
    return checked


def confirm(kind):
    results = json.loads((OUT / f"{kind}-screen.json").read_text())
    parts = rows(kind)
    splits = json.loads((OUT / "manifest.json").read_text())["splits"][kind]
    for part, data in parts.items():
        assert fingerprint(data) == splits[part]["sha256"]
    decision = paired(kind, results, parts["search"])
    frozen = decision["frozen"]
    (OUT / f"{kind}-selection.json").write_text(json.dumps(decision) + "\n")
    holdout = check_holdout(kind, results, frozen, parts["holdout"])
    winner = frozen if holdout[frozen]["quality"] == "pass" else key(BASE)
    print("WINNER", kind, winner, "pre-holdout", frozen, flush=True)
    (OUT / f"{kind}-holdout.json").write_text(json.dumps({
        "checked": holdout, "winner": winner}, allow_nan=False) + "\n")


if __name__ == "__main__":
    confirm(sys.argv[1])
