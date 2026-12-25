"""Standard-library regression test of published records, independent of model code."""
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import median, quantiles
import sys

if not __debug__:
    raise RuntimeError("audit checks require Python assertions")


def read(folder, name):
    return json.loads((folder / (name + ".json")).read_text(encoding="utf-8"))


def pct(times):
    assert all(type(t) is int and t > 0 for t in times)
    return quantiles(times, n=100, method="inclusive")[94]


def correct(bits, n):
    assert len(bits) == n and not (set(bits) - set("01"))
    return bits.count("1")


def compare(group, size):
    assert len(group) == 3 and len({r["seed"] for r in group}) == 3
    effects = [[], [], [], []]
    for i, r in enumerate(group):
        assert r["seed"] == 6426 + size + i
        assert r["warmup"] == 20 and len(r["order"]) == size
        for side in "ab":
            assert len(r[side]) == size and r["order"].count(side) == size // 2
            ms = pct(r[side]) / 1e6
            assert abs(r[side + "_olive"]["p95_ms"] - ms) < .0000051
            assert abs(float(r[side + "_ort"]["latency_95_percentile"]) - ms) < .005001
        for j, first in enumerate((None, None, "a", "b")):
            q = []
            for side in "ab":
                t = [x for x, order in zip(r[side], r["order"]) if not first or first == order]
                q.append(sorted(t)[size * 95 // 100] if j == 1 else pct(t))
            effects[j].append(1.0 - q[1] / q[0])
    return effects


def passes(values):
    return all(v > 0 for v in values) and median(values) >= .05 - 1e-14


def review(folder, task):
    manifest = read(folder, "manifest")
    splits = manifest["splits"][task]
    assert splits["search"]["sha256"] != splits["holdout"]["sha256"]
    g = read(folder, task + "-graphs")
    assert g["fp32"]["ops"] != g["rewrite"]["ops"]
    assert g["fp32"]["sha256"] == manifest["files"][task + ".onnx"]["sha256"]
    assert g["int8"]["ops"]["QuantizeLinear" if task == "image" else "MatMulInteger"] > 0
    s = read(folder, task + "-screen")
    candidates = s["candidates"]
    expected_grid = {f"{v}-t{t}-g{l}" for v in ("fp32", "rewrite", "int8")
                     for t in (1, 2) for l in (1, 99)}
    assert set(candidates) == expected_grid
    base = s["baseline"]
    assert base == "fp32-t1-g99"
    n = splits["search"]["count"]
    truth = correct(candidates[base]["hits"], n)
    scores = {}
    for name, row in candidates.items():
        c = row["config"]
        assert name == f'{c["variant"]}-t{c["threads"]}-g{c["level"]}'
        count = correct(row["hits"], n)
        assert isclose(count / n, row["accuracy"])
        if (truth - count) * 100 > n:
            assert row["status"] == "keep_fp32"
            continue
        assert row["status"] == "pass"
        t = row["timing"]
        assert len(t["raw_ns"]) == 80
        assert t["registered"] == ["CPUExecutionProvider"]
        assert t["peak_rss_kib"] > 0 and t["create_ns"] > 0 and t["cold_ns"] > 0
        for what in ("assigned", "executed"):
            assert t[what] and all(k.startswith("CPUExecutionProvider/") for k in t[what])
            assert any("Conv" in k or "MatMul" in k or "Gemm" in k for k in t[what])
        assert c["variant"] == "int8" or isfinite(row["max_abs"])
        scores[name] = pct(t["raw_ns"])
        assert isclose(scores[name], row["p95_ns"])
        assert abs(row["olive"]["mean_ms"] - sum(t["raw_ns"]) / 80e6) < .0000051
    ranking = sorted(scores, key=scores.get)
    assert ranking == s["by_p95"]
    assert sorted(scores, key=lambda k: candidates[k]["native_mean_ms"]) == s["by_native_mean"]
    assert sorted(scores, key=lambda k: candidates[k]["olive"]["mean_ms"]) == s["by_same_trace_mean"]
    assert s["finalists"] == [k for k in ranking if k != base][:3]
    trial = read(folder, task + "-selection")
    assert list(trial["tested"]) == s["finalists"]
    aa = {int(n): compare(r, int(n))[0] for n, r in trial["controls"].items()}
    contenders = {}
    for name, tests in trial["tested"].items():
        assert len(tests) in (1, 2)
        for index, test in enumerate(tests):
            size = test["count"]
            assert size == 200 * (index + 1)
            gains, ranks, ab, ba = compare(test["rounds"], size)
            assert len(test["gains"]) == len(gains)
            assert all(isclose(x, y, abs_tol=1e-12) for x, y in zip(test["gains"], gains))
            if passes(gains) != passes(ranks):
                status = "insufficient"
            elif not passes(gains):
                status = "keep_fp32"
            elif abs(median(aa[size])) >= median(gains) or min(median(ab), median(ba)) <= 0:
                status = "insufficient"
            else:
                status = "recommend"
            assert status == test["decision"]
            if index == 0:
                assert (len(tests) == 2) == (status == "insufficient")
            if status == "recommend":
                contenders[name] = median(gains)
    chosen = max(contenders, key=contenders.get, default=base)
    assert chosen == trial["frozen"]
    final = read(folder, task + "-holdout")
    checked = final["checked"]
    assert {base, "int8-t1-g99", "rewrite-t1-g99", chosen} == set(checked)
    n = splits["holdout"]["count"]
    for name, r in checked.items():
        assert r["n"] == n and r["correct"] == correct(r["hits"], n)
        assert isfinite(r["max_abs"])
        good = (checked[base]["correct"] - r["correct"]) * 100 <= n
        assert r["quality"] == ("pass" if good else "keep_fp32")
    winner = chosen if checked[chosen]["quality"] == "pass" else base
    assert winner == final["winner"]
    print("REVIEW", task, len(candidates), "candidates", winner, "verified")
    return winner


def verify(folder):
    record = read(folder, "audit")
    assert len(record["cases"]) == 48 and record["covered"] == 32
    assert record["false_passes"] == 0 and not record["mismatches"]
    assert all(r["expected"] == r["observed"] for r in record["cases"])
    return {task: review(folder, task) for task in ("image", "text")}


if __name__ == "__main__":
    verify(Path(sys.argv[1] if len(sys.argv) > 1 else "out"))
