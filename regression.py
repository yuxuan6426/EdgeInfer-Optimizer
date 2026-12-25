"""Regression fixtures for the existing configuration. These are not hardware trials."""
import csv
import json
from pathlib import Path

from policy import paired_decision, quality
from sources import CPU, OUT
from worker import device_status


def exercise(mutation, value):
    n = int(value) if mutation == "count" else 200
    warmup = int(value) if mutation == "warmup" else 20

    def trial(latency):
        return {"a": [100] * n, "b": [latency] * n,
                "warmup": warmup, "order": "ab" * (n // 2)}

    aa = [trial(float(value) if mutation == "control" else 100) for _ in range(3)]
    ab = [trial(float(value) if mutation == "constant" else 90) for _ in range(3)]
    idx = {"first": 0, "middle": 1, "last": 2}
    if mutation in idx:
        ab[idx[mutation]] = trial(float(value))
    baseline = "1" * 90 + "0" * 10
    correct = 90 - (int(value) if mutation == "accuracy_lost" else 0)
    hits = "1" * correct + "0" * (100 - correct)
    gpu = "CUDAExecutionProvider"
    info = {"registered": [gpu, CPU], "assigned": {gpu + "/MatMul": 1},
            "executed": {gpu + "/MatMul": 1, CPU + "/Shape": 1}}
    if mutation == "fallback":
        if value == "mixed":
            info["executed"][CPU + "/Conv"] = 1
        else:
            info[value] = [CPU] if value == "registered" else {CPU + "/MatMul": 1}
    elif mutation == "drop":
        del info[value]
    elif mutation == "missing":
        if value == "reference":
            baseline = ""
        elif value == "candidate":
            hits = ""
        elif value == "classes":
            hits = "?" + hits[1:]
        elif value == "control":
            aa = []
        elif value == "round":
            ab.pop()
    elif mutation == "corrupt":
        if value == "nan":
            ab[0]["b"][2] = float("nan")
        elif value == "length":
            ab[1]["b"].pop()
        else:
            for r in ab:
                r["b"] = ([90] * 190 + [150] * 10 if value == "rank" else [78, 102] * 100)
                if value == "order":
                    r["a"] = [100, 144] * 100
                    r["b"] = [102, 80] * 100
    for status in (device_status(info, gpu), quality(baseline, hits)):
        if status != "pass":
            return status
    return paired_decision(aa, ab)[0]


def main():
    with Path("docs/decisions.csv").open() as f:
        cases = list(csv.DictReader(f))
    assert len({c["case"] for c in cases}) == len(cases) == 48
    for row in cases:
        row["observed"] = exercise(row["mutation"], row["value"])
    definite = [r for r in cases if r["expected"] != "insufficient"]
    high = [r for r in cases if r["risk"] == "high"]
    assert len(definite) == 32 and len(high) == 20
    result = dict(cases=cases, count=len(cases),
                  covered=sum(r["observed"] != "insufficient" for r in definite),
                  false_passes=sum(r["observed"] == "recommend" for r in high),
                  mismatches=[r["case"] for r in cases if r["observed"] != r["expected"]])
    print("AUDIT", {k: v for k, v in result.items() if k != "cases"})
    OUT.mkdir(exist_ok=True)
    (OUT / "audit.json").write_text(json.dumps(result) + "\n")
    if result["mismatches"]:
        raise ValueError("unexpected regression decision")


if __name__ == "__main__":
    main()
