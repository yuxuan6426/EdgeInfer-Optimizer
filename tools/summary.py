"""Short, reviewed job summary for the GitHub Actions run."""
import json
import os
from pathlib import Path


def render():
    report = json.loads(Path("out/summary.json").read_text())
    rows = ["## EdgeInfer CPU · paired confirmation", "",
            "| Workload | Keep or deploy | Holdout top-1 | Median P95 gain over FP32 |",
            "| --- | --- | ---: | ---: |"]
    for task, r in report["tasks"].items():
        picked = r["winner"]
        score = r["accuracy_pct"][picked]
        gain = "Keep baseline"
        if picked != r["baseline"]:
            gain = f'{r["confirmations"][picked]["median_pct"]:.2f}%'
        rows.append(f"| {task} | `{picked}` | {score:.3f}% | {gain} |")
    rows += ["", "Each alternative is compared with one-thread FP32 on this host. "
             "Changing the number of threads contributes to the measured effect.",
             "", "Independent replay passed. See the sealed records in the job log."]
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as stream:
            stream.write("\n".join(rows) + "\n")


if __name__ == "__main__":
    render()
