# From a T4 notebook to a verified report

For an existing authorized remote Colab T4 allocation, choose one experiment. Both notebooks install in a temporary directory, use pinned public code and request release on exit. Review the code, quota and availability before starting. No personal drive, private model, API key or account sign-in inside the cell is required.

| Experiment | Open the pinned notebook | Limit on the remote command |
| --- | --- | ---: |
| Two workloads, CPU vs CUDA, INT8 diagnostics | [Search](https://colab.research.google.com/github/yuxuan6426/EdgeInfer-Optimizer/blob/4de2770953d81575fdd78e4106c911536b8843ad/examples/colab-t4.ipynb) | 45 min |
| Four previously screened FP32 CUDA settings and two CPU controls, text only | [Shared reference](https://colab.research.google.com/github/yuxuan6426/EdgeInfer-Optimizer/blob/2c39d2237a0407b7d53c6de233f28526453014dd/examples/colab-shared.ipynb) | 27 min 30 s |

1. Read the notebook and run its single code cell on a fresh hosted T4. The notebook pins the exact experiment revision inside the cell. The notebook wrapper and the measured source have different commits.
2. A complete result contains one block from `EDGE_RECORD_BEGIN` through `EDGE_RECORD_END`. Confirm the runtime is released in the Colab session manager. The message `RELEASING_T4` only signals a request. Disconnect and delete the runtime if the request failed.
3. Before leaving the tab, copy the plain-text output of the one cell into a text file on an approved remote worker with a trusted checkout. Preserve spaces, line boundaries and both markers. Avoid sharing a notebook with account information or unrelated output. The extraction commands below keep just the checked JSON and its checksum in a **new** directory. They refuse to overwrite existing results.

## Two-model search

```bash
python examples/read-colab search-cell.txt out/first-search
python examples/show-choice --require-gpu out/first-search/providers.json
python tools/report-providers out/first-search/providers.json out/first-search/report
(cd out/first-search/report && sha256sum -c SHA256SUMS)
```

Open `report/report.html` for the verdicts. Use `report/decisions.csv` to inspect rejected configurations, short-test memory and throughput. The summary records both the same-host reference and candidate P95 for each round.

## Common CPU control

```bash
python examples/read-colab shared-cell.txt out/shared-control
python tools/review-shared out/shared-control/shared.json
```

The `separated` list contains a code only if one CUDA configuration clears all three others and the CPU reference. An empty list calls for caution about configuration-level differences. See the [coded sessions and result](shared.md).

## Recovery checks

[The reader](../examples/read-colab) verifies length, offsets, both record markers, SHA-256, provider evidence and the recorded decisions. It accepts standard input with `-` in place of the text file. A matching hash detects a copying error. It cannot prove the origin of arbitrary input. A truncated cell or a failed task must be recovered from a complete run. The [release check](../tools/check-release) reconstructs the three archived T4 records using the same framing, tests damaged copies and verifies that repeated extraction preserves the original output.
