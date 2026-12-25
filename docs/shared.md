# Four CUDA configurations with a common CPU measurement

**Registered before measuring this diagnostic.** The two [existing searches](providers.md) both selected CUDA FP32 for sentiment. They chose different thread counts. In both runs the largest percentage improvement and the lowest absolute P95 of the CUDA finalists favored different settings. Each original comparison had its own CPU denominator. We preserve those decisions.

## Question and scope

Do the differences between the four previously screened FP32 GPU settings survive when all receive the **same inputs, in the same time window, with the same reference**? This measures sensitivity on the original 435-item search split. It does not revisit holdout labels, select a new deployment configuration or compare a GPU on one host against a CPU on another.

| Code | Provider | Graph | Host intra-op threads |
| --- | --- | --- | ---: |
| A | CPU | Original FP32 | 1 |
| X | CPU | Independent copy of A for control drift | 1 |
| B | CUDA | Original FP32 | 1 |
| C | CUDA | Original FP32 | 2 |
| D | CUDA | Portable FP32 rewrite | 1 |
| E | CUDA | Portable FP32 rewrite | 2 |

The [runner](../tools/recheck-shared) reads the exact configurations from both archives, verifies the two graph digests, checks FP32 outputs against the original CPU model and inspects assignment and execution on all three sequence lengths. All six sessions must pass before timing. The [reviewer](../tools/review-shared) uses the standard library.

## Procedure

1. Use one newly allocated T4 and the pinned CUDA environment. Run three rounds with seeds 26426, 26427 and 26428. Create six new sessions for each round. The two CPU sessions and four GPU sessions coexist. There is one request in flight at a time.
2. Draw 260 distinct search items without replacement in each round. Use 20 for warmup and 240 for timing. Feed each prepared item once to each session. The full set of 240 orderings consists of 20 random arrangements expanded to six rotations and their reversals, then shuffled. Every session appears in each position 40 times. For any pair each side goes first 120 times. All calls return outputs to the host.
3. Report all three absolute P95 values and each GPU's three reductions against the same A trace. For each ordered pair within CUDA, apply the usual three positive rounds and median reduction of at least 5%. Require the alternative rank quantile to pass too, a median reduction exceeding the absolute A/A median drift, and positive median effects for both relative orders. A unique leader must clear these tests against the CPU and **all three** other GPU settings. Otherwise report no clear leader.
4. This is an additional control with more resident sessions. Its numbers describe this allocation and may reflect contention or power management. The endpoints and trials are correlated. A failure to separate is inconclusive about equivalence. Do not pool these trials with the two earlier searches.

## Reproduce

For an approved remote worker already assigned one T4, check out the pinned source in a fresh directory, set `EDGEINFER_REVISION` to that commit and run `timeout -k 10s 1650s bash tools/colab-shared`. It creates an isolated Python environment. The outer launcher on a managed notebook must release its runtime on exit. To check a saved trace, run `python tools/review-shared out/shared.json`. To run just the offline schedule, tie and drift tests, omit the file.

## What the third T4 session showed

[Protocol as registered](https://github.com/yuxuan6426/EdgeInfer-Optimizer/blob/aa69b226b322506045b2b1daae432595c5f588a7/docs/shared.md) · [Notebook](../examples/colab-shared.ipynb) · [Raw timings and order](../evidence/shared/t4-03.json) · [Checksum](../evidence/shared/t4-03.sha256) · [Independent replay](https://github.com/yuxuan6426/EdgeInfer-Optimizer/actions/runs/51741878939)

Colab allocated a Tesla T4 with 15,360 MiB and an Intel Xeon at 2.00 GHz with two visible logical CPUs. The environment used driver 580.82.07, Python 3.11.14 and ONNX Runtime GPU 1.24.4. All six configurations got 397 of 435 search examples correct. They passed the FP32 logit and execution checks. This experiment collected no new holdout results.

| Session | Round 1 P95, ms | Round 2 | Round 3 | Median reduction vs A |
| --- | ---: | ---: | ---: | ---: |
| A · CPU reference | 85.184 | 84.818 | 81.044 | Reference |
| X · CPU duplicate | 83.449 | 84.121 | 82.453 | 0.82% absolute median drift |
| B · CUDA original, 1 | 5.099 | 5.098 | 5.127 | 93.99% |
| C · CUDA original, 2 | 5.116 | 5.115 | 5.109 | 93.97% |
| D · CUDA rewrite, 1 | 5.096 | 5.093 | 5.119 | 94.00% |
| E · CUDA rewrite, 2 | 5.072 | 5.111 | 5.087 | 93.97% |

**CUDA cleared the CPU reference in all four cases. No CUDA setting cleared the other three.** Among the twelve directed comparisons, the largest positive median reduction was 0.5423% (B to E), below the observed 0.8217% absolute CPU control drift and the required 5%. D reduced P95 relative to B in each round but its median gain was just 0.1010%. The two previously selected thread settings changed places in round 2.

A practical starting point for this workload is to measure the original FP32 graph on CUDA before maintaining a second graph or tuning host threads. Check on the intended device. These data cannot establish that the four configurations are equivalent. The original search records and their choices are unchanged.

```bash
(cd evidence/shared && sha256sum -c t4-03.sha256)
python tools/review-shared evidence/shared/t4-03.json
```

The original worker checked six deliberately altered records. The [current reviewer](../tools/review-shared) rejects ten, including four more cases with a wrong count, a failed quality flag, an impossible output difference or a missing driver. It recomputes all three quantiles and checks the full order schedule. A valid copy should end with `"separated":[]` in the summary.
