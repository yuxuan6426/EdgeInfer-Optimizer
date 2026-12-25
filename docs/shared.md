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
