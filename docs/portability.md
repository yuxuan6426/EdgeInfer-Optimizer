# Can the same ONNX file cross the one-point accuracy limit?

**Yes, on the two CPU workers below.** The same dynamic INT8 model passed on one and failed on the other. This is a result for these runtime builds, hardware and examples. The measurements alone cannot establish the cause or generalize to every ARM or x86 CPU.

Both jobs used [revision 68ae366c45](https://github.com/yuxuan6426/EdgeInfer-Optimizer/commit/68ae366c452ccbe4f8578ce661ff05c4b72888d8), Python 3.11.18, ONNX Runtime 1.24.4, Olive 0.13.0 and four logical cores. They generated an INT8 text file with SHA-256 `7a24c16902c26b9f8b71aeade5eff42a2e443e686436549b4cd2f399dcc008bd`. Each comparison is against the **same worker's** single-thread FP32 model.

| CPU | FP32 correct | INT8 correct | Net loss in points | Two-thread INT8 P95 reduction | Final text choice |
| --- | ---: | ---: | ---: | ---: | --- |
| Intel Xeon 6975P-C | 397 / 437 | 395 / 437 | 0.458 | 78.18% | INT8, two threads |
| Arm Neoverse-N2 | 397 / 437 | 392 / 437 | 1.144 | 85.29% | FP32, one thread |

For 437 examples the one-point gate permits losing up to four correct judgments. Five triggers the fallback. Single-thread and two-thread INT8 had the same number correct within each worker. The search winner was frozen before the holdout in both runs. The ARM trial stopped at the original model after the quality failure.

For images, the Xeon retained one-thread FP32. Neoverse-N2 kept the original graph with two threads and an 8.64% median reduction. The rewritten two-thread model led the short ARM screen. Its initial 200-pair test had a percentile conflict. With 400 pairs the first round was slower, preventing a recommendation.

## Reproduce and inspect

| Worker | Live run | HTML | Raw records |
| --- | --- | --- | --- |
| Xeon | [51727569593](https://github.com/yuxuan6426/EdgeInfer-Optimizer/actions/runs/51727569593) | [download](https://github.com/yuxuan6426/EdgeInfer-Optimizer/blob/main/results/cpu-51727569593/report.html?raw=1) | [inputs](../results/cpu-51727569593/manifest.json) · [graph](../results/cpu-51727569593/text-graphs.json) · [timings](../results/cpu-51727569593/text-selection.json) · [holdout](../results/cpu-51727569593/text-holdout.json) |
| Neoverse | [51727569530](https://github.com/yuxuan6426/EdgeInfer-Optimizer/actions/runs/51727569530) | [download](https://github.com/yuxuan6426/EdgeInfer-Optimizer/blob/main/results/cpu-51727569530/report.html?raw=1) | [inputs](../results/cpu-51727569530/manifest.json) · [graph](../results/cpu-51727569530/text-graphs.json) · [timings](../results/cpu-51727569530/text-selection.json) · [holdout](../results/cpu-51727569530/text-holdout.json) |

Use the [ARM64 workflow](../.github/workflows/arm64.yml) or [x64 workflow](../.github/workflows/cpu.yml) for a new clean run. The [preview recipe](../examples/cpu.json) describes the original x64 measurements. Applying it to a new target requires accuracy validation. A matching graph checksum alone is insufficient.

These observed cases are kept separate from the frozen 48 synthetic tests. Follow-up diagnostics use the fixed split and do not tune against the holdout.

## Replication on two new workers

[Revision 233d13f48e](https://github.com/yuxuan6426/EdgeInfer-Optimizer/commit/233d13f48e60c5b3a9bf555998b03283d7546916) reran the fixed experiment on Neoverse-N2 and a different x86 processor. Each cell compares configurations within a single job. The 437 held-out texts are the same in both rounds.

| CPU | FP32 correct | Two-thread INT8 correct | Text P95 reduction | Published decision | Evidence |
| --- | ---: | ---: | ---: | --- | --- |
| AMD EPYC 9V74 | 397 | 395 | 80.26% | INT8 | [run](https://github.com/yuxuan6426/EdgeInfer-Optimizer/actions/runs/51729482978) · [report](../results/cpu-51729482978/summary.json) · [raw](../results/cpu-51729482978) |
| Arm Neoverse-N2 | 397 | 392 | 85.42% | FP32 | [run](https://github.com/yuxuan6426/EdgeInfer-Optimizer/actions/runs/51729483022) · [report](../results/cpu-51729483022/summary.json) · [raw](../results/cpu-51729483022) |

In the new image run, Neoverse-N2 selected the two-thread rewritten graph at 11.42% median gain. Its original graph with two threads also cleared the threshold. The first Neoverse trial had selected that original graph. Tuning decisions on this very short task can vary even when the held-out correct count stays at 4,953 of 5,001.

Run `python tools/check_portability` after checking each folder's two checksum lists. It compares the held-out correctness of each example across runs and checks that the two repeat experiments used the same INT8 text graph and holdout. The image INT8 graphs differed across architectures in the first pair, so they cannot support a claim about running identical quantized image files.

## A disconnected Arm worker

A separate Intern InkStone managed training job completed on an aarch64 CPU with four cores and 16 GB of memory. The image label mentioned Python 3.10. Its interpreter reported 3.11.15. ONNX Runtime 1.24.4 issued an unknown CPU vendor warning. The job requested only the CPU provider and reported `EDGE_ORT_BOTH_PASS`. We have no measured processor model for this worker.

| Original FP32 | Correct | Total time for the full evaluation loop |
| --- | ---: | ---: |
| MNIST | 4,953 / 5,001 | 0.880 s |
| DistilBERT | 397 / 437 | 36.624 s |

[Sanitized receipt](../evidence/cpu/inkstone-fp32.json) · [Reproduction](../examples/offline-fp32) · [Pinned wheel versions](../environments/offline-cpu.lock) · [Two-architecture check](../.github/workflows/offline.yml)

The receipt transcribes the terminal success marker, counts, input fingerprints and aggregate loop times. It supplies no per-request percentiles, INT8 scores or individual prediction vector for this worker. The original job used a private staging wrapper. The public example reuses `sources.py` and `worker.py`, requires the same six input hashes and also compares the new worker's full correctness vectors against the CPU preview.

From a verified repository root on an authorized remote machine, use `python examples/offline-fp32 --check-receipt` to validate the saved counts with just Python. To repeat inference, stage the six verified inputs under `work/` and the wheels matching the **actual** architecture and Python ABI on a connected worker. In a clean ephemeral Python 3.11 environment, install only the execution components with `python -m pip install --no-index --no-deps --find-links ready -r environments/offline-cpu.lock`. Then run `python examples/offline-fp32`. Missing or changed files stop the check without fetching replacements. Keep the private wheel cache, model weights and datasets outside Git. The example checks CPU inference only.

[Run 51739113010](https://github.com/yuxuan6426/EdgeInfer-Optimizer/actions/runs/51739113010) exercised the public example on a Neoverse-V3 and an AMD EPYC 9V45. Each rejected a missing working set, fetched and verified all six requested inputs, then performed the offline check. Both reported zero differences from the preview in 5,001 image and 437 text correctness indicators. The receipt from InkStone only contains aggregate results and input fingerprints.
