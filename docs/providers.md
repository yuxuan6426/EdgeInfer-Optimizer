# Choosing between execution providers on one worker

This experiment keeps one input policy, one model set, one ONNX Runtime wheel and one host. It separates a faster runtime from changes in graph, thread count and precision. Each row starts with the original single-thread CPU configuration measured in the **same pair**.

## ORT CPU and Tesla T4 on one Colab runtime

[Notebook used for the first run](https://github.com/yuxuan6426/EdgeInfer-Optimizer/blob/b392f827bb48e3bc5d40aadda00f2ff29b08456b/examples/colab-t4.ipynb) · [Benchmark source](https://github.com/yuxuan6426/EdgeInfer-Optimizer/tree/b8ad56a5a1c1fb471cf1a7d4be1dc126f773e657) · [Raw record](../evidence/providers/t4-01.json) · [SHA-256](../evidence/providers/t4-01.sha256) · [HTML](https://github.com/yuxuan6426/EdgeInfer-Optimizer/blob/main/results/providers/t4-01/report.html?raw=1) · [CSV](../results/providers/t4-01/decisions.csv) · [Summary](../results/providers/t4-01/summary.json)

Both providers came from the same ONNX Runtime GPU 1.24.4 wheel under Python 3.11.14. The runtime reported a Xeon at 2.00 GHz with two logical CPUs and one Tesla T4 with 15,360 MiB, driver 580.82.07. The numerical stack included CUDA runtime 12.8.90 and cuDNN 9.10.2.21. The time interval includes transfers required by synchronous host inputs and outputs.

| Configuration | CPU reference P95 in ms | Candidate P95 in ms | Median change in P95 | Search and holdout |
| --- | --- | --- | ---: | --- |
| Digits, CUDA rewritten FP32, two host threads | 0.1614 / 0.1440 / 0.1402 | 0.2832 / 0.2696 / 0.2622 | 87.01% higher | 4,937/4,999 and 4,953/5,001 |
| Sentiment, CUDA FP32, two host threads | 84.601 / 67.371 / 84.630 | 5.205 / 5.161 / 5.185 | 93.85% lower | 397/435, no holdout |
| Sentiment, CUDA rewritten FP32, one host thread | 68.120 / 86.121 / 83.659 | 5.179 / 5.186 / 5.147 | 93.85% lower | 397/435, no holdout |
| Sentiment, CUDA rewritten FP32, two host threads | 93.222 / 92.655 / 69.621 | 5.240 / 5.249 / 5.159 | 94.34% lower | 397/435 and 397/437 |

**Decision.** Keep one-thread CPU FP32 for digits. The frozen paired-gain rule selected rewritten CUDA FP32 with two host threads for sentiment. CPU P95 varies across pairs. The last two rows show why a higher percentage improvement can coincide with a higher absolute candidate P95. The first run provides strong evidence for moving this workload onto CUDA. It does not establish an advantage for a specific host thread count or for rewriting the graph on CUDA.

At input length 16 the selected text profile contains 48 MatMul and two Gemm executions on the T4. The CPU handles 18 Concat, 13 Gather and 13 Unsqueeze events. The reviewer requires evidence at lengths 16, 32 and 64, and checks for a named convolution on the digit example. The rejected INT8 text requests missed the search accuracy threshold before profiling. See the [separate range experiment](quantization-range.md).

The selected text variant uses a 267,921,929-byte graph. The short test measured 478.8 serial requests/s and 784,920 KiB peak process RSS. NVIDIA's whole-device usage was 111 MiB before and 641 MiB after one call per width in a separate session. This is a snapshot, with other allocations included. Use the paired table for the decision and the CSV for resource planning.

[Independent reconstruction 51738311106](https://github.com/yuxuan6426/EdgeInfer-Optimizer/actions/runs/51738311106) ran on GitHub Actions, Intel Xeon Platinum 8573C. The offline reviewer recalculates quantiles, counts and placement decisions. Reconstructing a record runs no new GPU inference.

```bash
(cd evidence/providers && sha256sum -c t4-01.sha256)
python tools/review-providers --require-gpu evidence/providers/t4-01.json
python tools/test-provider-replay evidence/providers/t4-01.json
(cd results/providers/t4-01 && sha256sum -c SHA256SUMS)
```

## Independent T4 repeat

[Source](https://github.com/yuxuan6426/EdgeInfer-Optimizer/tree/673a3c9c675f869b5a73a26b43bd2fac4f339a3d) · [Raw record](../evidence/providers/t4-02.json) · [Checksum](../evidence/providers/t4-02.sha256) · [HTML](https://github.com/yuxuan6426/EdgeInfer-Optimizer/blob/main/results/providers/t4-02/report.html?raw=1) · [CSV](../results/providers/t4-02/decisions.csv) · [Summary](../results/providers/t4-02/summary.json) · [Independent reconstruction](https://github.com/yuxuan6426/EdgeInfer-Optimizer/actions/runs/51739424663)

After releasing the first runtime, we started a new Colab session. Both sessions reported the same operating configuration, though the service provides no assurance that the physical hosts differed. The second retained CPU FP32 for digits at 4,953/5,001. For sentiment, all four INT8 proposals failed accuracy screening again. The predeclared paired-gain rule froze CUDA rewritten FP32 with **one** host thread. Both this candidate and the CPU reference got 397/437 correct.

| Round | Same-session one-thread FP32 CPU P95 | CUDA rewritten FP32 P95 | Reduction |
| --- | ---: | ---: | ---: |
| 1 | 101.437 ms | 5.179 ms | 94.89% |
| 2 | 104.590 ms | 5.240 ms | 94.99% |
| 3 | 103.729 ms | 5.211 ms | 94.98% |

**What repeated?** The digit model stayed on CPU and the text model ran in FP32 on CUDA. The host thread count changed. In the second run the two-thread CUDA rewrite had lower absolute median P95 than the one-thread rewrite. In the first run the opposite occurred. The frozen rule compares each candidate to its own interleaved CPU reference. That reference moved enough to affect the ranking between close CUDA choices. Treat the thread settings as examples to recheck. Both runs use the same labeled examples.

For the selected text run the 80-request short test measured 464.8 serial requests/s with 785,584 KiB process high-water RSS. A separate session sampled whole-device memory at 111 and 649 MiB. Cold starts, model bytes, screening rates and all paired measurements are in the linked files. Search on the target machine before picking a deployment setting.

The notebook code in the second run was edited in a disposable Colab copy. Its [public version](https://github.com/yuxuan6426/EdgeInfer-Optimizer/blob/4de2770953d81575fdd78e4106c911536b8843ad/examples/colab-t4.ipynb) pins the benchmark source above, streams progress and limits the command to 45 minutes. The worker returned the result directly and released itself. No personal storage was mounted.

## ORT CPU and OpenVINO CPU

[Run 51732353965](https://github.com/yuxuan6426/EdgeInfer-Optimizer/actions/runs/51732353965) · [Raw record](../evidence/providers/openvino-01.json) · [SHA-256](../evidence/providers/openvino-01.sha256) · [HTML](https://github.com/yuxuan6426/EdgeInfer-Optimizer/blob/main/results/providers/openvino-01/report.html?raw=1) · [CSV](../results/providers/openvino-01/decisions.csv) · [Summary](../results/providers/openvino-01/summary.json)

The worker reported AMD EPYC 9V45 and four available logical CPUs. Both providers came from `onnxruntime-openvino==1.24.1`. Each ran the two models in one process environment under Python 3.11.18. The reference and the second provider both used the CPU.

| Task and configuration | Paired P95 in ms, rounds 1 / 2 / 3 | Median gain | Holdout | Result |
| --- | --- | ---: | ---: | --- |
| Digits, original ORT CPU FP32, one thread | Reference | — | 4,953 / 5,001 | Selected |
| Sentiment, ORT CPU INT8, two threads | 7.139 / 6.869 / 6.352 | 76.39% | 395 / 437 | Selected |
| Sentiment, OpenVINO CPU rewritten FP32, two threads | 14.295 / 14.456 / 14.278 | 51.84% | 397 / 437 | Frozen comparison |
| Sentiment, ORT CPU original FP32, two threads | 16.234 / 16.198 / 16.215 | 45.01% | — | Timing control |

The one-thread sentiment reference got 397 correct. Its P95 for the INT8 comparison was 29.948 / 29.091 / 29.321 ms. The observed gain from changing the host thread count alone is material. The OpenVINO comparison retained two more correct labels than the fastest candidate. A deployment requiring a smaller accuracy loss should choose its threshold **before** searching on a fresh evaluation set.

## What counts as a comparison

1. Start with the [six pinned inputs](../sources.py) and require the exact preview split hashes. Build a portable rewrite plus static QDQ for images and dynamic INT8 for text. [Olive's sampler](../search.py) enumerates original, rewritten and quantized variants with one or two host threads, all with ORT optimization level 99. Each provider gets six entries per task. GPU kernel thread counts are managed by the runtime.
2. Run on every search input. Reject non-finite outputs, invalid shapes, FP32 deviations beyond the tolerances in [models.py](../models.py), or more than one percentage point of net Top-1 loss. The reference has one host thread, uses FP32 and stays on the CPU.
3. Measure 80 requests following a separate cold invocation and 20 warm-ups. Count only synchronous wall time from ready host tensors to accessible host results, including necessary transfers. Record session creation, first inference, process high-water memory and throughput separately. Log available GPU memory observations in an untimed session as whole-device snapshots.
4. Require provider order, graph assignment and real execution for every width. OpenVINO can emit a single fused event for a graph fully assigned to its CPU provider. We accept this specific pattern only for OpenVINO CPU. Accelerator paths require named core operations at each width. A dense CPU fallback disqualifies the candidate. Unknown host operations or missing widths block acceptance. See [provider checks](../provider_evidence.py) and [counterexamples](../tools/test-provider).
5. Take the fastest three eligible challengers **per provider** when available. Test against FP32 with the [same paired procedure](protocol.md). Freeze the highest confirmed median improvement before checking holdout labels. Also predeclare one diagnostic per provider, using its best confirmed candidate or its short-test leader when none passed. Never replace a failed holdout winner with a different challenger.
6. Save request schedules, order, timings, correctness indicators, graphs, provider traces and failures. We share input hashes and derived correctness indicators. We exclude samples, weights and full runtime logs. The original and rewritten CPU configurations are explicit controls. A filtered INT8 candidate is valid evidence of a limitation.

## Reproduce

On a clean approved remote Linux worker with Python 3.11, use the [public workflow](../.github/workflows/provider-search.yml) or run this from the checked-out revision. Use the selected provider's wheel alone.

```bash
set -euo pipefail
export EDGEINFER_REVISION="$(git rev-parse HEAD)"
python -m venv .venv
source .venv/bin/activate
bash tools/install-providers OpenVINOExecutionProvider
bash tools/paired-search OpenVINOExecutionProvider
python tools/review-providers out/providers.json
python tools/report-providers out/providers.json out/portable
```

For an existing approved single NVIDIA worker, replace both provider arguments by `CUDAExecutionProvider` and add `--require-gpu` to the reviewer. The [T4 notebook](../examples/colab-t4.ipynb) is a bounded example that runs from a pinned public commit, requests release on exit, and needs no Drive mount. Check the runtime budget first. An environment preflight or notebook is insufficient evidence of execution.

## Independent reconstruction

[Run 51733300377](https://github.com/yuxuan6426/EdgeInfer-Optimizer/actions/runs/51733300377) used an Intel Xeon Platinum 8573C to check the OpenVINO record from a different processor. It rejected twelve deliberate changes, including a fabricated winner, a missing width, a CPU main operation and a CPU record submitted as GPU evidence. [Run 51733582467](https://github.com/yuxuan6426/EdgeInfer-Optimizer/actions/runs/51733582467) rebuilt the report on EPYC 9V74.

The standard-library reviewer reuses the provider evidence rule and independently recomputes percentiles, shortlist, control drift, order effects, retry eligibility, final accuracy and choice. It cannot prove the origin of a fabricated trace or reconstruct logits from correctness indicators. Consult the pinned run and repeat on the target device.

```bash
(cd evidence/providers && sha256sum -c openvino-01.sha256)
python tools/review-providers evidence/providers/openvino-01.json
python tools/test-provider-replay evidence/providers/openvino-01.json
(cd results/providers/openvino-01 && sha256sum -c SHA256SUMS)
```
