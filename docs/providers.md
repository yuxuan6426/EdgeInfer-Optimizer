# Choosing between execution providers on one worker

This experiment keeps one input policy, one model set, one ONNX Runtime wheel and one host. It separates a faster runtime from changes in graph, thread count and precision. Each row starts with the original single-thread CPU configuration measured in the **same pair**.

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
