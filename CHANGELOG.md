# Changes

## v0.1.0 · 2026-12-25

### Multi-provider measurements

- Search the original FP32 graph, an ORT rewrite and INT8 at one or two host threads on the same worker. Require provider assignment and execution traces at each input width. Count transfers within the timed synchronous call.
- Publish [two independent Colab T4 sessions](docs/providers.md) with CPU controls. Both retained CPU FP32 for digits. Both selected CUDA FP32 for sentiment with 397/437 correct. Median paired P95 reductions were 94.34% and 94.98% against each session's one-thread reference.
- Compare the close CUDA alternatives with [one common CPU trace](docs/shared.md). All four passed against CPU. None passed against the other three. The original task decisions remain frozen.
- Archive two ORT vs OpenVINO CPU comparisons, including [a digit rewrite](results/providers/openvino-02) with an apparent 8.06% improvement rejected by the order check.
- Document [INT8 accuracy on Arm and x86](docs/portability.md), [paired resampling](docs/sensitivity.md), [mixed CPU and GPU operator placement](docs/quantization-range.md) and the [offline FP32 repeat](evidence/cpu/inkstone-fp32.json). Keep the [BW projection check](docs/hip.md) separate from full-model measurements.

### Reproduction and fixes

- [Check the release](tools/check-release) using the Python standard library, [export validated choices](examples/show-choice) as JSON and [recover a Colab record](docs/colab.md) after runtime release. Include self-contained reports, raw nanoseconds, model digests and execution evidence for each paired search.
- Detect an unexpected CPU dense operation even if another unfamiliar operation appears first. Replay the archived diagnostic with both its original interpretation and the current check.
- Accept the standard `out/providers.json` path for a new report. Keep provider-specific checks on archived files.

[Fresh CPU run](https://github.com/yuxuan6426/EdgeInfer-Optimizer/actions/runs/51739809828) · [Second OpenVINO run](https://github.com/yuxuan6426/EdgeInfer-Optimizer/actions/runs/51739809830) · [Offline Arm and x64 runs](https://github.com/yuxuan6426/EdgeInfer-Optimizer/actions/runs/51739113010) · [Four paired reports](https://github.com/yuxuan6426/EdgeInfer-Optimizer/actions/runs/51741640357) · [Shared trace replay](https://github.com/yuxuan6426/EdgeInfer-Optimizer/actions/runs/51741878939) · [Notebook recovery](https://github.com/yuxuan6426/EdgeInfer-Optimizer/actions/runs/51742243118)

### Scope

The measurements cover these two classifiers and the named devices. The hardware sessions reuse the same datasets. A single GPU result applies to its own CPU comparison. The work includes no model binaries, private data or deployment guarantees. Full-model results on AMD GPUs, MetaX, Ascend and other NVIDIA devices remain open.

## v0.1.0-cpu.1 · 2026-12-25

### CPU preview

- Publish [two full CPU measurements](results) of MNIST-12 and DistilBERT SST-2. Each grid has 12 configurations. Both runs retained the original digit model and selected dynamic INT8 with two threads for sentiment.
- Reuse ONNX Runtime for graph optimization, static QDQ and execution evidence. Reuse Olive for dynamic quantization, sampling, tuning and latency evaluation.
- Compare three rankings, measure the three fastest alternatives against a fixed baseline, check A/A drift and order sensitivity, and verify the choice on a disjoint labeled split.
- Include 48 frozen regression fixtures, a [public-record replay](examples/replay.json), [restorable settings](examples/cpu.json), self-contained Chinese HTML, per-candidate CSV, JSON and per-request nanoseconds.
- Pin the CPU environment, including the OpenTelemetry version required for Olive imports. Measure Linux process peak memory in each isolated candidate worker.

### Checks

[Full run A](https://github.com/yuxuan6426/EdgeInfer-Optimizer/actions/runs/51718178283) · [Full run B](https://github.com/yuxuan6426/EdgeInfer-Optimizer/actions/runs/51719683471) · [Offline integrity and replay](https://github.com/yuxuan6426/EdgeInfer-Optimizer/actions/runs/51720854562) · [Clean graph restoration](https://github.com/yuxuan6426/EdgeInfer-Optimizer/actions/runs/51720912277)

### Boundaries

The measurements cover two shared x86-64 workers of the same reported CPU model. Tokenization and service queues are outside the synchronous inference interval. The sentiment split is internal to the public validation set. [Third-party terms](THIRD_PARTY.md) apply to the models and datasets. The preview contains no weights, input corpus or accelerator measurements. A GPU release requires new measurements on the same host as its CPU control.
