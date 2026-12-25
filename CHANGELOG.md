# Changes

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
