# EdgeInfer-Optimizer

[![CPU acceptance](https://github.com/yuxuan6426/EdgeInfer-Optimizer/actions/workflows/cpu.yml/badge.svg)](https://github.com/yuxuan6426/EdgeInfer-Optimizer/actions/workflows/cpu.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-24473c)](LICENSE)

**Which ONNX configuration would you actually deploy?** Compare the native Olive tuning mean, mean on a matched trace and single-request P95. Then confirm the finalists against FP32 on the same CPU. A smaller model can lose on both latency and accuracy.

[中文说明](docs/zh.md) · [Protocol](docs/protocol.md) · [Inputs and licenses](THIRD_PARTY.md) · [Public-record example](examples/replay.json)

## What this experiment tests

| Task | Reference model | Transformation | Decision inputs |
| --- | --- | --- | --- |
| Handwritten digits | MNIST-12 | Basic ORT graph rewrite, separate static QDQ INT8 with MinMax calibration | Top-1 on real digits, CPU kernel placement and paired P95 |
| English sentiment | DistilBERT SST-2 | Basic ORT graph rewrite, separate dynamic per-channel INT8 using Olive | True labels, length-bucketed inputs and paired P95 |

The grid has 12 cells per task including the baseline. Use the existing [Olive sampler and metrics](search.py), [Olive tuning pass](native.py), [ORT quantizer](models.py) and [ORT timing helper](screen.py). Keep a common candidate list. Benchmark only configurations within one percentage point of FP32 accuracy. Confirm the top three alternatives using A/A controls and randomly balanced AB/BA order in fresh sessions. A configuration must improve every round and achieve at least 5% median improvement, with a disjoint final accuracy check. See the [predeclared measurement protocol](docs/protocol.md).

## Reproduce on a hosted CPU

On a **public fork**, run **Actions → CPU acceptance → Run workflow** on a standard GitHub-hosted Linux runner. No secrets, paid runners, external storage, model uploads or persistent caches are needed. The repository workflow uses read-only permissions. Use the job log for the decision and its sealed JSON records. A successful CI run means the protocol executed correctly. It may recommend keeping FP32.

For an isolated remote Linux x86-64 worker with Python 3.11.18, network access, 4 logical cores, 16 GiB RAM and a clean Python environment, run these steps in that remote environment only.

```bash
python -m pip install --no-deps --only-binary=:all: --index-url https://download.pytorch.org/whl/cpu torch==2.8.0+cpu
python -m pip install --only-binary=:all: -r requirements.txt -c requirements-cpu.lock
python -m pip check
bash run.sh
```

Use plain Python with assertions enabled. The version constraints target the reference CPU job. The source lock in [sources.py](sources.py) covers both models, the vocabulary, label mapping and datasets. Artifacts regenerated under `work/` stay on the worker.

## Read a result

| File in `out/` | What to inspect |
| --- | --- |
| `environment.json`, `manifest.json` | Runtime, CPU, source and split digests |
| `*-graphs.json` | Operator counts, model bytes, precision and rewrite method |
| `*-screen.json` | Every candidate, three rankings, raw short measurements, cold start, process memory and provider evidence |
| `*-selection.json` | A/A and paired A/B raw nanoseconds, order, gain, decision and any retry |
| `*-holdout.json` | Frozen choice after the independent accuracy gate |
| `replay.json`, `audit.json` | Public record checks and 48 synthetic decision fixtures |

Recheck saved measurements on a remote runner with `python review.py out`. This assertion suite uses only Python's standard library, with inclusive quantiles calculated from each raw series. It does not invoke the benchmark or require model weights.

## Interpretation limits

These are tests of the sampled host. No accelerator results, production SLOs or mobile performance claims are implied. Compare identical thread counts when attributing a change to INT8. End-to-end server queues, decoding and tokenization are outside the timed region. Peak resident memory includes the worker process, libraries and prepared data. MLPerf results are outside the scope of this experiment.

[Apache-2.0](LICENSE) covers original code. Upstream inputs retain their own terms.
