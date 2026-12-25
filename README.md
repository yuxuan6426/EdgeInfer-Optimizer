# EdgeInfer-Optimizer

[![CPU acceptance](https://github.com/yuxuan6426/EdgeInfer-Optimizer/actions/workflows/cpu.yml/badge.svg)](https://github.com/yuxuan6426/EdgeInfer-Optimizer/actions/workflows/cpu.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-24473c)](LICENSE)

**Which ONNX configuration would you actually deploy?** Compare the native Olive tuning mean, mean on a matched trace and single-request P95. Then confirm the finalists against FP32 on the same CPU. A smaller model can lose on both latency and accuracy.

[中文说明](docs/zh.md) · [Changes](CHANGELOG.md) · [Compute history](docs/compute.md) · [Protocol](docs/protocol.md) · [Inputs and licenses](THIRD_PARTY.md) · [Public-record example](examples/replay.json)

## Same-host provider search

[Compare ORT CPU with OpenVINO CPU](docs/providers.md) · [Offline report](https://github.com/yuxuan6426/EdgeInfer-Optimizer/blob/main/results/providers/openvino-01/report.html?raw=1) · [All 24 configurations](results/providers/openvino-01/decisions.csv) · [Replay](https://github.com/yuxuan6426/EdgeInfer-Optimizer/actions/workflows/provider-replay.yml)

On one EPYC 9V45 worker the fastest confirmed dynamic INT8 sentiment configuration reduced P95 by 76.39%. The OpenVINO CPU FP32 rewrite reduced it by 51.84% and got two more held-out labels correct. Both comparisons use the same one-thread ORT CPU reference. For digits, the decision was to keep the original.

## Portability check · the same INT8 file crosses the accuracy limit

**Do not assume the x64 choice transfers to ARM.** On [Neoverse-N2](results/cpu-51727569530) the two-thread INT8 sentiment candidate reduced P95 by 85.29% and lost 5 of 437 held-out labels on net. The 1.14 percentage point drop exceeded the one-point limit, so the decision was FP32. On [Xeon 6975P-C](results/cpu-51727569593) the same INT8 graph lost 2 on net and passed. Both jobs used the same commit. [Inspect the comparison](docs/portability.md).

## CPU preview · two clean runs

On two standard hosted x86-64 workers reporting AMD EPYC 9V74, both runs chose the original graph for handwritten digits and a dynamic INT8 model for sentiment. The reference uses one thread with all ORT graph optimizations. Numbers below are the median of three paired P95 improvements in each run. A negative number means higher latency.

| Comparison against one-thread FP32 | Run A | Run B | Correct on holdout | Decision |
| --- | ---: | ---: | ---: | --- |
| MNIST-12 · rewritten FP32, one thread | −1.07% | −0.41% | 4,953 / 5,001 | Keep original |
| DistilBERT · dynamic INT8, one thread | 67.59% | 67.74% | 395 / 437 | Same-thread comparison |
| DistilBERT · dynamic INT8, two threads | **78.54%** | **80.19%** | 395 / 437 | Selected with two threads |

Sentiment FP32 got 397 / 437 correct. INT8 lost two correct outcomes overall, a 0.458 percentage point drop. The larger gain includes the effect of changing threads. The digit model shrank from 26,143 to 19,931 bytes after static quantization, yet its one-thread screening P95 in run B grew from 0.0371 to 0.0758 ms. It missed the shortlist. In that same run, the matched mean favored the rewritten digit model while the P95 favored the original. Paired confirmation kept the original.

**How much confidence should we put in these choices?** [Paired resampling](docs/sensitivity.md) kept the text P95 gain above the latency thresholds in all 10,000 draws per run. The one-point accuracy limit held in 8,528 draws on the same 437 sentences. Recheck with fresh labels before a quality-sensitive rollout.

| Evidence | Download or inspect |
| --- | --- |
| A · [Run 51718178283](https://github.com/yuxuan6426/EdgeInfer-Optimizer/actions/runs/51718178283) | [HTML](https://github.com/yuxuan6426/EdgeInfer-Optimizer/blob/main/results/cpu-51718178283/report.html?raw=1) · [CSV](results/cpu-51718178283/decisions.csv) · [JSON](results/cpu-51718178283/summary.json) · [Traces](results/cpu-51718178283) |
| B · [Run 51719683471](https://github.com/yuxuan6426/EdgeInfer-Optimizer/actions/runs/51719683471) | [HTML](https://github.com/yuxuan6426/EdgeInfer-Optimizer/blob/main/results/cpu-51719683471/report.html?raw=1) · [CSV](results/cpu-51719683471/decisions.csv) · [JSON](results/cpu-51719683471/summary.json) · [Traces](results/cpu-51719683471) |

Save the self-contained HTML to read the full tables offline. Each run has 24 rows, raw nanoseconds, device events, input digests and checksums. [Replaying both runs](https://github.com/yuxuan6426/EdgeInfer-Optimizer/actions/runs/51720854562) verifies the published files with Python's standard library. The [48 predeclared fixtures](docs/decisions.csv) produced 32 correct decisions and 16 abstentions, including zero false approvals among 20 high-risk cases. These are regression tests of the recipe. We reuse the existing optimizers.

### Use the measured settings

[examples/cpu.json](examples/cpu.json) holds the selected configurations and graph digests. In a clean remote environment with the reference dependencies below, run `python examples/restore`. It fetches the pinned inputs, regenerates only the chosen transformation, checks both graph hashes and checks the full holdout correctness pattern against both published runs. The graphs stay in `work/image.onnx` and `work/text-int8.onnx`. Reuse [worker.session](worker.py) for the measured runtime settings. The [clean restoration test](https://github.com/yuxuan6426/EdgeInfer-Optimizer/actions/runs/51720912277) matched both runs. Choose **Actions → Restore CPU choices** to repeat this check on a public fork.

Use **Actions → Replay published evidence** to check the tables without downloading weights. To do the same on an offline remote worker with a verified checkout, run the following from its repository root.

```bash
for dir in results/cpu-*; do
  (cd "$dir" && sha256sum -c SOURCE.SHA256 && sha256sum -c SHA256SUMS) || exit 1
  python review.py "$dir" || exit 1
done
```

## What this experiment tests

| Task | Reference model | Transformation | Decision inputs |
| --- | --- | --- | --- |
| Handwritten digits | MNIST-12 | Basic ORT graph rewrite, separate static QDQ INT8 with MinMax calibration | Top-1 on real digits, CPU kernel placement and paired P95 |
| English sentiment | DistilBERT SST-2 | Basic ORT graph rewrite, separate dynamic per-channel INT8 using Olive | True labels, length-bucketed inputs and paired P95 |

The grid has 12 cells per task including the baseline. The recipe uses the existing [Olive sampler and metrics](search.py), [Olive tuning pass](native.py), [ORT quantizer](models.py) and [ORT timing helper](screen.py). It benchmarks configurations within one percentage point of FP32 accuracy. It confirms the top three alternatives using A/A controls and randomly balanced AB/BA order in fresh sessions. A configuration must improve every round and achieve at least 5% median improvement, with a disjoint final accuracy check. See the [predeclared measurement protocol](docs/protocol.md).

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
