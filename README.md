# EdgeInfer-Optimizer

[![CPU acceptance](https://github.com/yuxuan6426/EdgeInfer-Optimizer/actions/workflows/cpu.yml/badge.svg)](https://github.com/yuxuan6426/EdgeInfer-Optimizer/actions/workflows/cpu.yml)
[![Evidence replay](https://github.com/yuxuan6426/EdgeInfer-Optimizer/actions/workflows/provider-replay.yml/badge.svg)](https://github.com/yuxuan6426/EdgeInfer-Optimizer/actions/workflows/provider-replay.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-24473c)](LICENSE)

**Should this model move to a GPU, stay on CPU, or use INT8?** EdgeInfer compares ONNX Runtime configurations on the same worker, using Microsoft Olive for tuning and quantization. It checks where operators ran, how many labels changed and whether single-request P95 improved in three paired rounds. If the evidence is weak, the original stays in place.

[中文说明](docs/zh.md) · [Changes](CHANGELOG.md) · [Compute history](docs/compute.md) · [Protocol](docs/protocol.md) · [Inputs and licenses](THIRD_PARTY.md)

## Start with the measurements

On two Colab Tesla T4 sessions, **digits stayed on the CPU and sentiment moved to CUDA**. Both comparisons used one interactive request at a time. Inputs were prepared on the host and outputs returned to the host. Each run tested 12 configurations per model, six per provider. The original one-thread FP32 CPU model ran on the same instance.

| Workload | Selected configuration | Paired P95 in ms, rounds 1 / 2 / 3 | Correct on holdout |
| --- | --- | --- | ---: |
| MNIST-12 · both sessions | CPU FP32, 1 thread | Kept the reference | 4,953 / 5,001 |
| DistilBERT SST-2 · [T4 A](results/providers/t4-01) | CUDA rewritten FP32, 2 host threads | 93.222 → 5.240 / 92.655 → 5.249 / 69.621 → 5.159 | 397 / 437 |
| DistilBERT SST-2 · [T4 B](results/providers/t4-02) | CUDA rewritten FP32, 1 host thread | 101.437 → 5.179 / 104.590 → 5.240 / 103.729 → 5.211 | 397 / 437 |

The median text reductions were **94.34% and 94.98%**. FP32 on CPU also got 397/437 correct. Both sessions reused the labels. The [third T4 control](docs/shared.md) gave all four FP32 CUDA settings the same CPU reference. Their P95 values ranged from 5.07 to 5.13 ms. No graph or thread setting cleared the other three. Try the original graph on CUDA first when reproducing this workload.

| What you need | Where to start |
| --- | --- |
| Inspect an actual decision | [T4 B offline HTML](https://github.com/yuxuan6426/EdgeInfer-Optimizer/blob/main/results/providers/t4-02/report.html?raw=1) · [24 candidates in CSV](results/providers/t4-02/decisions.csv) · [JSON](results/providers/t4-02/summary.json) · [Per-request timings](evidence/providers/t4-02.json) |
| Test a target CPU before downloading weights | [Run three MatMulInteger checks](docs/int8-probe.md) with `python int8_probe.py` |
| Understand a rejection | [8.06% apparent gain with order sensitivity](docs/providers.md#how-an-apparent-gain-failed-confirmation-on-a-second-cpu) · [INT8 dense operations running on CPU](docs/quantization-range.md) · [Architecture-dependent accuracy](docs/portability.md) |
| Repeat a measurement | [T4 notebooks and output recovery](docs/colab.md) · [ORT and OpenVINO on CPU](docs/providers.md) · [CPU workflow](https://github.com/yuxuan6426/EdgeInfer-Optimizer/actions/workflows/cpu.yml) |
| Verify results without weights | [Run the checks](https://github.com/yuxuan6426/EdgeInfer-Optimizer/actions/workflows/provider-replay.yml) · [Inspect the recovery test](https://github.com/yuxuan6426/EdgeInfer-Optimizer/actions/runs/51742243118) · [Public-record example](examples/replay.json) |

### Check a release and extract a configuration

On an approved remote worker with a trusted checkout, run from the repository root with Python 3.11 and assertions enabled. These commands use only the standard library. They need no GPU, network access or model weights.

```bash
python tools/check-release
python examples/show-choice --require-gpu evidence/providers/t4-02.json
```

The first command replays six CPU measurements, four same-host searches, three notebook transfers and the shared-reference control. The second writes verified JSON to stdout and diagnostics to stderr. Find the chosen provider, graph digest, thread count, model size, process memory, throughput and paired P95 in each task. [How to use the returned settings](docs/providers.md#extract-a-verified-choice).

## Same-host CPU provider search

[ORT CPU and OpenVINO CPU](docs/providers.md) · [EPYC 9V45 report](results/providers/openvino-01) · [Xeon Platinum 8573C report](results/providers/openvino-02)

On these two hosts the selected two-thread dynamic INT8 sentiment configuration reduced P95 by 76.39% and 73.86% relative to each host's single-thread ORT CPU reference. It got 395/437 correct. The strongest confirmed OpenVINO CPU alternatives used FP32, reduced P95 by 51.84% and 48.82%, and got 397/437 correct. The two runs kept the original digit model.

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

The CPU-only grid has 12 cells per task including the baseline. The paired provider grid has six cells per provider per task, all at ORT level 99. The recipe uses the existing [Olive sampler and metrics](search.py), [Olive tuning pass](native.py), [ORT quantizer](models.py) and [ORT timing helper](screen.py). It benchmarks configurations within one percentage point of FP32 accuracy. It confirms up to three eligible alternatives per provider using A/A controls and randomly balanced AB/BA order in fresh sessions. A configuration must improve every round and achieve at least 5% median improvement, with a disjoint final accuracy check. See the [predeclared measurement protocol](docs/protocol.md).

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

These measurements apply to the sampled hosts and models. CUDA evidence covers Tesla T4. [SCNet BW](docs/hip.md) covers nine synthetic matrix shapes only. AMD GPUs, MetaX, Ascend and mobile devices still require separate model-level measurements. The [InkStone result](evidence/cpu/inkstone-fp32.json) covers offline FP32 accuracy on Arm. Compare identical thread counts when attributing a change to INT8. End-to-end server queues, decoding and tokenization are outside the timed region. Peak resident memory includes the worker process, libraries and prepared data. MLPerf results are outside the scope of this experiment.

[Apache-2.0](LICENSE) covers original code. Upstream inputs retain their own terms.

[Four CPU targets and two release reruns](docs/frozen-cpu.md)
