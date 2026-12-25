# Compute history

The [CPU preview](https://github.com/yuxuan6426/EdgeInfer-Optimizer/releases/tag/v0.1.0-cpu.1) and its ancestors are immutable references for the published measurements. This table links each of their commits to the matching job or source of evidence. A dash in the job column means there was no GitHub Actions job on the commit. The provider's machine class is shown when an exact processor model was not logged. No processor model has been inferred from another worker.

## CPU preview · 25 December 2026

| Commit | Platform and device | GitHub run | Outcome |
| --- | --- | --- | --- |
| [`b9ce9ae1cc`](https://github.com/yuxuan6426/EdgeInfer-Optimizer/commit/b9ce9ae1cce98f260f1306512cb575758e0e7d20) | — | — | Repository initialization and license. No project job. |
| [`8adc86ade4`](https://github.com/yuxuan6426/EdgeInfer-Optimizer/commit/8adc86ade47654a6da71261c0bd054a89a65d7c2) | — | — | Source only. The next change ran this smoke test. |
| [`e9f2296209`](https://github.com/yuxuan6426/EdgeInfer-Optimizer/commit/e9f22962092b299a4554d6c3184b6a60e71f0c49) | GitHub Actions · standard ubuntu-24.04 x64 | [success · 51716384009](https://github.com/yuxuan6426/EdgeInfer-Optimizer/actions/runs/51716384009) | ORT sigmoid, 60 outputs verified. |
| [`6e632cca8a`](https://github.com/yuxuan6426/EdgeInfer-Optimizer/commit/6e632cca8a9ccd61bfbdf5a512a1bf01bc568e45) | GitHub Actions · standard ubuntu-24.04 x64 | [success · 51716686340](https://github.com/yuxuan6426/EdgeInfer-Optimizer/actions/runs/51716686340) | Pinned upstream examples and percentile comparison. |
| [`94845e40fe`](https://github.com/yuxuan6426/EdgeInfer-Optimizer/commit/94845e40fe09477df48f28f6252b0820a54b8b20) | GitHub Actions · standard ubuntu-24.04 x64 | [failure · 51716970455](https://github.com/yuxuan6426/EdgeInfer-Optimizer/actions/runs/51716970455) | Real inputs loaded. Olive import failed, see following fix. |
| [`ad6c5f48c8`](https://github.com/yuxuan6426/EdgeInfer-Optimizer/commit/ad6c5f48c873b378614e580d5560cffb28fedc40) | GitHub Actions · standard ubuntu-24.04 x64 | [success · 51717206586](https://github.com/yuxuan6426/EdgeInfer-Optimizer/actions/runs/51717206586) | Pinned telemetry dependency. Both transformations passed. |
| [`3831270d00`](https://github.com/yuxuan6426/EdgeInfer-Optimizer/commit/3831270d005ca36c2ba47fe5afb13acb637ba50b) | GitHub Actions · standard ubuntu-24.04 x64 | [success · 51717593582](https://github.com/yuxuan6426/EdgeInfer-Optimizer/actions/runs/51717593582) | Screening pilot. Superseded peak memory measurement. |
| [`7ae0b81caf`](https://github.com/yuxuan6426/EdgeInfer-Optimizer/commit/7ae0b81caf057863a58fdf8665a7fb5b41a6c825) | — | — | Protocol and labels frozen before acceptance. |
| [`6d3103665c`](https://github.com/yuxuan6426/EdgeInfer-Optimizer/commit/6d3103665c90cf76cd220d0f6f93487369411782) | GitHub Actions · standard ubuntu-24.04 x64 · AMD EPYC 9V74 (4 vCPU) | [success · 51718178283](https://github.com/yuxuan6426/EdgeInfer-Optimizer/actions/runs/51718178283) | Paired confirmation A, image and text. |
| [`a3be438924`](https://github.com/yuxuan6426/EdgeInfer-Optimizer/commit/a3be4389245a775aff2ba91d981053d33f50bbab) | — | — | Documentation and input provenance only. |
| [`6bc0970a63`](https://github.com/yuxuan6426/EdgeInfer-Optimizer/commit/6bc0970a63ab2a15ad9b55a6fc1318ae57419053) | Intern InkStone · CPU-4C-16G | — | Job reached the repository download stage. DNS lookup failed before Python started. |
| [`e3050069b4`](https://github.com/yuxuan6426/EdgeInfer-Optimizer/commit/e3050069b4f9ea0ea5c425ac5b89127c8a1150c0) | GitHub Actions · standard ubuntu-24.04 x64 · AMD EPYC 9V74 (4 vCPU) | — | Records from [A](https://github.com/yuxuan6426/EdgeInfer-Optimizer/actions/runs/51718178283), no new measurement. |
| [`0b89551e6e`](https://github.com/yuxuan6426/EdgeInfer-Optimizer/commit/0b89551e6e22403bf2676f47b2524fd55a2471b5) | GitHub Actions · standard ubuntu-24.04 x64 · AMD EPYC 9V74 (4 vCPU) | [success · 51719683471](https://github.com/yuxuan6426/EdgeInfer-Optimizer/actions/runs/51719683471) | Replayed A, then full independent measurement B. |
| [`bb43b81a00`](https://github.com/yuxuan6426/EdgeInfer-Optimizer/commit/bb43b81a0058179ff1f229d83eefce2ffae90c46) | GitHub Actions · standard ubuntu-24.04 x64 | [success · 51720693437](https://github.com/yuxuan6426/EdgeInfer-Optimizer/actions/runs/51720693437) | Verified both runs. New data from [B](https://github.com/yuxuan6426/EdgeInfer-Optimizer/actions/runs/51719683471), AMD EPYC 9V74 (4 vCPU). |
| [`6b9a08abf9`](https://github.com/yuxuan6426/EdgeInfer-Optimizer/commit/6b9a08abf9b91b1542ffe121b2d0d85b28a8f19a) | GitHub Actions · standard ubuntu-24.04 x64 | [success · 51720854562](https://github.com/yuxuan6426/EdgeInfer-Optimizer/actions/runs/51720854562) | Checked file hashes and HTML, CSV, JSON and configuration replay. |
| [`0c49d36b04`](https://github.com/yuxuan6426/EdgeInfer-Optimizer/commit/0c49d36b04b0962d443c24368b4bf91112e105c5) | GitHub Actions · standard ubuntu-24.04 x64 | [success · 51720912277](https://github.com/yuxuan6426/EdgeInfer-Optimizer/actions/runs/51720912277) | Reconstructed both selected graphs from pinned sources and matched the correctness vectors. |
| [`c42ca01131`](https://github.com/yuxuan6426/EdgeInfer-Optimizer/commit/c42ca011312d53966addbc8931247976cf1f78b8) | — | — | Documentation and CPU preview tag. See the separate replays below. |

The ten GitHub jobs used the standard Linux runner image `ubuntu-24.04`, build `20261129.29.1`. The two independent measurements include [environment A](../results/cpu-51718178283/environment.json) and [environment B](../results/cpu-51719683471/environment.json). Only those two jobs reported the CPU model in this series.

## Additional checks of the release

- SCNet H002, shared 7285H 32C / 128 GB queue, one allocated core per check, Python 3.8.10. The first job confirmed the percentile boundary at 200 and 400 samples. The second verified the Git blob identities of the reviewer and both manifests, verified all 24 SHA-256 records and reproduced both final choices from stored timings. These checks measured no inference latency.

## Follow-up experiments

| Platform | Worker | Scope and evidence |
| --- | --- | --- |
| SCNet H002 | 7285H queue, one CPU core | Recomputed [sensitivity estimates](sensitivity.md) from both stored trials with NumPy 1.24.4. Output matched the GitHub worker byte for byte. |
| Intern InkStone | 4 CPU cores, 16 GB, aarch64 | Offline review of both CPU runs, a PyTorch 2.7.1+cpu numerical check and a second PyTorch check of a 16×768 by 768×3072 product. ONNX Runtime was unavailable in this image. |
| SCNet D003 | BW 64 GB DCU, gfx936, DTK 25.04.4 | [Nine synthetic projections](hip.md). A multi-target compile hit the time limit. A strict targeted build exposed a transcription error in the record. The corrected record passed a fresh comparison. |
| GitHub Actions | Neoverse-N2, Xeon 6975P-C, EPYC 9V74 | [Two matched pairs](portability.md), each at a shared source revision. [Independent replay](https://github.com/yuxuan6426/EdgeInfer-Optimizer/actions/runs/51731623666) on EPYC 9V74 compared all six CPU reports. |
| GitHub Actions | AMD EPYC 7763 | [OpenVINO CPU probe](https://github.com/yuxuan6426/EdgeInfer-Optimizer/actions/runs/51729483084) verified FP32 outputs and a fully assigned fused subgraph on all tested widths. |
| GitHub Actions | Intel Xeon Platinum 8573C | [GPU package preflight](https://github.com/yuxuan6426/EdgeInfer-Optimizer/actions/runs/51730427956) checked download metadata and a source archive. The runner had no CUDA device. |

## How to trace a later commit

Open its full commit message. `Compute-Platform` identifies the service and `Compute-Target` names the provider class or measured device. `Validation` states what actually ran. `Evidence` points to the exact run or checked inputs. A submitted job is pending until its result is available. When a push starts a job, its final run URL becomes available after the commit exists. Use the check attached to that revision, then follow the evidence in the result commit.

Public records omit tenant identifiers, private dashboards, credentials and scheduler access information. Job diagnostics and quota receipts remain with the account owner. Documentation and metadata changes distinguish the source of earlier measurements from new execution.
