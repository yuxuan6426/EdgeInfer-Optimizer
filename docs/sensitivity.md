# How sensitive are the CPU decisions?

The original two trials use independent machines and the **same 437 held-out sentences**. They show run-to-run variation in latency. Counting the sentences twice would overstate the amount of accuracy evidence.

## Results on the stored records

| Endpoint | Run A | Run B |
| --- | ---: | ---: |
| Two-thread INT8 text, observed median P95 gain | 78.54% | 80.19% |
| Middle 95% of resampled median gains | 73.106% to 80.041% | 78.998% to 80.264% |
| Draws meeting the latency thresholds | 10,000 / 10,000 | 10,000 / 10,000 |
| Single-thread INT8 text, middle 95% | 67.149% to 67.852% | 67.581% to 67.806% |
| Rewritten single-thread digit model, middle 95% | −8.828% to 15.717% | −19.143% to 7.107% |
| Rewritten digit model draws meeting latency thresholds | 279 / 10,000 | 27 / 10,000 |

The sentiment model lost four FP32-correct labels and recovered two FP32 errors. The observed accuracy loss is 0.458 percentage points. The middle 95% of paired resampled losses spans **−0.686 to +1.602 points**. Of 10,000 draws, 8,528 meet the one-point limit. A new deployment that requires stronger assurance should evaluate the frozen choice on fresh, representative labels before relying on that limit. The same samples cannot establish a population guarantee. The two image choices remain FP32.

## How to reproduce

On a remote worker with NumPy 1.26.4 run

```sh
python tools/resample results/cpu-51718178283 results/cpu-51719683471
```

[Implementation](../tools/resample) · [two JSON lines](../evidence/cpu/sensitivity.jsonl) · [first run](https://github.com/yuxuan6426/EdgeInfer-Optimizer/actions/runs/51726013217) · [continuous check](../.github/workflows/sensitivity.yml)

1. Verify each source checksum and recompute the original verdict. Take the last confirmation attempt of each fixed finalist. Keep each A/B pair together, preserving the order stratum and round sizes. Draw with replacement independently within each stratum. Calculate the linear P95 of each side and 100 × (1 − candidate / baseline) per round.
2. Report the 2.5th, 50th and 97.5th percentiles across 10,000 medians of three round gains. The frequency counts draws with three positive gains and median gain at least 5%. It covers those two conditions alone. The original review still enforces control, order, percentile and holdout gates.
3. For quality, pair the binary correctness indicators by example. Sample counts of recovered, unchanged and lost examples from their empirical multinomial distribution with seed 6426. This matches resampling paired examples for the net loss statistic. Negative loss means improvement.
4. These are post-hoc sensitivity ranges conditional on measured requests and fixed candidates. They do not account for selection, serial dependence between neighboring requests, unseen machines or dataset shift. Frequencies are descriptive and have no interpretation as the probability that deployment will pass.

The two prefixed output lines, including their LF endings, have SHA-256 `6fe280a17bc1b607d2fba81fbf8f41599d250f60cd7a6fbe9ebe5736e346a521` on both GitHub Actions (AMD EPYC 9V74, Python 3.11.18, NumPy 1.26.4) and SCNet H002 (one core of the 7285H queue, Python 3.8.10, NumPy 1.24.4). The JSONL file omits the `SENSITIVITY ` prefix. This is a second implementation environment for the same analysis of stored measurements.
