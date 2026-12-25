# Frozen CPU comparison after v0.1.0

The [release](https://github.com/yuxuan6426/EdgeInfer-Optimizer/releases/tag/v0.1.0) stays fixed at `6513803`. These follow-up observations use ONNX Runtime 1.24.4. The two GitHub jobs rebuilt the graphs and screened 12 configurations per task. InkStone replayed the same serialized FP32 and INT8 files at fixed settings without timing or tuning. The text graph SHA-256 is `7a24c16902c26b9f8b71aeade5eff42a2e443e686436549b4cd2f399dcc008bd`.

| CPU | Text FP32 / INT8 correct out of 437 | Text result | Image result |
| --- | --- | --- | --- |
| [EPYC 9V45](../results/cpu-51755963219/summary.json) | 397 / 395 | INT8, two threads, 76.83% median P95 reduction | Original FP32, one thread |
| [Neoverse-V3](../results/cpu-51756022541/summary.json) | 397 / 392 | FP32 retained despite 87.04% median reduction for INT8 | Original FP32, two threads, 18.48% median reduction |
| InkStone Hygon C86-4G OPN 7491 | 397 / 213 | Failed accuracy | 4953 / 4949 of 5001 |
| InkStone Arm implementer 0x48 part 0xd01 | 397 / 393 | Passed accuracy only | 4953 / 4954 of 5001 |

The one percentage point rule allows four net misses here. Five triggers fallback. On the InkStone workers the one- and two-thread INT8 correctness vectors matched for each model. The Arm text vector differed from the prior Neoverse-N2 INT8 result on just one example. This observation applies to these builds and targets, without identifying a particular CPU instruction. Both InkStone runs used Python 3.11.15, NumPy 1.26.4, four vCPUs, 16 GB and CPUExecutionProvider. The offline export used ORT and reproduced Olive 0.13.0 serialization, checked against stored graph digests. The frozen image INT8 file was the x86 preview graph.

The [Hygon diagnostic](../evidence/range/hygon-01.json) used the separate 435-example search split. The original signed graph scored 211 with full optimization, 213 with basic optimization and 397 in FP32. None of the predeclared alternatives passed. The three arithmetic checks had 64, 0 and 0 mismatches respectively. Run [the probe](int8-probe.md) before moving a CPU recipe. Always validate labeled accuracy on the target.

## Replay without inference

[Original x86 job](https://github.com/yuxuan6426/EdgeInfer-Optimizer/actions/runs/51755963219) · [Original Arm job](https://github.com/yuxuan6426/EdgeInfer-Optimizer/actions/runs/51756022541)

~~~bash
for run in 51755963219 51756022541; do
  (cd results/cpu-$run && sha256sum -c SOURCE.SHA256 && sha256sum -c SHA256SUMS) || exit 1
  python tools/check_reports results/cpu-$run || exit 1
done
(cd evidence/range && sha256sum -c hygon-01.sha256)
python tools/review-range evidence/range/hygon-01.json
python tools/test-int8-probe
python tools/replay-frozen
~~~

The [two saved deltas](../evidence/cpu/frozen-deltas.json) record changes in correctness relative to the preview FP32 vector. Image indices are zero-based. For text, expand the hexadecimal mask to 437 binary digits with leading zeros. The leftmost bit corresponds to the first example. No raw input or model is distributed. The comparisons reuse the same holdout and do not establish an independent accuracy estimate.
