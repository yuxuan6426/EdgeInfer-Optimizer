# Test the target CPU before transferring an INT8 recipe

Run the probe on the target CPU with the inference runtime you intend to use. It constructs three tiny ONNX graphs in memory. It needs no model, tokenizer, dataset, Olive installation or network access after setup. The reference setup uses Python 3.11, NumPy 1.26.4, ONNX 1.20.1 and ONNX Runtime 1.24.4.

```bash
python -m pip install --only-binary=:all: numpy==1.26.4 onnx==1.20.1 onnxruntime==1.24.4
python int8_probe.py
```

The program prints one JSON object on standard output. ORT may write warnings to standard error. `source=live` identifies a measurement. Every result carries `model_validated=false`.

| Exit | Status | Next step |
| ---: | --- | --- |
| 0 | `exact` | The three arithmetic cases matched. Test the model on labeled data on this CPU. |
| 1 | `signed_range_mismatch` | Signed 127 differed while the two controls matched. Keep FP32 until a candidate passes target validation. |
| 2 | `inconclusive` | Inspect dependencies, malformed records or mismatched control products. Keep FP32. |

Each case computes a 1 × 768 by 768 × 64 MatMulInteger with unsigned input 255 and zero points of zero. Every output is checked against exact int32 arithmetic. Signed 127 is the stress case. Signed 63 and unsigned 127 are controls. This isolates one shape on the CPU execution provider, with one thread. A mismatch can be consistent with [saturation](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html#when-and-why-do-i-need-to-try-u8u8). Identifying an instruction requires additional evidence.

## Replay an observation with Python alone

```bash
python int8_probe.py --record evidence/range/x86-02.json
python int8_probe.py --record evidence/providers/t4-02.json
```

The second example returns 1 because it tests the **host CPU** recorded in that session. Recorded mode inspects the three product summaries only. Use [the full reviewer](../tools/review-range) and the matching checksum file to audit all measurements. The [original diagnostic](quantization-range.md) calls the same probe before evaluating seven text configurations on the search split.

An exact result cannot clear a target for deployment. The [CPU comparison](portability.md) shows that the same dynamic INT8 file can cross the one-point limit even on workers with exact synthetic arithmetic in a separate run. Keep model accuracy, paired P95 and provider assignment as independent checks.
