# EdgeInfer-Optimizer

Reproducible ONNX inference decisions for image and text classifiers.

**Bring-up.** The first remote CPU check compares ONNX Runtime's bundled sigmoid graph against NumPy on 60 fixed inputs. It verifies the runtime and output path. No latency or accuracy claims follow from this check.

## Hosted CPU smoke check

Use an isolated remote worker. For Python 3.10 use ONNX Runtime 1.23.2. The main acceptance suite targets Python 3.11+ and ONNX Runtime 1.24.4.

```bash
python -m pip install --only-binary=:all: numpy==1.26.4 onnxruntime==1.23.2
python smoke.py
```

A successful run prints a small JSON object and writes `smoke.json`. The check uses the [official ONNX Runtime example model](https://onnxruntime.ai/docs/api/python/auto_examples/plot_load_and_predict.html) from the installed wheel. No model is redistributed here.

## Target decision

Keep the FP32 baseline unless a candidate preserves labeled top-1 accuracy within one percentage point, improves single-request P95 in each of three paired rounds, and reaches at least 5% median improvement. Provider evidence and independent replay are part of acceptance.

Apache-2.0 for original source. NumPy (BSD-3-Clause) and ONNX Runtime (MIT) retain their upstream licenses.
