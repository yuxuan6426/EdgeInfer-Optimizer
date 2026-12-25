# Dynamic INT8 range diagnostic

## Question

On the initial Colab Tesla T4 worker, the CPU provider accepted 397 of 435 search labels with FP32. The per-channel signed INT8 file got only 211 correct on that host CPU. The CUDA-requested INT8 path got 213. Both failed the search accuracy check before timing or execution tracing. The device responsible for the rejected path's computation remains undetermined.

[ORT's quantization guidance](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html#when-and-why-do-i-need-to-try-u8u8) describes possible saturation on some x86 paths using unsigned activations and signed weights. A large accuracy difference alone cannot identify this mechanism. [Olive 0.13.0](https://github.com/microsoft/Olive/blob/v0.13.0/olive/passes/onnx/quantization.py) provides controls for both weight range and signedness.

## Protocol fixed before collecting the diagnostic results

- Use the same 435 search examples, their existing split digest and one CPU thread. Never consult the final 437 labels in this diagnostic. Reuse the pinned input, tokenizer, Olive pass and ORT version. Require that the original dynamic INT8 graph has exactly the preview hash.
- Test a small isolated ONNX MatMulInteger with a 1 by 768 vector filled with 255 and a constant 768 by 64 matrix. Check each of the 64 outputs against int32 arithmetic at signed weights 127 and 63 and unsigned weight 127. Record integer differences even when the test disagrees. This stress case is independent of the model.
- Evaluate the signed per-channel model under full and basic graph optimizations. Generate a signed reduced-range graph and an unsigned graph with full graph optimization. Verify that 38 MatMulInteger weights were transformed. Save graph digests and weight ranges, total correct and per-width counts, changed correctness, and maximum logit deviation.
- A recovery is a diagnostic result only. It cannot change the frozen selection or authorize deployment. Host feature flags do not prove a particular kernel ran. A different worker may yield a different result. Input labels, activations and weights remain outside the repository.

On a clean authorized worker with the pinned CPU dependencies, run `EDGEINFER_REVISION="$(git rev-parse HEAD)" python tools/diagnose-range`. [The workflow](../.github/workflows/range.yml) covers separate standard x86-64 and arm64 runners. The resulting JSON is written to `out/range.json`.
