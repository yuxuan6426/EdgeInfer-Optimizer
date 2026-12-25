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

## First range results and a separate follow-up

[Run 51734318854](https://github.com/yuxuan6426/EdgeInfer-Optimizer/actions/runs/51734318854) used [revision 0a874b77](https://github.com/yuxuan6426/EdgeInfer-Optimizer/commit/0a874b778cd850e3261b2add961a0b56af7fcded). All three synthetic products matched on both workers. The signed graph with full optimization answered 397 of 435 correctly on each. With basic optimization the count was 396. Reduced range had 392 and unsigned weights had 390 on Xeon Platinum 8573C, 389 on Neoverse-N2. Neither change met the one-point threshold there. The same graph digests can be checked in the [x86 record](../evidence/range/x86-01.json) and [Arm record](../evidence/range/arm-01.json).

Before the next jobs, fix three additional partial-quantization choices using Olive's existing `nodes_to_exclude`. Number the 38 constant-weight MatMuls in graph order after applying ORT's own [Gemm normalization](https://github.com/microsoft/onnxruntime/blob/v1.24.4/onnxruntime/python/tools/quantization/onnx_quantizer.py#L62-L68). The source graph has 36 constant-weight MatMuls and two Gemms. An initial attempt to count only source MatMuls [stopped at the size assertion](https://github.com/yuxuan6426/EdgeInfer-Optimizer/actions/runs/51734725956). Keep that assertion and obtain names from the graph that the quantizer sees. For signed reduced range preserve the last two, or preserve the first six and final eight. For unsigned weights preserve the first six and final eight. Verify the graph has 36 or 24 MatMulInteger operations respectively. Each retained projection stays in floating point. These use three more one-thread configurations. The six main CPU configurations plus one basic-optimization control, two range alternatives and three exclusion settings total twelve unique settings. These are exploratory search results. No additional holdout search is allowed.

For a new T4 session, an optional [separate trace](../tools/trace-int8) checks the original signed model at all three widths after the primary experiment. It uses the same model and inputs, with no benchmark or decision change. Its observations pertain to that session only.

## Fixed partial quantization

[Run 51735065775](https://github.com/yuxuan6426/EdgeInfer-Optimizer/actions/runs/51735065775) compared [EPYC 9V45](../evidence/range/x86-02.json) and [Neoverse-N2](../evidence/range/arm-02.json) at the same [source revision](https://github.com/yuxuan6426/EdgeInfer-Optimizer/tree/673a3c9c675f869b5a73a26b43bd2fac4f339a3d). Both passed all three integer checks. The unsigned graph with fourteen projections left in FP32 scored 393 and 392 respectively, versus 397 for FP32. That one answer changes the threshold decision on the search split. Full signed INT8 with graph optimization level 99 got 397 on both workers. These controls have no additional holdout or latency evaluation.

Check an individual record with `python tools/review-range evidence/range/arm-02.json`. For a T4 record carrying an optional diagnostic, use the same reviewer on the complete paired record. The reviewer checks the host, graph and split against the main measurement. The two experiments use the same examples.
