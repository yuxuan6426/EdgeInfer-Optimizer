# Dynamic INT8 range diagnostic

## Question

On the initial Colab Tesla T4 worker, the CPU provider accepted 397 of 435 search labels with FP32. The per-channel signed INT8 file got only 211 correct on that host CPU. The CUDA-requested INT8 path got 213. Both failed the search accuracy check before timing or execution tracing. This first run did not record placement for the rejected path. A separate trace in the second session below identifies the mixed execution on that worker.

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

## T4 host CPU and mixed execution

[The second Colab record](../evidence/providers/t4-02.json) stores the measurements under `diagnostic`. The host reported a Xeon at 2.00 GHz with AVX2, AVX-512F and AVX-512BW visible. The VNNI flags checked by the script were absent. This describes what the VM exposed.

| MatMulInteger case, input 255, K = 768 | Exact int32 value | Observed on the Colab CPU | Different out of 64 |
| --- | ---: | ---: | ---: |
| Signed 127 | 24,871,680 | 12,582,528 | 64 |
| Signed 63 | 12,337,920 | 12,337,920 | 0 |
| Unsigned 127 | 24,871,680 | 24,871,680 | 0 |

The first result equals 384 × 32,767, consistent with summing 384 saturated signed 16-bit partial products. The model-level failure and the isolated product are separate observations. This experiment does not identify an executed instruction or show how much of the model's score loss it explains.

| Weights and exclusions | Correct out of 435 | Search gate |
| --- | ---: | --- |
| Original FP32 | 397 | Reference |
| Signed INT8, full ORT graph optimization | 211 | Reject |
| Signed INT8, basic graph optimization | 214 | Reject |
| Signed reduced range | 392 | Reject |
| Unsigned | 390 | Reject |
| Signed reduced range, last two left in FP32 | 392 | Reject |
| Signed reduced range, first six and final eight left in FP32 | 392 | Reject |
| Unsigned, first six and final eight left in FP32 | 393 | Pass on search only |

Four net losses pass and five fail at this sample size. The last row kept 24 integer projections and used 183,247,729 bytes. It has no holdout evaluation, timing or deployment recommendation. Its 393 correct answers split into 93/98, 210/233 and 90/104 at lengths 16, 32 and 64.

### Why the CUDA-requested INT8 result is excluded

The separate trace observed **38 MatMulInteger and 26 DynamicQuantizeLinear operations on CPU** at each length. Twelve MatMul operations executed on CUDA. The profile also includes device transfers. Reading only the requested provider would miss this mixed path. The selected FP32 text profiles, by contrast, show 48 CUDA MatMul and two CUDA Gemm events per length.

The archived classifier reported `insufficient` because an unfamiliar CPU operation appeared before MatMulInteger. The current [classifier](../provider_evidence.py) reports the explicit dense fallback, independent of the order of these operations. [The range reviewer](../tools/review-range) checks the original reason using the original order for the pinned source and displays the current interpretation separately. The search excluded INT8 on accuracy before this trace was taken. Neither interpretation changes the winner.

```bash
(cd evidence/providers && sha256sum -c t4-02.sha256)
python tools/review-range evidence/providers/t4-02.json
python tools/review-providers --require-gpu evidence/providers/t4-02.json
```
