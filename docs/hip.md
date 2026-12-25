# HIP projection check

This optional test isolates the three dense projection **shapes** in the [SST-2 checkpoint configuration](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english/blob/714eb0fa89d2f80546fda750413ed43d93601a13/config.json). Batch size is one. Lengths 16, 32 and 64 match the [CPU input manifest](../results/cpu-51718178283/manifest.json). It calls the installed [hipBLAS SGEMM](https://rocm.docs.amd.com/projects/hipBLAS/en/latest/reference/hipblas-api-functions.html) on a single allocated device.

On a compatible worker with HIP, hipBLAS and one visible device, from the repository root run

```sh
hipcc -std=c++17 -O2 examples/hipblas-check.cpp -lhipblas -o check-projections
./check-projections
```

The check uses synthetic matrices with small binary fractions. A direct CPU loop independently checks every output. The chosen values permit exact accumulation in FP32. Non-finite values, any difference, an all-zero reference or an unexpected device count fail the check. A pass covers synthetic dense projections at these nine shapes only. Model weights, graph assignment, INT8 operators, service latency and end-to-end CPU versus accelerator comparisons remain outside this test.

The provider supplies the runtime and compiler under its own terms. This repository distributes the test source only.

## BW, one allocated device

[First source revision](https://github.com/yuxuan6426/EdgeInfer-Optimizer/blob/9884fae35fec1452132c94748f9a0d0062bf39b2/examples/hipblas-check.cpp) · [sanitized stdout](../evidence/hip/bw-01.txt)

SCNet D003 allocated one BW 64 GB DCU on a Hygon C86 host with DTK 25.04.4. The Git blob was checked on the worker before compilation. The batch job completed with exit code 0. All 516,096 values across nine SGEMMs matched exactly. The compiler warned that the void input generator fell through to its end. The next revision uses explicit returns to allow a stricter build. No conclusion about ONNX provider support follows from a BLAS call.

## Reconciliation

The first strict multi-target build exceeded its four-minute allocation. A [targeted build](https://github.com/yuxuan6426/EdgeInfer-Optimizer/blob/a6c005bfc46755678e282b4e5e07c28c6da7deaa/examples/hipblas-check.cpp) using `hipcc --offload-arch=gfx936 -std=c++17 -O2 -Werror=return-type` compiled and ran all nine shapes. Its final comparison deliberately failed on a mismatch with the published transcription. At (M, K, N) = (64, 768, 3072) the reference had 196,487 nonzero entries out of 196,608. The first copy had the last two digits reversed. Both runs produced identical raw stdout and zero maximum absolute error.

To check this record, the Git blob ID of [the 11 output lines](../evidence/hip/bw-01.txt) including LF endings must equal `be89147b1685ba75536ac39f6869265869ca36cc`. Both original files were hashed on the compute worker. The corrected blob was verified through GitHub before publication.

## Final check

After the correction the allocated BW worker rebuilt the source for gfx936 with strict return-type checks. The repeat finished in 14 seconds with exit code 0. Its output matched both earlier worker files and the published blob byte for byte.

```sh
timeout -k 5s 120s hipcc --offload-arch=gfx936 -std=c++17 -O2 -Werror=return-type examples/hipblas-check.cpp -lhipblas -o check-projections
timeout -k 5s 60s ./check-projections > check.txt
cmp check.txt evidence/hip/bw-01.txt
git hash-object check.txt
```

Use the target flag only on a worker reporting gfx936. Start a fresh executable for each test and stop on a nonzero exit code.
