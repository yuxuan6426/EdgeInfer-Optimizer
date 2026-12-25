# HIP projection check

This optional test isolates the three dense projection **shapes** in the [SST-2 checkpoint configuration](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english/blob/714eb0fa89d2f80546fda750413ed43d93601a13/config.json). Batch size is one. Lengths 16, 32 and 64 match the [CPU input manifest](../results/cpu-51718178283/manifest.json). It calls the installed [hipBLAS SGEMM](https://rocm.docs.amd.com/projects/hipBLAS/en/latest/reference/hipblas-api-functions.html) on a single allocated device.

On a compatible worker with HIP, hipBLAS and one visible device, from the repository root run

```sh
hipcc -std=c++17 -O2 examples/hipblas-check.cpp -lhipblas -o check-projections
./check-projections
```

The check uses synthetic matrices with small binary fractions. A direct CPU loop independently checks every output. The chosen values permit exact accumulation in FP32. Non-finite values, any difference, an all-zero reference or an unexpected device count fail the check. A pass covers synthetic dense projections at these nine shapes only. Model weights, graph assignment, INT8 operators, service latency and end-to-end CPU versus accelerator comparisons remain outside this test.

The provider supplies the runtime and compiler under its own terms. This repository distributes the test source only.
