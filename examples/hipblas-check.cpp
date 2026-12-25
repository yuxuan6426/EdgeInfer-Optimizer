// SPDX-License-Identifier: Apache-2.0
// A device conformance check for the three DistilBERT projection shapes.
// One visible HIP device. Synthetic data. No inference or latency claim.
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

static void checked(int code, int line) {
    if (code != 0) {
        std::fprintf(stderr, "device call failed line=%d status=%d\n", line, code);
        std::exit(2);
    }
    return;
}
#define CHECK(expr) checked(static_cast<int>(expr), __LINE__)

static void fill(std::vector<float>& data, std::mt19937& gen) {
    for (auto& v : data) {
        v = (int(gen() % 17) - 8) / 32.0f;
    }
    return;
}

static size_t check_shape(hipblasHandle_t h, int m, int k, int n) {
    std::mt19937 gen(6426);
    std::vector<float> a(m * k), b(k * n), ref(m * n, 0), out(m * n);
    fill(a, gen);
    fill(b, gen);
    const size_t na = a.size() * sizeof(float);
    const size_t nb = b.size() * sizeof(float);
    const size_t nc = out.size() * sizeof(float);
    float *da = nullptr, *db = nullptr, *dc = nullptr;
    CHECK(hipMalloc(reinterpret_cast<void**>(&da), na));
    CHECK(hipMalloc(reinterpret_cast<void**>(&db), nb));
    CHECK(hipMalloc(reinterpret_cast<void**>(&dc), nc));
    CHECK(hipMemcpy(da, a.data(), na, hipMemcpyHostToDevice));
    CHECK(hipMemcpy(db, b.data(), nb, hipMemcpyHostToDevice));
    CHECK(hipMemset(dc, 0, nc));
    const float alpha = 1.0f, beta = 0.0f;
    // Row-major A B corresponds to column-major B^T A^T.
    CHECK(hipblasSgemm(h, HIPBLAS_OP_N, HIPBLAS_OP_N, n, m, k, &alpha,
                       db, n, da, k, &beta, dc, n));
    CHECK(hipDeviceSynchronize());
    CHECK(hipMemcpy(out.data(), dc, nc, hipMemcpyDeviceToHost));
    CHECK(hipFree(dc));
    CHECK(hipFree(db));
    CHECK(hipFree(da));

    // Every term is a multiple of 1/1024. The absolute integer numerator
    // of any partial sum is at most 3072 * 64, exactly representable in FP32.
    for (int i = 0; i < m; ++i)
        for (int t = 0; t < k; ++t)
            for (int j = 0; j < n; ++j)
                ref[i*n+j] += a[i*k+t] * b[t*n+j];

    size_t nonzero = 0;
    float error = 0;
    for (size_t i = 0; i < out.size(); ++i) {
        if (!std::isfinite(out[i])) std::exit(3);
        nonzero += ref[i] != 0;
        error = std::max(error, std::abs(ref[i] - out[i]));
    }
    std::printf("SGEMM m=%d k=%d n=%d checked=%zu nonzero=%zu max_abs=%.9g\n",
                m, k, n, out.size(), nonzero, error);
    if (nonzero == 0 || error != 0.0f) std::exit(4);
    return out.size();
}

int main() {
    int count = 0;
    CHECK(hipGetDeviceCount(&count));
    if (count != 1) {
        std::fprintf(stderr, "expected one visible HIP device, observed %d\n", count);
        return 1;
    }
    CHECK(hipSetDevice(0));
    hipDeviceProp_t prop{};
    CHECK(hipGetDeviceProperties(&prop, 0));
    std::printf("HIP name=%s arch=%s visible=%d\n", prop.name, prop.gcnArchName, count);
    hipblasHandle_t handle{};
    CHECK(hipblasCreate(&handle));
    size_t total = 0;
    for (int m : {16, 32, 64}) {
        total += check_shape(handle, m, 768, 768);
        total += check_shape(handle, m, 768, 3072);
        total += check_shape(handle, m, 3072, 768);
    }
    CHECK(hipblasDestroy(handle));
    std::printf("DEVICE_CHECK_OK shapes=9 elements=%zu\n", total);
}
