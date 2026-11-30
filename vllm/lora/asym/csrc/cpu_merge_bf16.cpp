// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include <cstdint>
#include <cstring>

#if defined(_WIN32)
#define Asym_EXPORT __declspec(dllexport)
#else
#define Asym_EXPORT __attribute__((visibility("default")))
#endif

namespace {

float bf16_to_float(uint16_t value) {
    const uint32_t bits = static_cast<uint32_t>(value) << 16;
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

uint16_t float_to_bf16(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    if ((bits & 0x7fffffffU) > 0x7f800000U) {
        return static_cast<uint16_t>((bits >> 16) | 0x40U);
    }
    // Round to nearest, ties to even.
    return static_cast<uint16_t>((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
}

}  // namespace

extern "C" Asym_EXPORT void merge_weighted_bf16(
    const uint16_t* const* srcs, const float* weights, uint16_t* dst,
    int64_t numel, int k, int threads) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(threads) if (threads > 1)
#else
    (void)threads;
#endif
    for (int64_t i = 0; i < numel; ++i) {
        float sum = 0.0F;
        for (int j = 0; j < k; ++j) {
            sum += weights[j] * bf16_to_float(srcs[j][i]);
        }
        dst[i] = float_to_bf16(sum);
    }
}
