/***************************************************************************************************
 * Copyright (c) 2017 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this
 * list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 **************************************************************************************************/
// Adapted from CUTLASS4.8 NumericArrayConverter<float,uint8_t>.
// Upstream: https://github.com/NVIDIA/cutlass/blob/v4.8.0/include/cutlass/numeric_conversion.h
// Q6 bytes are 0..63: subtract32 together with the exact FP32 magic bias.
// Explicit round-to-nearest subtraction prevents contraction with ds scaling.
#pragma once
#include <cuda_runtime.h>
#include <cstdint>
namespace instinct::kernel::cuda::detail {
__device__ __forceinline__ float4 q6_f32_byteperm(std::uint32_t packed) {
    constexpr unsigned magic = 0x4B000000u;
    constexpr float bias = 8388640.f;
    return make_float4(
        __fsub_rn(__uint_as_float(__byte_perm(packed, magic, 0x7650)), bias),
        __fsub_rn(__uint_as_float(__byte_perm(packed, magic, 0x7651)), bias),
        __fsub_rn(__uint_as_float(__byte_perm(packed, magic, 0x7652)), bias),
        __fsub_rn(__uint_as_float(__byte_perm(packed, magic, 0x7653)), bias));
}
}  // namespace instinct::kernel::cuda::detail
