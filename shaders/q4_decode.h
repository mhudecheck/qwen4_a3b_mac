#pragma once
#include <metal_stdlib>

namespace {
using namespace metal;
struct Q4WordNibbles {
    half2 q04, q15, q26, q37;
};

// Target kernels subtract 8 from each nibble and use a pre-adjusted
// bias. DFlash2 supplies the original bias and uses uncentered nibbles.
// Moving the adjustment across a half-precision FMA can change the result.
template <bool Centered = true>
inline Q4WordNibbles q4_decode_word(uint packed) {
    const half2 q04 = as_type<half2>((packed & 0x000f000fu) | 0x64006400u) - half2(Centered ? 1032.0h : 1024.0h);
    const half2 q15 = as_type<half2>((packed & 0x00f000f0u) | 0x54005400u) - half2(Centered ? 72.0h : 64.0h);
    const uint p8 = packed >> 8;
    const half2 q26 = as_type<half2>((p8 & 0x000f000fu) | 0x64006400u) - half2(Centered ? 1032.0h : 1024.0h);
    const half2 q37 = as_type<half2>((p8 & 0x00f000f0u) | 0x54005400u) - half2(Centered ? 72.0h : 64.0h);
    return {q04, q15, q26, q37};
}

// Low-register float2 accumulator: M >= 2 already provides >= 4 independent FMA chains
// while halving per-token accumulator register footprint (10 regs vs 20 regs at M=5).
inline void q4_nibbles_accum2(Q4WordNibbles qn, float4 x0, float4 x1, thread float2& acc) {
    acc.x = fma(x0.x, float(qn.q04.x), acc.x);
    acc.y = fma(x0.y, float(qn.q15.x), acc.y);
    acc.x = fma(x0.z, float(qn.q26.x), acc.x);
    acc.y = fma(x0.w, float(qn.q37.x), acc.y);
    acc.x = fma(x1.x, float(qn.q04.y), acc.x);
    acc.y = fma(x1.y, float(qn.q15.y), acc.y);
    acc.x = fma(x1.z, float(qn.q26.y), acc.x);
    acc.y = fma(x1.w, float(qn.q37.y), acc.y);
}

template <bool Centered = true>
inline void q4_decode_word_f16(uint packed, half scale, half bias,
                               thread half4& w0, thread half4& w1) {
    const auto q = q4_decode_word<Centered>(packed);
    const half2 q04 = fma(q.q04, scale, bias);
    const half2 q15 = fma(q.q15, scale, bias);
    const half2 q26 = fma(q.q26, scale, bias);
    const half2 q37 = fma(q.q37, scale, bias);
    w0 = half4(q04.x, q15.x, q26.x, q37.x);
    w1 = half4(q04.y, q15.y, q26.y, q37.y);
}
} // namespace
