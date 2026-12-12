#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "qwen4/shader_types.h"
#include "math_utils.h"
#include "q4_decode.h"

using namespace metal;
using namespace qwen4::shader;

// Also included by moe_kernels.metal with only the Split-SoA helpers enabled.
namespace {
// Keep the short-row cache, but don't reserve a 32 KiB slab per linear group.
constant constexpr uint q4_max_cached_input = 512;

template <uint Group>
inline uint q4_row_bytes(uint k) { return k / 2 + 4 * (k / Group); }

inline uint q4_cache_index(uint i) {
    // Swizzle within each 32-float block: adjacent packed-weight loads use
    // different SRAM banks even when their activation vectors are 32 floats apart.
    return i ^ ((i >> 3) & 7u);
}

inline void q4_cache_input(threadgroup float* cache, device const float* x,
                           uint k, uint tid, uint threads) {
    auto dst = reinterpret_cast<threadgroup float4*>(cache);
    auto src = reinterpret_cast<device const packed_float4*>(x);
    for (uint i = tid; i < k / 4; i += threads) dst[q4_cache_index(i)] = float4(src[i]);
}

inline void q4_cache_input(threadgroup half* cache, device const half* x,
                           uint k, uint tid, uint threads) {
    auto dst = reinterpret_cast<threadgroup half4*>(cache);
    auto src = reinterpret_cast<device const packed_half4*>(x);
    for (uint i = tid; i < k / 4; i += threads) dst[q4_cache_index(i)] = half4(src[i]);
}

inline float4 q4_input4(threadgroup const half* x, uint i) {
    return float4(reinterpret_cast<threadgroup const half4*>(x)[q4_cache_index(i)]);
}

inline float4 q4_input4(device const half* x, uint i) {
    return float4(reinterpret_cast<device const packed_half4*>(x)[i]);
}

inline float4 q4_input4(threadgroup const float* x, uint i) {
    return reinterpret_cast<threadgroup const float4*>(x)[q4_cache_index(i)];
}

inline float4 q4_input4(device const float* x, uint i) {
    return float4(reinterpret_cast<device const packed_float4*>(x)[i]);
}

// 16B/8B-aligned vector input wrappers for guaranteed single wide coalesced loads.
struct AlignedFloatIn { device const float4* ptr; };
struct AlignedHalfIn { device const half4* ptr; };
inline float4 q4_input4(AlignedFloatIn x, uint i) { return x.ptr[i]; }
inline float4 q4_input4(AlignedHalfIn x, uint i) { return float4(x.ptr[i]); }

// Single-stream on-the-fly RMSNorm input adapter (aligned float4/half4, scalar inv_rms).
struct HcStreamNormIn {
    device const float4* streams;
    device const half4* norm_w;
    float inv_rms;
};
inline float4 q4_input4(HcStreamNormIn x, uint i) {
    return (x.streams[i] * x.inv_rms) * (1.0f + float4(x.norm_w[i]));
}

// Multi-stream on-the-fly HyperConnection RMSNorm input adapter (general fallback).
template <uint FixedHVec = 0>
struct HcNormInput {
    device const float* streams;
    device const half* norm_w;
    float4 inv_rms;
    uint h_vec; // hidden_size / 4
};

template <uint FixedHVec>
inline float4 q4_input4(HcNormInput<FixedHVec> x, uint i) {
    const uint s = FixedHVec == 512u ? (i >> 9) : (i / x.h_vec);
    const float4 v = float4(reinterpret_cast<device const packed_float4*>(x.streams)[i]);
    const float4 w = float4(reinterpret_cast<device const packed_half4*>(x.norm_w)[i]);
    return (v * x.inv_rms[s]) * (1.0f + w);
}

template <uint Words>
inline uint4 q4_load(device const uchar* w, uint i) {
    if constexpr (Words == 4) return reinterpret_cast<device const uint4*>(w)[i];
    if constexpr (Words == 2) return uint4(reinterpret_cast<device const uint2*>(w)[i], 0u, 0u);
    return uint4(reinterpret_cast<device const uint*>(w)[i], 0u, 0u, 0u);
}

// Extract 8 unsigned 4-bit nibbles from a 32-bit word as exact FP16 values
// centered by -8 (in [-8, +7]) using IEEE binary16 mantissa placement:
//   (w & 0x000f000f) | 0x64006400 == half2(1024 + n0, 1024 + n4) -> -1032.0h => (n0-8, n4-8)
//   (w & 0x00f000f0) | 0x54005400 == half2(  64 + n1,   64 + n5) ->   -72.0h => (n1-8, n5-8)
// Centering by -8 shrinks the affine bias term (b + 8*s) by ~15x for zero-mean
// weights, minimizing floating-point cancellation while keeping exact FP16 nibbles.
inline void q4_word_accum(uint packed, float4 x0, float4 x1,
                          thread float4& acc0, thread float4& acc1) {
    const half2 q04 = as_type<half2>((packed & 0x000f000fu) | 0x64006400u) - half2(1032.0h);
    const half2 q15 = as_type<half2>((packed & 0x00f000f0u) | 0x54005400u) - half2(72.0h);
    const uint p8 = packed >> 8;
    const half2 q26 = as_type<half2>((p8 & 0x000f000fu) | 0x64006400u) - half2(1032.0h);
    const half2 q37 = as_type<half2>((p8 & 0x00f000f0u) | 0x54005400u) - half2(72.0h);
    acc0.x = fma(x0.x, float(q04.x), acc0.x);
    acc0.y = fma(x0.y, float(q15.x), acc0.y);
    acc0.z = fma(x0.z, float(q26.x), acc0.z);
    acc0.w = fma(x0.w, float(q37.x), acc0.w);
    acc1.x = fma(x1.x, float(q04.y), acc1.x);
    acc1.y = fma(x1.y, float(q15.y), acc1.y);
    acc1.z = fma(x1.z, float(q26.y), acc1.z);
    acc1.w = fma(x1.w, float(q37.y), acc1.w);
}

// Single-accumulator variant for 4-row dots where 4 independent float4 chains
// already hide FMA latency at half the register footprint.
inline void q4_word_accum1(uint packed, float4 x0, float4 x1, thread float4& acc) {
    const half2 q04 = as_type<half2>((packed & 0x000f000fu) | 0x64006400u) - half2(1032.0h);
    const half2 q15 = as_type<half2>((packed & 0x00f000f0u) | 0x54005400u) - half2(72.0h);
    const uint p8 = packed >> 8;
    const half2 q26 = as_type<half2>((p8 & 0x000f000fu) | 0x64006400u) - half2(1032.0h);
    const half2 q37 = as_type<half2>((p8 & 0x00f000f0u) | 0x54005400u) - half2(72.0h);
    acc.x = fma(x0.x, float(q04.x), acc.x);
    acc.y = fma(x0.y, float(q15.x), acc.y);
    acc.z = fma(x0.z, float(q26.x), acc.z);
    acc.w = fma(x0.w, float(q37.x), acc.w);
    acc.x = fma(x1.x, float(q04.y), acc.x);
    acc.y = fma(x1.y, float(q15.y), acc.y);
    acc.z = fma(x1.z, float(q26.y), acc.z);
    acc.w = fma(x1.w, float(q37.y), acc.w);
}

template <typename X>
inline float q4_dot_uint4_preloaded(X x, uint vec_base, uint4 packed, float2 sb) {
    float4 q = 0.0f, xsum = 0.0f;
    #pragma clang loop unroll(full)
    for (uint word = 0; word < 4; ++word) {
        const float4 x0 = q4_input4(x, vec_base + 2 * word);
        const float4 x1 = q4_input4(x, vec_base + 2 * word + 1);
        xsum += x0 + x1;
        q4_word_accum1(packed[word], x0, x1, q);
    }
    const float xs = (xsum.x + xsum.y) + (xsum.z + xsum.w);
    const float qs = (q.x + q.y) + (q.z + q.w);
    return fma(qs, sb.x, xs * fma(8.0f, sb.x, sb.y));
}

// Explicit packed/meta slice Q4 dot (for stream-split slices of wide Split-SoA rows).
template <uint Group, bool Pair, uint Unroll = 2, typename X>
inline float2 q4_dot_slice_words(X x, device const uchar* w_pack, device const half2* w_meta,
                                 device const uchar* up_pack, device const half2* up_meta,
                                 uint k_slice, uint lane) {
    constexpr uint values = 32;
    constexpr uint lanes_per_group = Group / values;
    const uint leader = lane & ~(lanes_per_group - 1u);
    float acc = 0.0f, up_acc = 0.0f;
    #pragma clang loop unroll_count(Unroll)
    for (uint i = lane; i < k_slice / values; i += 32u) {
        const uint4 packed = reinterpret_cast<device const uint4*>(w_pack)[i];
        const uint4 up_packed = Pair ? reinterpret_cast<device const uint4*>(up_pack)[i] : uint4(0u);
        const uint g = i / lanes_per_group;
        const uint bits = lane == leader ? as_type<uint>(w_meta[g]) : 0u;
        const float2 sb = float2(as_type<half2>(simd_shuffle(bits, leader)));
        float2 up_sb = 0.0f;
        if constexpr (Pair) {
            const uint up_bits = lane == leader ? as_type<uint>(up_meta[g]) : 0u;
            up_sb = float2(as_type<half2>(simd_shuffle(up_bits, leader)));
        }
        float4 q = 0.0f, uq = 0.0f, xsum = 0.0f;
        #pragma clang loop unroll(full)
        for (uint word = 0; word < 4; ++word) {
            const uint j = i * 8u + 2u * word;
            const float4 x0 = q4_input4(x, j), x1 = q4_input4(x, j + 1u);
            xsum += x0 + x1;
            q4_word_accum1(packed[word], x0, x1, q);
            if constexpr (Pair) q4_word_accum1(up_packed[word], x0, x1, uq);
        }
        const float xs = (xsum.x + xsum.y) + (xsum.z + xsum.w);
        const float qs = (q.x + q.y) + (q.z + q.w);
        acc = fma(qs, sb.x, fma(xs, fma(8.0f, sb.x, sb.y), acc));
        if constexpr (Pair) {
            const float uqs = (uq.x + uq.y) + (uq.z + uq.w);
            up_acc = fma(uqs, up_sb.x, fma(xs, fma(8.0f, up_sb.x, up_sb.y), up_acc));
        }
    }
    return float2(simd_sum(acc), Pair ? simd_sum(up_acc) : 0.0f);
}

template <uint Lanes>
inline float q4_sum(float x) {
    if constexpr (Lanes == 32) return simd_sum(x);
    #pragma clang loop unroll(full)
    for (uint offset = Lanes / 2; offset > 0; offset /= 2) x += simd_shuffle_xor(x, offset);
    return x;
}

template <uint Group, uint Words, bool Pair, uint Lanes = 32, uint Unroll = 1,
          bool Reduce = true, typename X>
inline float2 q4_dot_words(X x, device const uchar* w, device const uchar* up, uint k, uint lane) {
    constexpr uint values = Words * 8;
    constexpr uint lanes_per_group = Group / values;
    auto meta = reinterpret_cast<device const half2*>(w + k / 2);
    device const half2* up_meta = nullptr;
    if constexpr (Pair) up_meta = reinterpret_cast<device const half2*>(up + k / 2);
    const uint leader = lane & ~(lanes_per_group - 1u);
    float acc = 0.0f, up_acc = 0.0f;
    #pragma clang loop unroll_count(Unroll)
    for (uint i = lane % Lanes; i < k / values; i += Lanes) {
        const uint4 packed = q4_load<Words>(w, i);
        const uint4 up_packed = Pair ? q4_load<Words>(up, i) : uint4(0u);
        // A single lane reads each affine pair; every lane reads unique nibbles.
        const uint bits = lane == leader ? as_type<uint>(meta[i / lanes_per_group]) : 0u;
        const float2 sb = float2(as_type<half2>(simd_shuffle(bits, leader)));
        float2 up_sb = 0.0f;
        if constexpr (Pair) {
            const uint up_bits = lane == leader ? as_type<uint>(up_meta[i / lanes_per_group]) : 0u;
            up_sb = float2(as_type<half2>(simd_shuffle(up_bits, leader)));
        }
        float4 q = 0.0f, uq = 0.0f, xsum = 0.0f;
        #pragma clang loop unroll(full)
        for (uint word = 0; word < Words; ++word) {
            const uint j = i * (2 * Words) + 2 * word;
            const float4 x0 = q4_input4(x, j), x1 = q4_input4(x, j + 1);
            xsum += x0 + x1;
            q4_word_accum1(packed[word], x0, x1, q);
            if constexpr (Pair) q4_word_accum1(up_packed[word], x0, x1, uq);
        }
        const float xs = (xsum.x + xsum.y) + (xsum.z + xsum.w);
        const float qs = (q.x + q.y) + (q.z + q.w);
        acc = fma(qs, sb.x, fma(xs, fma(8.0f, sb.x, sb.y), acc));
        if constexpr (Pair) {
            const float uqs = (uq.x + uq.y) + (uq.z + uq.w);
            up_acc = fma(uqs, up_sb.x, fma(xs, fma(8.0f, up_sb.x, up_sb.y), up_acc));
        }
    }
    const float result = Reduce ? q4_sum<Lanes>(acc) : acc;
    if constexpr (Pair) return float2(result, Reduce ? q4_sum<Lanes>(up_acc) : up_acc);
    return float2(result, 0.0f);
}

// 4-row SIMD32 affine Q4 dot sharing one activation load stream and x_sum across
// all 4 rows. Caller guarantees 16-byte alignment on w0..w3 and k % Group == 0.
template <uint Group, uint Unroll = 2, typename X>
inline float4 q4_dot_quad_words(X x, device const uchar* w0, device const uchar* w1,
                                device const uchar* w2, device const uchar* w3,
                                uint k, uint lane) {
    constexpr uint values = 32;
    constexpr uint lanes_per_group = Group / values;
    auto m0 = reinterpret_cast<device const half2*>(w0 + k / 2);
    auto m1 = reinterpret_cast<device const half2*>(w1 + k / 2);
    auto m2 = reinterpret_cast<device const half2*>(w2 + k / 2);
    auto m3 = reinterpret_cast<device const half2*>(w3 + k / 2);
    const uint leader = lane & ~(lanes_per_group - 1u);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    #pragma clang loop unroll_count(Unroll)
    for (uint i = lane; i < k / values; i += 32) {
        const uint4 p0 = reinterpret_cast<device const uint4*>(w0)[i];
        const uint4 p1 = reinterpret_cast<device const uint4*>(w1)[i];
        const uint4 p2 = reinterpret_cast<device const uint4*>(w2)[i];
        const uint4 p3 = reinterpret_cast<device const uint4*>(w3)[i];
        const uint g = i / lanes_per_group;
        const uint b0 = lane == leader ? as_type<uint>(m0[g]) : 0u;
        const uint b1 = lane == leader ? as_type<uint>(m1[g]) : 0u;
        const uint b2 = lane == leader ? as_type<uint>(m2[g]) : 0u;
        const uint b3 = lane == leader ? as_type<uint>(m3[g]) : 0u;
        float4 q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f, xsum = 0.0f;
        #pragma clang loop unroll(full)
        for (uint word = 0; word < 4; ++word) {
            const uint j = i * 8 + 2 * word;
            const float4 x0 = q4_input4(x, j), x1 = q4_input4(x, j + 1);
            xsum += x0 + x1;
            q4_word_accum1(p0[word], x0, x1, q0);
            q4_word_accum1(p1[word], x0, x1, q1);
            q4_word_accum1(p2[word], x0, x1, q2);
            q4_word_accum1(p3[word], x0, x1, q3);
        }
        const float xs = (xsum.x + xsum.y) + (xsum.z + xsum.w);
        const float2 sb0 = float2(as_type<half2>(simd_shuffle(b0, leader)));
        const float2 sb1 = float2(as_type<half2>(simd_shuffle(b1, leader)));
        const float2 sb2 = float2(as_type<half2>(simd_shuffle(b2, leader)));
        const float2 sb3 = float2(as_type<half2>(simd_shuffle(b3, leader)));
        a0 = fma((q0.x + q0.y) + (q0.z + q0.w), sb0.x, fma(xs, fma(8.0f, sb0.x, sb0.y), a0));
        a1 = fma((q1.x + q1.y) + (q1.z + q1.w), sb1.x, fma(xs, fma(8.0f, sb1.x, sb1.y), a1));
        a2 = fma((q2.x + q2.y) + (q2.z + q2.w), sb2.x, fma(xs, fma(8.0f, sb2.x, sb2.y), a2));
        a3 = fma((q3.x + q3.y) + (q3.z + q3.w), sb3.x, fma(xs, fma(8.0f, sb3.x, sb3.y), a3));
    }
    return float4(simd_sum(a0), simd_sum(a1), simd_sum(a2), simd_sum(a3));
}

// Lightweight fallback affine Q4 dot (Words=1, 4-byte aligned) for cold/arbitrary
// shapes so hot vectorized kernels avoid multi-template whole-function register bloat.
template <uint Group, typename X>
inline float q4_dot_fallback(X x, device const uchar* w, uint k, uint lane) {
    constexpr uint lanes_per_group = Group / 8u;
    auto meta = reinterpret_cast<device const half2*>(w + k / 2u);
    auto packed_w = reinterpret_cast<device const uint*>(w);
    float acc = 0.0f;
    for (uint i = lane; i < k / 8u; i += 32u) {
        const uint word = packed_w[i];
        const float2 sb = float2(meta[i / lanes_per_group]);
        const float4 x0 = q4_input4(x, 2u * i);
        const float4 x1 = q4_input4(x, 2u * i + 1u);
        float4 q = 0.0f;
        q4_word_accum1(word, x0, x1, q);
        const float4 xs4 = x0 + x1;
        const float xs = (xs4.x + xs4.y) + (xs4.z + xs4.w);
        const float qs = (q.x + q.y) + (q.z + q.w);
        acc = fma(qs, sb.x, fma(xs, fma(8.0f, sb.x, sb.y), acc));
    }
    return simd_sum(acc);
}

// Fuse HC residual injection for up to 2 output columns (col0, col1) owned by
// this SIMD and reduce per-stream sum-of-squares across the threadgroup into
// 4 relaxed atomic_float adds per threadgroup. Caller guarantees uniform TG entry.
inline void hc_inject_sq_2col(device float* hyper_inout,
                              device const float* inject_weights,
                              device atomic_float* stream_sq,
                              threadgroup float* sq_tg,
                              uint row, uint n, uint col0, uint col1,
                              float y0, float y1,
                              uint lane, uint sg, uint simd_count) {
    float sq_s = 0.0f;
    if (lane < 4 && col0 < n) {
        const ulong stream = ulong(row) * 4 + lane;
        const float inj = inject_weights[stream];
        const ulong off0 = stream * n + col0;
        const float v0 = fma(inj, y0, hyper_inout[off0]);
        hyper_inout[off0] = v0;
        sq_s = v0 * v0;
        if (col1 < n) {
            const ulong off1 = stream * n + col1;
            const float v1 = fma(inj, y1, hyper_inout[off1]);
            hyper_inout[off1] = v1;
            sq_s = fma(v1, v1, sq_s);
        }
    }
    if (lane < 4) sq_tg[sg * 4 + lane] = sq_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        if (simd_count <= 8) {
            const uint s = lane >> 3, g = lane & 7u;
            const float tot = q4_sum<8>(g < simd_count ? sq_tg[g * 4 + s] : 0.0f);
            if (g == 0 && tot != 0.0f) {
                atomic_fetch_add_explicit(&stream_sq[ulong(row) * 4 + s], tot, memory_order_relaxed);
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint s = 0; s < 4; ++s) {
                const float tot = simd_sum(lane < simd_count ? sq_tg[lane * 4 + s] : 0.0f);
                if (lane == 0 && tot != 0.0f) {
                    atomic_fetch_add_explicit(&stream_sq[ulong(row) * 4 + s], tot, memory_order_relaxed);
                }
            }
        }
    }
}

template <uint Group, bool Pair = false, bool Narrow512 = false, typename X>
inline float2 q4_dot(X x, device const uchar* w, device const uchar* up, uint k, uint lane) {
    // G64/G128 strides are 36/68 bytes per group. Check the row pointers too,
    // so a slice with weaker alignment than the enclosing buffer is safe.
    const ulong addr = q4_row_bytes<Group>(k) | reinterpret_cast<ulong>(w) |
                       (Pair ? reinterpret_cast<ulong>(up) : 0ul);
    if constexpr (Narrow512) {
        if (k == 512 && (addr & 7ul) == 0) return q4_dot_words<Group, 2, Pair>(x, w, up, 512, lane);
    }
    if ((addr & 15ul) == 0) return q4_dot_words<Group, 4, Pair>(x, w, up, k, lane);
    if ((addr & 7ul) == 0) return q4_dot_words<Group, 2, Pair>(x, w, up, k, lane);
    return q4_dot_words<Group, 1, Pair>(x, w, up, k, lane);
}

// ============================================================================
// Speculative Batch-M (1 <= M <= 8) 1x-Weight-Read Q4 Helpers (Shared w/ MoE & DFlash2)
// ============================================================================

struct BatchAlignedFloatIn {
    device const float4* base;
    ulong row_vecs;
};
struct BatchAlignedHalfIn {
    device const half4* base;
    ulong row_vecs;
};
struct BatchUnalignedFloatIn {
    device const float* base;
    ulong row_elems;
};
struct BatchUnalignedHalfIn {
    device const half* base;
    ulong row_elems;
};
struct BatchIndexedAlignedFloatIn {
    device const float4* base;
    ulong row_vecs;
    uint toks[8];
};
struct BatchIndexedUnalignedFloatIn {
    device const float* base;
    ulong row_elems;
    uint toks[8];
};

inline float4 q4_batch_input4(BatchAlignedFloatIn x, uint m, uint vec_idx) {
    return x.base[ulong(m) * x.row_vecs + vec_idx];
}
inline float4 q4_batch_input4(BatchAlignedHalfIn x, uint m, uint vec_idx) {
    return float4(x.base[ulong(m) * x.row_vecs + vec_idx]);
}
inline float4 q4_batch_input4(BatchUnalignedFloatIn x, uint m, uint vec_idx) {
    return float4(reinterpret_cast<device const packed_float4*>(x.base + ulong(m) * x.row_elems)[vec_idx]);
}
inline float4 q4_batch_input4(BatchUnalignedHalfIn x, uint m, uint vec_idx) {
    return float4(reinterpret_cast<device const packed_half4*>(x.base + ulong(m) * x.row_elems)[vec_idx]);
}
inline float4 q4_batch_input4(BatchIndexedAlignedFloatIn x, uint m, uint vec_idx) {
    return x.base[ulong(x.toks[m]) * x.row_vecs + vec_idx];
}
inline float4 q4_batch_input4(BatchIndexedUnalignedFloatIn x, uint m, uint vec_idx) {
    return float4(reinterpret_cast<device const packed_float4*>(x.base + ulong(x.toks[m]) * x.row_elems)[vec_idx]);
}

// Register-only runtime selector (avoids thread-stack spill when lane picks token m).
template <uint M>
inline float q4_pick_m(thread const float v[M], uint m) {
    float r = v[0];
    #pragma clang loop unroll(full)
    for (uint i = 1; i < M; ++i) r = (m == i) ? v[i] : r;
    return r;
}

struct BatchPackedHeadIn {
    device const float4* data;
    uint rows;
};

inline float4 q4_batch_input4(BatchPackedHeadIn x, uint m, uint j) {
    return x.data[packed_projection_index(m, x.rows, j)];
}

inline float q4_fma_dot4_h(float4 a, half4 b, float acc) {
    acc = fma(a.x, float(b.x), acc);
    acc = fma(a.y, float(b.y), acc);
    acc = fma(a.z, float(b.z), acc);
    acc = fma(a.w, float(b.w), acc);
    return acc;
}

// 1-row batched Q4 dot: reads each uint4 & half2 of w ONCE across all M tokens.
// Pre-scales decoded weights into half4 ONCE per word (zero q[M]/xs[M] regs, minimal decode ALU).
template <uint Group, uint M, uint Lanes = 32, uint Unroll = 1, bool Reduce = true, typename BatchX>
inline void q4_dot_batch_1row(BatchX x, device const uchar* w, uint k, uint lane,
                              thread float out[M]) {
    constexpr uint values = 32u;
    constexpr uint lanes_per_group = Group / values;
    const uint meta_off = k >> 1;
    const uint leader = lane & ~(lanes_per_group - 1u);
    #pragma clang loop unroll(full)
    for (uint m = 0; m < M; ++m) out[m] = 0.0f;

    #pragma clang loop unroll_count(Unroll)
    for (uint i = lane % Lanes; i < k / values; i += Lanes) {
        const uint4 packed = reinterpret_cast<device const uint4*>(w)[i];
        const uint bits = lane == leader ? as_type<uint>(reinterpret_cast<device const half2*>(w + meta_off)[i / lanes_per_group]) : 0u;
        const half2 hm = as_type<half2>(simd_shuffle(bits, leader));
        const half sc = hm.x;
        const half bias8 = half(fma(8.0f, float(hm.x), float(hm.y)));

        #pragma clang loop unroll(full)
        for (uint word = 0; word < 4u; ++word) {
            half4 w0, w1;
            q4_decode_word_f16(packed[word], sc, bias8, w0, w1);
            const uint j = i * 8u + 2u * word;
            #pragma clang loop unroll(full)
            for (uint m = 0; m < M; ++m) {
                out[m] = q4_fma_dot4_h(q4_batch_input4(x, m, j), w0, out[m]);
                out[m] = q4_fma_dot4_h(q4_batch_input4(x, m, j + 1u), w1, out[m]);
            }
        }
    }
    if constexpr (Reduce) {
        #pragma clang loop unroll(full)
        for (uint m = 0; m < M; ++m) out[m] = q4_sum<Lanes>(out[m]);
    }
}

// 2-row batched Q4 dot: reads w0 and w1 ONCE across all M tokens while sharing
// activation loads across both rows using 13-bit-op half4 decoded weights (zero spill!).
template <uint Group, uint M, uint Unroll = 1, typename BatchX>
inline void q4_dot_batch_2row(BatchX x, device const uchar* w0, device const uchar* w1,
                              uint k, uint lane,
                              thread float out0[M], thread float out1[M]) {
    constexpr uint values = 32u;
    constexpr uint lanes_per_group = Group / values;
    const uint meta_off = k >> 1;
    const uint leader = lane & ~(lanes_per_group - 1u);
    #pragma clang loop unroll(full)
    for (uint m = 0; m < M; ++m) { out0[m] = 0.0f; out1[m] = 0.0f; }

    #pragma clang loop unroll_count(Unroll)
    for (uint i = lane; i < k / values; i += 32u) {
        const uint4 p0 = reinterpret_cast<device const uint4*>(w0)[i];
        const uint4 p1 = reinterpret_cast<device const uint4*>(w1)[i];
        const uint g = i / lanes_per_group;
        const uint b0 = lane == leader ? as_type<uint>(reinterpret_cast<device const half2*>(w0 + meta_off)[g]) : 0u;
        const uint b1 = lane == leader ? as_type<uint>(reinterpret_cast<device const half2*>(w1 + meta_off)[g]) : 0u;
        const half2 h0 = as_type<half2>(simd_shuffle(b0, leader));
        const half2 h1 = as_type<half2>(simd_shuffle(b1, leader));
        const half s0 = h0.x, bias0 = half(fma(8.0f, float(h0.x), float(h0.y)));
        const half s1 = h1.x, bias1 = half(fma(8.0f, float(h1.x), float(h1.y)));

        // 1-word sub-loop prevents scheduler load-hoisting register spill at M=4..5
        // while keeping uint4 components strictly register-addressed.
        #pragma clang loop unroll(disable)
        for (uint word = 0; word < 4u; ++word) {
            const uint u0 = (word == 0u) ? p0.x : ((word == 1u) ? p0.y : ((word == 2u) ? p0.z : p0.w));
            const uint u1 = (word == 0u) ? p1.x : ((word == 1u) ? p1.y : ((word == 2u) ? p1.z : p1.w));
            half4 w0a, w0b, w1a, w1b;
            q4_decode_word_f16(u0, s0, bias0, w0a, w0b);
            q4_decode_word_f16(u1, s1, bias1, w1a, w1b);
            const uint j = i * 8u + 2u * word;
            #pragma clang loop unroll(full)
            for (uint m = 0; m < M; ++m) {
                const float4 x0 = q4_batch_input4(x, m, j);
                out0[m] = q4_fma_dot4_h(x0, w0a, out0[m]);
                out1[m] = q4_fma_dot4_h(x0, w1a, out1[m]);
                const float4 x1 = q4_batch_input4(x, m, j + 1u);
                out0[m] = q4_fma_dot4_h(x1, w0b, out0[m]);
                out1[m] = q4_fma_dot4_h(x1, w1b, out1[m]);
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint m = 0; m < M; ++m) {
        out0[m] = simd_sum(out0[m]);
        out1[m] = simd_sum(out1[m]);
    }
}

// 4-row batched Q4 dot using half4 decoded weights + single base pointer + stride.
// 4x less L1 activation traffic & 4-way DRAM MLP while keeping register count below spill cliff.
template <uint Group, uint M, typename BatchX>
inline void q4_dot_batch_4row_h(BatchX x, device const uchar* w0, uint stride,
                                uint k, uint lane,
                                thread float out0[M], thread float out1[M],
                                thread float out2[M], thread float out3[M]) {
    constexpr uint values = 32u;
    constexpr uint lanes_per_group = Group / values;
    const uint meta_off = k >> 1;
    const uint leader = lane & ~(lanes_per_group - 1u);
    #pragma clang loop unroll(full)
    for (uint m = 0; m < M; ++m) { out0[m] = 0.0f; out1[m] = 0.0f; out2[m] = 0.0f; out3[m] = 0.0f; }

    #pragma clang loop unroll(disable)
    for (uint i = lane; i < k / values; i += 32u) {
        const ulong off = ulong(i) * 16ul;
        const uint4 p0 = *reinterpret_cast<device const uint4*>(w0 + off);
        const uint4 p1 = *reinterpret_cast<device const uint4*>(w0 + ulong(stride) + off);
        const uint4 p2 = *reinterpret_cast<device const uint4*>(w0 + ulong(stride) * 2ul + off);
        const uint4 p3 = *reinterpret_cast<device const uint4*>(w0 + ulong(stride) * 3ul + off);
        const ulong moff = ulong(meta_off) + ulong(i / lanes_per_group) * 4ul;
        const uint b0 = lane == leader ? *reinterpret_cast<device const uint*>(w0 + moff) : 0u;
        const uint b1 = lane == leader ? *reinterpret_cast<device const uint*>(w0 + ulong(stride) + moff) : 0u;
        const uint b2 = lane == leader ? *reinterpret_cast<device const uint*>(w0 + ulong(stride) * 2ul + moff) : 0u;
        const uint b3 = lane == leader ? *reinterpret_cast<device const uint*>(w0 + ulong(stride) * 3ul + moff) : 0u;
        const half2 h0 = as_type<half2>(simd_shuffle(b0, leader));
        const half2 h1 = as_type<half2>(simd_shuffle(b1, leader));
        const half2 h2 = as_type<half2>(simd_shuffle(b2, leader));
        const half2 h3 = as_type<half2>(simd_shuffle(b3, leader));
        const half bias0 = half(fma(8.0f, float(h0.x), float(h0.y)));
        const half bias1 = half(fma(8.0f, float(h1.x), float(h1.y)));
        const half bias2 = half(fma(8.0f, float(h2.x), float(h2.y)));
        const half bias3 = half(fma(8.0f, float(h3.x), float(h3.y)));

        // 1-word sub-loop prevents scheduler load-hoisting across all 4 rows at M=4..5!
        #pragma clang loop unroll(disable)
        for (uint word = 0; word < 4u; ++word) {
            const uint u0 = (word == 0u) ? p0.x : ((word == 1u) ? p0.y : ((word == 2u) ? p0.z : p0.w));
            const uint u1 = (word == 0u) ? p1.x : ((word == 1u) ? p1.y : ((word == 2u) ? p1.z : p1.w));
            const uint u2 = (word == 0u) ? p2.x : ((word == 1u) ? p2.y : ((word == 2u) ? p2.z : p2.w));
            const uint u3 = (word == 0u) ? p3.x : ((word == 1u) ? p3.y : ((word == 2u) ? p3.z : p3.w));
            const uint j = i * 8u + 2u * word;
            half4 w0a, w0b, w1a, w1b, w2a, w2b, w3a, w3b;
            q4_decode_word_f16(u0, h0.x, bias0, w0a, w0b);
            q4_decode_word_f16(u1, h1.x, bias1, w1a, w1b);
            q4_decode_word_f16(u2, h2.x, bias2, w2a, w2b);
            q4_decode_word_f16(u3, h3.x, bias3, w3a, w3b);
            #pragma clang loop unroll(full)
            for (uint m = 0; m < M; ++m) {
                const float4 x0 = q4_batch_input4(x, m, j);
                out0[m] = fma(x0.x, float(w0a.x), out0[m]);
                out1[m] = fma(x0.x, float(w1a.x), out1[m]);
                out2[m] = fma(x0.x, float(w2a.x), out2[m]);
                out3[m] = fma(x0.x, float(w3a.x), out3[m]);
                out0[m] = fma(x0.y, float(w0a.y), out0[m]);
                out1[m] = fma(x0.y, float(w1a.y), out1[m]);
                out2[m] = fma(x0.y, float(w2a.y), out2[m]);
                out3[m] = fma(x0.y, float(w3a.y), out3[m]);
                out0[m] = fma(x0.z, float(w0a.z), out0[m]);
                out1[m] = fma(x0.z, float(w1a.z), out1[m]);
                out2[m] = fma(x0.z, float(w2a.z), out2[m]);
                out3[m] = fma(x0.z, float(w3a.z), out3[m]);
                out0[m] = fma(x0.w, float(w0a.w), out0[m]);
                out1[m] = fma(x0.w, float(w1a.w), out1[m]);
                out2[m] = fma(x0.w, float(w2a.w), out2[m]);
                out3[m] = fma(x0.w, float(w3a.w), out3[m]);
                const float4 x1 = q4_batch_input4(x, m, j + 1u);
                out0[m] = fma(x1.x, float(w0b.x), out0[m]);
                out1[m] = fma(x1.x, float(w1b.x), out1[m]);
                out2[m] = fma(x1.x, float(w2b.x), out2[m]);
                out3[m] = fma(x1.x, float(w3b.x), out3[m]);
                out0[m] = fma(x1.y, float(w0b.y), out0[m]);
                out1[m] = fma(x1.y, float(w1b.y), out1[m]);
                out2[m] = fma(x1.y, float(w2b.y), out2[m]);
                out3[m] = fma(x1.y, float(w3b.y), out3[m]);
                out0[m] = fma(x1.z, float(w0b.z), out0[m]);
                out1[m] = fma(x1.z, float(w1b.z), out1[m]);
                out2[m] = fma(x1.z, float(w2b.z), out2[m]);
                out3[m] = fma(x1.z, float(w3b.z), out3[m]);
                out0[m] = fma(x1.w, float(w0b.w), out0[m]);
                out1[m] = fma(x1.w, float(w1b.w), out1[m]);
                out2[m] = fma(x1.w, float(w2b.w), out2[m]);
                out3[m] = fma(x1.w, float(w3b.w), out3[m]);
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint m = 0; m < M; ++m) {
        out0[m] = simd_sum(out0[m]);
        out1[m] = simd_sum(out1[m]);
        out2[m] = simd_sum(out2[m]);
        out3[m] = simd_sum(out3[m]);
    }
}

// 4-byte-aligned fallback batched Q4 dot: still reads each weight word ONCE for all M tokens.
template <uint Group, uint M, typename BatchX>
inline void q4_dot_batch_fallback(BatchX x, device const uchar* w, uint k, uint lane,
                                  thread float out[M]) {
    constexpr uint lanes_per_group = Group / 8u;
    auto meta = reinterpret_cast<device const half2*>(w + k / 2u);
    auto packed_w = reinterpret_cast<device const uint*>(w);
    #pragma clang loop unroll(full)
    for (uint m = 0; m < M; ++m) out[m] = 0.0f;

    for (uint i = lane; i < k / 8u; i += 32u) {
        const Q4WordNibbles qn = q4_decode_word(packed_w[i]);
        const float2 sb = float2(meta[i / lanes_per_group]);
        const float bias8 = fma(8.0f, sb.x, sb.y);
        #pragma clang loop unroll(full)
        for (uint m = 0; m < M; ++m) {
            const float4 x0 = q4_batch_input4(x, m, 2u * i);
            const float4 x1 = q4_batch_input4(x, m, 2u * i + 1u);
            const float4 s01 = x0 + x1;
            const float xs = (s01.x + s01.y) + (s01.z + s01.w);
            float2 q = 0.0f;
            q4_nibbles_accum2(qn, x0, x1, q);
            out[m] = fma(q.x + q.y, sb.x, fma(xs, bias8, out[m]));
        }
    }
    #pragma clang loop unroll(full)
    for (uint m = 0; m < M; ++m) out[m] = simd_sum(out[m]);
}

// Batched (1 <= M <= 8) HC stream injection + stream_sq[M, 4] relaxed atomics for 2 output cols/SIMD.
// Lanes 0..(4*M-1) handle every (m, s) pair in parallel (4*8 = 32 == SIMD width).
// Caller guarantees uniform TG entry (no early return before this call) and sq_tg[8 * 32].
template <uint M, bool AccumulateSq = true>
inline void hc_inject_sq_2col_batch(device float* hyper_inout,
                                    device const float* inject_weights,
                                    device atomic_float* stream_sq,
                                    threadgroup float* sq_tg,
                                    uint base_row, uint n, uint col0, uint col1,
                                    thread const float y0[M], thread const float y1[M],
                                    uint lane, uint sg, uint simd_count) {
    constexpr uint total_lanes = 4u * M;
    float sq_ms = 0.0f;
    if (lane < total_lanes && col0 < n) {
        const uint m = lane >> 2;
        const uint s = lane & 3u;
        const float ym0 = q4_pick_m<M>(y0, m);
        const ulong stream = ulong(base_row + m) * 4ul + s;
        const float inj = inject_weights[stream];
        const ulong off0 = stream * n + col0;
        const float v0 = fma(inj, ym0, hyper_inout[off0]);
        hyper_inout[off0] = v0;
        if constexpr (AccumulateSq) sq_ms = v0 * v0;
        if (col1 < n) {
            const float ym1 = q4_pick_m<M>(y1, m);
            const ulong off1 = stream * n + col1;
            const float v1 = fma(inj, ym1, hyper_inout[off1]);
            hyper_inout[off1] = v1;
            if constexpr (AccumulateSq) sq_ms = fma(v1, v1, sq_ms);
        }
    }
    if constexpr (!AccumulateSq) return;
    if (simd_count <= 8u) {
        if (lane < total_lanes) sq_tg[sg * 32u + lane] = sq_ms;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0 && lane < total_lanes) {
            float tot = 0.0f;
            for (uint g = 0; g < simd_count; ++g) tot += sq_tg[g * 32u + lane];
            if (tot != 0.0f) {
                atomic_fetch_add_explicit(&stream_sq[ulong(base_row) * 4ul + lane], tot, memory_order_relaxed);
            }
        }
        // Barrier before any subsequent chunk reuses sq_tg (caller may loop over chunks of 8).
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else if (lane < total_lanes && sq_ms != 0.0f) {
        atomic_fetch_add_explicit(&stream_sq[ulong(base_row) * 4ul + lane], sq_ms, memory_order_relaxed);
    }
}
} // namespace

#ifndef QWEN4_Q4_HELPERS_ONLY
namespace {
constant constexpr uint hc_max_hidden = 2048;
constant constexpr uint hc_max_streams = 4;
constant constexpr uint hc_max_rank = 256;

// Project format::Q4Block32 (18-byte stride), not the SDK int4 tensor layout.
struct LmQ4Block32 { half scale; uchar packed[16]; };
static_assert(sizeof(LmQ4Block32) == 18);


inline float group_sum(float x, threadgroup float* subgroup_sums,
                       uint tid, uint lane, uint sg, uint simd_count) {
    const float s = simd_sum(x);
    if (lane == 0) subgroup_sums[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        const float total = simd_sum(lane < simd_count ? subgroup_sums[lane] : 0.0f);
        if (tid == 0) subgroup_sums[0] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return subgroup_sums[0];
}

// Grid is [ceil(vocab/SIMDs per group), rows]; each SIMD computes one logit.
template <bool Q4>
inline void lm_head_dot(constant LmHeadParams& p, device const float* hidden,
                        device const uchar* weight, device float* logits,
                        uint2 group, uint lane, uint sg, uint simd_count, uint simd_width) {
    const uint row = group.y;
    const uint vocab = group.x * simd_count + sg;
    if (row >= p.rows || vocab >= p.vocab_size) return;
    device const float* x = hidden + (ulong(p.first_row) + row) * p.hidden_size;
    float acc = 0.0f;
    if constexpr (Q4) {
        const uint blocks = (p.hidden_size + 31) / 32;
        device const LmQ4Block32* w = reinterpret_cast<device const LmQ4Block32*>(weight)
                                     + ulong(vocab) * blocks;
        for (uint b = 0; b < blocks; ++b) {
            for (uint j = lane; j < 32 && b * 32 + j < p.hidden_size; j += simd_width) {
                const uint bits = (uint(w[b].packed[j / 2]) >> (4 * (j & 1))) & 15u;
                const float v = float(int(bits ^ 8u) - 8) * float(w[b].scale);
                acc = fma(x[b * 32 + j], v, acc);
            }
        }
    } else {
        device const half* w = reinterpret_cast<device const half*>(weight) + ulong(vocab) * p.hidden_size;
        for (uint j = lane; j < p.hidden_size; j += simd_width) acc = fma(x[j], float(w[j]), acc);
    }
    acc = simd_sum(acc);
    if (lane == 0) logits[ulong(row) * p.vocab_size + vocab] = acc;
}

inline uint lm_q3_code(device const uint* packed, uint word, uint shift) {
    // A code crosses a word boundary only at offsets 30 and 31.
    const uint hi = shift > 29 ? packed[word + 1] << (32 - shift) : 0u;
    return ((packed[word] >> shift) | hi) & 7u;
}

inline void lm_head_q3_dot(constant LmHeadParams& p, device const float* hidden,
                           device const uint* weights, device float* logits,
                           uint2 group, uint lane, uint sg, uint simd_count, uint simd_width) {
    const uint row = group.y;
    const uint col = group.x * simd_count + sg;
    if (row >= p.rows || col >= p.vocab_size || p.hidden_size % 64 != 0 || simd_width != 32) return;
    const uint blocks = p.hidden_size / 64;
    device const float* x = hidden + (ulong(p.first_row) + row) * p.hidden_size;
    // Q3Block64 is seven uints (28 bytes), with just 4-byte alignment.
    device const uint* w = weights + ulong(col) * blocks * 7;
    const uint bit = 3 * lane, word = bit / 32, shift = bit % 32;
    float acc = 0.0f;
    for (uint b = 0; b < blocks; ++b, w += 7) {
        const uint affine = w[0];
        const float scale = float(as_type<half>(ushort(affine & 0xffffu)));
        const float bias = float(as_type<half>(ushort(affine >> 16)));
        const float q0 = float(lm_q3_code(w + 1, word, shift));
        const float q1 = float(lm_q3_code(w + 4, word, shift));
        acc = fma(x[b * 64 + lane], q0 * scale + bias, acc);
        acc = fma(x[b * 64 + 32 + lane], q1 * scale + bias, acc);
    }
    const float sum = simd_sum(acc);
    if (lane == 0) logits[ulong(row) * p.vocab_size + col] = sum;
}
} // namespace

// One threadgroup per [row, RMS group]; full SIMD groups, at most 1024 threads.
// Activations/gate/output are FP32; checkpoint weights are FP16. Slot 4 is
// not read in one_plus_weight mode (bind a dummy if required by the encoder).
kernel void rmsnorm_kernel(constant RMSNormParams& p [[buffer(0)]],
                           device const float* input [[buffer(1)]],
                           device const half* weight [[buffer(2)]],
                           device float* output [[buffer(3)]],
                           device const float* gate [[buffer(4)]],
                           uint group [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]],
                           uint simd_count [[simdgroups_per_threadgroup]],
                           uint group_width [[threads_per_threadgroup]]) {
    const uint size = p.group_size == 0 ? p.width : p.group_size;
    if (p.width == 0 || size == 0 || p.width % size != 0) return;
    const uint groups_per_row = p.width / size;
    const uint row = group / groups_per_row;
    const uint col = (group % groups_per_row) * size;
    if (row >= p.rows) return;
    const ulong base = ulong(row) * p.width + col;

    threadgroup float subgroup_sums[32];
    float squares = 0.0f;
    for (uint j = tid; j < size; j += group_width) {
        const float x = input[base + j];
        squares = fma(x, x, squares);
    }
    const float inv = rsqrt(group_sum(squares, subgroup_sums, tid, lane, sg, simd_count) / float(size) + p.eps);
    for (uint j = tid; j < size; j += group_width) {
        const float x = input[base + j] * inv;
        const float w = float(weight[col + j]);
        if (p.mode == RMSNormMode::one_plus_weight) {
            output[base + j] = x * (1.0f + w);
        } else {
            const float z = gate[base + j];
            const float a = qwen_sigmoid<true>(z);
            output[base + j] = (x * w) * (p.mode == RMSNormMode::gated_silu ? z * a : a);
        }
    }
}

// One threadgroup per row. Projection weights are FP16, [out,in]. Cache one
// normalized stream at a time to keep FP32 scratch below the 32 KiB limit.
kernel void hyper_connection_mix_kernel(constant HyperConnParams& p [[buffer(0)]],
                                         device const float* hyper_input [[buffer(1)]],
                                         device const half* hc_norm_w [[buffer(2)]],
                                         device const half* mix_down_w [[buffer(3)]],
                                         device const half* mix_up_w [[buffer(4)]],
                                         device const half* block_inject_w [[buffer(5)]],
                                         device float* mixed_out [[buffer(6)]],
                                         device float* inject_weights_out [[buffer(7)]],
                                         uint row [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]],
                                         uint lane [[thread_index_in_simdgroup]],
                                         uint sg [[simdgroup_index_in_threadgroup]],
                                         uint simd_count [[simdgroups_per_threadgroup]],
                                         uint simd_width [[threads_per_simdgroup]],
                                         uint group_width [[threads_per_threadgroup]]) {
    const uint h = p.hidden_size, streams = p.hc_count, rank = p.hc_lowrank;
    if (row >= p.rows || h == 0 || h > hc_max_hidden || streams == 0 || streams > hc_max_streams ||
        rank == 0 || rank > hc_max_rank) return;
    const uint width = h * streams;
    const uint projections = rank + (p.compute_injection != 0 ? streams : 0);
    const float inv_streams = 1.0f / float(streams);
    device const float* input = hyper_input + ulong(row) * width;

    threadgroup float subgroup_sums[32];
    threadgroup float inv_rms[hc_max_streams];
    threadgroup float normed[hc_max_hidden];
    threadgroup float proj[hc_max_rank + hc_max_streams];
    for (uint s = 0; s < streams; ++s) {
        const uint col = s * h;
        float sq = 0.0f;
        for (uint j = tid; j < h; j += group_width) {
            const float x = input[col + j];
            sq = fma(x, x, sq);
        }
        const float inv = rsqrt(group_sum(sq, subgroup_sums, tid, lane, sg, simd_count) / float(h) + p.eps);
        if (tid == 0) inv_rms[s] = inv;
        for (uint j = tid; j < h; j += group_width) {
            normed[j] = (input[col + j] * inv) * (1.0f + float(hc_norm_w[col + j]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = sg; r < projections; r += simd_count) {
            device const half* w = (r < rank ? mix_down_w + ulong(r) * width
                                             : block_inject_w + ulong(r - rank) * width) + col;
            float dot = 0.0f;
            for (uint j = lane; j < h; j += simd_width) dot = fma(normed[j], float(w[j]), dot);
            dot = simd_sum(dot);
            if (lane == 0) {
                const float sum = (s == 0 ? dot : proj[r] + dot);
                if (s + 1 < streams) proj[r] = sum;
                else {
                    const float z = sum * inv_streams;
                    if (r < rank) proj[r] = z * qwen_sigmoid<true>(z);
                    else inject_weights_out[ulong(row) * streams + r - rank] = 2.0f * qwen_sigmoid<true>(z);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint j = sg; j < h; j += simd_count) {
        float mixed = 0.0f;
        for (uint s = 0; s < streams; ++s) {
            const uint col = s * h + j;
            device const half* w = mix_up_w + ulong(col) * rank;
            float dot = 0.0f;
            for (uint r = lane; r < rank; r += simd_width) dot = fma(proj[r], float(w[r]), dot);
            dot = simd_sum(dot);
            if (lane == 0) {
                const float u = (input[col] * inv_rms[s]) * (1.0f + float(hc_norm_w[col]));
                mixed = fma(qwen_sigmoid<true>(dot), u, mixed);
            }
        }
        if (lane == 0) mixed_out[ulong(row) * h + j] = mixed * inv_streams;
    }
}

// Linear grid [rows * hc_count * hidden_size]. hyper_out may alias hyper_input.
kernel void hyper_connection_inject_kernel(constant HyperConnParams& p [[buffer(0)]],
                                            device const float* hyper_input [[buffer(1)]],
                                            device const float* sublayer_out [[buffer(2)]],
                                            device const float* inject_weights [[buffer(3)]],
                                            device float* hyper_out [[buffer(4)]],
                                            uint index [[thread_position_in_grid]]) {
    const uint width = p.hc_count * p.hidden_size;
    if (width == 0 || ulong(index) >= ulong(p.rows) * width) return;
    const uint row = index / width, feat = index % p.hidden_size;
    const uint stream_index = index / p.hidden_size;
    hyper_out[index] = fma(sublayer_out[ulong(row) * p.hidden_size + feat], inject_weights[stream_index],
                          hyper_input[index]);
}

// Linear grid [B * T * heads * (rotary_dim / 2)], FP32 [B,T,heads,D]. One
// thread owns both elements of a rotate_half pair. Tail elements are untouched.
// positions is int32 [B,T] or [3,B,T], and is unused for implicit positions.
kernel void partial_rope_kernel(constant RopeParams& p [[buffer(0)]],
                                device float* qk_inout [[buffer(1)]],
                                device const int* positions [[buffer(2)]],
                                uint index [[thread_position_in_grid]]) {
    const uint pairs = p.rotary_dim / 2;
    if (pairs == 0 || (p.rotary_dim & 1u) != 0 || p.rotary_dim > p.head_dim || p.head_count == 0) return;
    const uint head = index / pairs, pair = index % pairs;
    const uint token = head / p.head_count;
    const ulong tokens = ulong(p.batch_size) * p.seq_len;
    if (token >= tokens) return;

    float pos;
    if (p.position_axes == 0) {
        pos = float(p.first_position + token % p.seq_len);
    } else {
        uint axis = 0;
        if (p.position_axes == 3) {
            // Python recomposition overwrites T only at H/W indices below each section's limit.
            if (pair % 3 == 1 && pair / 3 < p.mrope_section_h) axis = 1;
            else if (pair % 3 == 2 && pair / 3 < p.mrope_section_w) axis = 2;
        }
        pos = float(positions[axis * tokens + token]);
    }
    const float angle = pos / pow(p.theta, float(pair) / float(pairs));
    float c;
    const float s = sincos(angle, c);
    const ulong offset = ulong(head) * p.head_dim + pair;
    const float a = qk_inout[offset], b = qk_inout[offset + pairs];
    qk_inout[offset] = a * c - b * s;
    qk_inout[offset + pairs] = b * c + a * s;
}

// FP16 weight path. Hidden/logits are FP32; first_row slices only the hidden
// input. The Q4 variant below has the same constant-buffer and launch ABI.
kernel void lm_head_kernel(constant LmHeadParams& p [[buffer(0)]],
                            device const float* hidden [[buffer(1)]],
                            device const uchar* lm_head_w [[buffer(2)]],
                            device float* logits [[buffer(3)]],
                            uint2 group [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]],
                            uint simd_count [[simdgroups_per_threadgroup]],
                            uint simd_width [[threads_per_simdgroup]]) {
    lm_head_dot<false>(p, hidden, lm_head_w, logits, group, lane, sg, simd_count, simd_width);
}

// Q4_BLOCK32 weight path, selected by entry point instead of overloading a params field.
kernel void lm_head_q4_kernel(constant LmHeadParams& p [[buffer(0)]],
                               device const float* hidden [[buffer(1)]],
                               device const uchar* lm_head_w [[buffer(2)]],
                               device float* logits [[buffer(3)]],
                               uint2 group [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]],
                               uint simd_count [[simdgroups_per_threadgroup]],
                               uint simd_width [[threads_per_simdgroup]]) {
    lm_head_dot<true>(p, hidden, lm_head_w, logits, group, lane, sg, simd_count, simd_width);
}

// Q3_G64 weights, full SIMD32 groups. Same grid and input slicing as lm_head_kernel.
kernel void lm_head_q3_kernel(constant LmHeadParams& p [[buffer(0)]],
                              device const float* hidden [[buffer(1)]],
                              device const uint* lm_head_q3 [[buffer(2)]],
                              device float* logits_out [[buffer(3)]],
                              uint2 group [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]],
                              uint simd_count [[simdgroups_per_threadgroup]],
                              uint simd_width [[threads_per_simdgroup]]) {
    lm_head_q3_dot(p, hidden, lm_head_q3, logits_out, group, lane, sg, simd_count, simd_width);
}

// FP32 [rows,K] x Q3_G64 [N,K] -> FP32 [rows,N]. Use LmHeadParams with
// hidden_size = K, vocab_size = N, first_row = 0; grid [ceil(N/SIMDs per group), rows].
kernel void linear_q3_kernel(constant LmHeadParams& p [[buffer(0)]],
                             device const float* input [[buffer(1)]],
                             device const uint* weights [[buffer(2)]],
                             device float* output [[buffer(3)]],
                             uint2 group [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint simd_count [[simdgroups_per_threadgroup]],
                             uint simd_width [[threads_per_simdgroup]]) {
    lm_head_q3_dot(p, input, weights, output, group, lane, sg, simd_count, simd_width);
}

namespace {
template <bool Inject>
inline void linear_q4_store(device float* output, device const float* inject,
                            uint row, uint n, uint col, float y) {
    if constexpr (Inject) {
        #pragma clang loop unroll(full)
        for (uint s = 0; s < 4; ++s) {
            const ulong stream = ulong(row) * 4 + s, offset = stream * n + col;
            output[offset] = fma(inject[stream], y, output[offset]);
        }
    } else {
        output[ulong(row) * n + col] = y;
    }
}

// Grid [ceil(N / SIMD groups), rows], with full SIMD32 threadgroups.
template <bool Inject, uint CacheSize = q4_max_cached_input>
inline void linear_q4_g64(constant LmHeadParams& p, device const float* input,
                          device const uchar* weights, device const float* inject,
                          device float* output, threadgroup float* cache,
                          uint2 group, uint tid, uint lane, uint sg, uint simd_count, uint threads) {
    const uint row = group.y, k = p.hidden_size, n = p.vocab_size;
    const uint col = group.x * simd_count + sg;
    if (row >= p.rows || k == 0 || k % 64 != 0) return;
    const bool split = k == 512 && (reinterpret_cast<ulong>(weights) & 15ul) == 0;
    if (split && 2 * ulong(group.x) * simd_count >= n) return;
    device const float* x = input + (ulong(p.first_row) + row) * k;
    const bool cached = k <= CacheSize;
    if (cached) {
        q4_cache_input(cache, x, k, tid, threads);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (split) {
        const ulong j = 2 * ulong(col) + lane / 16;
        if (j < n) {
            device const uchar* w = weights + j * q4_row_bytes<64>(512);
            const float y = q4_dot_words<64, 4, false, 16>(cache, w, nullptr, 512, lane).x;
            if (lane % 16 == 0) linear_q4_store<Inject>(output, inject, row, n, uint(j), y);
        }
        return;
    }
    if (col >= n) return;
    device const uchar* w = weights + ulong(col) * q4_row_bytes<64>(k);
    float y;
    if ((k == 2048 || k == 4096) && (reinterpret_cast<ulong>(w) & 15ul) == 0) {
        // Two consecutive SIMD-width uint4 loads at K=2048, four at K=4096.
        y = k == 2048 ? (cached ? q4_dot_words<64, 4, false, 32, 2>(cache, w, nullptr, 2048, lane).x
                                : q4_dot_words<64, 4, false, 32, 2>(x, w, nullptr, 2048, lane).x)
                      : q4_dot_words<64, 4, false, 32, 2>(x, w, nullptr, 4096, lane).x;
    } else {
        y = cached ? q4_dot<64>(cache, w, nullptr, k, lane).x
                   : q4_dot<64>(x, w, nullptr, k, lane).x;
    }
    if (lane == 0) linear_q4_store<Inject>(output, inject, row, n, col, y);
}

struct ArgmaxPair { float value; uint index; };

inline ArgmaxPair argmax_best(ArgmaxPair a, ArgmaxPair b) {
    return (b.value > a.value || (b.value == a.value && b.index < a.index)) ? b : a;
}

inline ArgmaxPair argmax_simd(ArgmaxPair best, uint simd_width) {
    for (uint offset = simd_width / 2; offset != 0; offset /= 2) {
        best = argmax_best(best, {simd_shuffle_xor(best.value, offset), simd_shuffle_xor(best.index, offset)});
    }
    return best;
}

inline ArgmaxPair argmax_group(ArgmaxPair best, threadgroup ArgmaxPair* scratch,
                               uint sg, uint lane, uint simd_count, uint simd_width) {
    best = argmax_simd(best, simd_width);
    if (lane == 0) scratch[sg] = best;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        best = {-INFINITY, ~0u};
        for (uint i = lane; i < simd_count; i += simd_width) best = argmax_best(best, scratch[i]);
        best = argmax_simd(best, simd_width);
    }
    return best; // Only thread 0 consumes this result.
}
} // namespace

kernel void linear_q4_g64_kernel(constant LmHeadParams& p [[buffer(0)]],
                                 device const float* input [[buffer(1)]],
                                 device const uchar* weights [[buffer(2)]],
                                 device float* output [[buffer(3)]],
                                 uint2 group [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]],
                                 uint simd_count [[simdgroups_per_threadgroup]]) {
    alignas(16) threadgroup float cache[q4_max_cached_input];
    linear_q4_g64<false>(p, input, weights, nullptr, output, cache, group, tid, lane, sg, simd_count,
                         simd_count * 32);
}

kernel void linear_q4_g64_hc_inject_kernel(constant LmHeadParams& p [[buffer(0)]],
                                           device const float* input [[buffer(1)]],
                                           device const uchar* weights [[buffer(2)]],
                                           device const float* inject_weights [[buffer(3)]],
                                           device float* hyper_inout [[buffer(4)]],
                                           uint2 group [[threadgroup_position_in_grid]],
                                           uint tid [[thread_index_in_threadgroup]],
                                           uint lane [[thread_index_in_simdgroup]],
                                           uint sg [[simdgroup_index_in_threadgroup]],
                                           uint simd_count [[simdgroups_per_threadgroup]]) {
    alignas(16) threadgroup float cache[q4_max_cached_input];
    linear_q4_g64<true>(p, input, weights, inject_weights, hyper_inout, cache, group, tid, lane, sg,
                        simd_count, simd_count * 32);
}

kernel void lm_head_q4_g64_kernel(constant LmHeadParams& p [[buffer(0)]],
                                  device const float* hidden [[buffer(1)]],
                                  device const uchar* lm_head_q4_g64 [[buffer(2)]],
                                  device float* logits_out [[buffer(3)]],
                                  uint2 group [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]],
                                  uint simd_count [[simdgroups_per_threadgroup]]) {
    alignas(16) threadgroup float cache[hc_max_hidden];
    linear_q4_g64<false, hc_max_hidden>(p, hidden, lm_head_q4_g64, nullptr, logits_out, cache, group, tid,
                                        lane, sg, simd_count, simd_count * 32);
}

// Full SIMD groups; a grid-stride scan also handles n < num_groups * threads.
kernel void argmax_stage1_kernel(constant uint& n [[buffer(0)]],
                                 device const float* logits [[buffer(1)]],
                                 device float* partial_vals [[buffer(2)]],
                                 device uint* partial_idxs [[buffer(3)]],
                                 uint group [[threadgroup_position_in_grid]],
                                 uint groups [[threadgroups_per_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint threads [[threads_per_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]],
                                 uint simd_count [[simdgroups_per_threadgroup]],
                                 uint simd_width [[threads_per_simdgroup]]) {
    threadgroup ArgmaxPair scratch[32];
    ArgmaxPair best = {-INFINITY, ~0u};
    for (ulong i = ulong(group) * threads + tid; i < n; i += ulong(groups) * threads)
        best = argmax_best(best, {logits[i], uint(i)});
    best = argmax_group(best, scratch, sg, lane, simd_count, simd_width);
    if (tid == 0) { partial_vals[group] = best.value; partial_idxs[group] = best.index; }
}

kernel void argmax_stage2_kernel(constant uint& num_groups [[buffer(0)]],
                                 device const float* partial_vals [[buffer(1)]],
                                 device const uint* partial_idxs [[buffer(2)]],
                                 device uint* out_token [[buffer(3)]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint threads [[threads_per_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]],
                                 uint simd_count [[simdgroups_per_threadgroup]],
                                 uint simd_width [[threads_per_simdgroup]]) {
    threadgroup ArgmaxPair scratch[32];
    ArgmaxPair best = {-INFINITY, ~0u};
    for (ulong i = tid; i < num_groups; i += threads)
        best = argmax_best(best, {partial_vals[i], partial_idxs[i]});
    best = argmax_group(best, scratch, sg, lane, simd_count, simd_width);
    if (tid == 0) out_token[0] = best.index;
}

kernel void hc_mix_down_q4_g64_kernel(constant HyperConnParams& p [[buffer(0)]],
                                       device const float* normed [[buffer(1)]],
                                       device const uchar* mix_down_q4_g64 [[buffer(2)]],
                                       device const uchar* block_inject_q4_g64 [[buffer(3)]],
                                       device float* low_out [[buffer(4)]],
                                       device float* inject_out [[buffer(5)]],
                                       uint2 group [[threadgroup_position_in_grid]],
                                       uint lane [[thread_index_in_simdgroup]],
                                       uint sg [[simdgroup_index_in_threadgroup]],
                                       uint simd_count [[simdgroups_per_threadgroup]]) {
    const uint row = group.y, col = group.x * simd_count + sg;
    const uint streams = p.hc_count, rank = p.hc_lowrank, k = p.hidden_size * streams;
    if (row >= p.rows || k == 0 || k % 64 != 0 || col >= rank + (p.compute_injection ? streams : 0)) return;
    const bool inject = col >= rank;
    const uint stride = q4_row_bytes<64>(k);
    device const uchar* w = inject ? block_inject_q4_g64 + ulong(col - rank) * stride
                                   : mix_down_q4_g64 + ulong(col) * stride;
    device const float* x = normed + ulong(row) * k;
    // Use the shared device cache for the 32 KiB FP32 input rather than
    // allocating a separate copy for every threadgroup.
    const float value = k == 8192 && (reinterpret_cast<ulong>(w) & 15ul) == 0
        ? q4_dot_words<64, 4, false, 32, 2>(x, w, nullptr, 8192, lane).x
        : q4_dot<64>(x, w, nullptr, k, lane).x;
    const float z = value / float(streams);
    if (lane == 0) {
        if (inject) inject_out[ulong(row) * streams + col - rank] = 2.0f * qwen_sigmoid<true>(z);
        else low_out[ulong(row) * rank + col] = z * qwen_sigmoid<true>(z);
    }
}

kernel void hc_mix_up_q4_g64_kernel(constant HyperConnParams& p [[buffer(0)]],
                                     device const float* normed [[buffer(1)]],
                                     device const float* low [[buffer(2)]],
                                     device const uchar* mix_up_q4_g64 [[buffer(3)]],
                                     device float* mixed_out [[buffer(4)]],
                                     uint2 group [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]],
                                     uint simd_count [[simdgroups_per_threadgroup]]) {
    const uint row = group.y, col = group.x * simd_count + sg;
    const uint h = p.hidden_size, streams = p.hc_count, rank = p.hc_lowrank;
    if (row >= p.rows || streams == 0 || rank == 0 || rank % 64 != 0) return;
    device const float* x = low + ulong(row) * rank;
    device const float* u = normed + ulong(row) * streams * h;
    if (streams == 4 && rank == hc_max_rank && (reinterpret_cast<ulong>(mix_up_q4_g64) & 15ul) == 0) {
        if (col >= h) return;
        // Eight uint4s cover rank 256. Reuse the 1 KiB input through the
        // device cache; each eight-lane subgroup computes one stream.
        const ulong j = ulong(lane >> 3) * h + col;
        device const uchar* w = mix_up_q4_g64 + j * q4_row_bytes<64>(hc_max_rank);
        const float gate = q4_dot_words<64, 4, false, 8>(x, w, nullptr, hc_max_rank, lane).x;
        const float contribution = (lane & 7u) == 0 ? qwen_sigmoid<true>(gate) * u[j] : 0.0f;
        const float mixed = simd_sum(contribution);
        if (lane == 0) mixed_out[ulong(row) * h + col] = 0.25f * mixed;
        return;
    }
    alignas(16) threadgroup float cache[hc_max_rank];
    const bool cached = rank <= hc_max_rank;
    if (cached) {
        q4_cache_input(cache, x, rank, tid, simd_count * 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (col >= h) return;
    const uint stride = q4_row_bytes<64>(rank);
    float mixed = 0.0f;
    for (uint s = 0; s < streams; ++s) {
        const ulong j = ulong(s) * h + col;
        device const uchar* w = mix_up_q4_g64 + j * stride;
        const float gate = cached ? q4_dot<64>(cache, w, nullptr, rank, lane).x
                                  : q4_dot<64>(x, w, nullptr, rank, lane).x;
        if (lane == 0) mixed = fma(qwen_sigmoid<true>(gate), u[j], mixed);
    }
    if (lane == 0) mixed_out[ulong(row) * h + col] = mixed / float(streams);
}

// ============================================================================
// P2.1 HyperConnection Fusion & P2.6 + C6(b) Persistent LM Head / Safe Argmax
// ============================================================================
namespace {
// IEEE-754 float32 non-finite check (NaN, +Inf, -Inf) via raw exponent bits,
// immune to fast-math folding.
inline bool is_nonfinite_bits(float x) {
    return (as_type<uint>(x) & 0x7f800000u) == 0x7f800000u;
}

template <typename InputT, typename AlignedWrap>
inline void linear_q4_g64_hc_inject_sq_impl(constant LmHeadParams& p,
                                            device const InputT* input,
                                            device const uchar* weights,
                                            device const float* inject_weights,
                                            device float* hyper_inout,
                                            device atomic_float* stream_sq,
                                            threadgroup float* sq_tg,
                                            uint2 group, uint lane, uint sg,
                                            uint simd_count) {
    const uint row = group.y, k = p.hidden_size, n = p.vocab_size;
    if (row >= p.rows || k == 0 || k % 64 != 0) return;
    const uint col0 = 2u * (group.x * simd_count + sg);
    const uint col1 = col0 + 1u;
    const bool has_col0 = col0 < n;
    const bool has_col1 = col1 < n;
    const uint stride = q4_row_bytes<64>(k);
    device const InputT* x = input + (ulong(p.first_row) + row) * k;
    constexpr ulong in_align_mask = (sizeof(InputT) * 4u) - 1ul;
    const bool x_aligned = (reinterpret_cast<ulong>(x) & in_align_mask) == 0;
    const bool w_aligned = ((stride | reinterpret_cast<ulong>(weights)) & 15ul) == 0ul;

    float y0 = 0.0f, y1 = 0.0f;
    if (k == 512u && x_aligned && w_aligned) {
        const uint j = col0 + (lane >> 4);
        float y_half = 0.0f;
        if (j < n) {
            device const uchar* w = weights + ulong(j) * stride;
            y_half = q4_dot_words<64, 4, false, 16>(AlignedWrap{reinterpret_cast<decltype(AlignedWrap::ptr)>(x)}, w, nullptr, 512u, lane).x;
        }
        y0 = simd_broadcast(y_half, 0);
        y1 = simd_broadcast(y_half, 16);
    } else if (has_col0) {
        device const uchar* w0 = weights + ulong(col0) * stride;
        if (k >= 1024u && x_aligned && w_aligned) {
            const AlignedWrap ax{reinterpret_cast<decltype(AlignedWrap::ptr)>(x)};
            if (has_col1) {
                // Pair=true shares input loads & x_sum across 2 rows/SIMD with 2x uint4 MLP.
                const float2 y01 = q4_dot_words<64, 4, true, 32, 2>(ax, w0, w0 + stride, k, lane);
                y0 = y01.x;
                y1 = y01.y;
            } else {
                y0 = q4_dot_words<64, 4, false, 32, 2>(ax, w0, nullptr, k, lane).x;
            }
        } else {
            y0 = q4_dot_fallback<64>(x, w0, k, lane);
            if (has_col1) y1 = q4_dot_fallback<64>(x, w0 + stride, k, lane);
        }
    }

    hc_inject_sq_2col(hyper_inout, inject_weights, stream_sq, sq_tg,
                      row, n, col0, col1, y0, y1, lane, sg, simd_count);
}
} // namespace

// P2.1: Initialize per-stream sum-of-squares stream_sq[row, s] = sum_j streams[row, s, j]^2
// after embed_tokens or PLE so subsequent fused HC kernels skip rmsnorm_kernel.
// Buffers:
//   0: constant HyperConnParams& p   (uses rows, hidden_size, hc_count)
//   1: device const float* streams   ([rows, hc_count, hidden_size])
//   2: device float* stream_sq_out   ([rows, hc_count], overwritten directly)
// Grid: {p.hc_count, p.rows} (i.e. {4, rows})
// Threadgroup: {256} (full SIMD32 multiple, <= 1024)
kernel void stream_sq_init_kernel(constant HyperConnParams& p [[buffer(0)]],
                                  device const float* streams [[buffer(1)]],
                                  device float* stream_sq_out [[buffer(2)]],
                                  uint2 group [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]],
                                  uint simd_count [[simdgroups_per_threadgroup]],
                                  uint2 group_size [[threads_per_threadgroup]]) {
    const uint group_width = group_size.x * group_size.y;
    const uint s = group.x, row = group.y, h = p.hidden_size;
    if (row >= p.rows || s >= p.hc_count || h == 0) return;
    device const float* src = streams + (ulong(row) * p.hc_count + s) * h;
    threadgroup float subgroup_sums[32];
    float sq = 0.0f;
    if ((h & 3u) == 0 && (reinterpret_cast<ulong>(src) & 15ul) == 0) {
        auto vsrc = reinterpret_cast<device const float4*>(src);
        float4 acc = 0.0f;
        for (uint j = tid; j < h / 4; j += group_width) {
            const float4 v = vsrc[j];
            acc = fma(v, v, acc);
        }
        sq = (acc.x + acc.y) + (acc.z + acc.w);
    } else {
        for (uint j = tid; j < h; j += group_width) {
            const float v = src[j];
            sq = fma(v, v, sq);
        }
    }
    const float total = group_sum(sq, subgroup_sums, tid, lane, sg, simd_count);
    if (tid == 0) stream_sq_out[ulong(row) * p.hc_count + s] = total;
}

// Verifier H=2048, four streams, 256 threads. The same float4 FMA sequence and
// group_sum as stream_sq_init preserve the canonical squares. Down projections
// consume packed[stream][half][word][row][lane], with contiguous SIMD loads.
kernel void hc_pack_streams_kernel(constant HyperConnParams& p [[buffer(0)]],
                                   device const float4* streams [[buffer(1)]],
                                   device float* inverse [[buffer(2)]],
                                   device float4* packed [[buffer(3)]],
                                   device float* squares [[buffer(4)]],
                                   uint2 group [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]],
                                   uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint s = group.x, row = group.y, stream = row * 4u + s;
    threadgroup float subgroup_sums[8];
    float4 acc = 0.0f;
    for (uint j = tid; j < 512u; j += 256u) {
        const float4 v = streams[stream * 512u + j];
        const uint plane = s * 16u + (j / 256u) * 8u + (j & 7u);
        packed[(plane * p.rows + row) * 32u + ((j / 8u) & 31u)] = v;
        acc = fma(v, v, acc);
    }
    const float sum = group_sum((acc.x + acc.y) + (acc.z + acc.w), subgroup_sums, tid, lane, sg, 8u);
    if (tid == 0) {
        squares[stream] = sum;
        inverse[stream] = rsqrt(sum * (1.0f / 2048.0f) + p.eps);
    }
}

// P2.1 + P2.3: Fused Q4_G64 FP16-input linear projection + HC stream inject + stream_sq[4] atomics.
// Eliminates FP16->FP32 casts on DeltaNet out_proj & QSA o_proj, drops unused cache[512],
// computes 2 output rows/SIMD, and accumulates updated v_s^2 into stream_sq.
// Buffers:
//   0: constant LmHeadParams& p           (rows, hidden_size=K, vocab_size=N, first_row)
//   1: device const half* input           ([first_row + rows, K], FP16)
//   2: device const uchar* weights        (Q4_G64 [N, K])
//   3: device const float* inject_weights ([rows, 4])
//   4: device float* hyper_inout          ([rows, 4, N], updated in-place)
//   5: device atomic_float* stream_sq     ([rows, 4], MUST be zeroed prior to launch)
// Grid: {ceil_div(N, 2 * simd_count), rows}
// Threadgroup: {256} (8 SIMDs/TG, or {128} = 4 SIMDs/TG; full SIMD32 multiple <= 1024)
kernel void linear_q4_g64_half_hc_inject_sq_kernel(constant LmHeadParams& p [[buffer(0)]],
                                                   device const half* input [[buffer(1)]],
                                                   device const uchar* weights [[buffer(2)]],
                                                   device const float* inject_weights [[buffer(3)]],
                                                   device float* hyper_inout [[buffer(4)]],
                                                   device atomic_float* stream_sq [[buffer(5)]],
                                                   uint2 group [[threadgroup_position_in_grid]],
                                                   uint lane [[thread_index_in_simdgroup]],
                                                   uint sg [[simdgroup_index_in_threadgroup]],
                                                   uint simd_count [[simdgroups_per_threadgroup]]) {
    threadgroup float sq_tg[32 * 4];
    linear_q4_g64_hc_inject_sq_impl<half, AlignedHalfIn>(p, input, weights, inject_weights, hyper_inout,
                                                         stream_sq, sq_tg, group, lane, sg, simd_count);
}

// P2.1: FP32-input variant of linear_q4_g64_half_hc_inject_sq_kernel (same ABI/grid, FP32 buffer 1).
// Buffers:
//   0: constant LmHeadParams& p           (rows, hidden_size=K, vocab_size=N, first_row)
//   1: device const float* input          ([first_row + rows, K], FP32)
//   2: device const uchar* weights        (Q4_G64 [N, K])
//   3: device const float* inject_weights ([rows, 4])
//   4: device float* hyper_inout          ([rows, 4, N], updated in-place)
//   5: device atomic_float* stream_sq     ([rows, 4], MUST be zeroed prior to launch)
// Grid: {ceil_div(N, 2 * simd_count), rows}
// Threadgroup: {256} (8 SIMDs/TG, or {128} = 4 SIMDs/TG; full SIMD32 multiple <= 1024)
kernel void linear_q4_g64_hc_inject_sq_kernel(constant LmHeadParams& p [[buffer(0)]],
                                              device const float* input [[buffer(1)]],
                                              device const uchar* weights [[buffer(2)]],
                                              device const float* inject_weights [[buffer(3)]],
                                              device float* hyper_inout [[buffer(4)]],
                                              device atomic_float* stream_sq [[buffer(5)]],
                                              uint2 group [[threadgroup_position_in_grid]],
                                              uint lane [[thread_index_in_simdgroup]],
                                              uint sg [[simdgroup_index_in_threadgroup]],
                                              uint simd_count [[simdgroups_per_threadgroup]]) {
    threadgroup float sq_tg[32 * 4];
    linear_q4_g64_hc_inject_sq_impl<float, AlignedFloatIn>(p, input, weights, inject_weights, hyper_inout,
                                                           stream_sq, sq_tg, group, lane, sg, simd_count);
}

// P2.1: Fused on-the-fly RMSNorm + 4-stream-split 2-row/SIMD HC mix_down + block_inject Q4_G64.
// Eliminates rmsnorm_kernel dispatch/barrier! When hc_count == 4 and simd_count is a multiple of 4
// (recommended TG={128} = 4 SIMDs), each group of 4 SIMDs cooperates on 2 output rows (r0, r1) with
// 1 SIMD per stream s=0..3: 4x higher GPU occupancy (520 SIMDs across 16 cores), 4x smaller L1
// working set (12 KB/SIMD vs 48 KB), scalar inv_rms per SIMD, and 2 rows computed simultaneously.
// Buffers:
//   0: constant HyperConnParams& p             (rows, hidden_size, hc_count, hc_lowrank, eps, compute_injection)
//   1: device const float* streams             ([rows, hc_count * H])
//   2: device const half* hc_norm_w            ([hc_count * H])
//   3: device const float* stream_sq           ([rows, hc_count], sum of squares per stream)
//   4: device const uchar* mix_down_q4_g64     ([hc_lowrank, q4_g64_row_bytes(hc_count * H)])
//   5: device const uchar* block_inject_q4_g64 ([hc_count, q4_g64_row_bytes(hc_count * H)]; unused if compute_injection == 0)
//   6: device float* low_out                   ([rows, hc_lowrank])
//   7: device float* inject_out                ([rows, hc_count]; unused if compute_injection == 0)
// Grid (stream-split fast path, hc_count == 4 && simd_count % 4 == 0):
//   {ceil_div(hc_lowrank + (compute_injection ? hc_count : 0), 2 * (simd_count / 4)), rows}
//   e.g. TG={128} (4 SIMDs) -> Grid={ceil_div(projections, 2), rows} = {130, rows} (or {128, rows} final)
//        TG={256} (8 SIMDs) -> Grid={ceil_div(projections, 4), rows} = {65, rows} (or {64, rows} final)
// Threadgroup: {128} (4 SIMDs/TG, recommended) or {256} (8 SIMDs/TG)
kernel void hc_mix_down_fused_q4_g64_kernel(constant HyperConnParams& p [[buffer(0)]],
                                            device const float* streams [[buffer(1)]],
                                            device const half* hc_norm_w [[buffer(2)]],
                                            device const float* stream_sq [[buffer(3)]],
                                            device const uchar* mix_down_q4_g64 [[buffer(4)]],
                                            device const uchar* block_inject_q4_g64 [[buffer(5)]],
                                            device float* low_out [[buffer(6)]],
                                            device float* inject_out [[buffer(7)]],
                                            uint2 group [[threadgroup_position_in_grid]],
                                            uint lane [[thread_index_in_simdgroup]],
                                            uint sg [[simdgroup_index_in_threadgroup]],
                                            uint simd_count [[simdgroups_per_threadgroup]]) {
    const uint row = group.y;
    const uint h = p.hidden_size, streams_n = p.hc_count, rank = p.hc_lowrank;
    const uint k = h * streams_n;
    const uint projections = rank + (p.compute_injection != 0 ? streams_n : 0u);
    if (row >= p.rows || streams_n == 0 || streams_n > hc_max_streams || h == 0 ||
        (h & 3u) != 0 || k % 64 != 0) return;

    const uint stride = q4_row_bytes<64>(k);
    device const float* row_streams = streams + ulong(row) * k;
    threadgroup float2 part_tg[8][4]; // up to 8 row-pairs x 4 streams = 256 B

    // Fast path: 4-SIMD stream-split per 2 output rows (hc_count == 4, h % 64 == 0, aligned).
    const bool stream_split = (streams_n == 4u) && (simd_count >= 4u) && ((simd_count & 3u) == 0u) &&
                              (h % 64u == 0u) && ((h / 2u) % 16u == 0u) &&
                              ((reinterpret_cast<ulong>(row_streams) & 15ul) == 0ul) &&
                              ((reinterpret_cast<ulong>(hc_norm_w) & 7ul) == 0ul) &&
                              ((reinterpret_cast<ulong>(mix_down_q4_g64) & 15ul) == 0ul) &&
                              (p.compute_injection == 0 || (reinterpret_cast<ulong>(block_inject_q4_g64) & 15ul) == 0ul);
    if (stream_split) {
        const uint pairs_per_tg = simd_count >> 2;
        const uint pair_idx = sg >> 2;
        const uint s = sg & 3u;
        const uint r0 = 2u * (group.x * pairs_per_tg + pair_idx);
        const uint r1 = r0 + 1u;
        const bool has_r0 = r0 < projections;
        const bool has_r1 = r1 < projections;

        float2 partial = 0.0f;
        if (has_r0) {
            const float inv_rms_s = rsqrt(stream_sq[ulong(row) * 4u + s] / float(h) + p.eps);
            const HcStreamNormIn x_s{
                reinterpret_cast<device const float4*>(row_streams + ulong(s) * h),
                reinterpret_cast<device const half4*>(hc_norm_w + ulong(s) * h),
                inv_rms_s
            };
            device const uchar* row0 = r0 >= rank ? block_inject_q4_g64 + ulong(r0 - rank) * stride
                                                  : mix_down_q4_g64 + ulong(r0) * stride;
            device const uchar* w0_pack = row0 + ulong(s) * (h / 2u);
            device const half2* w0_meta = reinterpret_cast<device const half2*>(row0 + k / 2u) + ulong(s) * (h / 64u);
            if (has_r1) {
                device const uchar* row1 = r1 >= rank ? block_inject_q4_g64 + ulong(r1 - rank) * stride
                                                      : mix_down_q4_g64 + ulong(r1) * stride;
                device const uchar* w1_pack = row1 + ulong(s) * (h / 2u);
                device const half2* w1_meta = reinterpret_cast<device const half2*>(row1 + k / 2u) + ulong(s) * (h / 64u);
                partial = q4_dot_slice_words<64, true, 2>(x_s, w0_pack, w0_meta, w1_pack, w1_meta, h, lane);
            } else {
                partial = q4_dot_slice_words<64, false, 2>(x_s, w0_pack, w0_meta, nullptr, nullptr, h, lane);
            }
        }
        if (lane == 0) part_tg[pair_idx][s] = partial;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (s == 0 && lane == 0 && has_r0) {
            const float2 tot = (part_tg[pair_idx][0] + part_tg[pair_idx][1]) +
                               (part_tg[pair_idx][2] + part_tg[pair_idx][3]);
            const float z0 = tot.x * 0.25f;
            if (r0 >= rank) inject_out[ulong(row) * 4u + (r0 - rank)] = 2.0f * qwen_sigmoid<true>(z0);
            else low_out[ulong(row) * rank + r0] = z0 * qwen_sigmoid<true>(z0);
            if (has_r1) {
                const float z1 = tot.y * 0.25f;
                if (r1 >= rank) inject_out[ulong(row) * 4u + (r1 - rank)] = 2.0f * qwen_sigmoid<true>(z1);
                else low_out[ulong(row) * rank + r1] = z1 * qwen_sigmoid<true>(z1);
            }
        }
        return;
    }

    // General fallback: 2 rows per SIMD over full K.
    const uint r0 = 2u * (group.x * simd_count + sg);
    if (r0 >= projections) return;
    const uint r1 = r0 + 1u;
    const bool has_r1 = r1 < projections;
    device const uchar* w0 = r0 >= rank ? block_inject_q4_g64 + ulong(r0 - rank) * stride
                                        : mix_down_q4_g64 + ulong(r0) * stride;
    device const uchar* w1 = has_r1 ? (r1 >= rank ? block_inject_q4_g64 + ulong(r1 - rank) * stride
                                                  : mix_down_q4_g64 + ulong(r1) * stride)
                                    : nullptr;
    float4 inv_rms = 0.0f;
    const float inv_h = 1.0f / float(h);
    device const float* sq_row = stream_sq + ulong(row) * streams_n;
    #pragma clang loop unroll(full)
    for (uint s = 0; s < hc_max_streams; ++s) {
        if (s < streams_n) inv_rms[s] = rsqrt(sq_row[s] * inv_h + p.eps);
    }
    const HcNormInput<0u> x{row_streams, hc_norm_w, inv_rms, h / 4u};
    const float v0 = q4_dot_fallback<64>(x, w0, k, lane);
    const float v1 = has_r1 ? q4_dot_fallback<64>(x, w1, k, lane) : 0.0f;
    if (lane == 0) {
        const float inv_s = 1.0f / float(streams_n);
        const float z0 = v0 * inv_s;
        if (r0 >= rank) inject_out[ulong(row) * streams_n + (r0 - rank)] = 2.0f * qwen_sigmoid<true>(z0);
        else low_out[ulong(row) * rank + r0] = z0 * qwen_sigmoid<true>(z0);
        if (has_r1) {
            const float z1 = v1 * inv_s;
            if (r1 >= rank) inject_out[ulong(row) * streams_n + (r1 - rank)] = 2.0f * qwen_sigmoid<true>(z1);
            else low_out[ulong(row) * rank + r1] = z1 * qwen_sigmoid<true>(z1);
        }
    }
}

// P2.1: Fused on-the-fly RMSNorm + repacked [H, 4, lowrank] HC mix_up Q4_G64 kernel.
// Each SIMD computes 2 consecutive output columns (col0, col0+1), streaming contiguous
// 1,152-byte weight slabs with 2x MLP and low register footprint (maximizing 16-core
// wave saturation & minimizing per-barrier drain tail) while reading L1-hot low[256] (1 KB)
// directly with ZERO TG copy and ZERO threadgroup barrier!
// TG (0, row) zeros stream_sq_zero_out[row, 0..hc_count-1] when p.compute_injection != 0
// so the upcoming inject_sq epilogue can accumulate into a clean ping-pong buffer race-free.
// Buffers:
//   0: constant HyperConnParams& p                (rows, hidden_size, hc_count, hc_lowrank, eps, compute_injection)
//   1: device const float* streams                ([rows, hc_count * H])
//   2: device const half* hc_norm_w               ([hc_count * H])
//   3: device const float* stream_sq_in           ([rows, hc_count], read-only current stream_sq)
//   4: device const float* low                    ([rows, hc_lowrank])
//   5: device const uchar* mix_up_repacked_q4_g64 ([H, hc_count, q4_g64_row_bytes(hc_lowrank)])
//   6: device float* stream_sq_zero_out           ([rows, hc_count], distinct from buffer 3; zeroed when compute_injection != 0)
//   7: device float* mixed_out                    ([rows, H])
// Grid: {ceil_div(p.hidden_size, 2 * simd_count), p.rows}
// Threadgroup: {256} (8 SIMDs/TG, recommended -> Grid={128, rows} for H=2048) or {128} (4 SIMDs/TG)
kernel void hc_mix_up_repacked_q4_g64_kernel(constant HyperConnParams& p [[buffer(0)]],
                                             device const float* streams [[buffer(1)]],
                                             device const half* hc_norm_w [[buffer(2)]],
                                             device const float* stream_sq_in [[buffer(3)]],
                                             device const float* low [[buffer(4)]],
                                             device const uchar* mix_up_repacked_q4_g64 [[buffer(5)]],
                                             device float* stream_sq_zero_out [[buffer(6)]],
                                             device float* mixed_out [[buffer(7)]],
                                             uint2 group [[threadgroup_position_in_grid]],
                                             uint tid [[thread_index_in_threadgroup]],
                                             uint lane [[thread_index_in_simdgroup]],
                                             uint sg [[simdgroup_index_in_threadgroup]],
                                             uint simd_count [[simdgroups_per_threadgroup]]) {
    const uint row = group.y;
    const uint h = p.hidden_size, streams_n = p.hc_count, rank = p.hc_lowrank;
    if (row >= p.rows || h == 0 || streams_n == 0 || streams_n > hc_max_streams ||
        rank == 0 || rank % 64 != 0) return;

    // Race-free zeroing of the ping-pong stream_sq buffer for the upcoming sublayer inject_sq.
    if (group.x == 0 && tid < streams_n && p.compute_injection != 0) {
        stream_sq_zero_out[ulong(row) * streams_n + tid] = 0.0f;
    }

    device const float* x_low = low + ulong(row) * rank;
    const uint col0 = 2u * (group.x * simd_count + sg);
    if (col0 >= h) return;
    const bool has_col1 = (col0 + 1u) < h;

    if (streams_n == 4u && rank == hc_max_rank &&
        (reinterpret_cast<ulong>(mix_up_repacked_q4_g64) & 15ul) == 0ul &&
        (reinterpret_cast<ulong>(x_low) & 15ul) == 0ul) {
        // Zero TG copy & zero barrier: low[256] is 1 KB (100% L1-resident).
        // 4 streams x 8 lanes/stream = 32 lanes; each 8-lane sub-group computes 2 consecutive
        // columns (col0, col0+1) for stream s with 2x MLP and shared x_vec + xsum.
        const uint s = lane >> 3;
        const uint sub = lane & 7u;
        const uint grp = sub >> 1;
        const float inv_rms_s = rsqrt(stream_sq_in[ulong(row) * 4u + s] / float(h) + p.eps);
        constexpr ulong row_bytes = 144ul; // q4_g64_row_bytes(256)
        constexpr ulong col_bytes = 576ul; // 4 * 144 contiguous per column
        auto x_vec = reinterpret_cast<device const float4*>(x_low) + sub * 8u;

        device const uchar* w0 = mix_up_repacked_q4_g64 + (ulong(col0) * 4ul + s) * row_bytes;
        device const uchar* w1 = has_col1 ? (w0 + col_bytes) : w0;

        const uint4 p0 = reinterpret_cast<device const uint4*>(w0)[sub];
        const uint4 p1 = reinterpret_cast<device const uint4*>(w1)[sub];
        const half2 h0 = reinterpret_cast<device const half2*>(w0 + 128)[grp];
        const half2 h1 = reinterpret_cast<device const half2*>(w1 + 128)[grp];

        float4 q0 = 0.0f, q1 = 0.0f, xsum = 0.0f;
        #pragma clang loop unroll(full)
        for (uint word = 0; word < 4; ++word) {
            const float4 x0 = x_vec[2u * word];
            const float4 x1 = x_vec[2u * word + 1u];
            xsum += x0 + x1;
            q4_word_accum1(p0[word], x0, x1, q0);
            q4_word_accum1(p1[word], x0, x1, q1);
        }
        const float xs = (xsum.x + xsum.y) + (xsum.z + xsum.w);
        const float2 sb0 = float2(h0), sb1 = float2(h1);
        const float g0 = q4_sum<8>(fma((q0.x + q0.y) + (q0.z + q0.w), sb0.x, xs * fma(8.0f, sb0.x, sb0.y)));
        const float g1 = q4_sum<8>(fma((q1.x + q1.y) + (q1.z + q1.w), sb1.x, xs * fma(8.0f, sb1.x, sb1.y)));

        float2 contrib = 0.0f;
        if (sub == 0) {
            const ulong stream_off = (ulong(row) * 4ul + s) * h + col0;
            const ulong norm_off = ulong(s) * h + col0;
            const float u0 = (streams[stream_off] * inv_rms_s) * (1.0f + float(hc_norm_w[norm_off]));
            contrib.x = qwen_sigmoid<true>(g0) * u0;
            if (has_col1) {
                const float u1 = (streams[stream_off + 1u] * inv_rms_s) * (1.0f + float(hc_norm_w[norm_off + 1u]));
                contrib.y = qwen_sigmoid<true>(g1) * u1;
            }
        }
        contrib += simd_shuffle_xor(contrib, 8);
        contrib += simd_shuffle_xor(contrib, 16);
        if (lane == 0) {
            device float* dst = mixed_out + ulong(row) * h + col0;
            dst[0] = contrib.x * 0.25f;
            if (has_col1) dst[1] = contrib.y * 0.25f;
        }
        return;
    }

    // General fallback for arbitrary rank % 64 == 0, streams_n <= 4, or unaligned base.
    float4 inv_rms = 0.0f;
    const float inv_h = 1.0f / float(h);
    for (uint s = 0; s < streams_n; ++s) {
        inv_rms[s] = rsqrt(stream_sq_in[ulong(row) * streams_n + s] * inv_h + p.eps);
    }
    const uint stride = q4_row_bytes<64>(rank);
    const float inv_s = 1.0f / float(streams_n);
    for (uint d = 0; d < 2 && col0 + d < h; ++d) {
        const uint col = col0 + d;
        float mixed = 0.0f;
        for (uint s = 0; s < streams_n; ++s) {
            device const uchar* w = mix_up_repacked_q4_g64 + (ulong(col) * streams_n + s) * stride;
            const float gate = q4_dot_fallback<64>(x_low, w, rank, lane);
            if (lane == 0) {
                const ulong stream_off = (ulong(row) * streams_n + s) * h + col;
                const float u = (streams[stream_off] * inv_rms[s]) * (1.0f + float(hc_norm_w[ulong(s) * h + col]));
                mixed = fma(qwen_sigmoid<true>(gate), u, mixed);
            }
        }
        if (lane == 0) mixed_out[ulong(row) * h + col] = mixed * inv_s;
    }
}

// P2.6 + C6(b): Persistent LM Head Q4_G64 + Fused NaN-Safe Stage-1 Argmax.
// Loads hidden[K] ONCE per persistent threadgroup (512x vs 31,040x), computes 4 vocab rows
// per SIMD over contiguous DRAM slabs, reduces ArgmaxPair (tie-break by smaller index) in
// registers/TG memory, and sets partial_has_nan = 1 if ANY logit in the partition is NaN/Inf.
// Eliminates full logits DRAM write/read and argmax_stage1_kernel dispatch/barrier.
// Buffers:
//   0: constant LmHeadParams& p           (rows, hidden_size=K, vocab_size=V, first_row)
//   1: device const float* hidden         ([first_row + rows, K])
//   2: device const uchar* lm_head_q4_g64 (Q4_G64 [V, K])
//   3: device float* partial_vals         ([rows, num_groups]; [num_groups] for rows == 1)
//   4: device uint* partial_idxs          ([rows, num_groups]; ~0u for empty partitions)
//   5: device uint* partial_has_nan       ([rows, num_groups]; 0 or 1 per partition)
// Grid: {num_groups, rows} (recommended {512, 1} for M=1 decode)
// Threadgroup: {256} (8 SIMDs/TG; full SIMD32 multiple <= 1024)
kernel void lm_head_q4_g64_argmax_kernel(constant LmHeadParams& p [[buffer(0)]],
                                         device const float* hidden [[buffer(1)]],
                                         device const uchar* lm_head_q4_g64 [[buffer(2)]],
                                         device float* partial_vals [[buffer(3)]],
                                         device uint* partial_idxs [[buffer(4)]],
                                         device uint* partial_has_nan [[buffer(5)]],
                                         uint2 group [[threadgroup_position_in_grid]],
                                         uint2 grid [[threadgroups_per_grid]],
                                         uint tid [[thread_index_in_threadgroup]],
                                         uint lane [[thread_index_in_simdgroup]],
                                         uint sg [[simdgroup_index_in_threadgroup]],
                                         uint simd_count [[simdgroups_per_threadgroup]]) {
    const uint row = group.y, k = p.hidden_size, vocab = p.vocab_size;
    if (row >= p.rows || k == 0 || k % 64 != 0) return;

    device const float* x = hidden + (ulong(p.first_row) + row) * k;
    alignas(16) threadgroup float cache[hc_max_hidden];
    const bool cached = k <= hc_max_hidden;
    if (cached) {
        q4_cache_input(cache, x, k, tid, simd_count * 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint stride = q4_row_bytes<64>(k);
    const bool fast_quad = k >= 1024u && ((stride | reinterpret_cast<ulong>(lm_head_q4_g64)) & 15ul) == 0;
    const uint tile_rows = simd_count * 4u;
    const uint num_tiles = vocab == 0 ? 0u : (vocab + tile_rows - 1u) / tile_rows;
    const uint t_begin = uint((ulong(group.x) * num_tiles) / grid.x);
    const uint t_end = uint((ulong(group.x + 1u) * num_tiles) / grid.x);

    ArgmaxPair best = {-INFINITY, ~0u};
    uint has_nan = 0u;
    for (uint t = t_begin; t < t_end; ++t) {
        const uint col0 = t * tile_rows + sg * 4u;
        if (col0 >= vocab) break;
        if (fast_quad && col0 + 4u <= vocab) {
            device const uchar* w0 = lm_head_q4_g64 + ulong(col0) * stride;
            device const uchar* w1 = w0 + stride;
            device const uchar* w2 = w1 + stride;
            device const uchar* w3 = w2 + stride;
            const float4 vals = cached ? q4_dot_quad_words<64, 2>(cache, w0, w1, w2, w3, k, lane)
                                       : q4_dot_quad_words<64, 2>(x, w0, w1, w2, w3, k, lane);
            if (lane == 0) {
                #pragma clang loop unroll(full)
                for (uint d = 0; d < 4; ++d) {
                    const float v = vals[d];
                    if (is_nonfinite_bits(v)) has_nan = 1u;
                    else best = argmax_best(best, {v, col0 + d});
                }
            }
        } else {
            for (uint d = 0; d < 4 && col0 + d < vocab; ++d) {
                device const uchar* w = lm_head_q4_g64 + ulong(col0 + d) * stride;
                const float v = cached ? q4_dot_fallback<64>(cache, w, k, lane)
                                       : q4_dot_fallback<64>(x, w, k, lane);
                if (lane == 0) {
                    if (is_nonfinite_bits(v)) has_nan = 1u;
                    else best = argmax_best(best, {v, col0 + d});
                }
            }
        }
    }

    threadgroup ArgmaxPair scratch[32];
    threadgroup uint nan_scratch[32];
    if (lane == 0) {
        scratch[sg] = best;
        nan_scratch[sg] = has_nan;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        ArgmaxPair gbest = {-INFINITY, ~0u};
        uint gnan = 0u;
        for (uint i = lane; i < simd_count; i += 32u) {
            gbest = argmax_best(gbest, scratch[i]);
            gnan |= nan_scratch[i];
        }
        gbest = argmax_simd(gbest, 32u);
        gnan = simd_or(gnan);
        if (lane == 0) {
            const ulong out_idx = ulong(row) * grid.x + group.x;
            partial_vals[out_idx] = gbest.value;
            partial_idxs[out_idx] = gbest.index;
            partial_has_nan[out_idx] = gnan;
        }
    }
}

// P2.6 + C6(b): NaN-Safe Stage-2 Argmax reduction.
// Reduces num_groups partial maxima (tie-breaking by smaller index) and propagates any
// NaN/Inf flag without misclassifying empty-partition sentinels (idx == ~0u).
// Buffers:
//   0: constant uint& num_groups          (number of stage-1 partitions, e.g. 512)
//   1: device const float* partial_vals   ([num_groups])
//   2: device const uint* partial_idxs    ([num_groups])
//   3: device const uint* partial_has_nan ([num_groups])
//   4: device uint* out_token_and_flag    ([2]: [0] = best_token, [1] = any_nan_flag (0 or 1))
// Grid: {1}
// Threadgroup: {256} (full SIMD32 multiple <= 1024)
kernel void argmax_stage2_safe_kernel(constant uint& num_groups [[buffer(0)]],
                                      device const float* partial_vals [[buffer(1)]],
                                      device const uint* partial_idxs [[buffer(2)]],
                                      device const uint* partial_has_nan [[buffer(3)]],
                                      device uint* out_token_and_flag [[buffer(4)]],
                                      uint tid [[thread_index_in_threadgroup]],
                                      uint threads [[threads_per_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]],
                                      uint sg [[simdgroup_index_in_threadgroup]],
                                      uint simd_count [[simdgroups_per_threadgroup]],
                                      uint simd_width [[threads_per_simdgroup]]) {
    threadgroup ArgmaxPair scratch[32];
    threadgroup uint nan_scratch[32];
    ArgmaxPair best = {-INFINITY, ~0u};
    uint any_nan = 0u;
    for (uint i = tid; i < num_groups; i += threads) {
        const uint idx = partial_idxs[i];
        const float val = partial_vals[i];
        const bool nonfinite = (idx != ~0u) && is_nonfinite_bits(val);
        if (partial_has_nan[i] != 0u || nonfinite) any_nan = 1u;
        if (idx != ~0u && !nonfinite) best = argmax_best(best, {val, idx});
    }
    best = argmax_simd(best, simd_width);
    any_nan = simd_or(any_nan);
    if (lane == 0) {
        scratch[sg] = best;
        nan_scratch[sg] = any_nan;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        ArgmaxPair gbest = {-INFINITY, ~0u};
        uint gnan = 0u;
        for (uint i = lane; i < simd_count; i += simd_width) {
            gbest = argmax_best(gbest, scratch[i]);
            gnan |= nan_scratch[i];
        }
        gbest = argmax_simd(gbest, simd_width);
        gnan = simd_or(gnan);
        if (lane == 0) {
            out_token_and_flag[0] = gbest.index;
            out_token_and_flag[1] = gnan;
        }
    }
}

// ============================================================================
// Part C: Speculative Batch-M (M = 1..8) 1x-Weight-Read Q4, Shortlist & MTP
// ============================================================================
namespace {
// Helper: compute 2 output columns (col0, col1) for M tokens reading weights ONCE.
template <uint M, typename InputT, typename AlignedBatchT, typename UnalignedBatchT>
inline void linear_q4_g64_batch_2col(device const InputT* x_base, device const uchar* weights,
                                     uint k, uint n, uint col0, uint col1, uint stride,
                                     bool x_aligned, bool w_aligned, uint lane,
                                     thread float y0[M], thread float y1[M]) {
    #pragma clang loop unroll(full)
    for (uint m = 0; m < M; ++m) { y0[m] = 0.0f; y1[m] = 0.0f; }

    const bool has_col0 = col0 < n;
    const bool has_col1 = col1 < n;
    if (k == 512u && x_aligned && w_aligned) {
        const uint j = col0 + (lane >> 4);
        float yh[M];
        #pragma clang loop unroll(full)
        for (uint m = 0; m < M; ++m) yh[m] = 0.0f;
        if (j < n) {
            device const uchar* w = weights + ulong(j) * stride;
            const AlignedBatchT ax{reinterpret_cast<decltype(AlignedBatchT::base)>(x_base), k / 4u};
            q4_dot_batch_1row<64, M, 16, 1, true>(ax, w, 512u, lane, yh);
        }
        #pragma clang loop unroll(full)
        for (uint m = 0; m < M; ++m) {
            y0[m] = simd_broadcast(yh[m], 0);
            y1[m] = simd_broadcast(yh[m], 16);
        }
    } else if (has_col0) {
        device const uchar* w0 = weights + ulong(col0) * stride;
        if (k >= 1024u && x_aligned && w_aligned) {
            const AlignedBatchT ax{reinterpret_cast<decltype(AlignedBatchT::base)>(x_base), k / 4u};
            if (has_col1) {
                q4_dot_batch_2row<64, M, 1>(ax, w0, w0 + stride, k, lane, y0, y1);
            } else {
                q4_dot_batch_1row<64, M, 32, 1, true>(ax, w0, k, lane, y0);
            }
        } else {
            const UnalignedBatchT ux{x_base, k};
            q4_dot_batch_fallback<64, M>(ux, w0, k, lane, y0);
            if (has_col1) q4_dot_batch_fallback<64, M>(ux, w0 + stride, k, lane, y1);
        }
    }
}

template <uint M>
inline void linear_q4_g64_batch_chunk(constant LmHeadParams& p, device const float* input,
                                      device const uchar* weights, device float* output,
                                      uint base_row, uint col0, uint col1, uint stride, uint lane) {
    const uint k = p.hidden_size, n = p.vocab_size;
    device const float* x_base = input + (ulong(p.first_row) + base_row) * k;
    const bool x_aligned = ((reinterpret_cast<ulong>(x_base) | ulong(k * 4u)) & 15ul) == 0ul;
    const bool w_aligned = ((ulong(stride) | reinterpret_cast<ulong>(weights)) & 15ul) == 0ul;
    float y0[M], y1[M];
    linear_q4_g64_batch_2col<M, float, BatchAlignedFloatIn, BatchUnalignedFloatIn>(
        x_base, weights, k, n, col0, col1, stride, x_aligned, w_aligned, lane, y0, y1);
    if (lane == 0 && col0 < n) {
        const bool has_col1 = col1 < n;
        #pragma clang loop unroll(full)
        for (uint m = 0; m < M; ++m) {
            device float* dst = output + ulong(base_row + m) * n;
            dst[col0] = y0[m];
            if (has_col1) dst[col1] = y1[m];
        }
    }
}

template <uint M, typename InputT, typename AlignedBatchT, typename UnalignedBatchT, bool AccumulateSq>
inline void linear_q4_g64_hc_inject_sq_batch_chunk(constant LmHeadParams& p,
                                                   device const InputT* input,
                                                   device const uchar* weights,
                                                   device const float* inject_weights,
                                                   device float* hyper_inout,
                                                   device atomic_float* stream_sq,
                                                   threadgroup float* sq_tg,
                                                   uint base_row, uint col0, uint col1, uint stride,
                                                   uint lane, uint sg, uint simd_count) {
    const uint k = p.hidden_size, n = p.vocab_size;
    device const InputT* x_base = input + (ulong(p.first_row) + base_row) * k;
    constexpr ulong in_align_mask = (sizeof(InputT) * 4u) - 1ul;
    const bool x_aligned = ((reinterpret_cast<ulong>(x_base) | (ulong(k) * sizeof(InputT))) & in_align_mask) == 0ul;
    const bool w_aligned = ((ulong(stride) | reinterpret_cast<ulong>(weights)) & 15ul) == 0ul;
    float y0[M], y1[M];
    linear_q4_g64_batch_2col<M, InputT, AlignedBatchT, UnalignedBatchT>(
        x_base, weights, k, n, col0, col1, stride, x_aligned, w_aligned, lane, y0, y1);
    hc_inject_sq_2col_batch<M, AccumulateSq>(hyper_inout, inject_weights, stream_sq, sq_tg,
                               base_row, n, col0, col1, y0, y1, lane, sg, simd_count);
}

template <typename InputT, typename AlignedBatchT, typename UnalignedBatchT, bool AccumulateSq>
inline void linear_q4_g64_hc_inject_batch(constant LmHeadParams& p, device const InputT* input,
                                          device const uchar* weights_q4_g64, device const float* inject_weights,
                                          device float* hyper_inout, device atomic_float* stream_sq,
                                          threadgroup float* sq_tg, uint group, uint lane, uint sg, uint simd_count) {
    const uint k = p.hidden_size;
    if (p.rows == 0 || k == 0 || k % 64u != 0u) return;
    const uint col0 = 2u * (group * simd_count + sg);
    const uint col1 = col0 + 1u;
    const uint stride = q4_row_bytes<64>(k);

    for (uint m0 = 0; m0 < p.rows; m0 += 8u) {
        const uint mc = min(8u, p.rows - m0);
        switch (mc) {
            case 1u: linear_q4_g64_hc_inject_sq_batch_chunk<1, InputT, AlignedBatchT, UnalignedBatchT, AccumulateSq>(
                p, input, weights_q4_g64, inject_weights, hyper_inout, stream_sq, sq_tg, m0, col0, col1, stride, lane, sg, simd_count); break;
            case 2u: linear_q4_g64_hc_inject_sq_batch_chunk<2, InputT, AlignedBatchT, UnalignedBatchT, AccumulateSq>(
                p, input, weights_q4_g64, inject_weights, hyper_inout, stream_sq, sq_tg, m0, col0, col1, stride, lane, sg, simd_count); break;
            case 3u: linear_q4_g64_hc_inject_sq_batch_chunk<3, InputT, AlignedBatchT, UnalignedBatchT, AccumulateSq>(
                p, input, weights_q4_g64, inject_weights, hyper_inout, stream_sq, sq_tg, m0, col0, col1, stride, lane, sg, simd_count); break;
            case 4u: linear_q4_g64_hc_inject_sq_batch_chunk<4, InputT, AlignedBatchT, UnalignedBatchT, AccumulateSq>(
                p, input, weights_q4_g64, inject_weights, hyper_inout, stream_sq, sq_tg, m0, col0, col1, stride, lane, sg, simd_count); break;
            case 5u: linear_q4_g64_hc_inject_sq_batch_chunk<5, InputT, AlignedBatchT, UnalignedBatchT, AccumulateSq>(
                p, input, weights_q4_g64, inject_weights, hyper_inout, stream_sq, sq_tg, m0, col0, col1, stride, lane, sg, simd_count); break;
            case 6u: linear_q4_g64_hc_inject_sq_batch_chunk<6, InputT, AlignedBatchT, UnalignedBatchT, AccumulateSq>(
                p, input, weights_q4_g64, inject_weights, hyper_inout, stream_sq, sq_tg, m0, col0, col1, stride, lane, sg, simd_count); break;
            case 7u: linear_q4_g64_hc_inject_sq_batch_chunk<7, InputT, AlignedBatchT, UnalignedBatchT, AccumulateSq>(
                p, input, weights_q4_g64, inject_weights, hyper_inout, stream_sq, sq_tg, m0, col0, col1, stride, lane, sg, simd_count); break;
            default: linear_q4_g64_hc_inject_sq_batch_chunk<8, InputT, AlignedBatchT, UnalignedBatchT, AccumulateSq>(
                p, input, weights_q4_g64, inject_weights, hyper_inout, stream_sq, sq_tg, m0, col0, col1, stride, lane, sg, simd_count); break;
        }
    }
}

// 2-row batched stream-slice Q4_G64 dot for HC mix_down: reads weights, streams, and hc_norm_w ONCE
// across all M tokens. Factors (1 + norm_w) into half4 decoded weights ONCE (zero spill, 13 bit-ops!).
template <uint M, bool Pair, bool Packed = false, bool PackedNorm = false>
inline void hc_mix_down_slice_batch_aligned(device const float4* streams_s, uint row_vecs,
                                            device const half4* norm_w_s,
                                            device const uchar* w0_pack, device const half2* w0_meta,
                                            device const uchar* w1_pack, device const half2* w1_meta,
                                            uint h, uint lane,
                                            thread float out0[M], thread float out1[M]) {
    constexpr uint values = 32u;
    constexpr uint lanes_per_group = 64u / values; // 2
    const uint leader = lane & ~(lanes_per_group - 1u);
    #pragma clang loop unroll(full)
    for (uint m = 0; m < M; ++m) { out0[m] = 0.0f; out1[m] = 0.0f; }

    #pragma clang loop unroll(disable)
    for (uint i = lane; i < h / values; i += 32u) {
        const uint4 p0 = reinterpret_cast<device const uint4*>(w0_pack)[i];
        const uint4 p1 = Pair ? reinterpret_cast<device const uint4*>(w1_pack)[i] : uint4(0u);
        const uint g = i / lanes_per_group;
        const uint b0 = lane == leader ? as_type<uint>(w0_meta[g]) : 0u;
        const half2 h0 = as_type<half2>(simd_shuffle(b0, leader));
        const half s0 = h0.x, bias0 = half(fma(8.0f, float(h0.x), float(h0.y)));
        half s1 = 0.0h, bias1 = 0.0h;
        if constexpr (Pair) {
            const uint b1 = lane == leader ? as_type<uint>(w1_meta[g]) : 0u;
            const half2 h1 = as_type<half2>(simd_shuffle(b1, leader));
            s1 = h1.x;
            bias1 = half(fma(8.0f, float(h1.x), float(h1.y)));
        }

        #pragma clang loop unroll(disable)
        for (uint word = 0; word < 4u; ++word) {
            const uint u0 = (word == 0u) ? p0.x : ((word == 1u) ? p0.y : ((word == 2u) ? p0.z : p0.w));
            const uint u1 = Pair ? ((word == 0u) ? p1.x : ((word == 1u) ? p1.y : ((word == 2u) ? p1.z : p1.w))) : 0u;
            const uint j = i * 8u + 2u * word;
            const uint ni = (i / 32u) * 256u + word * 64u + lane;
            const half4 nwa = PackedNorm ? norm_w_s[ni] : half4(1.0h) + norm_w_s[j];
            const half4 nwb = PackedNorm ? norm_w_s[ni + 32u] : half4(1.0h) + norm_w_s[j + 1u];
            half4 w0a, w0b, w1a, w1b;
            q4_decode_word_f16(u0, s0, bias0, w0a, w0b);
            w0a *= nwa;
            w0b *= nwb;
            if constexpr (Pair) {
                q4_decode_word_f16(u1, s1, bias1, w1a, w1b);
                w1a *= nwa;
                w1b *= nwb;
            }
            #pragma clang loop unroll(full)
            for (uint m = 0; m < M; ++m) {
                const ulong off = Packed ? (ulong((i / 32u) * 8u + 2u * word) * row_vecs + m) * 32u + lane
                                         : ulong(m) * row_vecs + j;
                const float4 sv0 = streams_s[off];
                out0[m] = q4_fma_dot4_h(sv0, w0a, out0[m]);
                if constexpr (Pair) out1[m] = q4_fma_dot4_h(sv0, w1a, out1[m]);
                const float4 sv1 = streams_s[off + (Packed ? row_vecs * 32u : 1u)];
                out0[m] = q4_fma_dot4_h(sv1, w0b, out0[m]);
                if constexpr (Pair) out1[m] = q4_fma_dot4_h(sv1, w1b, out1[m]);
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint m = 0; m < M; ++m) {
        out0[m] = simd_sum(out0[m]);
        if constexpr (Pair) out1[m] = simd_sum(out1[m]);
    }
}

template <uint M, bool Pair>
inline void hc_mix_down_slice_batch_fallback(device const float* streams_s, ulong row_elems,
                                             device const half* norm_w_s,
                                             thread const float inv_rms[M],
                                             device const uchar* w0_pack, device const half2* w0_meta,
                                             device const uchar* w1_pack, device const half2* w1_meta,
                                             uint h, uint lane,
                                             thread float out0[M], thread float out1[M]) {
    auto pw0 = reinterpret_cast<device const uint*>(w0_pack);
    auto pw1 = Pair ? reinterpret_cast<device const uint*>(w1_pack) : nullptr;
    #pragma clang loop unroll(full)
    for (uint m = 0; m < M; ++m) { out0[m] = 0.0f; out1[m] = 0.0f; }

    for (uint i = lane; i < h / 8u; i += 32u) {
        const Q4WordNibbles qn0 = q4_decode_word(pw0[i]);
        const float2 sb0 = float2(w0_meta[i / 8u]);
        const float bias0 = fma(8.0f, sb0.x, sb0.y);
        Q4WordNibbles qn1;
        float2 sb1 = 0.0f;
        float bias1 = 0.0f;
        if constexpr (Pair) {
            qn1 = q4_decode_word(pw1[i]);
            sb1 = float2(w1_meta[i / 8u]);
            bias1 = fma(8.0f, sb1.x, sb1.y);
        }
        const float4 nw0 = 1.0f + float4(reinterpret_cast<device const packed_half4*>(norm_w_s)[2u * i]);
        const float4 nw1 = 1.0f + float4(reinterpret_cast<device const packed_half4*>(norm_w_s)[2u * i + 1u]);
        #pragma clang loop unroll(full)
        for (uint m = 0; m < M; ++m) {
            auto sm = reinterpret_cast<device const packed_float4*>(streams_s + ulong(m) * row_elems);
            const float4 x0 = (float4(sm[2u * i]) * inv_rms[m]) * nw0;
            const float4 x1 = (float4(sm[2u * i + 1u]) * inv_rms[m]) * nw1;
            const float4 s01 = x0 + x1;
            const float xs = (s01.x + s01.y) + (s01.z + s01.w);
            float2 q0 = 0.0f;
            q4_nibbles_accum2(qn0, x0, x1, q0);
            out0[m] = fma(q0.x + q0.y, sb0.x, fma(xs, bias0, out0[m]));
            if constexpr (Pair) {
                float2 q1 = 0.0f;
                q4_nibbles_accum2(qn1, x0, x1, q1);
                out1[m] = fma(q1.x + q1.y, sb1.x, fma(xs, bias1, out1[m]));
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint m = 0; m < M; ++m) {
        out0[m] = simd_sum(out0[m]);
        if constexpr (Pair) out1[m] = simd_sum(out1[m]);
    }
}

template <uint M, bool Packed = false, bool PackedNorm = false>
inline void hc_mix_down_batch_4stream_chunk(constant HyperConnParams& p,
                                            device const float* streams,
                                            device const half* hc_norm_w,
                                            device const float* stream_sq,
                                            device const uchar* mix_down_q4_g64,
                                            device const uchar* block_inject_q4_g64,
                                            device float* low_out,
                                            device float* inject_out,
                                            threadgroup float2 part_tg[8][4][8],
                                            uint base_row, uint r0, uint r1,
                                            uint pair_idx, uint s, uint lane) {
    const uint h = p.hidden_size, rank = p.hc_lowrank, k = h * 4u;
    const uint projections = rank + (p.compute_injection != 0 ? 4u : 0u);
    const uint stride = q4_row_bytes<64>(k);
    const bool has_r0 = r0 < projections;
    const bool has_r1 = r1 < projections;

    if (has_r0) {
        device const float* streams_s = streams + ulong(base_row) * k + ulong(s) * h;
        device const half* norm_w_s = hc_norm_w + ulong(s) * h;
        device const uchar* row0 = r0 >= rank ? block_inject_q4_g64 + ulong(r0 - rank) * stride
                                              : mix_down_q4_g64 + ulong(r0) * stride;
        device const uchar* w0_pack = row0 + ulong(s) * (h / 2u);
        device const half2* w0_meta = reinterpret_cast<device const half2*>(row0 + k / 2u) + ulong(s) * (h / 64u);
        device const uchar* w1_pack = nullptr;
        device const half2* w1_meta = nullptr;
        if (has_r1) {
            device const uchar* row1 = r1 >= rank ? block_inject_q4_g64 + ulong(r1 - rank) * stride
                                                  : mix_down_q4_g64 + ulong(r1) * stride;
            w1_pack = row1 + ulong(s) * (h / 2u);
            w1_meta = reinterpret_cast<device const half2*>(row1 + k / 2u) + ulong(s) * (h / 64u);
        }

        const bool aligned = ((h / 2u) % 16u == 0u) &&
                             ((reinterpret_cast<ulong>(streams_s) | ulong(k * 4u)) & 15ul) == 0ul &&
                             ((reinterpret_cast<ulong>(norm_w_s) & 7ul) == 0ul) &&
                             ((reinterpret_cast<ulong>(w0_pack) & 15ul) == 0ul) &&
                             (!has_r1 || (reinterpret_cast<ulong>(w1_pack) & 15ul) == 0ul);
        if (Packed || PackedNorm || aligned) {
            auto s4 = Packed ? reinterpret_cast<device const float4*>(streams) + (ulong(s) * 16u * p.rows + base_row) * 32u
                             : reinterpret_cast<device const float4*>(streams_s);
            const uint stride = Packed ? p.rows : k / 4u;
            auto nw4 = reinterpret_cast<device const half4*>(norm_w_s);
            float out0[M], out1[M];
            if (has_r1) {
                hc_mix_down_slice_batch_aligned<M, true, Packed, PackedNorm>(s4, stride, nw4,
                                                         w0_pack, w0_meta, w1_pack, w1_meta, h, lane, out0, out1);
            } else {
                hc_mix_down_slice_batch_aligned<M, false, Packed, PackedNorm>(s4, stride, nw4,
                                                          w0_pack, w0_meta, nullptr, nullptr, h, lane, out0, out1);
            }
            if (lane == 0) {
                const float inv_h = 1.0f / float(h);
                #pragma clang loop unroll(full)
                for (uint m = 0; m < M; ++m) {
                    const float sq = stream_sq[ulong(base_row + m) * 4ul + s];
                    const float inv_rms = Packed ? sq : rsqrt(sq * inv_h + p.eps);
                    part_tg[pair_idx][s][m] = float2(out0[m] * inv_rms, out1[m] * inv_rms);
                }
            }
        } else {
            float inv_rms[M];
            const float inv_h = 1.0f / float(h);
            #pragma clang loop unroll(full)
            for (uint m = 0; m < M; ++m) {
                inv_rms[m] = rsqrt(stream_sq[ulong(base_row + m) * 4ul + s] * inv_h + p.eps);
            }
            float out0[M], out1[M];
            if (has_r1) {
                hc_mix_down_slice_batch_fallback<M, true>(streams_s, k, norm_w_s, inv_rms,
                                                          w0_pack, w0_meta, w1_pack, w1_meta, h, lane, out0, out1);
            } else {
                hc_mix_down_slice_batch_fallback<M, false>(streams_s, k, norm_w_s, inv_rms,
                                                           w0_pack, w0_meta, nullptr, nullptr, h, lane, out0, out1);
            }
            if (lane == 0) {
                #pragma clang loop unroll(full)
                for (uint m = 0; m < M; ++m) part_tg[pair_idx][s][m] = float2(out0[m], out1[m]);
            }
        }
    } else if (lane == 0) {
        #pragma clang loop unroll(full)
        for (uint m = 0; m < M; ++m) part_tg[pair_idx][s][m] = float2(0.0f, 0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (s == 0 && lane < M && has_r0) {
        const uint m = lane;
        const float2 tot = (part_tg[pair_idx][0][m] + part_tg[pair_idx][1][m]) +
                           (part_tg[pair_idx][2][m] + part_tg[pair_idx][3][m]);
        const ulong dst_row = ulong(base_row + m);
        const float z0 = tot.x * 0.25f;
        if (r0 >= rank) inject_out[dst_row * 4ul + (r0 - rank)] = 2.0f * qwen_sigmoid<true>(z0);
        else low_out[dst_row * rank + r0] = z0 * qwen_sigmoid<true>(z0);
        if (has_r1) {
            const float z1 = tot.y * 0.25f;
            if (r1 >= rank) inject_out[dst_row * 4ul + (r1 - rank)] = 2.0f * qwen_sigmoid<true>(z1);
            else low_out[dst_row * rank + r1] = z1 * qwen_sigmoid<true>(z1);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Fast batched HC mix_up for hc_count == 4, rank == 256, 2 cols/SIMD, 1x weight read across M tokens.
template <uint M, bool Inverse = false, bool Attention = false>
inline void hc_mix_up_repacked_batch_chunk_fast(constant HyperConnParams& p,
                                                device const float* streams,
                                                device const half* hc_norm_w,
                                                device const float* stream_sq_in,
                                                device const float* low,
                                                device const uchar* mix_up_repacked_q4_g64,
                                                device float* mixed_out,
                                                uint base_row, uint col0, bool has_col1, uint lane,
                                                device float2* taps = nullptr) {
    const uint h = p.hidden_size;
    const uint s = lane >> 3;
    const uint sub = lane & 7u;
    const uint grp = sub >> 1;
    constexpr ulong row_bytes = 144ul; // q4_g64_row_bytes(256)
    constexpr ulong col_bytes = 576ul; // 4 * 144 contiguous per column

    device const uchar* w0 = mix_up_repacked_q4_g64 + (ulong(col0) * 4ul + s) * row_bytes;
    device const uchar* w1 = has_col1 ? (w0 + col_bytes) : w0;
    const uint4 p0 = reinterpret_cast<device const uint4*>(w0)[sub];
    const uint4 p1 = reinterpret_cast<device const uint4*>(w1)[sub];
    const half2 hm0 = reinterpret_cast<device const half2*>(w0 + 128)[grp];
    const half2 hm1 = reinterpret_cast<device const half2*>(w1 + 128)[grp];
    const half s0 = hm0.x, bias0 = half(fma(8.0f, float(hm0.x), float(hm0.y)));
    const half s1 = hm1.x, bias1 = half(fma(8.0f, float(hm1.x), float(hm1.y)));

    auto x_low4 = reinterpret_cast<device const float4*>(low + ulong(base_row) * 256ul) + sub * 8u;
    float g0[M], g1[M];
    #pragma clang loop unroll(full)
    for (uint m = 0; m < M; ++m) { g0[m] = 0.0f; g1[m] = 0.0f; }

    #pragma clang loop unroll(disable)
    for (uint word = 0; word < 4u; ++word) {
        const uint u0 = (word == 0u) ? p0.x : ((word == 1u) ? p0.y : ((word == 2u) ? p0.z : p0.w));
        const uint u1 = (word == 0u) ? p1.x : ((word == 1u) ? p1.y : ((word == 2u) ? p1.z : p1.w));
        half4 w0a, w0b, w1a, w1b;
        q4_decode_word_f16(u0, s0, bias0, w0a, w0b);
        q4_decode_word_f16(u1, s1, bias1, w1a, w1b);
        #pragma clang loop unroll(full)
        for (uint m = 0; m < M; ++m) {
            const float4 x0 = x_low4[ulong(m) * 64ul + 2u * word];
            g0[m] = q4_fma_dot4_h(x0, w0a, g0[m]);
            g1[m] = q4_fma_dot4_h(x0, w1a, g1[m]);
            const float4 x1 = x_low4[ulong(m) * 64ul + 2u * word + 1u];
            g0[m] = q4_fma_dot4_h(x1, w0b, g0[m]);
            g1[m] = q4_fma_dot4_h(x1, w1b, g1[m]);
        }
    }

    // q4_sum broadcasts each dot product to the eight lanes of its stream.
    // Give each row its own lane for normalization, gating and the four-stream
    // reduction. Inactive lanes still participate in both SIMD shuffles.
    static_assert(M > 0 && M <= 8);
    float2 gate = 0.0f;
    #pragma clang loop unroll(full)
    for (uint m = 0; m < M; ++m) {
        const float2 v = float2(q4_sum<8>(g0[m]), q4_sum<8>(g1[m]));
        if (sub == m) gate = v;
    }
    float2 result = 0.0f;
    if (sub < M) {
        const uint row = base_row + sub;
        const float sq = stream_sq_in[ulong(row) * 4ul + s];
        const float inv = Inverse ? sq : rsqrt(sq * (1.0f / float(h)) + p.eps);
        const ulong i = ulong(s) * h + col0;
        device const float* x = streams + ulong(row) * 4ul * h + i;
        result.x = qwen_sigmoid<true>(gate.x) * ((x[0] * inv) * (1.0f + float(hc_norm_w[i])));
        if (has_col1) {
            result.y = qwen_sigmoid<true>(gate.y) * ((x[1] * inv) * (1.0f + float(hc_norm_w[i + 1u])));
        }
    }
    result += simd_shuffle_xor(result, 8u);
    result += simd_shuffle_xor(result, 16u);
    if constexpr (Attention) {
        // simd_shuffle_xor broadcasts two adjacent output channels to all four
        // streams. Each token owns one lane in the first stream. Only the store
        // layout changes; both projection paths consume the same FP32 pair.
        const float2 pair = result * 0.25f;
        if (p.reserved[1] && lane < M)
            taps[(lane * 5u + p.reserved[1] - 1u) * 1024u + col0 / 2u] = pair;
        if (p.reserved[0] & hc_flag_qsa_projection) {
            if (lane < M) {
                const uint pair_index = 2u * packed_projection_index(lane, M, col0 / 4u) + ((col0 / 2u) & 1u);
                reinterpret_cast<device float2*>(mixed_out)[pair_index] = pair;
            }
        } else {
            // Inverse of deltanet_pack_verify_fragments_kernel. The two entries
            // in a fragment lane are adjacent tokens for a single channel.
            // Replicate the last live token in every padded row.
            const float2 padded = M == 8u ? pair : simd_shuffle(pair, min(lane, M - 1u));
            if (lane < 8u) {
                const uint offset = (col0 / 8u) * 64u + (col0 & 4u) * 8u + (col0 & 2u) * 4u
                                  + (lane & 4u) * 4u + (lane & 3u);
                mixed_out[offset] = padded.x;
                mixed_out[offset + 4u] = padded.y;
            }
        }
    } else if (lane < M) {
        device float* dst = mixed_out + ulong(base_row + lane) * h + col0;
        dst[0] = result.x * 0.25f;
        if (has_col1) dst[1] = result.y * 0.25f;
    }
}

template <uint M, bool Packed>
inline void lm_head_q4_g64_argmax_batch_chunk(constant LmHeadParams& p,
                                              device const float* hidden,
                                              device const uchar* lm_head_q4_g64,
                                              device float* partial_vals,
                                              device uint* partial_idxs,
                                              device uint* partial_has_nan,
                                              threadgroup ArgmaxPair* scratch,
                                              threadgroup uint* nan_scratch,
                                              uint base_row, uint group_x, uint grid_x,
                                              uint lane, uint sg, uint simd_count) {
    const uint k = p.hidden_size, vocab = p.vocab_size;
    const uint stride = q4_row_bytes<64>(k);
    device const float* x_base = hidden + (ulong(p.first_row) + base_row) * k;
    const bool x_aligned = ((reinterpret_cast<ulong>(x_base) | ulong(k * 4u)) & 15ul) == 0ul;
    const bool w_aligned = ((ulong(stride) | reinterpret_cast<ulong>(lm_head_q4_g64)) & 15ul) == 0ul;
    constexpr uint outputs = Packed ? 2u : 4u;
    const bool fast_aligned = Packed || (k >= 1024u && x_aligned && w_aligned);

    const auto ax = [&]() {
        if constexpr (Packed) return BatchPackedHeadIn{reinterpret_cast<device const float4*>(hidden), M};
        else return BatchAlignedFloatIn{reinterpret_cast<device const float4*>(x_base), k / 4u};
    }();
    const BatchUnalignedFloatIn ux{x_base, k};

    // Lane m (0 <= m < M) owns token m's running ArgmaxPair + NaN flag (3 regs total vs 11 regs at M=5!).
    ArgmaxPair my_best = {-INFINITY, ~0u};
    uint my_nan = 0u;

    {
        const uint tile_rows = simd_count * outputs;
        const uint num_tiles = vocab == 0 ? 0u : (vocab + tile_rows - 1u) / tile_rows;
        const uint t_begin = uint((ulong(group_x) * num_tiles) / grid_x);
        const uint t_end = uint((ulong(group_x + 1u) * num_tiles) / grid_x);

        for (uint t = t_begin; t < t_end; ++t) {
            const uint col0 = t * tile_rows + sg * outputs;
            if (col0 >= vocab) break;
            if (fast_aligned && col0 + outputs <= vocab) {
                device const uchar* w0 = lm_head_q4_g64 + ulong(col0) * stride;
                float values[outputs][M];
                if constexpr (Packed)
                    q4_dot_batch_2row<64, M, 1>(ax, w0, w0 + stride, k, lane, values[0], values[1]);
                else
                    q4_dot_batch_4row_h<64, M>(ax, w0, stride, k, lane, values[0], values[1], values[2], values[3]);
                if (lane < M) {
                    #pragma clang loop unroll(full)
                    for (uint d = 0; d < outputs; ++d) {
                        const float score = q4_pick_m<M>(values[d], lane);
                        if (is_nonfinite_bits(score)) my_nan = 1u;
                        else my_best = argmax_best(my_best, {score, col0 + d});
                    }
                }
            } else {
                for (uint d = 0; d < outputs && col0 + d < vocab; ++d) {
                    float v[M];
                    device const uchar* w = lm_head_q4_g64 + ulong(col0 + d) * stride;
                    if (fast_aligned) q4_dot_batch_1row<64, M, 32, 1, true>(ax, w, k, lane, v);
                    else q4_dot_batch_fallback<64, M>(ux, w, k, lane, v);
                    if (lane < M) {
                        const float r = q4_pick_m<M>(v, lane);
                        if (is_nonfinite_bits(r)) my_nan = 1u;
                        else my_best = argmax_best(my_best, {r, col0 + d});
                    }
                }
            }
        }
    }

    if constexpr (Packed) {
        // One SIMD merges each live row after all SIMDs publish their local winners.
        if (lane < M) {
            scratch[lane * 32u + sg] = my_best;
            nan_scratch[lane * 32u + sg] = my_nan;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint m = sg; m < M; m += simd_count) {
            ArgmaxPair best = {-INFINITY, ~0u};
            uint bad = 0u;
            if (lane < simd_count) {
                best = scratch[m * 32u + lane];
                bad = nan_scratch[m * 32u + lane];
            }
            best = argmax_simd(best, 32u);
            bad = simd_or(bad);
            if (lane == 0u) {
                const ulong idx = ulong(base_row + m) * grid_x + group_x;
                partial_vals[idx] = best.value;
                partial_idxs[idx] = best.index;
                partial_has_nan[idx] = bad;
            }
        }
    } else {
        // Reuse a tiny 384 B TG scratch sequentially across M tokens (executed ONCE per persistent TG).
        #pragma clang loop unroll(full)
        for (uint m = 0; m < M; ++m) {
            if (lane == m) {
                scratch[sg] = my_best;
                nan_scratch[sg] = my_nan;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0) {
                ArgmaxPair gbest = {-INFINITY, ~0u};
                uint gnan = 0u;
                for (uint i = lane; i < simd_count; i += 32u) {
                    gbest = argmax_best(gbest, scratch[i]);
                    gnan |= nan_scratch[i];
                }
                gbest = argmax_simd(gbest, 32u);
                gnan = simd_or(gnan);
                if (lane == 0) {
                    const ulong out_idx = ulong(base_row + m) * grid_x + group_x;
                    partial_vals[out_idx] = gbest.value;
                    partial_idxs[out_idx] = gbest.index;
                    partial_has_nan[out_idx] = gnan;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

} // namespace

// Part C: Batched M=1..8 1x-weight-read Q4_G64 linear projection (2 output cols/SIMD).
// Reads each weight uint4/half2 ONCE from DRAM and multiplies against all M input rows in registers.
// Buffers:
//   0: constant LmHeadParams& p           (rows=M, hidden_size=K, vocab_size=N, first_row)
//   1: device const float* input          ([first_row + M, K], FP32)
//   2: device const uchar* weights_q4_g64 ([N, q4_g64_row_bytes(K)])
//   3: device float* output               ([M, N], FP32)
// Grid: {ceil_div(N, 2 * simd_count)} (1D; handles all M tokens in one launch, chunks of 8)
// Threadgroup: {128} (4 SIMDs/TG, recommended) or {256} (8 SIMDs/TG)
kernel void linear_q4_g64_batch_kernel(constant LmHeadParams& p [[buffer(0)]],
                                       device const float* input [[buffer(1)]],
                                       device const uchar* weights_q4_g64 [[buffer(2)]],
                                       device float* output [[buffer(3)]],
                                       uint group [[threadgroup_position_in_grid]],
                                       uint lane [[thread_index_in_simdgroup]],
                                       uint sg [[simdgroup_index_in_threadgroup]],
                                       uint simd_count [[simdgroups_per_threadgroup]]) {
    const uint k = p.hidden_size, n = p.vocab_size;
    if (p.rows == 0 || k == 0 || k % 64u != 0u) return;
    const uint col0 = 2u * (group * simd_count + sg);
    if (col0 >= n) return;
    const uint col1 = col0 + 1u;
    const uint stride = q4_row_bytes<64>(k);

    for (uint m0 = 0; m0 < p.rows; m0 += 8u) {
        const uint mc = min(8u, p.rows - m0);
        switch (mc) {
            case 1u: linear_q4_g64_batch_chunk<1>(p, input, weights_q4_g64, output, m0, col0, col1, stride, lane); break;
            case 2u: linear_q4_g64_batch_chunk<2>(p, input, weights_q4_g64, output, m0, col0, col1, stride, lane); break;
            case 3u: linear_q4_g64_batch_chunk<3>(p, input, weights_q4_g64, output, m0, col0, col1, stride, lane); break;
            case 4u: linear_q4_g64_batch_chunk<4>(p, input, weights_q4_g64, output, m0, col0, col1, stride, lane); break;
            case 5u: linear_q4_g64_batch_chunk<5>(p, input, weights_q4_g64, output, m0, col0, col1, stride, lane); break;
            case 6u: linear_q4_g64_batch_chunk<6>(p, input, weights_q4_g64, output, m0, col0, col1, stride, lane); break;
            case 7u: linear_q4_g64_batch_chunk<7>(p, input, weights_q4_g64, output, m0, col0, col1, stride, lane); break;
            default: linear_q4_g64_batch_chunk<8>(p, input, weights_q4_g64, output, m0, col0, col1, stride, lane); break;
        }
    }
}

// Part C: Batched M=1..8 1x-weight-read FP16-input Q4_G64 projection + HC stream inject + stream_sq[M, 4].
// Reads each weight row ONCE across all M tokens, updates hyper_inout[m, s, col] += inject[m, s] * y[m],
// and accumulates updated v_s^2 into stream_sq[m, s] via 4*M relaxed atomic adds per TG.
// Buffers:
//   0: constant LmHeadParams& p           (rows=M, hidden_size=K, vocab_size=N, first_row)
//   1: device const half* input           ([first_row + M, K], FP16)
//   2: device const uchar* weights_q4_g64 ([N, q4_g64_row_bytes(K)])
//   3: device const float* inject_weights ([M, 4], FP32)
//   4: device float* hyper_inout          ([M, 4 * N], FP32, updated in-place)
//   5: device atomic_float* stream_sq     ([M, 4], FP32, MUST be zeroed prior to launch)
// Grid: {ceil_div(N, 2 * simd_count)} (1D; handles all M tokens in one launch, chunks of 8)
// Threadgroup: {128} (4 SIMDs/TG, recommended) or {256} (8 SIMDs/TG)
kernel void linear_q4_g64_half_hc_inject_sq_batch_kernel(constant LmHeadParams& p [[buffer(0)]],
                                                         device const half* input [[buffer(1)]],
                                                         device const uchar* weights_q4_g64 [[buffer(2)]],
                                                         device const float* inject_weights [[buffer(3)]],
                                                         device float* hyper_inout [[buffer(4)]],
                                                         device atomic_float* stream_sq [[buffer(5)]],
                                                         uint group [[threadgroup_position_in_grid]],
                                                         uint lane [[thread_index_in_simdgroup]],
                                                         uint sg [[simdgroup_index_in_threadgroup]],
                                                         uint simd_count [[simdgroups_per_threadgroup]]) {
    threadgroup float sq_tg[8 * 32];
    linear_q4_g64_hc_inject_batch<half, BatchAlignedHalfIn, BatchUnalignedHalfIn, true>(
        p, input, weights_q4_g64, inject_weights, hyper_inout, stream_sq, sq_tg, group, lane, sg, simd_count);
}

// The parallel verifier recomputes stream norms from the updated FP32 streams before its next HC mix.
kernel void linear_q4_g64_half_hc_inject_batch_kernel(constant LmHeadParams& p [[buffer(0)]],
                                                      device const half* input [[buffer(1)]],
                                                      device const uchar* weights [[buffer(2)]],
                                                      device const float* inject_weights [[buffer(3)]],
                                                      device float* hyper_inout [[buffer(4)]],
                                                      uint group [[threadgroup_position_in_grid]],
                                                      uint lane [[thread_index_in_simdgroup]],
                                                      uint sg [[simdgroup_index_in_threadgroup]],
                                                      uint simd_count [[simdgroups_per_threadgroup]]) {
    linear_q4_g64_hc_inject_batch<half, BatchAlignedHalfIn, BatchUnalignedHalfIn, false>(
        p, input, weights, inject_weights, hyper_inout, nullptr, nullptr, group, lane, sg, simd_count);
}

// Part C: FP32-input twin of linear_q4_g64_half_hc_inject_sq_batch_kernel (M=1..8, same ABI/grid, FP32 buffer 1).
// Buffers:
//   0: constant LmHeadParams& p           (rows=M, hidden_size=K, vocab_size=N, first_row)
//   1: device const float* input          ([first_row + M, K], FP32)
//   2: device const uchar* weights_q4_g64 ([N, q4_g64_row_bytes(K)])
//   3: device const float* inject_weights ([M, 4], FP32)
//   4: device float* hyper_inout          ([M, 4 * N], FP32, updated in-place)
//   5: device atomic_float* stream_sq     ([M, 4], FP32, MUST be zeroed prior to launch)
// Grid: {ceil_div(N, 2 * simd_count)} (1D; handles all M tokens in one launch, chunks of 8)
// Threadgroup: {128} (4 SIMDs/TG, recommended) or {256} (8 SIMDs/TG)
kernel void linear_q4_g64_hc_inject_sq_batch_kernel(constant LmHeadParams& p [[buffer(0)]],
                                                    device const float* input [[buffer(1)]],
                                                    device const uchar* weights_q4_g64 [[buffer(2)]],
                                                    device const float* inject_weights [[buffer(3)]],
                                                    device float* hyper_inout [[buffer(4)]],
                                                    device atomic_float* stream_sq [[buffer(5)]],
                                                    uint group [[threadgroup_position_in_grid]],
                                                    uint lane [[thread_index_in_simdgroup]],
                                                    uint sg [[simdgroup_index_in_threadgroup]],
                                                    uint simd_count [[simdgroups_per_threadgroup]]) {
    threadgroup float sq_tg[8 * 32];
    linear_q4_g64_hc_inject_batch<float, BatchAlignedFloatIn, BatchUnalignedFloatIn, true>(
        p, input, weights_q4_g64, inject_weights, hyper_inout, stream_sq, sq_tg, group, lane, sg, simd_count);
}

// Part C: Batched M=1..8 1x-weight-read fused RMSNorm + HC mix_down + block_inject Q4_G64.
// Reads mix_down_q4_g64, block_inject_q4_g64, and hc_norm_w ONCE across all M tokens using
// 4-SIMD stream-split (2 output rows per 4-SIMD group).
// Buffers:
//   0: constant HyperConnParams& p             (rows=M, hidden_size=H, hc_count=4, hc_lowrank=256, eps, compute_injection)
//   1: device const float* streams             ([M, hc_count * H])
//   2: device const half* hc_norm_w            ([hc_count * H])
//   3: device const float* stream_sq           ([M, hc_count])
//   4: device const uchar* mix_down_q4_g64     ([hc_lowrank, q4_g64_row_bytes(hc_count * H)])
//   5: device const uchar* block_inject_q4_g64 ([hc_count, q4_g64_row_bytes(hc_count * H)]; unused if compute_injection == 0)
//   6: device float* low_out                   ([M, hc_lowrank])
//   7: device float* inject_out                ([M, hc_count]; unused if compute_injection == 0)
// Grid (hc_count == 4 && simd_count % 4 == 0):
//   X = ceil_div(hc_lowrank + (compute_injection ? hc_count : 0), 2 * (simd_count / 4))
//   Y = 1 processes chunks of eight rows; Y > 1 divides four-row tiles across threadgroups.
//   e.g. TG={128} (4 SIMDs) -> Grid={130} (sublayer) or {128} (final)
//        TG={256} (8 SIMDs) -> Grid={65}  (sublayer) or {64}  (final)
// Threadgroup: {128} (4 SIMDs/TG, recommended) or {256} (8 SIMDs/TG)
kernel void hc_mix_down_fused_q4_g64_batch_kernel(constant HyperConnParams& p [[buffer(0)]],
                                                  device const float* streams [[buffer(1)]],
                                                  device const half* hc_norm_w [[buffer(2)]],
                                                  device const float* stream_sq [[buffer(3)]],
                                                  device const uchar* mix_down_q4_g64 [[buffer(4)]],
                                                  device const uchar* block_inject_q4_g64 [[buffer(5)]],
                                                  device float* low_out [[buffer(6)]],
                                                  device float* inject_out [[buffer(7)]],
                                                  uint2 group [[threadgroup_position_in_grid]],
                                                  uint2 grid [[threadgroups_per_grid]],
                                                  uint lane [[thread_index_in_simdgroup]],
                                                  uint sg [[simdgroup_index_in_threadgroup]],
                                                  uint simd_count [[simdgroups_per_threadgroup]]) {
    const uint h = p.hidden_size, streams_n = p.hc_count, rank = p.hc_lowrank;
    const uint k = h * streams_n;
    const uint projections = rank + (p.compute_injection != 0 ? streams_n : 0u);
    if (p.rows == 0 || streams_n == 0 || streams_n > hc_max_streams || h == 0 ||
        (h & 3u) != 0 || k % 64u != 0u) return;

    if (streams_n == 4u && simd_count >= 4u && (simd_count & 3u) == 0u && (h % 64u == 0u)) {
        threadgroup float2 part_tg[8][4][8];
        const uint pairs_per_tg = simd_count >> 2;
        const uint pair_idx = sg >> 2;
        const uint s = sg & 3u;
        const uint r0 = 2u * (group.x * pairs_per_tg + pair_idx);
        const uint r1 = r0 + 1u;

        const uint tile_rows = grid.y > 1u ? 4u : 8u;
        for (uint m0 = group.y * tile_rows; m0 < p.rows; m0 += grid.y * tile_rows) {
            const uint mc = min(tile_rows, p.rows - m0);
            if (p.reserved[0] & hc_flag_packed_streams) {
                // Eight verifier rows use two four-row tiles.
                if (mc == 4u) hc_mix_down_batch_4stream_chunk<4, true>(p, streams, hc_norm_w, stream_sq,
                    mix_down_q4_g64, block_inject_q4_g64, low_out, inject_out, part_tg, m0, r0, r1, pair_idx, s, lane);
                else if (mc == 6u) hc_mix_down_batch_4stream_chunk<6, true>(p, streams, hc_norm_w, stream_sq,
                    mix_down_q4_g64, block_inject_q4_g64, low_out, inject_out, part_tg, m0, r0, r1, pair_idx, s, lane);
                else if (mc == 7u) hc_mix_down_batch_4stream_chunk<7, true>(p, streams, hc_norm_w, stream_sq,
                    mix_down_q4_g64, block_inject_q4_g64, low_out, inject_out, part_tg, m0, r0, r1, pair_idx, s, lane);
                continue;
            }
            switch (mc) {
                case 1u: hc_mix_down_batch_4stream_chunk<1>(p, streams, hc_norm_w, stream_sq, mix_down_q4_g64,
                    block_inject_q4_g64, low_out, inject_out, part_tg, m0, r0, r1, pair_idx, s, lane); break;
                case 2u: hc_mix_down_batch_4stream_chunk<2>(p, streams, hc_norm_w, stream_sq, mix_down_q4_g64,
                    block_inject_q4_g64, low_out, inject_out, part_tg, m0, r0, r1, pair_idx, s, lane); break;
                case 3u: hc_mix_down_batch_4stream_chunk<3>(p, streams, hc_norm_w, stream_sq, mix_down_q4_g64,
                    block_inject_q4_g64, low_out, inject_out, part_tg, m0, r0, r1, pair_idx, s, lane); break;
                case 4u: hc_mix_down_batch_4stream_chunk<4>(p, streams, hc_norm_w, stream_sq, mix_down_q4_g64,
                    block_inject_q4_g64, low_out, inject_out, part_tg, m0, r0, r1, pair_idx, s, lane); break;
                case 5u: hc_mix_down_batch_4stream_chunk<5>(p, streams, hc_norm_w, stream_sq, mix_down_q4_g64,
                    block_inject_q4_g64, low_out, inject_out, part_tg, m0, r0, r1, pair_idx, s, lane); break;
                case 6u: hc_mix_down_batch_4stream_chunk<6>(p, streams, hc_norm_w, stream_sq, mix_down_q4_g64,
                    block_inject_q4_g64, low_out, inject_out, part_tg, m0, r0, r1, pair_idx, s, lane); break;
                case 7u: hc_mix_down_batch_4stream_chunk<7>(p, streams, hc_norm_w, stream_sq, mix_down_q4_g64,
                    block_inject_q4_g64, low_out, inject_out, part_tg, m0, r0, r1, pair_idx, s, lane); break;
                default: hc_mix_down_batch_4stream_chunk<8>(p, streams, hc_norm_w, stream_sq, mix_down_q4_g64,
                    block_inject_q4_g64, low_out, inject_out, part_tg, m0, r0, r1, pair_idx, s, lane); break;
            }
        }
        return;
    }

    // General fallback for non-4-stream or unaligned hidden_size (2 rows/SIMD).
    const uint stride = q4_row_bytes<64>(k);
    const uint r0 = 2u * (group.x * simd_count + sg);
    if (r0 >= projections) return;
    const uint r1 = r0 + 1u;
    const bool has_r1 = r1 < projections;
    device const uchar* w0 = r0 >= rank ? block_inject_q4_g64 + ulong(r0 - rank) * stride
                                        : mix_down_q4_g64 + ulong(r0) * stride;
    device const uchar* w1 = has_r1 ? (r1 >= rank ? block_inject_q4_g64 + ulong(r1 - rank) * stride
                                                  : mix_down_q4_g64 + ulong(r1) * stride)
                                    : nullptr;
    const float inv_h = 1.0f / float(h);
    const float inv_s = 1.0f / float(streams_n);
    for (uint row = group.y; row < p.rows; row += grid.y) {
        float4 inv_rms = 0.0f;
        device const float* sq_row = stream_sq + ulong(row) * streams_n;
        #pragma clang loop unroll(full)
        for (uint s = 0; s < hc_max_streams; ++s) {
            if (s < streams_n) inv_rms[s] = rsqrt(sq_row[s] * inv_h + p.eps);
        }
        const HcNormInput<0u> x{streams + ulong(row) * k, hc_norm_w, inv_rms, h / 4u};
        const float v0 = q4_dot_fallback<64>(x, w0, k, lane);
        const float v1 = has_r1 ? q4_dot_fallback<64>(x, w1, k, lane) : 0.0f;
        if (lane == 0) {
            const float z0 = v0 * inv_s;
            if (r0 >= rank) inject_out[ulong(row) * streams_n + (r0 - rank)] = 2.0f * qwen_sigmoid<true>(z0);
            else low_out[ulong(row) * rank + r0] = z0 * qwen_sigmoid<true>(z0);
            if (has_r1) {
                const float z1 = v1 * inv_s;
                if (r1 >= rank) inject_out[ulong(row) * streams_n + (r1 - rank)] = 2.0f * qwen_sigmoid<true>(z1);
                else low_out[ulong(row) * rank + r1] = z1 * qwen_sigmoid<true>(z1);
            }
        }
    }
}

// Native verifier only. Emit packed attention inputs instead of a temporary
// [M,H] matrix. The low-rank projection has finished reading its packed input,
// so the first 64 KiB of that allocation is available as the destination.
kernel void hc_mix_up_attention_kernel(constant HyperConnParams& p [[buffer(0)]],
                                       device const float* streams [[buffer(1)]],
                                       device const half* norm [[buffer(2)]],
                                       device const float* squares_or_inverse [[buffer(3)]],
                                       device const float* low [[buffer(4)]],
                                       device const uchar* weights [[buffer(5)]],
                                       device float* next_sq [[buffer(6)]],
                                       device float* output [[buffer(7)]],
                                       device float2* taps [[buffer(8)]],
                                       uint group [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]],
                                       uint sg [[simdgroup_index_in_threadgroup]],
                                       uint simd_count [[simdgroups_per_threadgroup]]) {
    const uint col = 2u * (group * simd_count + sg);
    if (col >= 2048u || p.rows < 2u || p.rows > 8u || p.hidden_size != 2048u ||
        p.hc_count != 4u || p.hc_lowrank != 256u || p.reserved[1] > 5u) return;
    if (group == 0u && p.compute_injection && tid < p.rows * 4u) next_sq[tid] = 0.0f;
    switch (p.rows) {
        case 2u: hc_mix_up_repacked_batch_chunk_fast<2, false, true>(p, streams, norm,
            squares_or_inverse, low, weights, output, 0u, col, true, lane, taps); break;
        case 3u: hc_mix_up_repacked_batch_chunk_fast<3, false, true>(p, streams, norm,
            squares_or_inverse, low, weights, output, 0u, col, true, lane, taps); break;
        case 4u: hc_mix_up_repacked_batch_chunk_fast<4, false, true>(p, streams, norm,
            squares_or_inverse, low, weights, output, 0u, col, true, lane, taps); break;
        case 5u: hc_mix_up_repacked_batch_chunk_fast<5, false, true>(p, streams, norm,
            squares_or_inverse, low, weights, output, 0u, col, true, lane, taps); break;
        case 6u: hc_mix_up_repacked_batch_chunk_fast<6, true, true>(p, streams, norm,
            squares_or_inverse, low, weights, output, 0u, col, true, lane, taps); break;
        case 7u: hc_mix_up_repacked_batch_chunk_fast<7, true, true>(p, streams, norm,
            squares_or_inverse, low, weights, output, 0u, col, true, lane, taps); break;
        case 8u: hc_mix_up_repacked_batch_chunk_fast<8, true, true>(p, streams, norm,
            squares_or_inverse, low, weights, output, 0u, col, true, lane, taps); break;
    }
}

// Native verifier only, four SIMDs per group. Same buffers as HC down
// above, except slot 2 contains the transposed FP16 factors from hc_norm.hpp.
// Width eight retains two independent four-row tiles.
kernel void hc_mix_down_coalesced_kernel(constant HyperConnParams& p [[buffer(0)]],
                                         device const float* streams [[buffer(1)]],
                                         device const half* hc_norm_w [[buffer(2)]],
                                         device const float* stream_sq [[buffer(3)]],
                                         device const uchar* mix_down_q4_g64 [[buffer(4)]],
                                         device const uchar* block_inject_q4_g64 [[buffer(5)]],
                                         device float* low_out [[buffer(6)]],
                                         device float* inject_out [[buffer(7)]],
                                         uint2 group [[threadgroup_position_in_grid]],
                                         uint lane [[thread_index_in_simdgroup]],
                                         uint sg [[simdgroup_index_in_threadgroup]],
                                         uint simd_count [[simdgroups_per_threadgroup]]) {
    if (simd_count != 4u || p.hidden_size != 2048u || p.hc_count != 4u || p.hc_lowrank != 256u ||
        group.x >= (p.compute_injection ? 130u : 128u) || group.y >= (p.rows == 8u ? 2u : 1u)) return;
    threadgroup float2 parts[8][4][8];
    const uint r0 = 2u * group.x;
    const uint rows = p.rows == 8u ? 4u : p.rows;
    switch (p.rows) {
        case 2u: hc_mix_down_batch_4stream_chunk<2, false, true>(
            p, streams, hc_norm_w, stream_sq, mix_down_q4_g64, block_inject_q4_g64, low_out, inject_out, parts,
            group.y * rows, r0, r0 + 1u, 0, sg, lane); break;
        case 3u: hc_mix_down_batch_4stream_chunk<3, false, true>(
            p, streams, hc_norm_w, stream_sq, mix_down_q4_g64, block_inject_q4_g64, low_out, inject_out, parts,
            group.y * rows, r0, r0 + 1u, 0, sg, lane); break;
        case 4u: hc_mix_down_batch_4stream_chunk<4, false, true>(
            p, streams, hc_norm_w, stream_sq, mix_down_q4_g64, block_inject_q4_g64, low_out, inject_out, parts,
            group.y * rows, r0, r0 + 1u, 0, sg, lane); break;
        case 5u: hc_mix_down_batch_4stream_chunk<5, false, true>(
            p, streams, hc_norm_w, stream_sq, mix_down_q4_g64, block_inject_q4_g64, low_out, inject_out, parts,
            group.y * rows, r0, r0 + 1u, 0, sg, lane); break;
        case 6u: hc_mix_down_batch_4stream_chunk<6, true, true>(
            p, streams, hc_norm_w, stream_sq, mix_down_q4_g64, block_inject_q4_g64, low_out, inject_out, parts,
            group.y * rows, r0, r0 + 1u, 0, sg, lane); break;
        case 7u: hc_mix_down_batch_4stream_chunk<7, true, true>(
            p, streams, hc_norm_w, stream_sq, mix_down_q4_g64, block_inject_q4_g64, low_out, inject_out, parts,
            group.y * rows, r0, r0 + 1u, 0, sg, lane); break;
        case 8u: hc_mix_down_batch_4stream_chunk<4, true, true>(
            p, streams, hc_norm_w, stream_sq, mix_down_q4_g64, block_inject_q4_g64, low_out, inject_out, parts,
            group.y * rows, r0, r0 + 1u, 0, sg, lane); break;
    }
}

// Part C: Batched M=1..8 1x-weight-read fused RMSNorm + repacked [H, 4, lowrank] HC mix_up Q4_G64.
// Reads each repacked mix_up weight slab and hc_norm_w ONCE across all M tokens (2 cols/SIMD),
// and zeros stream_sq_zero_out[M, hc_count] on TG 0 when compute_injection != 0.
// Buffers:
//   0: constant HyperConnParams& p                (rows=M, hidden_size=H, hc_count=4, hc_lowrank=256, eps, compute_injection)
//   1: device const float* streams                ([M, hc_count * H])
//   2: device const half* hc_norm_w               ([hc_count * H])
//   3: device const float* stream_sq_in           ([M, hc_count])
//   4: device const float* low                    ([M, hc_lowrank])
//   5: device const uchar* mix_up_repacked_q4_g64 ([H, hc_count, q4_g64_row_bytes(hc_lowrank)])
//   6: device float* stream_sq_zero_out           ([M, hc_count]; zeroed when compute_injection != 0)
//   7: device float* mixed_out                    ([M, H])
// Grid: {ceil_div(p.hidden_size, 2 * simd_count)} (1D; handles all M tokens in one launch, chunks of 8)
// Threadgroup: {128} (4 SIMDs/TG -> Grid={256} for H=2048) or {256} (8 SIMDs/TG -> Grid={128})
kernel void hc_mix_up_repacked_q4_g64_batch_kernel(constant HyperConnParams& p [[buffer(0)]],
                                                   device const float* streams [[buffer(1)]],
                                                   device const half* hc_norm_w [[buffer(2)]],
                                                   device const float* stream_sq_in [[buffer(3)]],
                                                   device const float* low [[buffer(4)]],
                                                   device const uchar* mix_up_repacked_q4_g64 [[buffer(5)]],
                                                   device float* stream_sq_zero_out [[buffer(6)]],
                                                   device float* mixed_out [[buffer(7)]],
                                                   uint group [[threadgroup_position_in_grid]],
                                                   uint tid [[thread_index_in_threadgroup]],
                                                   uint lane [[thread_index_in_simdgroup]],
                                                   uint sg [[simdgroup_index_in_threadgroup]],
                                                   uint simd_count [[simdgroups_per_threadgroup]]) {
    const uint h = p.hidden_size, streams_n = p.hc_count, rank = p.hc_lowrank;
    if (p.rows == 0 || h == 0 || streams_n == 0 || streams_n > hc_max_streams ||
        rank == 0 || rank % 64u != 0u) return;

    // Race-free zeroing of the ping-pong stream_sq[M, streams_n] buffer for upcoming inject_sq.
    if (group == 0 && p.compute_injection != 0) {
        const uint total_sq = p.rows * streams_n;
        for (uint i = tid; i < total_sq; i += simd_count * 32u) stream_sq_zero_out[i] = 0.0f;
    }

    const uint col0 = 2u * (group * simd_count + sg);
    if (col0 >= h) return;
    const bool has_col1 = (col0 + 1u) < h;

    if (streams_n == 4u && rank == hc_max_rank &&
        (reinterpret_cast<ulong>(mix_up_repacked_q4_g64) & 15ul) == 0ul &&
        (reinterpret_cast<ulong>(low) & 15ul) == 0ul) {
        if (p.reserved[0] & hc_flag_packed_streams) {
            if (p.rows == 6u) hc_mix_up_repacked_batch_chunk_fast<6, true>(p, streams, hc_norm_w,
                stream_sq_in, low, mix_up_repacked_q4_g64, mixed_out, 0u, col0, has_col1, lane);
            else if (p.rows == 7u) hc_mix_up_repacked_batch_chunk_fast<7, true>(p, streams, hc_norm_w,
                stream_sq_in, low, mix_up_repacked_q4_g64, mixed_out, 0u, col0, has_col1, lane);
            else if (p.rows == 8u) hc_mix_up_repacked_batch_chunk_fast<8, true>(p, streams, hc_norm_w,
                stream_sq_in, low, mix_up_repacked_q4_g64, mixed_out, 0u, col0, has_col1, lane);
            return;
        }
        for (uint m0 = 0; m0 < p.rows; m0 += 8u) {
            const uint mc = min(8u, p.rows - m0);
            switch (mc) {
                case 1u: hc_mix_up_repacked_batch_chunk_fast<1>(p, streams, hc_norm_w, stream_sq_in, low,
                    mix_up_repacked_q4_g64, mixed_out, m0, col0, has_col1, lane); break;
                case 2u: hc_mix_up_repacked_batch_chunk_fast<2>(p, streams, hc_norm_w, stream_sq_in, low,
                    mix_up_repacked_q4_g64, mixed_out, m0, col0, has_col1, lane); break;
                case 3u: hc_mix_up_repacked_batch_chunk_fast<3>(p, streams, hc_norm_w, stream_sq_in, low,
                    mix_up_repacked_q4_g64, mixed_out, m0, col0, has_col1, lane); break;
                case 4u: hc_mix_up_repacked_batch_chunk_fast<4>(p, streams, hc_norm_w, stream_sq_in, low,
                    mix_up_repacked_q4_g64, mixed_out, m0, col0, has_col1, lane); break;
                case 5u: hc_mix_up_repacked_batch_chunk_fast<5>(p, streams, hc_norm_w, stream_sq_in, low,
                    mix_up_repacked_q4_g64, mixed_out, m0, col0, has_col1, lane); break;
                case 6u: hc_mix_up_repacked_batch_chunk_fast<6>(p, streams, hc_norm_w, stream_sq_in, low,
                    mix_up_repacked_q4_g64, mixed_out, m0, col0, has_col1, lane); break;
                case 7u: hc_mix_up_repacked_batch_chunk_fast<7>(p, streams, hc_norm_w, stream_sq_in, low,
                    mix_up_repacked_q4_g64, mixed_out, m0, col0, has_col1, lane); break;
                default: hc_mix_up_repacked_batch_chunk_fast<8>(p, streams, hc_norm_w, stream_sq_in, low,
                    mix_up_repacked_q4_g64, mixed_out, m0, col0, has_col1, lane); break;
            }
        }
        return;
    }

    // General fallback for arbitrary rank % 64 == 0, streams_n <= 4, or unaligned base.
    const uint stride = q4_row_bytes<64>(rank);
    const float inv_h = 1.0f / float(h);
    const float inv_s = 1.0f / float(streams_n);
    for (uint row = 0; row < p.rows; ++row) {
        float4 inv_rms = 0.0f;
        for (uint s = 0; s < streams_n; ++s) {
            inv_rms[s] = rsqrt(stream_sq_in[ulong(row) * streams_n + s] * inv_h + p.eps);
        }
        device const float* x_low = low + ulong(row) * rank;
        for (uint d = 0; d < 2u && col0 + d < h; ++d) {
            const uint col = col0 + d;
            float mixed = 0.0f;
            for (uint s = 0; s < streams_n; ++s) {
                device const uchar* w = mix_up_repacked_q4_g64 + (ulong(col) * streams_n + s) * stride;
                const float gate = q4_dot_fallback<64>(x_low, w, rank, lane);
                if (lane == 0) {
                    const ulong stream_off = (ulong(row) * streams_n + s) * h + col;
                    const float u = (streams[stream_off] * inv_rms[s]) * (1.0f + float(hc_norm_w[ulong(s) * h + col]));
                    mixed = fma(qwen_sigmoid<true>(gate), u, mixed);
                }
            }
            if (lane == 0) mixed_out[ulong(row) * h + col] = mixed * inv_s;
        }
    }
}

// Part C: Persistent Batched M=1..8 1x-weight-read LM Head Q4_G64 + Fused NaN-Safe Stage-1 Argmax.
// Reads the 286 MB lm_head_q4_g64 table EXACTLY ONCE across all M tokens, reducing M independent
// ArgmaxPairs + has_nan flags in registers with only 384 B TG SRAM.
// Follow with argmax_stage2_safe_batch_kernel (Grid={M}, TG={256}).
// Buffers:
//   0: constant LmHeadParams& p           (rows=M, hidden_size=K, vocab_size=V, first_row)
//   1: device const float* hidden         ([first_row + M, K], FP32)
//   2: device const uchar* lm_head_q4_g64 ([V, q4_g64_row_bytes(K)])
//   3: device float* partial_vals         ([M, num_groups])
//   4: device uint* partial_idxs          ([M, num_groups]; ~0u for empty partitions)
//   5: device uint* partial_has_nan       ([M, num_groups]; 0 or 1 per partition)
// Grid: {num_groups} (1D persistent grid, recommended {512} or {1024})
// Threadgroup: {256} (8 SIMDs/TG, recommended) or {128} (4 SIMDs/TG)
template <bool Packed>
inline void lm_head_q4_argmax_rows(constant LmHeadParams& p, device const float* hidden,
                                   device const uchar* lm_head_q4_g64, device float* partial_vals,
                                   device uint* partial_idxs, device uint* partial_has_nan,
                                   threadgroup ArgmaxPair* scratch, threadgroup uint* nan_scratch,
                                   uint group, uint grid, uint lane, uint sg, uint simd_count) {
    for (uint m0 = 0; m0 < p.rows; m0 += 8u) {
        const uint mc = min(8u, p.rows - m0);
        switch (mc) {
            case 1u: lm_head_q4_g64_argmax_batch_chunk<1, Packed>(p, hidden, lm_head_q4_g64, partial_vals, partial_idxs,
                partial_has_nan, scratch, nan_scratch, m0, group, grid, lane, sg, simd_count); break;
            case 2u: lm_head_q4_g64_argmax_batch_chunk<2, Packed>(p, hidden, lm_head_q4_g64, partial_vals, partial_idxs,
                partial_has_nan, scratch, nan_scratch, m0, group, grid, lane, sg, simd_count); break;
            case 3u: lm_head_q4_g64_argmax_batch_chunk<3, Packed>(p, hidden, lm_head_q4_g64, partial_vals, partial_idxs,
                partial_has_nan, scratch, nan_scratch, m0, group, grid, lane, sg, simd_count); break;
            case 4u: lm_head_q4_g64_argmax_batch_chunk<4, Packed>(p, hidden, lm_head_q4_g64, partial_vals, partial_idxs,
                partial_has_nan, scratch, nan_scratch, m0, group, grid, lane, sg, simd_count); break;
            case 5u: lm_head_q4_g64_argmax_batch_chunk<5, Packed>(p, hidden, lm_head_q4_g64, partial_vals, partial_idxs,
                partial_has_nan, scratch, nan_scratch, m0, group, grid, lane, sg, simd_count); break;
            case 6u: lm_head_q4_g64_argmax_batch_chunk<6, Packed>(p, hidden, lm_head_q4_g64, partial_vals, partial_idxs,
                partial_has_nan, scratch, nan_scratch, m0, group, grid, lane, sg, simd_count); break;
            case 7u: lm_head_q4_g64_argmax_batch_chunk<7, Packed>(p, hidden, lm_head_q4_g64, partial_vals, partial_idxs,
                partial_has_nan, scratch, nan_scratch, m0, group, grid, lane, sg, simd_count); break;
            default: lm_head_q4_g64_argmax_batch_chunk<8, Packed>(p, hidden, lm_head_q4_g64, partial_vals, partial_idxs,
                partial_has_nan, scratch, nan_scratch, m0, group, grid, lane, sg, simd_count); break;
        }
    }
}
kernel void lm_head_q4_g64_argmax_batch_kernel(constant LmHeadParams& p [[buffer(0)]],
                                               device const float* hidden [[buffer(1)]],
                                               device const uchar* lm_head_q4_g64 [[buffer(2)]],
                                               device float* partial_vals [[buffer(3)]],
                                               device uint* partial_idxs [[buffer(4)]],
                                               device uint* partial_has_nan [[buffer(5)]],
                                               uint group [[threadgroup_position_in_grid]],
                                               uint grid [[threadgroups_per_grid]],
                                               uint lane [[thread_index_in_simdgroup]],
                                               uint sg [[simdgroup_index_in_threadgroup]],
                                               uint simd_count [[simdgroups_per_threadgroup]]) {
    const uint k = p.hidden_size;
    if (p.rows == 0 || k == 0 || k % 64u != 0u) return;

    threadgroup ArgmaxPair scratch[32];
    threadgroup uint nan_scratch[32];
    lm_head_q4_argmax_rows<false>(p, hidden, lm_head_q4_g64, partial_vals, partial_idxs, partial_has_nan,
                                  scratch, nan_scratch, group, grid, lane, sg, simd_count);
}

kernel void lm_head_q4_g64_argmax_packed_kernel(constant LmHeadParams& p [[buffer(0)]],
                                               device const float* hidden [[buffer(1)]],
                                               device const uchar* lm_head_q4_g64 [[buffer(2)]],
                                               device float* partial_vals [[buffer(3)]],
                                               device uint* partial_idxs [[buffer(4)]],
                                               device uint* partial_has_nan [[buffer(5)]],
                                               uint group [[threadgroup_position_in_grid]],
                                               uint grid [[threadgroups_per_grid]],
                                               uint lane [[thread_index_in_simdgroup]],
                                               uint sg [[simdgroup_index_in_threadgroup]],
                                               uint simd_count [[simdgroups_per_threadgroup]]) {
    const uint k = p.hidden_size;
    if (p.rows == 0 || p.rows > 8u || k != 2048u) return;

    threadgroup ArgmaxPair scratch[8 * 32];
    threadgroup uint nan_scratch[8 * 32];
    lm_head_q4_argmax_rows<true>(p, hidden, lm_head_q4_g64, partial_vals, partial_idxs, partial_has_nan,
                                  scratch, nan_scratch, group, grid, lane, sg, simd_count);
}

// Transpose FP32 input vectors so the lanes of a SIMD group read contiguous memory.
kernel void lm_head_pack_input_kernel(constant LmHeadParams& p [[buffer(0)]],
    device const float4* source [[buffer(1)]], device float4* packed [[buffer(2)]],
    uint2 t [[thread_position_in_grid]]) {
    const uint j = t.x, r = t.y;
    if (j >= 512u || r >= p.rows || p.hidden_size != 2048u) return;
    packed[packed_projection_index(r, p.rows, j)] = source[r * 512u + j];
}

// Part C: Batched NaN-Safe Stage-2 Argmax reduction (1 TG per token row m = 0..M-1).
// Reduces M independent stage-1 partial arrays in parallel and writes out_token_and_flag[M, 2].
// Buffers:
//   0: constant uint& num_groups          (number of stage-1 partitions per row, e.g. 512 or 1024)
//   1: device const float* partial_vals   ([M, num_groups])
//   2: device const uint* partial_idxs    ([M, num_groups])
//   3: device const uint* partial_has_nan ([M, num_groups])
//   4: device uint* out_token_and_flag    ([M, 2]: [m*2 + 0] = best_token, [m*2 + 1] = any_nan_flag)
// Grid: {M} (1 TG per token)
// Threadgroup: {256} (full SIMD32 multiple <= 1024)
kernel void argmax_stage2_safe_batch_kernel(constant uint& num_groups [[buffer(0)]],
                                            device const float* partial_vals [[buffer(1)]],
                                            device const uint* partial_idxs [[buffer(2)]],
                                            device const uint* partial_has_nan [[buffer(3)]],
                                            device uint* out_token_and_flag [[buffer(4)]],
                                            uint row [[threadgroup_position_in_grid]],
                                            uint tid [[thread_index_in_threadgroup]],
                                            uint threads [[threads_per_threadgroup]],
                                            uint lane [[thread_index_in_simdgroup]],
                                            uint sg [[simdgroup_index_in_threadgroup]],
                                            uint simd_count [[simdgroups_per_threadgroup]],
                                            uint simd_width [[threads_per_simdgroup]]) {
    const ulong base = ulong(row) * num_groups;
    threadgroup ArgmaxPair scratch[32];
    threadgroup uint nan_scratch[32];
    ArgmaxPair best = {-INFINITY, ~0u};
    uint any_nan = 0u;
    for (uint i = tid; i < num_groups; i += threads) {
        const uint idx = partial_idxs[base + i];
        const float val = partial_vals[base + i];
        const bool nonfinite = (idx != ~0u) && is_nonfinite_bits(val);
        if (partial_has_nan[base + i] != 0u || nonfinite) any_nan = 1u;
        if (idx != ~0u && !nonfinite) best = argmax_best(best, {val, idx});
    }
    best = argmax_simd(best, simd_width);
    any_nan = simd_or(any_nan);
    if (lane == 0) {
        scratch[sg] = best;
        nan_scratch[sg] = any_nan;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        ArgmaxPair gbest = {-INFINITY, ~0u};
        uint gnan = 0u;
        for (uint i = lane; i < simd_count; i += simd_width) {
            gbest = argmax_best(gbest, scratch[i]);
            gnan |= nan_scratch[i];
        }
        gbest = argmax_simd(gbest, simd_width);
        gnan = simd_or(gnan);
        if (lane == 0) {
            out_token_and_flag[ulong(row) * 2ul + 0ul] = gbest.index;
            out_token_and_flag[ulong(row) * 2ul + 1ul] = gnan;
        }
    }
}

// Part C: Lossless draft-only Vocab Shortlist Q4_G64 LM Head + Fused NaN-Safe Stage-1 Argmax.
// Evaluates ONLY shortlist_len rows (e.g. 32,768 -> 37.7 MB vs 286 MB -> ~0.14 ms!) using
// 4-row quad gathers (4x random DRAM MLP) and emits ORIGINAL global vocab IDs shortlist_ids[s]
// into partial_idxs so argmax_stage2_safe_kernel reduces directly to the global vocab token ID.
// Buffers:
//   0: constant LmHeadParams& p           (rows=1, hidden_size=2048, vocab_size=shortlist_len, first_row=0)
//   1: device const float* hidden         ([first_row + rows, K])
//   2: device const uchar* lm_head_q4_g64 ([full_vocab, q4_g64_row_bytes(K)])
//   3: device const uint* shortlist_ids   ([shortlist_len], global vocab token IDs)
//   4: device float* partial_vals         ([rows, num_groups])
//   5: device uint* partial_idxs          ([rows, num_groups], stores ORIGINAL global vocab ID)
//   6: device uint* partial_has_nan       ([rows, num_groups])
// Grid: {num_groups, rows} (recommended {128, 1} or {256, 1} for 32K shortlist)
// Threadgroup: {256} (8 SIMDs/TG; full SIMD32 multiple <= 1024)
// Research path only. This scores the selected rows using the same Q4 arithmetic
// as the full packed head. Selection itself is approximate.
struct ScreenedHeadParams { uint rows, hidden_size, vocab_size, picks_per_half; };
kernel void lm_head_screened_pairs(constant ScreenedHeadParams& p [[buffer(0)]],
                                   device const float4* hidden [[buffer(1)]],
                                   device const uchar* weights [[buffer(2)]],
                                   device const uint* candidates [[buffer(3)]],
                                   device float* partial_vals [[buffer(4)]],
                                   device uint* partial_ids [[buffer(5)]],
                                   device uint* partial_bad [[buffer(6)]],
                                   uint2 g [[threadgroup_position_in_grid]],
                                   uint2 grid [[threadgroups_per_grid]],
                                   uint lane [[thread_index_in_simdgroup]],
                                   uint sg [[simdgroup_index_in_threadgroup]],
                                   uint sgs [[simdgroups_per_threadgroup]]) {
    // Candidates are [vocabulary half, row, picks]. Each SIMD takes two.
    const uint picks = p.picks_per_half;
    const uint k = p.hidden_size;
    const uint stride = q4_row_bytes<64>(k);
    const BatchAlignedFloatIn x{hidden + g.y * (k / 4u), k / 4u};
    ArgmaxPair best = {-INFINITY, ~0u};
    uint bad = 0;
    for (uint i = g.x * sgs + sg; i < picks; i += grid.x * sgs) {
        const uint j = 2u * i;
        const uint base = ((j >= picks ? p.rows : 0u) + g.y) * picks + (j % picks);
        const uint a = candidates[base], b = candidates[base + 1u];
        if (a >= p.vocab_size || b >= p.vocab_size) {
            bad = 1u;
            continue;
        }
        float va[1], vb[1];
        q4_dot_batch_2row<64, 1, 1>(x, weights + ulong(a) * stride, weights + ulong(b) * stride, k, lane, va, vb);
        if (is_nonfinite_bits(va[0]) || is_nonfinite_bits(vb[0])) bad = 1u;
        best = argmax_best(best, argmax_best({va[0], a}, {vb[0], b}));
    }
    threadgroup ArgmaxPair local[32];
    threadgroup uint errors[32];
    if (lane == 0u) {
        local[sg] = best;
        errors[sg] = bad;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        ArgmaxPair value = {-INFINITY, ~0u};
        if (lane < sgs) value = local[lane];
        value = argmax_simd(value, 32u);
        const uint invalid = simd_or(lane < sgs ? errors[lane] : 0u);
        if (lane == 0u) {
            const uint out = g.y * grid.x + g.x;
            partial_vals[out] = value.value;
            partial_ids[out] = value.index;
            partial_bad[out] = invalid;
        }
    }
}

kernel void lm_head_q4_g64_shortlist_argmax_kernel(constant LmHeadParams& p [[buffer(0)]],
                                                   device const float* hidden [[buffer(1)]],
                                                   device const uchar* lm_head_q4_g64 [[buffer(2)]],
                                                   device const uint* shortlist_ids [[buffer(3)]],
                                                   device float* partial_vals [[buffer(4)]],
                                                   device uint* partial_idxs [[buffer(5)]],
                                                   device uint* partial_has_nan [[buffer(6)]],
                                                   uint2 group [[threadgroup_position_in_grid]],
                                                   uint2 grid [[threadgroups_per_grid]],
                                                   uint lane [[thread_index_in_simdgroup]],
                                                   uint sg [[simdgroup_index_in_threadgroup]],
                                                   uint simd_count [[simdgroups_per_threadgroup]]) {
    const uint row = group.y, k = p.hidden_size, shortlist_len = p.vocab_size;
    if (row >= p.rows || k == 0 || k % 64u != 0u) return;

    device const float* x = hidden + (ulong(p.first_row) + row) * k;
    const uint stride = q4_row_bytes<64>(k);
    const bool x_aligned = (reinterpret_cast<ulong>(x) & 15ul) == 0ul;
    const bool fast_quad = k >= 1024u && x_aligned && ((ulong(stride) | reinterpret_cast<ulong>(lm_head_q4_g64)) & 15ul) == 0ul;
    const uint tile_rows = simd_count * 4u;
    const uint num_tiles = shortlist_len == 0 ? 0u : (shortlist_len + tile_rows - 1u) / tile_rows;
    const uint t_begin = uint((ulong(group.x) * num_tiles) / grid.x);
    const uint t_end = uint((ulong(group.x + 1u) * num_tiles) / grid.x);

    const AlignedFloatIn ax{reinterpret_cast<device const float4*>(x)};
    ArgmaxPair best = {-INFINITY, ~0u};
    uint has_nan = 0u;
    for (uint t = t_begin; t < t_end; ++t) {
        const uint s0 = t * tile_rows + sg * 4u;
        if (s0 >= shortlist_len) break;
        if (fast_quad && s0 + 4u <= shortlist_len) {
            const uint id0 = shortlist_ids[s0 + 0u];
            const uint id1 = shortlist_ids[s0 + 1u];
            const uint id2 = shortlist_ids[s0 + 2u];
            const uint id3 = shortlist_ids[s0 + 3u];
            device const uchar* w0 = lm_head_q4_g64 + ulong(id0) * stride;
            device const uchar* w1 = lm_head_q4_g64 + ulong(id1) * stride;
            device const uchar* w2 = lm_head_q4_g64 + ulong(id2) * stride;
            device const uchar* w3 = lm_head_q4_g64 + ulong(id3) * stride;
            const float4 vals = q4_dot_quad_words<64, 2>(ax, w0, w1, w2, w3, k, lane);
            if (lane == 0) {
                const uint ids[4] = {id0, id1, id2, id3};
                #pragma clang loop unroll(full)
                for (uint d = 0; d < 4u; ++d) {
                    const float v = vals[d];
                    if (is_nonfinite_bits(v)) has_nan = 1u;
                    else best = argmax_best(best, {v, ids[d]});
                }
            }
        } else {
            for (uint d = 0; d < 4u && s0 + d < shortlist_len; ++d) {
                const uint id = shortlist_ids[s0 + d];
                device const uchar* w = lm_head_q4_g64 + ulong(id) * stride;
                const float v = q4_dot_fallback<64>(x, w, k, lane);
                if (lane == 0) {
                    if (is_nonfinite_bits(v)) has_nan = 1u;
                    else best = argmax_best(best, {v, id});
                }
            }
        }
    }

    threadgroup ArgmaxPair scratch[32];
    threadgroup uint nan_scratch[32];
    if (lane == 0) {
        scratch[sg] = best;
        nan_scratch[sg] = has_nan;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        ArgmaxPair gbest = {-INFINITY, ~0u};
        uint gnan = 0u;
        for (uint i = lane; i < simd_count; i += 32u) {
            gbest = argmax_best(gbest, scratch[i]);
            gnan |= nan_scratch[i];
        }
        gbest = argmax_simd(gbest, 32u);
        gnan = simd_or(gnan);
        if (lane == 0) {
            const ulong out_idx = ulong(row) * grid.x + group.x;
            partial_vals[out_idx] = gbest.value;
            partial_idxs[out_idx] = gbest.index;
            partial_has_nan[out_idx] = gnan;
        }
    }
}

// Part C: Exact Qwen4 MTP pre-FC normalization (Stage 1 of 2).
//   TG (0, row): computes RMSNorm_2048(embed) * (1 + pre_fc_norm_embedding_w) AND zeros stream_sq_zero_out[row, 0..hc_count-1]
//   TG (1, row): computes single full-8192 RMSNorm_full_8192(h_trunk) * (1 + pre_fc_norm_hidden_w)
// Buffers:
//   0: constant HyperConnParams& p             (rows, hidden_size=H (2048), hc_count=4, eps)
//   1: device const float* embed               ([rows, H], FP32)
//   2: device const float* h_trunk             ([rows, hc_count * H], FP32)
//   3: device const half* pre_fc_norm_emb_w    ([H], FP16)
//   4: device const half* pre_fc_norm_hid_w    ([hc_count * H], FP16)
//   5: device float* e_norm_out                ([rows, H], FP32)
//   6: device float* h_norm_out                ([rows, hc_count * H], FP32)
//   7: device float* stream_sq_zero_out        ([rows, hc_count], FP32; zeroed for mtp_fc_proj_sq_q4_g64_kernel)
// Grid: {2, rows} ({2, 1} for M=1 drafting)
// Threadgroup: {256} (full SIMD32 multiple <= 1024)
kernel void mtp_pre_fc_norm_kernel(constant HyperConnParams& p [[buffer(0)]],
                                   device const float* embed [[buffer(1)]],
                                   device const float* h_trunk [[buffer(2)]],
                                   device const half* pre_fc_norm_emb_w [[buffer(3)]],
                                   device const half* pre_fc_norm_hid_w [[buffer(4)]],
                                   device float* e_norm_out [[buffer(5)]],
                                   device float* h_norm_out [[buffer(6)]],
                                   device float* stream_sq_zero_out [[buffer(7)]],
                                   uint2 group [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]],
                                   uint sg [[simdgroup_index_in_threadgroup]],
                                   uint simd_count [[simdgroups_per_threadgroup]],
                                   uint2 group_size [[threads_per_threadgroup]]) {
    const uint row = group.y, h = p.hidden_size, streams_n = p.hc_count;
    if (row >= p.rows || h == 0 || streams_n == 0 || group.x >= 2u) return;
    const uint group_width = group_size.x * group_size.y;

    if (group.x == 0 && tid < streams_n) {
        stream_sq_zero_out[ulong(row) * streams_n + tid] = 0.0f;
    }

    const bool is_hidden = (group.x == 1u);
    const uint width = is_hidden ? (streams_n * h) : h;
    device const float* src = is_hidden ? (h_trunk + ulong(row) * width) : (embed + ulong(row) * width);
    device const half* w = is_hidden ? pre_fc_norm_hid_w : pre_fc_norm_emb_w;
    device float* dst = is_hidden ? (h_norm_out + ulong(row) * width) : (e_norm_out + ulong(row) * width);

    threadgroup float subgroup_sums[32];
    const bool vec4_ok = ((width & 3u) == 0u) &&
                         (((reinterpret_cast<ulong>(src) | reinterpret_cast<ulong>(dst)) & 15ul) == 0ul) &&
                         ((reinterpret_cast<ulong>(w) & 7ul) == 0ul);
    float sq = 0.0f;
    if (vec4_ok) {
        auto vsrc = reinterpret_cast<device const float4*>(src);
        float4 acc = 0.0f;
        for (uint j = tid; j < width / 4u; j += group_width) {
            const float4 v = vsrc[j];
            acc = fma(v, v, acc);
        }
        sq = (acc.x + acc.y) + (acc.z + acc.w);
    } else {
        for (uint j = tid; j < width; j += group_width) {
            const float v = src[j];
            sq = fma(v, v, sq);
        }
    }
    const float inv = rsqrt(group_sum(sq, subgroup_sums, tid, lane, sg, simd_count) / float(width) + p.eps);
    if (vec4_ok) {
        auto vsrc = reinterpret_cast<device const float4*>(src);
        auto vw = reinterpret_cast<device const half4*>(w);
        auto vdst = reinterpret_cast<device float4*>(dst);
        for (uint j = tid; j < width / 4u; j += group_width) {
            vdst[j] = (vsrc[j] * inv) * (1.0f + float4(vw[j]));
        }
    } else {
        for (uint j = tid; j < width; j += group_width) {
            dst[j] = (src[j] * inv) * (1.0f + float(w[j]));
        }
    }
}

// Part C: Exact Qwen4 MTP FC fusion + stream_sq[4] atomics (Stage 2 of 2).
// Computes mtp_streams_out[row, s, col] = dot(fc_embedding[col], e_norm[row]) + dot(fc_hidden[col], h_norm[row, s])
// for all s = 0..hc_count-1, reading each fc_embedding row ONCE and each fc_hidden row ONCE across all 4 streams!
// Also accumulates stream_sq_out[row, s] = sum_col mtp_streams_out[row, s, col]^2 via relaxed atomics.
// Buffers:
//   0: constant HyperConnParams& p               (rows, hidden_size=H (2048), hc_count=4)
//   1: device const float* e_norm                ([rows, H], FP32)
//   2: device const float* h_norm                ([rows, hc_count, H], FP32)
//   3: device const uchar* fc_embedding_q4_g64   ([H, q4_g64_row_bytes(H)])
//   4: device const uchar* fc_hidden_q4_g64      ([H, q4_g64_row_bytes(H)])
//   5: device float* mtp_streams_out             ([rows, hc_count, H], FP32)
//   6: device atomic_float* stream_sq_out        ([rows, hc_count], FP32; zeroed by mtp_pre_fc_norm_kernel)
// Grid: {ceil_div(H, simd_count), rows} ({512, 1} for H=2048, TG={128})
// Threadgroup: {128} (4 SIMDs/TG, recommended) or {256} (8 SIMDs/TG)
kernel void mtp_fc_proj_sq_q4_g64_kernel(constant HyperConnParams& p [[buffer(0)]],
                                         device const float* e_norm [[buffer(1)]],
                                         device const float* h_norm [[buffer(2)]],
                                         device const uchar* fc_embedding_q4_g64 [[buffer(3)]],
                                         device const uchar* fc_hidden_q4_g64 [[buffer(4)]],
                                         device float* mtp_streams_out [[buffer(5)]],
                                         device atomic_float* stream_sq_out [[buffer(6)]],
                                         uint2 group [[threadgroup_position_in_grid]],
                                         uint lane [[thread_index_in_simdgroup]],
                                         uint sg [[simdgroup_index_in_threadgroup]],
                                         uint simd_count [[simdgroups_per_threadgroup]]) {
    const uint row = group.y, h = p.hidden_size, streams_n = p.hc_count;
    if (row >= p.rows || h == 0 || h % 64u != 0u || streams_n == 0 || streams_n > hc_max_streams) return;
    const uint col = group.x * simd_count + sg;
    const uint stride = q4_row_bytes<64>(h);

    float emb_val = 0.0f;
    float hid_val[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (col < h) {
        device const float* xe = e_norm + ulong(row) * h;
        device const float* xh = h_norm + ulong(row) * streams_n * h;
        device const uchar* we = fc_embedding_q4_g64 + ulong(col) * stride;
        device const uchar* wh = fc_hidden_q4_g64 + ulong(col) * stride;
        const bool aligned = (h >= 1024u) &&
                             (((reinterpret_cast<ulong>(xe) | reinterpret_cast<ulong>(xh) |
                                reinterpret_cast<ulong>(we) | reinterpret_cast<ulong>(wh) |
                                ulong(stride) | ulong(h * 4u)) & 15ul) == 0ul);
        if (aligned) {
            emb_val = q4_dot_words<64, 4, false, 32, 2>(AlignedFloatIn{reinterpret_cast<device const float4*>(xe)},
                                                        we, nullptr, h, lane).x;
            const BatchAlignedFloatIn ah{reinterpret_cast<device const float4*>(xh), h / 4u};
            if (streams_n == 4u) {
                q4_dot_batch_1row<64, 4, 32, 2, true>(ah, wh, h, lane, hid_val);
            } else {
                for (uint s = 0; s < streams_n; ++s) {
                    hid_val[s] = q4_dot_words<64, 4, false, 32, 2>(
                        AlignedFloatIn{reinterpret_cast<device const float4*>(xh + ulong(s) * h)},
                        wh, nullptr, h, lane).x;
                }
            }
        } else {
            emb_val = q4_dot_fallback<64>(xe, we, h, lane);
            if (streams_n == 4u) {
                q4_dot_batch_fallback<64, 4>(BatchUnalignedFloatIn{xh, h}, wh, h, lane, hid_val);
            } else {
                for (uint s = 0; s < streams_n; ++s) {
                    hid_val[s] = q4_dot_fallback<64>(xh + ulong(s) * h, wh, h, lane);
                }
            }
        }
    }

    float sq_s = 0.0f;
    if (lane < streams_n && col < h) {
        const float hv = q4_pick_m<4>(hid_val, lane);
        const float v = emb_val + hv;
        mtp_streams_out[(ulong(row) * streams_n + lane) * h + col] = v;
        sq_s = v * v;
    }
    threadgroup float sq_tg[32 * 4];
    if (lane < streams_n) sq_tg[sg * 4u + lane] = sq_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < streams_n) {
        float tot = 0.0f;
        for (uint g = 0; g < simd_count; ++g) tot += sq_tg[g * 4u + lane];
        if (tot != 0.0f) {
            atomic_fetch_add_explicit(&stream_sq_out[ulong(row) * streams_n + lane], tot, memory_order_relaxed);
        }
    }
}

// ============================================================================
// Penalized Top-K (K <= 64) Batched M=1..8 1x-Weight-Read Q4_G64 LM Head
// ============================================================================
struct alignas(16) LmHeadTopKParams {
    uint rows;              // M in 1..8
    uint hidden_size;       // H (multiple of 64)
    uint vocab_size;        // V
    uint first_row;         // row offset into hidden
    uint top_k;             // K in 1..64
    uint num_tgs;           // Stage-1 grid.x
    float presence_penalty; // flat logit subtraction for seen tokens
    float repeat_penalty;   // multiplicative penalty (> 0) for seen tokens
    uint shortlist_size;    // 0 = full vocab [0..vocab_size); >0 = gather via shortlist_ids
    uint seen_row_bits;     // 0 = any nonzero byte, 1 = bit m for prediction row m
    uint reserved1;
    uint reserved2;
};

namespace {
inline bool lm_topk_better(float va, uint ia, float vb, uint ib) {
    return (va > vb) || (va == vb && ia < ib);
}

inline float lm_apply_penalty(float val, uchar seen, float presence_penalty, float repeat_penalty) {
    if (seen != 0u) {
        val -= presence_penalty;
        if (repeat_penalty != 1.0f) {
            val = (val > 0.0f) ? (val / repeat_penalty) : (val * repeat_penalty);
        }
    }
    return val;
}

inline void lm_topk_insert(threadgroup float* tv, threadgroup uint* ti,
                           uint top_k, float val, uint id,
                           thread uint& count, thread float& min_v,
                           thread uint& min_id, thread uint& min_slot,
                           thread uint& my_nan) {
    if (is_nonfinite_bits(val)) {
        my_nan = 1u;
        return;
    }
    if (count < top_k) {
        tv[count] = val;
        ti[count] = id;
        if (count == 0u || lm_topk_better(min_v, min_id, val, id)) {
            min_v = val;
            min_id = id;
            min_slot = count;
        }
        ++count;
        return;
    }
    if (!lm_topk_better(val, id, min_v, min_id)) return;
    tv[min_slot] = val;
    ti[min_slot] = id;
    float wv = tv[0];
    uint wi = ti[0];
    uint ws = 0u;
    for (uint k = 1u; k < top_k; ++k) {
        const float vk = tv[k];
        const uint ik = ti[k];
        if (lm_topk_better(wv, wi, vk, ik)) {
            wv = vk;
            wi = ik;
            ws = k;
        }
    }
    min_v = wv;
    min_id = wi;
    min_slot = ws;
}

inline void lm_bitonic_merge32(thread float& v, thread uint& id, uint lane) {
    #pragma clang loop unroll(full)
    for (uint s = 16u; s >= 1u; s >>= 1) {
        const float pv = simd_shuffle_xor(v, s);
        const uint pid = simd_shuffle_xor(id, s);
        const bool want_better = (lane & s) == 0u;
        const bool p_is_better = lm_topk_better(pv, pid, v, id);
        if (want_better == p_is_better) {
            v = pv;
            id = pid;
        }
    }
}

inline void lm_bitonic_merge64_step(thread float& v0, thread uint& id0,
                                    thread float& v1, thread uint& id1,
                                    float inc0_v, uint inc0_id,
                                    float inc1_v, uint inc1_id,
                                    uint lane) {
    if (lm_topk_better(inc0_v, inc0_id, v0, id0)) { v0 = inc0_v; id0 = inc0_id; }
    if (lm_topk_better(inc1_v, inc1_id, v1, id1)) { v1 = inc1_v; id1 = inc1_id; }
    if (lm_topk_better(v1, id1, v0, id0)) {
        const float tv = v0; v0 = v1; v1 = tv;
        const uint ti = id0; id0 = id1; id1 = ti;
    }
    lm_bitonic_merge32(v0, id0, lane);
    lm_bitonic_merge32(v1, id1, lane);
}

template <uint M>
inline void lm_head_topk_penalized_impl(constant LmHeadTopKParams& p,
                                        device const float* hidden,
                                        device const uchar* lm_head_q4_g64,
                                        device const uchar* token_seen,
                                        device const uint* shortlist_ids,
                                        device float* partial_vals,
                                        device uint* partial_ids,
                                        device uint* partial_has_nan,
                                        threadgroup float sg_top_v[4][8][65],
                                        threadgroup uint sg_top_id[4][8][65],
                                        threadgroup uint sg_nan[4][8],
                                        uint group, uint grid, uint lane, uint sg, uint simd_count) {
    const uint k = p.hidden_size;
    const uint top_k = clamp(p.top_k, 1u, 64u);
    const bool use_shortlist = p.shortlist_size > 0u;
    const uint scan_len = use_shortlist ? p.shortlist_size : p.vocab_size;
    const uint stride = q4_row_bytes<64>(k);
    device const float* x_base = hidden + ulong(p.first_row) * k;
    const bool x_aligned = ((reinterpret_cast<ulong>(x_base) | ulong(k * 4u)) & 15ul) == 0ul;
    const bool w_aligned = ((ulong(stride) | reinterpret_cast<ulong>(lm_head_q4_g64)) & 15ul) == 0ul;
    const bool fast_aligned = k >= 1024u && x_aligned && w_aligned;
    const uchar seen_mask = p.seen_row_bits ? uchar(1u << lane) : uchar(0xffu);
    const float pres = p.presence_penalty;
    const float rep = p.repeat_penalty;

    const BatchAlignedFloatIn ax{reinterpret_cast<device const float4*>(x_base), k / 4u};
    const BatchUnalignedFloatIn ux{x_base, k};

    if (lane < M) {
        for (uint j = 0u; j < top_k; ++j) {
            sg_top_v[sg][lane][j] = -INFINITY;
            sg_top_id[sg][lane][j] = ~0u;
        }
    }
    uint count = 0u;
    float min_v = -INFINITY;
    uint min_id = ~0u;
    uint min_slot = 0u;
    uint my_nan = 0u;

    if (!use_shortlist) {
        const uint tile_rows = simd_count * 4u;
        const uint num_tiles = scan_len == 0u ? 0u : (scan_len + tile_rows - 1u) / tile_rows;
        const uint t_begin = uint((ulong(group) * num_tiles) / grid);
        const uint t_end = uint((ulong(group + 1u) * num_tiles) / grid);
        for (uint t = t_begin; t < t_end; ++t) {
            const uint col0 = t * tile_rows + sg * 4u;
            if (col0 >= scan_len) break;
            if (fast_aligned && col0 + 4u <= scan_len) {
                device const uchar* w0 = lm_head_q4_g64 + ulong(col0) * stride;
                float v0[M], v1[M], v2[M], v3[M];
                q4_dot_batch_4row_h<64, M>(ax, w0, stride, k, lane, v0, v1, v2, v3);
                if (lane < M) {
                    const uchar s0 = uchar(token_seen[col0 + 0u] & seen_mask);
                    const uchar s1 = uchar(token_seen[col0 + 1u] & seen_mask);
                    const uchar s2 = uchar(token_seen[col0 + 2u] & seen_mask);
                    const uchar s3 = uchar(token_seen[col0 + 3u] & seen_mask);
                    const float r0 = q4_pick_m<M>(v0, lane);
                    const float r1 = q4_pick_m<M>(v1, lane);
                    const float r2 = q4_pick_m<M>(v2, lane);
                    const float r3 = q4_pick_m<M>(v3, lane);
                    if (is_nonfinite_bits(r0)) my_nan = 1u;
                    else lm_topk_insert(sg_top_v[sg][lane], sg_top_id[sg][lane], top_k,
                                        lm_apply_penalty(r0, s0, pres, rep), col0 + 0u,
                                        count, min_v, min_id, min_slot, my_nan);
                    if (is_nonfinite_bits(r1)) my_nan = 1u;
                    else lm_topk_insert(sg_top_v[sg][lane], sg_top_id[sg][lane], top_k,
                                        lm_apply_penalty(r1, s1, pres, rep), col0 + 1u,
                                        count, min_v, min_id, min_slot, my_nan);
                    if (is_nonfinite_bits(r2)) my_nan = 1u;
                    else lm_topk_insert(sg_top_v[sg][lane], sg_top_id[sg][lane], top_k,
                                        lm_apply_penalty(r2, s2, pres, rep), col0 + 2u,
                                        count, min_v, min_id, min_slot, my_nan);
                    if (is_nonfinite_bits(r3)) my_nan = 1u;
                    else lm_topk_insert(sg_top_v[sg][lane], sg_top_id[sg][lane], top_k,
                                        lm_apply_penalty(r3, s3, pres, rep), col0 + 3u,
                                        count, min_v, min_id, min_slot, my_nan);
                }
            } else {
                for (uint d = 0u; d < 4u && col0 + d < scan_len; ++d) {
                    float v[M];
                    const uint id = col0 + d;
                    device const uchar* w = lm_head_q4_g64 + ulong(id) * stride;
                    if (fast_aligned) q4_dot_batch_1row<64, M, 32, 1, true>(ax, w, k, lane, v);
                    else q4_dot_batch_fallback<64, M>(ux, w, k, lane, v);
                    if (lane < M) {
                        const float r = q4_pick_m<M>(v, lane);
                        if (is_nonfinite_bits(r)) my_nan = 1u;
                        else lm_topk_insert(sg_top_v[sg][lane], sg_top_id[sg][lane], top_k,
                                            lm_apply_penalty(r, uchar(token_seen[id] & seen_mask), pres, rep), id,
                                            count, min_v, min_id, min_slot, my_nan);
                    }
                }
            }
        }
    } else {
        const uint tile_rows = simd_count * 2u;
        const uint num_tiles = scan_len == 0u ? 0u : (scan_len + tile_rows - 1u) / tile_rows;
        const uint t_begin = uint((ulong(group) * num_tiles) / grid);
        const uint t_end = uint((ulong(group + 1u) * num_tiles) / grid);
        for (uint t = t_begin; t < t_end; ++t) {
            const uint s0 = t * tile_rows + sg * 2u;
            if (s0 >= scan_len) break;
            const bool has_s1 = (s0 + 1u) < scan_len;
            const uint id0 = shortlist_ids[s0];
            const uint id1 = has_s1 ? shortlist_ids[s0 + 1u] : id0;
            device const uchar* w0 = lm_head_q4_g64 + ulong(id0) * stride;
            device const uchar* w1 = has_s1 ? (lm_head_q4_g64 + ulong(id1) * stride) : w0;
            float v0[M], v1[M];
            if (fast_aligned) {
                if (has_s1) q4_dot_batch_2row<64, M, 1>(ax, w0, w1, k, lane, v0, v1);
                else q4_dot_batch_1row<64, M, 32, 1, true>(ax, w0, k, lane, v0);
            } else {
                q4_dot_batch_fallback<64, M>(ux, w0, k, lane, v0);
                if (has_s1) q4_dot_batch_fallback<64, M>(ux, w1, k, lane, v1);
            }
            if (lane < M) {
                const float r0 = q4_pick_m<M>(v0, lane);
                if (is_nonfinite_bits(r0)) my_nan = 1u;
                else lm_topk_insert(sg_top_v[sg][lane], sg_top_id[sg][lane], top_k,
                                    lm_apply_penalty(r0, uchar(token_seen[id0] & seen_mask), pres, rep), id0,
                                    count, min_v, min_id, min_slot, my_nan);
                if (has_s1) {
                    const float r1 = q4_pick_m<M>(v1, lane);
                    if (is_nonfinite_bits(r1)) my_nan = 1u;
                    else lm_topk_insert(sg_top_v[sg][lane], sg_top_id[sg][lane], top_k,
                                        lm_apply_penalty(r1, uchar(token_seen[id1] & seen_mask), pres, rep), id1,
                                        count, min_v, min_id, min_slot, my_nan);
                }
            }
        }
    }

    if (lane < M) sg_nan[sg][lane] = my_nan;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint m = sg; m < M; m += simd_count) {
        if (lane == 0u) {
            uint gnan = 0u;
            for (uint s = 0u; s < simd_count; ++s) gnan |= sg_nan[s][m];
            partial_has_nan[ulong(group) * M + m] = gnan;
        }
        float cv[8];
        uint ci[8];
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 8u; ++c) {
            const uint idx = c * 32u + lane;
            const uint src_sg = idx >> 6;
            const uint src_k = idx & 63u;
            if (src_sg < simd_count && src_k < top_k) {
                cv[c] = sg_top_v[src_sg][m][src_k];
                ci[c] = sg_top_id[src_sg][m][src_k];
            } else {
                cv[c] = -INFINITY;
                ci[c] = ~0u;
            }
        }
        const ulong out_base = (ulong(group) * M + m) * ulong(top_k);
        for (uint out_k = 0u; out_k < top_k; ++out_k) {
            float lv = cv[0];
            uint li = ci[0];
            uint lc = 0u;
            #pragma clang loop unroll(full)
            for (uint c = 1u; c < 8u; ++c) {
                if (lm_topk_better(cv[c], ci[c], lv, li)) {
                    lv = cv[c];
                    li = ci[c];
                    lc = c;
                }
            }
            const float gmax = simd_max(lv);
            const uint gid = simd_min((lv == gmax) ? li : ~0u);
            if (lane == 0u) {
                partial_vals[out_base + out_k] = gmax;
                partial_ids[out_base + out_k] = gid;
            }
            if (lv == gmax && li == gid && gid != ~0u) {
                if (lc == 0u) { cv[0] = -INFINITY; ci[0] = ~0u; }
                else if (lc == 1u) { cv[1] = -INFINITY; ci[1] = ~0u; }
                else if (lc == 2u) { cv[2] = -INFINITY; ci[2] = ~0u; }
                else if (lc == 3u) { cv[3] = -INFINITY; ci[3] = ~0u; }
                else if (lc == 4u) { cv[4] = -INFINITY; ci[4] = ~0u; }
                else if (lc == 5u) { cv[5] = -INFINITY; ci[5] = ~0u; }
                else if (lc == 6u) { cv[6] = -INFINITY; ci[6] = ~0u; }
                else { cv[7] = -INFINITY; ci[7] = ~0u; }
            }
        }
    }
}
} // namespace

// Stage 1: 1x-weight-read Penalized Q4_G64 LM Head Top-K (M=1..8, K<=64, NaN-safe).
// Buffers:
//   0: constant LmHeadTopKParams& p
//   1: device const float* hidden         ([first_row + M, hidden_size], FP32)
//   2: device const uchar* lm_head_q4_g64 ([vocab_size, q4_g64_row_bytes(hidden_size)])
//   3: device const uchar* token_seen     ([vocab_size], shared or one bit per speculative row)
//   4: device const uint* shortlist_ids   ([shortlist_size]; unused when shortlist_size==0)
//   5: device float* partial_vals         ([num_tgs, M, top_k], FP32 sorted desc)
//   6: device uint* partial_ids           ([num_tgs, M, top_k], uint32 global vocab IDs, ~0u sentinel)
//   7: device uint* partial_has_nan       ([num_tgs, M], uint32 0 or 1)
// Grid: {num_tgs} (recommended {256} full vocab, {128} shortlist)
// Threadgroup: {128} (4 SIMDs/TG; must have simd_count <= 4)
kernel void lm_head_topk_penalized_q4_g64_batch_kernel(constant LmHeadTopKParams& p [[buffer(0)]],
                                                       device const float* hidden [[buffer(1)]],
                                                       device const uchar* lm_head_q4_g64 [[buffer(2)]],
                                                       device const uchar* token_seen [[buffer(3)]],
                                                       device const uint* shortlist_ids [[buffer(4)]],
                                                       device float* partial_vals [[buffer(5)]],
                                                       device uint* partial_ids [[buffer(6)]],
                                                       device uint* partial_has_nan [[buffer(7)]],
                                                       uint group [[threadgroup_position_in_grid]],
                                                       uint grid [[threadgroups_per_grid]],
                                                       uint lane [[thread_index_in_simdgroup]],
                                                       uint sg [[simdgroup_index_in_threadgroup]],
                                                       uint simd_count [[simdgroups_per_threadgroup]]) {
    if (p.rows == 0u || p.rows > 8u || p.hidden_size == 0u || (p.hidden_size % 64u) != 0u ||
        simd_count == 0u || simd_count > 4u) return;

    threadgroup float sg_top_v[4][8][65];
    threadgroup uint sg_top_id[4][8][65];
    threadgroup uint sg_nan[4][8];

    switch (p.rows) {
        case 1u: lm_head_topk_penalized_impl<1>(p, hidden, lm_head_q4_g64, token_seen, shortlist_ids,
            partial_vals, partial_ids, partial_has_nan, sg_top_v, sg_top_id, sg_nan,
            group, grid, lane, sg, simd_count); break;
        case 2u: lm_head_topk_penalized_impl<2>(p, hidden, lm_head_q4_g64, token_seen, shortlist_ids,
            partial_vals, partial_ids, partial_has_nan, sg_top_v, sg_top_id, sg_nan,
            group, grid, lane, sg, simd_count); break;
        case 3u: lm_head_topk_penalized_impl<3>(p, hidden, lm_head_q4_g64, token_seen, shortlist_ids,
            partial_vals, partial_ids, partial_has_nan, sg_top_v, sg_top_id, sg_nan,
            group, grid, lane, sg, simd_count); break;
        case 4u: lm_head_topk_penalized_impl<4>(p, hidden, lm_head_q4_g64, token_seen, shortlist_ids,
            partial_vals, partial_ids, partial_has_nan, sg_top_v, sg_top_id, sg_nan,
            group, grid, lane, sg, simd_count); break;
        case 5u: lm_head_topk_penalized_impl<5>(p, hidden, lm_head_q4_g64, token_seen, shortlist_ids,
            partial_vals, partial_ids, partial_has_nan, sg_top_v, sg_top_id, sg_nan,
            group, grid, lane, sg, simd_count); break;
        case 6u: lm_head_topk_penalized_impl<6>(p, hidden, lm_head_q4_g64, token_seen, shortlist_ids,
            partial_vals, partial_ids, partial_has_nan, sg_top_v, sg_top_id, sg_nan,
            group, grid, lane, sg, simd_count); break;
        case 7u: lm_head_topk_penalized_impl<7>(p, hidden, lm_head_q4_g64, token_seen, shortlist_ids,
            partial_vals, partial_ids, partial_has_nan, sg_top_v, sg_top_id, sg_nan,
            group, grid, lane, sg, simd_count); break;
        default: lm_head_topk_penalized_impl<8>(p, hidden, lm_head_q4_g64, token_seen, shortlist_ids,
            partial_vals, partial_ids, partial_has_nan, sg_top_v, sg_top_id, sg_nan,
            group, grid, lane, sg, simd_count); break;
    }
}

// Stage 2: Exact 6-step SIMD32 bitonic Top-K (K <= 64) merge + NaN reduction across num_tgs blocks.
// Buffers:
//   0: constant LmHeadTopKParams& p      (rows=M, top_k in 1..64, num_tgs=Stage-1 grid.x)
//   1: device const float* partial_vals  ([num_tgs, M, top_k], FP32 sorted desc)
//   2: device const uint* partial_ids    ([num_tgs, M, top_k], uint32)
//   3: device const uint* partial_has_nan ([num_tgs, M], uint32)
//   4: device float* out_vals            ([M, top_k], FP32 exact global top-K sorted desc)
//   5: device uint* out_ids              ([M, top_k], uint32)
//   6: device uint* out_has_nan          ([M], uint32 0 or 1)
// Grid: {M}
// Threadgroup: {256} (8 SIMDs/TG; must have simd_count <= 8)
kernel void lm_head_topk_merge_batch_kernel(constant LmHeadTopKParams& p [[buffer(0)]],
                                            device const float* partial_vals [[buffer(1)]],
                                            device const uint* partial_ids [[buffer(2)]],
                                            device const uint* partial_has_nan [[buffer(3)]],
                                            device float* out_vals [[buffer(4)]],
                                            device uint* out_ids [[buffer(5)]],
                                            device uint* out_has_nan [[buffer(6)]],
                                            uint m [[threadgroup_position_in_grid]],
                                            uint lane [[thread_index_in_simdgroup]],
                                            uint sg [[simdgroup_index_in_threadgroup]],
                                            uint simd_count [[simdgroups_per_threadgroup]]) {
    if (m >= p.rows || simd_count == 0u || simd_count > 8u) return;
    const uint top_k = clamp(p.top_k, 1u, 64u);
    const uint min_lane = (top_k <= 32u) ? (top_k - 1u) : (top_k - 33u);

    float v0 = -INFINITY, v1 = -INFINITY;
    uint id0 = ~0u, id1 = ~0u;
    uint my_nan = 0u;

    for (uint g = sg; g < p.num_tgs; g += simd_count) {
        if (partial_has_nan[ulong(g) * p.rows + m] != 0u) my_nan = 1u;
        const ulong base = (ulong(g) * p.rows + m) * ulong(top_k);
        const float inc_max_v = partial_vals[base];
        const uint inc_max_id = partial_ids[base];
        const float cur_min_v = (top_k <= 32u) ? simd_broadcast(v0, min_lane) : simd_broadcast(v1, min_lane);
        const uint cur_min_id = (top_k <= 32u) ? simd_broadcast(id0, min_lane) : simd_broadcast(id1, min_lane);
        if (lm_topk_better(inc_max_v, inc_max_id, cur_min_v, cur_min_id)) {
            const uint r0 = 63u - lane;
            const uint r1 = 31u - lane;
            const float inc0_v = (r0 < top_k) ? partial_vals[base + r0] : -INFINITY;
            const uint inc0_id = (r0 < top_k) ? partial_ids[base + r0] : ~0u;
            const float inc1_v = (r1 < top_k) ? partial_vals[base + r1] : -INFINITY;
            const uint inc1_id = (r1 < top_k) ? partial_ids[base + r1] : ~0u;
            lm_bitonic_merge64_step(v0, id0, v1, id1, inc0_v, inc0_id, inc1_v, inc1_id, lane);
        }
    }

    threadgroup float tg_v[8][64];
    threadgroup uint tg_id[8][64];
    threadgroup uint tg_nan[8];
    tg_v[sg][lane] = v0;
    tg_id[sg][lane] = id0;
    tg_v[sg][32u + lane] = v1;
    tg_id[sg][32u + lane] = id1;
    if (lane == 0u) tg_nan[sg] = my_nan;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        uint gnan = tg_nan[0];
        for (uint s = 1u; s < simd_count; ++s) {
            gnan |= tg_nan[s];
            const uint r0 = 63u - lane;
            const uint r1 = 31u - lane;
            lm_bitonic_merge64_step(v0, id0, v1, id1,
                                    tg_v[s][r0], tg_id[s][r0],
                                    tg_v[s][r1], tg_id[s][r1], lane);
        }
        const ulong out_base = ulong(m) * ulong(top_k);
        if (lane < top_k) {
            out_vals[out_base + lane] = v0;
            out_ids[out_base + lane] = id0;
        }
        if (32u + lane < top_k) {
            out_vals[out_base + 32u + lane] = v1;
            out_ids[out_base + 32u + lane] = id1;
        }
        if (lane == 0u) {
            out_has_nan[m] = gnan;
        }
    }
}

// Each SIMD reduces one vocabulary stripe for a single row of logits.
kernel void logits_argmax_stripes_kernel(constant LmHeadParams& p [[buffer(0)]],
                                         device const float* logits [[buffer(1)]],
                                         device float* values [[buffer(2)]],
                                         device uint* indices [[buffer(3)]],
                                         device uint* nonfinite [[buffer(4)]],
                                         uint2 group [[threadgroup_position_in_grid]],
                                         uint2 grid [[threadgroups_per_grid]],
                                         uint lane [[thread_index_in_simdgroup]],
                                         uint sg [[simdgroup_index_in_threadgroup]],
                                         uint simds [[simdgroups_per_threadgroup]]) {
    const uint row = group.y * simds + sg;
    if (row >= p.rows) return;
    const uint begin = uint(ulong(group.x) * p.vocab_size / grid.x);
    const uint end = uint(ulong(group.x + 1u) * p.vocab_size / grid.x);
    ArgmaxPair best = {-INFINITY, ~0u};
    uint bad = 0;
    for (uint i = begin + lane; i < end; i += 32u) {
        const float score = logits[ulong(row) * p.vocab_size + i];
        if (is_nonfinite_bits(score)) bad = 1;
        else best = argmax_best(best, {score, i});
    }
    best = argmax_simd(best, 32u);
    bad = simd_or(bad);
    if (!lane) {
        const ulong index = ulong(row) * grid.x + group.x;
        values[index] = best.value;
        indices[index] = best.index;
        nonfinite[index] = bad;
    }
}
#endif // QWEN4_Q4_HELPERS_ONLY
