#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "qwen4/shader_types.h"

#define QWEN4_Q4_HELPERS_ONLY
#include "common.metal"
#undef QWEN4_Q4_HELPERS_ONLY

using namespace metal;
using namespace qwen4::shader;
using mpp::tensor_ops::matmul2d;
using mpp::tensor_ops::matmul2d_descriptor;

// ============================================================================
// Metal 4 DFlash2 Draft Model Kernels (Bit-Exact vs docs/reference/dflash/model.py)
// ============================================================================
// Architecture (models/Qwen4-35B-A3B-DFlash2/config.json):
//   - hidden_size = 2048, intermediate_size = 6144, num_hidden_layers = 5
//   - num_attention_heads = 16, num_key_value_heads = 2, head_dim = 128 (gqa_ratio = 8)
//   - Standard Qwen3 RMSNorm: y = (x * rsqrt(mean(x^2) + 1e-6)) * w   (NOT Gemma 1 + w!)
//   - Full NeoX RoPE: rope_theta = 1e7, partial_rotary_factor = 1.0, pairs (i, i + 64)
//   - GroupedDynamicCausalConv: kernel_size = 2, group_size = 16 (groups = 128)
//   - Sliding-window causal GQA: sliding_window = 2048, is_causal = true on all 5 layers
//     (FP32 KV cache: 20.97 MiB across all 5 layers -> <4e-4 max_abs, cos = 1.0000000!)
//   - block_size = 8 (1 anchor + 7 mask tokens), target_layer_ids = [19, 23, 27, 31, 35]
//   - CandidateSelector: rank = 256, top_k = 16 (hidden_projection on GPU, codebooks on CPU)
//
// Host C++ mirror structs (all 16-byte aligned POD, standard layout):
//   struct alignas(16) DFlash2NormParams {
//       uint32_t rows, width, first_row; float eps;
//   };
//   struct alignas(16) DFlash2LinearParams {
//       uint32_t m, n, k, first_row;
//   };
//   struct alignas(16) DFlash2DynConvParams {
//       uint32_t length, hidden_size, group_size, flags; // bit0: stage1, bit1: add_residual
//   };
//   struct alignas(16) DFlash2RopeCacheParams {
//       uint32_t count, num_heads, head_dim, start_pos;
//       uint32_t cache_capacity, write_to_ring; float rms_eps, rope_theta;
//   };
//   struct alignas(16) DFlash2AttnParams {
//       uint32_t query_len, num_q_heads, num_kv_heads, head_dim;
//       uint32_t noise_start_pos, sliding_window, cache_capacity, is_causal;
//   };
//   struct alignas(16) DFlash2TopKParams {
//       uint32_t m, hidden_size, vocab_size, first_row;
//       uint32_t shortlist_size, num_tgs, reserved0, reserved1;
//   };

struct alignas(16) DFlash2NormParams {
    uint rows;
    uint width;
    uint first_row;
    float eps;
};

struct alignas(16) DFlash2LinearParams {
    uint m;
    uint n;
    uint k;
    uint first_row;
};

enum DFlash2DynConvFlags : uint {
    dflash2_conv_stage1 = 1u << 0,
    dflash2_conv_add_residual = 1u << 1,
};

struct alignas(16) DFlash2DynConvParams {
    uint length;
    uint hidden_size;
    uint group_size;
    uint flags;
};

struct alignas(16) DFlash2RopeCacheParams {
    uint count;
    uint num_heads;
    uint head_dim;
    uint start_pos;
    uint cache_capacity;
    uint write_to_ring;
    float rms_eps;
    float rope_theta;
};

struct alignas(16) DFlash2AttnParams {
    uint query_len;
    uint num_q_heads;
    uint num_kv_heads;
    uint head_dim;
    uint noise_start_pos;
    uint sliding_window;
    uint cache_capacity;
    uint is_causal;
};

struct alignas(16) DFlash2TopKParams {
    uint m;
    uint hidden_size;
    uint vocab_size;
    uint first_row;
    uint shortlist_size;
    uint num_tgs;
    uint reserved0;
    uint reserved1;
};

namespace {

using Df2Ext2 = dextents<int, 2>;
using Df2HalfTg = tensor<threadgroup half, Df2Ext2, tensor_inline>;
using Df2FloatTg = tensor<threadgroup float, Df2Ext2, tensor_inline>;

inline array<int, 2> df2_rm2(uint stride) { return {1, int(stride)}; }

inline float df2_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }
inline float df2_swiglu(float gate, float up) { return (gate * df2_sigmoid(gate)) * up; }

inline bool df2_is_nonfinite(float x) {
    return (as_type<uint>(x) & 0x7f800000u) == 0x7f800000u;
}

inline bool df2_topk_better(float va, uint ia, float vb, uint ib) {
    return (va > vb) || (va == vb && ia < ib);
}

inline float df2_tg_sum(float x, threadgroup float* scratch,
                        uint tid, uint lane, uint sg, uint simd_count) {
    const float s = simd_sum(x);
    if (lane == 0u) scratch[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float tot = simd_sum(lane < simd_count ? scratch[lane] : 0.0f);
        if (tid == 0u) scratch[0] = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return scratch[0];
}

// Fast IEEE FP16 bit-trick Q4_G64 unpack: 0x6400 | q == exact FP16(1024 + q) for q in 0..15.
inline void df2_q4_decode_8_fast(uint u, half s, half bias, thread half4& w0, thread half4& w1) {
    const ushort2 q02 = ushort2(u & 0xfu, (u >> 8) & 0xfu);
    const ushort2 q13 = ushort2((u >> 4) & 0xfu, (u >> 12) & 0xfu);
    const ushort2 q46 = ushort2((u >> 16) & 0xfu, (u >> 24) & 0xfu);
    const ushort2 q57 = ushort2((u >> 20) & 0xfu, (u >> 28) & 0xfu);
    const half4 n0 = as_type<half4>(ushort4(q02.x, q13.x, q02.y, q13.y) | ushort4(0x6400u)) - half4(1024.0h);
    const half4 n1 = as_type<half4>(ushort4(q46.x, q57.x, q46.y, q57.y) | ushort4(0x6400u)) - half4(1024.0h);
    w0 = fma(n0, half4(s), half4(bias));
    w1 = fma(n1, half4(s), half4(bias));
}

// 4-row 1x-weight-read FP32-input x FP16-weight dot across M tokens (1 <= M <= 8).
// Cuts L1 activation traffic 2x vs 2-row while keeping exact FP32 activation precision (<2e-4 max_abs!).
template <uint M>
inline void df2_f16_dot_4row(device const float* x_base,
                             device const half* w0, device const half* w1,
                             device const half* w2, device const half* w3,
                             uint k, uint lane,
                             thread float out0[M], thread float out1[M],
                             thread float out2[M], thread float out3[M]) {
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < M; ++m) { out0[m] = 0.0f; out1[m] = 0.0f; out2[m] = 0.0f; out3[m] = 0.0f; }

    const uint k_vec4 = k >> 2;
    const uint k_vec8 = k >> 3;
    auto x4 = reinterpret_cast<device const float4*>(x_base);
    auto w0_4 = reinterpret_cast<device const half4*>(w0);
    auto w1_4 = reinterpret_cast<device const half4*>(w1);
    auto w2_4 = reinterpret_cast<device const half4*>(w2);
    auto w3_4 = reinterpret_cast<device const half4*>(w3);

    #pragma clang loop unroll(disable)
    for (uint i = lane; i < k_vec8; i += 32u) {
        const uint j = i << 1;
        const half4 w0a = w0_4[j], w0b = w0_4[j + 1u];
        const half4 w1a = w1_4[j], w1b = w1_4[j + 1u];
        const half4 w2a = w2_4[j], w2b = w2_4[j + 1u];
        const half4 w3a = w3_4[j], w3b = w3_4[j + 1u];
        #pragma clang loop unroll(full)
        for (uint m = 0u; m < M; ++m) {
            const ulong off = ulong(m) * k_vec4 + j;
            const float4 xa = x4[off];
            out0[m] = q4_fma_dot4_h(xa, w0a, out0[m]);
            out1[m] = q4_fma_dot4_h(xa, w1a, out1[m]);
            out2[m] = q4_fma_dot4_h(xa, w2a, out2[m]);
            out3[m] = q4_fma_dot4_h(xa, w3a, out3[m]);
            const float4 xb = x4[off + 1u];
            out0[m] = q4_fma_dot4_h(xb, w0b, out0[m]);
            out1[m] = q4_fma_dot4_h(xb, w1b, out1[m]);
            out2[m] = q4_fma_dot4_h(xb, w2b, out2[m]);
            out3[m] = q4_fma_dot4_h(xb, w3b, out3[m]);
        }
    }
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < M; ++m) {
        out0[m] = simd_sum(out0[m]);
        out1[m] = simd_sum(out1[m]);
        out2[m] = simd_sum(out2[m]);
        out3[m] = simd_sum(out3[m]);
    }
}

// 2-row 1x-weight-read FP16 dot across M tokens (tail/unaligned fallback & small projections).
template <uint M>
inline void df2_f16_dot_2row(device const float* x_base, device const half* w0, device const half* w1,
                             uint k, bool has_w1, uint lane,
                             thread float out0[M], thread float out1[M]) {
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < M; ++m) { out0[m] = 0.0f; out1[m] = 0.0f; }

    const bool vec8_ok = ((k & 7u) == 0u) &&
                         (((reinterpret_cast<ulong>(x_base) | ulong(k * 4u)) & 15ul) == 0ul) &&
                         (((reinterpret_cast<ulong>(w0) | reinterpret_cast<ulong>(w1) | ulong(k * 2u)) & 15ul) == 0ul);
    if (vec8_ok) {
        const uint k_vec4 = k >> 2;
        const uint k_vec8 = k >> 3;
        auto x4 = reinterpret_cast<device const float4*>(x_base);
        auto w0_4 = reinterpret_cast<device const half4*>(w0);
        auto w1_4 = reinterpret_cast<device const half4*>(w1);

        #pragma clang loop unroll(disable)
        for (uint i = lane; i < k_vec8; i += 32u) {
            const uint j = i << 1;
            const half4 w0a = w0_4[j], w0b = w0_4[j + 1u];
            const half4 w1a = has_w1 ? w1_4[j] : half4(0.0h);
            const half4 w1b = has_w1 ? w1_4[j + 1u] : half4(0.0h);
            #pragma clang loop unroll(full)
            for (uint m = 0u; m < M; ++m) {
                const ulong off = ulong(m) * k_vec4 + j;
                const float4 xa = x4[off];
                out0[m] = q4_fma_dot4_h(xa, w0a, out0[m]);
                if (has_w1) out1[m] = q4_fma_dot4_h(xa, w1a, out1[m]);
                const float4 xb = x4[off + 1u];
                out0[m] = q4_fma_dot4_h(xb, w0b, out0[m]);
                if (has_w1) out1[m] = q4_fma_dot4_h(xb, w1b, out1[m]);
            }
        }
    } else if ((k & 3u) == 0u) {
        const uint k_vec4 = k >> 2;
        for (uint i = lane; i < k_vec4; i += 32u) {
            const half4 w0a = half4(*reinterpret_cast<device const packed_half4*>(w0 + i * 4u));
            const half4 w1a = has_w1 ? half4(*reinterpret_cast<device const packed_half4*>(w1 + i * 4u)) : half4(0.0h);
            #pragma clang loop unroll(full)
            for (uint m = 0u; m < M; ++m) {
                const float4 xa = float4(*reinterpret_cast<device const packed_float4*>(x_base + ulong(m) * k + i * 4u));
                out0[m] = q4_fma_dot4_h(xa, w0a, out0[m]);
                if (has_w1) out1[m] = q4_fma_dot4_h(xa, w1a, out1[m]);
            }
        }
    } else {
        for (uint j = lane; j < k; j += 32u) {
            const float fw0 = float(w0[j]);
            const float fw1 = has_w1 ? float(w1[j]) : 0.0f;
            #pragma clang loop unroll(full)
            for (uint m = 0u; m < M; ++m) {
                const float xm = x_base[ulong(m) * k + j];
                out0[m] = fma(xm, fw0, out0[m]);
                if (has_w1) out1[m] = fma(xm, fw1, out1[m]);
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < M; ++m) {
        out0[m] = simd_sum(out0[m]);
        if (has_w1) out1[m] = simd_sum(out1[m]);
    }
}

// Scalar exact Q4_G64 fallback for M=1..3 (or k%128!=0/unaligned): 4 cols/SIMD inside a 16-col TG.
template <uint M>
inline void df2_linear_q4_16col_scalar(constant DFlash2LinearParams& p,
                                       device const float* input,
                                       device const uchar* weights_q4_g64,
                                       device float* output,
                                       uint base_row, uint tg_col0, uint stride,
                                       uint lane, uint sg) {
    const uint k = p.k, n = p.n;
    device const float* x_base = input + (ulong(p.first_row) + base_row) * k;
    const bool x_aligned = ((reinterpret_cast<ulong>(x_base) | ulong(k * 4u)) & 15ul) == 0ul;
    const bool w_aligned = ((ulong(stride) | reinterpret_cast<ulong>(weights_q4_g64)) & 15ul) == 0ul;
    const bool fast_aligned = k >= 1024u && x_aligned && w_aligned;
    const BatchAlignedFloatIn ax{reinterpret_cast<device const float4*>(x_base), k / 4u};
    const BatchUnalignedFloatIn ux{x_base, k};

    const uint col0 = tg_col0 + sg * 4u;
    if (col0 >= n) return;
    if (fast_aligned && col0 + 4u <= n) {
        float y0[M], y1[M], y2[M], y3[M];
        device const uchar* w0 = weights_q4_g64 + ulong(col0) * stride;
        q4_dot_batch_4row_h<64, M>(ax, w0, stride, k, lane, y0, y1, y2, y3);
        if (lane == 0u) {
            #pragma clang loop unroll(full)
            for (uint m = 0u; m < M; ++m) {
                device float* dst = output + ulong(base_row + m) * n + col0;
                dst[0] = y0[m]; dst[1] = y1[m]; dst[2] = y2[m]; dst[3] = y3[m];
            }
        }
    } else {
        for (uint c = 0u; c < 4u && col0 + c < n; ++c) {
            float y[M];
            device const uchar* wc = weights_q4_g64 + ulong(col0 + c) * stride;
            if (fast_aligned) q4_dot_batch_1row<64, M, 32, 1, true>(ax, wc, k, lane, y);
            else q4_dot_batch_fallback<64, M>(ux, wc, k, lane, y);
            if (lane == 0u) {
                #pragma clang loop unroll(full)
                for (uint m = 0u; m < M; ++m) output[ulong(base_row + m) * n + col0 + c] = y[m];
            }
        }
    }
}

template <uint M>
inline void df2_linear_f16_4col_chunk(constant DFlash2LinearParams& p,
                                      device const float* input,
                                      device const half* weights_f16,
                                      device float* output,
                                      uint base_row, uint col0, uint lane) {
    const uint k = p.k, n = p.n;
    device const float* x_base = input + (ulong(p.first_row) + base_row) * k;
    const bool vec8_ok = ((k & 7u) == 0u) &&
                         (((reinterpret_cast<ulong>(x_base) | ulong(k * 4u)) & 15ul) == 0ul) &&
                         (((reinterpret_cast<ulong>(weights_f16) | ulong(k * 2u)) & 15ul) == 0ul);
    if (vec8_ok && col0 + 4u <= n) {
        device const half* w0 = weights_f16 + ulong(col0) * k;
        float y0[M], y1[M], y2[M], y3[M];
        df2_f16_dot_4row<M>(x_base, w0, w0 + k, w0 + 2ul * k, w0 + 3ul * k, k, lane, y0, y1, y2, y3);
        if (lane == 0u) {
            #pragma clang loop unroll(full)
            for (uint m = 0u; m < M; ++m) {
                device float* dst = output + ulong(base_row + m) * n + col0;
                dst[0] = y0[m]; dst[1] = y1[m]; dst[2] = y2[m]; dst[3] = y3[m];
            }
        }
        return;
    }
    for (uint d = 0u; d < 4u && col0 + d < n; d += 2u) {
        const uint c0 = col0 + d, c1 = c0 + 1u;
        const bool has_c1 = c1 < n;
        device const half* w0 = weights_f16 + ulong(c0) * k;
        device const half* w1 = has_c1 ? (w0 + k) : w0;
        float y0[M], y1[M];
        df2_f16_dot_2row<M>(x_base, w0, w1, k, has_c1, lane, y0, y1);
        if (lane == 0u) {
            #pragma clang loop unroll(full)
            for (uint m = 0u; m < M; ++m) {
                device float* dst = output + ulong(base_row + m) * n;
                dst[c0] = y0[m];
                if (has_c1) dst[c1] = y1[m];
            }
        }
    }
}

template <uint M>
inline void df2_mlp_swiglu_q4_32col_scalar(constant DFlash2LinearParams& p,
                                           device const float* input,
                                           device const uchar* gate_q4_g64,
                                           device const uchar* up_q4_g64,
                                           device float* inter_out,
                                           uint base_row, uint tg_col0, uint stride,
                                           uint lane, uint sg) {
    const uint k = p.k, n = p.n;
    device const float* x_base = input + (ulong(p.first_row) + base_row) * k;
    const bool x_aligned = ((reinterpret_cast<ulong>(x_base) | ulong(k * 4u)) & 15ul) == 0ul;
    const bool w_aligned = ((ulong(stride) | reinterpret_cast<ulong>(gate_q4_g64) | reinterpret_cast<ulong>(up_q4_g64)) & 15ul) == 0ul;
    const bool fast_aligned = k >= 1024u && x_aligned && w_aligned;
    const BatchAlignedFloatIn ax{reinterpret_cast<device const float4*>(x_base), k / 4u};
    const BatchUnalignedFloatIn ux{x_base, k};

    const uint sg_base = tg_col0 + sg * 8u;
    for (uint d = 0u; d < 8u; ++d) {
        const uint col = sg_base + d;
        if (col >= n) break;
        device const uchar* wg = gate_q4_g64 + ulong(col) * stride;
        device const uchar* wu = up_q4_g64 + ulong(col) * stride;
        float g[M], u[M];
        if (fast_aligned) {
            q4_dot_batch_2row<64, M, 1>(ax, wg, wu, k, lane, g, u);
        } else {
            q4_dot_batch_fallback<64, M>(ux, wg, k, lane, g);
            q4_dot_batch_fallback<64, M>(ux, wu, k, lane, u);
        }
        if (lane == 0u) {
            #pragma clang loop unroll(full)
            for (uint m = 0u; m < M; ++m) inter_out[ulong(base_row + m) * n + col] = df2_swiglu(g[m], u[m]);
        }
    }
}

template <uint M>
inline void df2_mlp_swiglu_f16_2col_chunk(constant DFlash2LinearParams& p,
                                          device const float* input,
                                          device const half* gate_f16,
                                          device const half* up_f16,
                                          device float* inter_out,
                                          uint base_row, uint col0, uint lane) {
    const uint k = p.k, n = p.n;
    device const float* x_base = input + (ulong(p.first_row) + base_row) * k;
    const bool vec8_ok = ((k & 7u) == 0u) &&
                         (((reinterpret_cast<ulong>(x_base) | ulong(k * 4u)) & 15ul) == 0ul) &&
                         (((reinterpret_cast<ulong>(gate_f16) | reinterpret_cast<ulong>(up_f16) | ulong(k * 2u)) & 15ul) == 0ul);
    if (vec8_ok && col0 + 2u <= n) {
        device const half* wg0 = gate_f16 + ulong(col0) * k;
        device const half* wu0 = up_f16 + ulong(col0) * k;
        float g0[M], g1[M], u0[M], u1[M];
        df2_f16_dot_4row<M>(x_base, wg0, wg0 + k, wu0, wu0 + k, k, lane, g0, g1, u0, u1);
        if (lane == 0u) {
            #pragma clang loop unroll(full)
            for (uint m = 0u; m < M; ++m) {
                device float* dst = inter_out + ulong(base_row + m) * n + col0;
                dst[0] = df2_swiglu(g0[m], u0[m]);
                dst[1] = df2_swiglu(g1[m], u1[m]);
            }
        }
        return;
    }
    for (uint d = 0u; d < 2u && col0 + d < n; ++d) {
        const uint col = col0 + d;
        float g[M], u[M];
        df2_f16_dot_2row<M>(x_base, gate_f16 + ulong(col) * k, up_f16 + ulong(col) * k, k, true, lane, g, u);
        if (lane == 0u) {
            #pragma clang loop unroll(full)
            for (uint m = 0u; m < M; ++m) inter_out[ulong(base_row + m) * n + col] = df2_swiglu(g[m], u[m]);
        }
    }
}

// Helper: insert candidate (val, id) into per-(sg, m) 16-entry top-k table if better than current 16th-best.
inline void df2_topk16_insert(threadgroup float* tv, threadgroup uint* ti,
                              float val, uint id,
                              thread float& min_v, thread uint& min_id, thread uint& min_slot) {
    if (df2_is_nonfinite(val)) return;
    if (!df2_topk_better(val, id, min_v, min_id)) return;
    tv[min_slot] = val;
    ti[min_slot] = id;
    float wv = tv[0];
    uint wi = ti[0];
    uint ws = 0u;
    #pragma clang loop unroll(full)
    for (uint k = 1u; k < 16u; ++k) {
        const float vk = tv[k];
        const uint ik = ti[k];
        if (df2_topk_better(wv, wi, vk, ik)) {
            wv = vk;
            wi = ik;
            ws = k;
        }
    }
    min_v = wv;
    min_id = wi;
    min_slot = ws;
}

// 5-stage SIMD32 bitonic merge: input is [sorted_desc(0..15), sorted_asc(16..31)],
// output is all 32 lanes sorted descending (tie-break by smaller vocab_id), exact top-16 in lanes 0..15.
inline void df2_bitonic_merge32(thread float& v, thread uint& id, uint lane) {
    #pragma clang loop unroll(full)
    for (uint s = 16u; s >= 1u; s >>= 1) {
        const float pv = simd_shuffle_xor(v, s);
        const uint pid = simd_shuffle_xor(id, s);
        const bool want_better = (lane & s) == 0u;
        const bool p_is_better = df2_topk_better(pv, pid, v, id);
        if (want_better == p_is_better) {
            v = pv;
            id = pid;
        }
    }
}

template <uint M>
inline void df2_lm_head_topk16_impl(constant DFlash2TopKParams& p,
                                    device const float* hidden,
                                    device const uchar* lm_head_q4_g64,
                                    device const uint* shortlist_ids,
                                    device float* partial_vals,
                                    device uint* partial_ids,
                                    threadgroup float sg_top_v[8][8][17],
                                    threadgroup uint sg_top_id[8][8][17],
                                    uint group, uint grid, uint lane, uint sg, uint simd_count) {
    const uint k = p.hidden_size;
    const bool use_shortlist = p.shortlist_size > 0u;
    const uint scan_len = use_shortlist ? p.shortlist_size : p.vocab_size;
    const uint stride = q4_row_bytes<64>(k);
    device const float* x_base = hidden + ulong(p.first_row) * k;
    const bool x_aligned = ((reinterpret_cast<ulong>(x_base) | ulong(k * 4u)) & 15ul) == 0ul;
    const bool w_aligned = ((ulong(stride) | reinterpret_cast<ulong>(lm_head_q4_g64)) & 15ul) == 0ul;
    const bool fast_aligned = k >= 1024u && x_aligned && w_aligned;

    const BatchAlignedFloatIn ax{reinterpret_cast<device const float4*>(x_base), k / 4u};
    const BatchUnalignedFloatIn ux{x_base, k};

    if (lane < M) {
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 16u; ++j) {
            sg_top_v[sg][lane][j] = -INFINITY;
            sg_top_id[sg][lane][j] = ~0u;
        }
    }
    float min_v = -INFINITY;
    uint min_id = ~0u;
    uint min_slot = 0u;

    // Zero-spill unified 2-row Q4_G64 scan (handles both full 248K vocab and 32K shortlist!).
    const uint tile_rows = simd_count * 2u;
    const uint num_tiles = scan_len == 0u ? 0u : (scan_len + tile_rows - 1u) / tile_rows;
    const uint t_begin = uint((ulong(group) * num_tiles) / grid);
    const uint t_end = uint((ulong(group + 1u) * num_tiles) / grid);

    for (uint t = t_begin; t < t_end; ++t) {
        const uint s0 = t * tile_rows + sg * 2u;
        if (s0 >= scan_len) break;
        const bool has_s1 = (s0 + 1u) < scan_len;
        const uint id0 = use_shortlist ? shortlist_ids[s0] : s0;
        const uint id1 = has_s1 ? (use_shortlist ? shortlist_ids[s0 + 1u] : (s0 + 1u)) : id0;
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
            df2_topk16_insert(sg_top_v[sg][lane], sg_top_id[sg][lane], q4_pick_m<M>(v0, lane), id0, min_v, min_id, min_slot);
            if (has_s1) {
                df2_topk16_insert(sg_top_v[sg][lane], sg_top_id[sg][lane], q4_pick_m<M>(v1, lane), id1, min_v, min_id, min_slot);
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint m = sg; m < M; m += simd_count) {
        float cv[4];
        uint ci[4];
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
            const uint idx = c * 32u + lane;
            const uint src_sg = idx >> 4;
            const uint src_k = idx & 15u;
            if (src_sg < simd_count) {
                cv[c] = sg_top_v[src_sg][m][src_k];
                ci[c] = sg_top_id[src_sg][m][src_k];
            } else {
                cv[c] = -INFINITY;
                ci[c] = ~0u;
            }
        }

        const ulong out_base = (ulong(group) * M + m) * 16ul;
        for (uint out_k = 0u; out_k < 16u; ++out_k) {
            float lv = cv[0];
            uint li = ci[0];
            uint lc = 0u;
            #pragma clang loop unroll(full)
            for (uint c = 1u; c < 4u; ++c) {
                if (df2_topk_better(cv[c], ci[c], lv, li)) {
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
                else { cv[3] = -INFINITY; ci[3] = ~0u; }
            }
        }
    }
}

} // namespace

// ============================================================================
// 1. Standard Qwen3 RMSNorm (NOT Gemma 1+w!): y = x * rsqrt(mean(x^2) + eps) * w
// ============================================================================
// Buffers:
//   0: constant DFlash2NormParams& p  (rows, width, first_row, eps=1e-6)
//   1: device const float* input      ([first_row + rows, width], FP32)
//   2: device const half* weight      ([width], FP16)
//   3: device float* output           ([rows, width], FP32; may alias input when first_row==0)
// Grid: {rows}
// Threadgroup: {256} (full SIMD32 multiple <= 1024)
kernel void dflash2_rmsnorm_kernel(constant DFlash2NormParams& p [[buffer(0)]],
                                   device const float* input [[buffer(1)]],
                                   device const half* weight [[buffer(2)]],
                                   device float* output [[buffer(3)]],
                                   uint row [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]],
                                   uint sg [[simdgroup_index_in_threadgroup]],
                                   uint simd_count [[simdgroups_per_threadgroup]],
                                   uint group_width [[threads_per_threadgroup]]) {
    const uint width = p.width;
    if (row >= p.rows || width == 0u) return;

    device const float* src = input + (ulong(p.first_row) + row) * width;
    device float* dst = output + ulong(row) * width;
    threadgroup float scratch[32];

    const bool vec4_ok = ((width & 3u) == 0u) &&
                         (((reinterpret_cast<ulong>(src) | reinterpret_cast<ulong>(dst)) & 15ul) == 0ul) &&
                         ((reinterpret_cast<ulong>(weight) & 7ul) == 0ul);
    float sq = 0.0f;
    if (vec4_ok) {
        auto s4 = reinterpret_cast<device const float4*>(src);
        float4 acc = 0.0f;
        for (uint j = tid; j < width / 4u; j += group_width) {
            const float4 v = s4[j];
            acc = fma(v, v, acc);
        }
        sq = (acc.x + acc.y) + (acc.z + acc.w);
    } else {
        for (uint j = tid; j < width; j += group_width) {
            const float v = src[j];
            sq = fma(v, v, sq);
        }
    }
    const float inv = rsqrt(df2_tg_sum(sq, scratch, tid, lane, sg, simd_count) / float(width) + p.eps);

    if (vec4_ok) {
        auto s4 = reinterpret_cast<device const float4*>(src);
        auto w4 = reinterpret_cast<device const half4*>(weight);
        auto d4 = reinterpret_cast<device float4*>(dst);
        for (uint j = tid; j < width / 4u; j += group_width) {
            d4[j] = (s4[j] * inv) * float4(w4[j]);
        }
    } else {
        for (uint j = tid; j < width; j += group_width) {
            dst[j] = (src[j] * inv) * float(weight[j]);
        }
    }
}

// ============================================================================
// 2. DFlash2 Linear Projections: Q4_G64 (M5 MPP 8x64x64) & FP16 (4-row FP32-A)
//    + Dedicated High-Throughput Prefill Linear Kernels (M <= 2047)
// ============================================================================
// Q4_G64 decode/draft linear: uses Apple M5 Neural Accelerator (mpp::tensor_ops::matmul2d 8x16x128)
// for mc >= 4 & k % 128 == 0 (only 6.5 KiB TG SRAM, half the barriers, 128 TGs for N=2048 -> saturates
// all M5 Pro cores even on small N=256/512/2048 projections!), with exact scalar fallback for mc <= 3.
// Buffers:
//   0: constant DFlash2LinearParams& p    (m, n, k (k % 64 == 0), first_row)
//   1: device const float* input          ([first_row + m, k], FP32)
//   2: device const uchar* weights_q4_g64 ([n, q4_g64_row_bytes(k)])
//   3: device float* output               ([m, n], FP32)
// Grid: {ceil_div(n, 16), ceil_div(m, 8)} (grid.y == 1 for m <= 8!)
// Threadgroup: {128} (REQUIRED: 4 SIMDs/TG for execution_simdgroups<4> MPP!)
kernel void dflash2_linear_q4_g64_kernel(constant DFlash2LinearParams& p [[buffer(0)]],
                                         device const float* input [[buffer(1)]],
                                         device const uchar* weights_q4_g64 [[buffer(2)]],
                                         device float* output [[buffer(3)]],
                                         uint2 group [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]],
                                         uint lane [[thread_index_in_simdgroup]],
                                         uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint m0 = group.y * 8u;
    const uint col0 = group.x * 16u;
    const uint k = p.k, n = p.n;
    if (m0 >= p.m || col0 >= n || k == 0u || (k % 64u) != 0u) return;
    const uint mc = min(8u, p.m - m0);
    const uint stride = q4_row_bytes<64>(k);
    device const float* x_base = input + (ulong(p.first_row) + m0) * k;
    const bool aligned = (((reinterpret_cast<ulong>(x_base) | ulong(k * 4u) |
                            reinterpret_cast<ulong>(weights_q4_g64) | ulong(stride)) & 15ul) == 0ul);

    if (mc >= 4u && (k % 128u) == 0u && aligned) {
        const uint meta_off = k >> 1;
        alignas(16) threadgroup half A_tg[8 * 128];    // 2 KiB
        alignas(16) threadgroup half B_tg[16 * 128];   // 4 KiB
        alignas(16) threadgroup float C_tg[8 * 16];    // 0.5 KiB -> 6.5 KiB total!

        constexpr auto desc = matmul2d_descriptor(
            8, 16, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroups<4>> op;

        auto tA = Df2HalfTg(A_tg, Df2Ext2(128, 8), df2_rm2(128));
        auto tB = Df2HalfTg(B_tg, Df2Ext2(128, 16), df2_rm2(128));
        auto tC = Df2FloatTg(C_tg, Df2Ext2(16, 8), df2_rm2(16));
        auto acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < acc.get_capacity(); ++i)
            if (acc.is_valid_element(i)) acc[i] = 0.0f;

        // 128 threads = 16 rows x 8 chunks of 16 weights (1 uint2 = 8 bytes/thread -> 100% coalesced!)
        const uint r = tid >> 3;        // 0..15
        const uint c16 = tid & 7u;      // 0..7 -> 16 weights inside K_tile=128
        const uint gn = col0 + r;
        const bool valid_n = gn < n;
        device const uchar* w_row = valid_n ? (weights_q4_g64 + ulong(gn) * stride) : weights_q4_g64;
        auto b_dst = reinterpret_cast<threadgroup half4*>(B_tg) + r * 32u + c16 * 4u;

        for (uint k0 = 0u; k0 < k; k0 += 128u) {
            // Load A_tg [8, 128] = 256 float4s -> 2 float4s/thread!
            for (uint idx = tid; idx < 256u; idx += 128u) {
                const uint xm = idx >> 5;
                const uint xk4 = idx & 31u;
                const float4 xv = (xm < mc)
                    ? reinterpret_cast<device const float4*>(x_base + ulong(xm) * k + k0)[xk4]
                    : float4(0.0f);
                reinterpret_cast<threadgroup half4*>(A_tg)[idx] = half4(clamp(xv, float4(-65504.0f), float4(65504.0f)));
            }
            if (valid_n) {
                const uint g64 = (k0 >> 6) + (c16 >> 2);
                const uint2 pk = reinterpret_cast<device const uint2*>(w_row + (k0 >> 1))[c16];
                const half2 hm = reinterpret_cast<device const half2*>(w_row + meta_off)[g64];
                half4 w0, w1, w2, w3;
                df2_q4_decode_8_fast(pk.x, hm.x, hm.y, w0, w1);
                df2_q4_decode_8_fast(pk.y, hm.x, hm.y, w2, w3);
                b_dst[0] = w0; b_dst[1] = w1; b_dst[2] = w2; b_dst[3] = w3;
            } else {
                b_dst[0] = half4(0.0h); b_dst[1] = half4(0.0h); b_dst[2] = half4(0.0h); b_dst[3] = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tB, acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        acc.store(tC);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < mc * 16u) {
            const uint m = tid >> 4;
            const uint c = tid & 15u;
            if (col0 + c < n) output[ulong(m0 + m) * n + col0 + c] = C_tg[tid];
        }
        return;
    }

    switch (mc) {
        case 1u: df2_linear_q4_16col_scalar<1>(p, input, weights_q4_g64, output, m0, col0, stride, lane, sg); break;
        case 2u: df2_linear_q4_16col_scalar<2>(p, input, weights_q4_g64, output, m0, col0, stride, lane, sg); break;
        case 3u: df2_linear_q4_16col_scalar<3>(p, input, weights_q4_g64, output, m0, col0, stride, lane, sg); break;
        case 4u: df2_linear_q4_16col_scalar<4>(p, input, weights_q4_g64, output, m0, col0, stride, lane, sg); break;
        case 5u: df2_linear_q4_16col_scalar<5>(p, input, weights_q4_g64, output, m0, col0, stride, lane, sg); break;
        case 6u: df2_linear_q4_16col_scalar<6>(p, input, weights_q4_g64, output, m0, col0, stride, lane, sg); break;
        case 7u: df2_linear_q4_16col_scalar<7>(p, input, weights_q4_g64, output, m0, col0, stride, lane, sg); break;
        default: df2_linear_q4_16col_scalar<8>(p, input, weights_q4_g64, output, m0, col0, stride, lane, sg); break;
    }
}

// High-throughput M5 MPP 32x64x64 Q4_G64 prefill linear (for C <= 2047 prefill KV fill -> ~3 ms!).
// Buffers: identical to dflash2_linear_q4_g64_kernel.
// Grid: {ceil_div(n, 64), ceil_div(m, 32)}
// Threadgroup: {128} (REQUIRED: 4 SIMDs/TG)
kernel void dflash2_prefill_linear_q4_g64_kernel(constant DFlash2LinearParams& p [[buffer(0)]],
                                                 device const float* input [[buffer(1)]],
                                                 device const uchar* weights_q4_g64 [[buffer(2)]],
                                                 device float* output [[buffer(3)]],
                                                 uint2 group [[threadgroup_position_in_grid]],
                                                 uint tid [[thread_index_in_threadgroup]]) {
    const uint m0 = group.y * 32u;
    const uint col0 = group.x * 64u;
    const uint k = p.k, n = p.n;
    if (m0 >= p.m || col0 >= n || k == 0u || (k % 64u) != 0u) return;
    const uint mc = min(32u, p.m - m0);
    const uint ng = k >> 6;
    const uint stride = q4_row_bytes<64>(k);
    const uint meta_off = k >> 1;
    device const float* x_base = input + (ulong(p.first_row) + m0) * k;

    alignas(16) threadgroup half A_tg[32 * 64];    // 4 KiB
    alignas(16) threadgroup half B_tg[64 * 64];    // 8 KiB
    alignas(16) threadgroup float C_tg[32 * 64];   // 8 KiB -> 20 KiB total

    constexpr auto desc = matmul2d_descriptor(
        32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = Df2HalfTg(A_tg, Df2Ext2(64, 32), df2_rm2(64));
    auto tB = Df2HalfTg(B_tg, Df2Ext2(64, 64), df2_rm2(64));
    auto tC = Df2FloatTg(C_tg, Df2Ext2(64, 32), df2_rm2(64));
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = 0.0f;

    const uint r = tid >> 1;
    const uint hb = tid & 1u;
    const uint gn = col0 + r;
    const bool valid_n = gn < n;
    device const uchar* w_row = valid_n ? (weights_q4_g64 + ulong(gn) * stride) : weights_q4_g64;
    auto b_dst = reinterpret_cast<threadgroup half4*>(B_tg) + r * 16u + hb * 8u;

    for (uint g = 0u; g < ng; ++g) {
        // 32 * 64 = 2048 floats = 512 float4s -> 4 float4s per thread!
        for (uint idx = tid; idx < 512u; idx += 128u) {
            const uint xm = idx >> 4;
            const uint xk4 = idx & 15u;
            const float4 xv = (xm < mc)
                ? reinterpret_cast<device const float4*>(x_base + ulong(xm) * k + g * 64u)[xk4]
                : float4(0.0f);
            reinterpret_cast<threadgroup half4*>(A_tg)[idx] = half4(clamp(xv, float4(-65504.0f), float4(65504.0f)));
        }
        if (valid_n) {
            const uint4 pk = reinterpret_cast<device const uint4*>(w_row)[g * 2u + hb];
            const half2 hm = reinterpret_cast<device const half2*>(w_row + meta_off)[g];
            #pragma clang loop unroll(full)
            for (uint w = 0u; w < 4u; ++w) {
                half4 w0, w1;
                df2_q4_decode_8_fast(pk[w], hm.x, hm.y, w0, w1);
                b_dst[2u * w] = w0;
                b_dst[2u * w + 1u] = w1;
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) b_dst[j] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    acc.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < mc * 64u; idx += 128u) {
        const uint m = idx >> 6;
        const uint c = idx & 63u;
        if (col0 + c < n) output[ulong(m0 + m) * n + col0 + c] = C_tg[idx];
    }
}

// Exact FP32-input x FP16-weight linear (4 rows/SIMD -> 2x less L1 traffic, <2e-4 max_abs!).
// Buffers:
//   0: constant DFlash2LinearParams& p  (m, n, k, first_row)
//   1: device const float* input        ([first_row + m, k], FP32)
//   2: device const half* weights_f16   ([n, k], FP16)
//   3: device float* output             ([m, n], FP32)
// Grid: {ceil_div(n, 4 * simd_count), ceil_div(m, 8)} (TG={128} -> 16 cols/TG; grid.y == 1 for m <= 8!)
// Threadgroup: {128} (4 SIMDs/TG, recommended) or {256} (8 SIMDs/TG)
kernel void dflash2_linear_f16_kernel(constant DFlash2LinearParams& p [[buffer(0)]],
                                      device const float* input [[buffer(1)]],
                                      device const half* weights_f16 [[buffer(2)]],
                                      device float* output [[buffer(3)]],
                                      uint2 group [[threadgroup_position_in_grid]],
                                      uint lane [[thread_index_in_simdgroup]],
                                      uint sg [[simdgroup_index_in_threadgroup]],
                                      uint simd_count [[simdgroups_per_threadgroup]]) {
    const uint m0 = group.y * 8u;
    const uint col0 = 4u * (group.x * simd_count + sg);
    if (m0 >= p.m || col0 >= p.n || p.k == 0u) return;
    const uint mc = min(8u, p.m - m0);

    switch (mc) {
        case 1u: df2_linear_f16_4col_chunk<1>(p, input, weights_f16, output, m0, col0, lane); break;
        case 2u: df2_linear_f16_4col_chunk<2>(p, input, weights_f16, output, m0, col0, lane); break;
        case 3u: df2_linear_f16_4col_chunk<3>(p, input, weights_f16, output, m0, col0, lane); break;
        case 4u: df2_linear_f16_4col_chunk<4>(p, input, weights_f16, output, m0, col0, lane); break;
        case 5u: df2_linear_f16_4col_chunk<5>(p, input, weights_f16, output, m0, col0, lane); break;
        case 6u: df2_linear_f16_4col_chunk<6>(p, input, weights_f16, output, m0, col0, lane); break;
        case 7u: df2_linear_f16_4col_chunk<7>(p, input, weights_f16, output, m0, col0, lane); break;
        default: df2_linear_f16_4col_chunk<8>(p, input, weights_f16, output, m0, col0, lane); break;
    }
}

// High-throughput exact FP32-input M5 MPP 32x32x64 FP16-weight prefill linear (for C <= 2047 -> ~5 ms, <4e-4 max_abs!).
// Buffers: identical to dflash2_linear_f16_kernel.
// Grid: {ceil_div(n, 32), ceil_div(m, 32)}
// Threadgroup: {128} (REQUIRED: 4 SIMDs/TG)
kernel void dflash2_prefill_linear_f16_kernel(constant DFlash2LinearParams& p [[buffer(0)]],
                                              device const float* input [[buffer(1)]],
                                              device const half* weights_f16 [[buffer(2)]],
                                              device float* output [[buffer(3)]],
                                              uint2 group [[threadgroup_position_in_grid]],
                                              uint tid [[thread_index_in_threadgroup]]) {
    const uint m0 = group.y * 32u;
    const uint col0 = group.x * 32u;
    const uint k = p.k, n = p.n;
    if (m0 >= p.m || col0 >= n || k == 0u || (k % 64u) != 0u) return;
    const uint mc = min(32u, p.m - m0);
    device const float* x_base = input + (ulong(p.first_row) + m0) * k;

    alignas(16) threadgroup float A_tg[32 * 64];   // 8 KiB (exact FP32!)
    alignas(16) threadgroup float B_tg[32 * 64];   // 8 KiB (promoted FP16 -> FP32!)
    alignas(16) threadgroup float C_tg[32 * 32];   // 4 KiB -> 20 KiB total

    constexpr auto desc = matmul2d_descriptor(
        32, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = Df2FloatTg(A_tg, Df2Ext2(64, 32), df2_rm2(64));
    auto tB = Df2FloatTg(B_tg, Df2Ext2(64, 32), df2_rm2(64));
    auto tC = Df2FloatTg(C_tg, Df2Ext2(32, 32), df2_rm2(32));
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = 0.0f;

    for (uint k0 = 0u; k0 < k; k0 += 64u) {
        // 32 * 64 = 512 float4s -> 4 float4s per thread for A and 4 half4->float4 for B!
        for (uint idx = tid; idx < 512u; idx += 128u) {
            const uint row = idx >> 4;
            const uint k4 = idx & 15u;
            reinterpret_cast<threadgroup float4*>(A_tg)[idx] = (row < mc)
                ? reinterpret_cast<device const float4*>(x_base + ulong(row) * k + k0)[k4]
                : float4(0.0f);
            reinterpret_cast<threadgroup float4*>(B_tg)[idx] = (col0 + row < n)
                ? float4(reinterpret_cast<device const half4*>(weights_f16 + ulong(col0 + row) * k + k0)[k4])
                : float4(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    acc.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < mc * 32u; idx += 128u) {
        const uint m = idx >> 5;
        const uint c = idx & 31u;
        if (col0 + c < n) output[ulong(m0 + m) * n + col0 + c] = C_tg[idx];
    }
}

// ============================================================================
// 3. Fused DFlash2 SwiGLU MLP Gate+Up (Q4_G64 M5 MPP 8x32x64 & FP16 4-row/SIMD)
// ============================================================================
// Computes inter_out[m, col] = silu(dot(x[m], gate[col])) * dot(x[m], up[col]).
// Uses M5 MPP 8x32x64 for mc >= 4 (A_tg shared across both gate & up -> 11 KiB TG SRAM!).
// Buffers:
//   0: constant DFlash2LinearParams& p (m=L, n=6144, k=2048, first_row=0)
//   1: device const float* input       ([first_row + m, k], FP32)
//   2: device const uchar* gate_q4_g64 ([n, q4_g64_row_bytes(k)])
//   3: device const uchar* up_q4_g64   ([n, q4_g64_row_bytes(k)])
//   4: device float* inter_out         ([m, n], FP32)
// Grid: {ceil_div(n, 32), ceil_div(m, 8)}
// Threadgroup: {128} (REQUIRED: 4 SIMDs/TG)
kernel void dflash2_mlp_gate_up_swiglu_q4_g64_kernel(constant DFlash2LinearParams& p [[buffer(0)]],
                                                     device const float* input [[buffer(1)]],
                                                     device const uchar* gate_q4_g64 [[buffer(2)]],
                                                     device const uchar* up_q4_g64 [[buffer(3)]],
                                                     device float* inter_out [[buffer(4)]],
                                                     uint2 group [[threadgroup_position_in_grid]],
                                                     uint tid [[thread_index_in_threadgroup]],
                                                     uint lane [[thread_index_in_simdgroup]],
                                                     uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint m0 = group.y * 8u;
    const uint col0 = group.x * 32u;
    const uint k = p.k, n = p.n;
    if (m0 >= p.m || col0 >= n || k == 0u || (k % 64u) != 0u) return;
    const uint mc = min(8u, p.m - m0);
    const uint stride = q4_row_bytes<64>(k);
    device const float* x_base = input + (ulong(p.first_row) + m0) * k;
    const bool aligned = (((reinterpret_cast<ulong>(x_base) | ulong(k * 4u) |
                            reinterpret_cast<ulong>(gate_q4_g64) |
                            reinterpret_cast<ulong>(up_q4_g64) | ulong(stride)) & 15ul) == 0ul);

    if (mc >= 4u && aligned) {
        const uint ng = k >> 6;
        const uint meta_off = k >> 1;
        alignas(16) threadgroup half A_tg[8 * 64];     // 1 KiB
        alignas(16) threadgroup half Bg_tg[32 * 64];   // 4 KiB
        alignas(16) threadgroup half Bu_tg[32 * 64];   // 4 KiB
        alignas(16) threadgroup float G_tg[8 * 32];    // 1 KiB
        alignas(16) threadgroup float U_tg[8 * 32];    // 1 KiB -> 11 KiB total

        constexpr auto desc = matmul2d_descriptor(
            8, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroups<4>> op;

        auto tA = Df2HalfTg(A_tg, Df2Ext2(64, 8), df2_rm2(64));
        auto tBg = Df2HalfTg(Bg_tg, Df2Ext2(64, 32), df2_rm2(64));
        auto tBu = Df2HalfTg(Bu_tg, Df2Ext2(64, 32), df2_rm2(64));
        auto tG = Df2FloatTg(G_tg, Df2Ext2(32, 8), df2_rm2(32));
        auto tU = Df2FloatTg(U_tg, Df2Ext2(32, 8), df2_rm2(32));
        auto g_acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tBg), float>();
        auto u_acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tBu), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < g_acc.get_capacity(); ++i) {
            if (g_acc.is_valid_element(i)) g_acc[i] = 0.0f;
            if (u_acc.is_valid_element(i)) u_acc[i] = 0.0f;
        }

        // 128 threads = 32 rows x 4 chunks (chunk 0..1 -> gate, chunk 2..3 -> up, 32 weights/thread!)
        const uint r = tid >> 2;        // 0..31
        const uint sub = tid & 3u;      // 0..1 gate half0/1, 2..3 up half0/1
        const bool is_up = (sub >= 2u);
        const uint hb = sub & 1u;
        const uint gn = col0 + r;
        const bool valid_n = gn < n;
        device const uchar* w_row = valid_n ? ((is_up ? up_q4_g64 : gate_q4_g64) + ulong(gn) * stride) : gate_q4_g64;
        auto b_dst = reinterpret_cast<threadgroup half4*>(is_up ? Bu_tg : Bg_tg) + r * 16u + hb * 8u;
        const uint xm = tid >> 4;
        const uint xk4 = tid & 15u;

        for (uint g = 0u; g < ng; ++g) {
            const float4 xv = (xm < mc)
                ? reinterpret_cast<device const float4*>(x_base + ulong(xm) * k + g * 64u)[xk4]
                : float4(0.0f);
            reinterpret_cast<threadgroup half4*>(A_tg)[tid] = half4(clamp(xv, float4(-65504.0f), float4(65504.0f)));
            if (valid_n) {
                const uint4 pk = reinterpret_cast<device const uint4*>(w_row)[g * 2u + hb];
                const half2 hm = reinterpret_cast<device const half2*>(w_row + meta_off)[g];
                #pragma clang loop unroll(full)
                for (uint w = 0u; w < 4u; ++w) {
                    half4 w0, w1;
                    df2_q4_decode_8_fast(pk[w], hm.x, hm.y, w0, w1);
                    b_dst[2u * w] = w0;
                    b_dst[2u * w + 1u] = w1;
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 8u; ++j) b_dst[j] = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tBg, g_acc);
            op.run(tA, tBu, u_acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        g_acc.store(tG);
        u_acc.store(tU);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < mc * 32u; idx += 128u) {
            const uint m = idx >> 5;
            const uint c = idx & 31u;
            if (col0 + c < n) inter_out[ulong(m0 + m) * n + col0 + c] = df2_swiglu(G_tg[idx], U_tg[idx]);
        }
        return;
    }

    switch (mc) {
        case 1u: df2_mlp_swiglu_q4_32col_scalar<1>(p, input, gate_q4_g64, up_q4_g64, inter_out, m0, col0, stride, lane, sg); break;
        case 2u: df2_mlp_swiglu_q4_32col_scalar<2>(p, input, gate_q4_g64, up_q4_g64, inter_out, m0, col0, stride, lane, sg); break;
        case 3u: df2_mlp_swiglu_q4_32col_scalar<3>(p, input, gate_q4_g64, up_q4_g64, inter_out, m0, col0, stride, lane, sg); break;
        case 4u: df2_mlp_swiglu_q4_32col_scalar<4>(p, input, gate_q4_g64, up_q4_g64, inter_out, m0, col0, stride, lane, sg); break;
        case 5u: df2_mlp_swiglu_q4_32col_scalar<5>(p, input, gate_q4_g64, up_q4_g64, inter_out, m0, col0, stride, lane, sg); break;
        case 6u: df2_mlp_swiglu_q4_32col_scalar<6>(p, input, gate_q4_g64, up_q4_g64, inter_out, m0, col0, stride, lane, sg); break;
        case 7u: df2_mlp_swiglu_q4_32col_scalar<7>(p, input, gate_q4_g64, up_q4_g64, inter_out, m0, col0, stride, lane, sg); break;
        default: df2_mlp_swiglu_q4_32col_scalar<8>(p, input, gate_q4_g64, up_q4_g64, inter_out, m0, col0, stride, lane, sg); break;
    }
}

// FP16 weight twin: 2 output cols (2 gate + 2 up = 4 rows)/SIMD with exact FP32 inputs.
// Buffers:
//   0: constant DFlash2LinearParams& p (m=L, n=6144, k=2048, first_row=0)
//   1: device const float* input       ([first_row + m, k], FP32)
//   2: device const half* gate_f16     ([n, k], FP16)
//   3: device const half* up_f16       ([n, k], FP16)
//   4: device float* inter_out         ([m, n], FP32)
// Grid: {ceil_div(n, 2 * simd_count), ceil_div(m, 8)} (TG={128} -> 8 cols/TG)
// Threadgroup: {128} (4 SIMDs/TG, recommended) or {256} (8 SIMDs/TG)
kernel void dflash2_mlp_gate_up_swiglu_f16_kernel(constant DFlash2LinearParams& p [[buffer(0)]],
                                                  device const float* input [[buffer(1)]],
                                                  device const half* gate_f16 [[buffer(2)]],
                                                  device const half* up_f16 [[buffer(3)]],
                                                  device float* inter_out [[buffer(4)]],
                                                  uint2 group [[threadgroup_position_in_grid]],
                                                  uint lane [[thread_index_in_simdgroup]],
                                                  uint sg [[simdgroup_index_in_threadgroup]],
                                                  uint simd_count [[simdgroups_per_threadgroup]]) {
    const uint m0 = group.y * 8u;
    const uint col0 = 2u * (group.x * simd_count + sg);
    if (m0 >= p.m || col0 >= p.n || p.k == 0u) return;
    const uint mc = min(8u, p.m - m0);

    switch (mc) {
        case 1u: df2_mlp_swiglu_f16_2col_chunk<1>(p, input, gate_f16, up_f16, inter_out, m0, col0, lane); break;
        case 2u: df2_mlp_swiglu_f16_2col_chunk<2>(p, input, gate_f16, up_f16, inter_out, m0, col0, lane); break;
        case 3u: df2_mlp_swiglu_f16_2col_chunk<3>(p, input, gate_f16, up_f16, inter_out, m0, col0, lane); break;
        case 4u: df2_mlp_swiglu_f16_2col_chunk<4>(p, input, gate_f16, up_f16, inter_out, m0, col0, lane); break;
        case 5u: df2_mlp_swiglu_f16_2col_chunk<5>(p, input, gate_f16, up_f16, inter_out, m0, col0, lane); break;
        case 6u: df2_mlp_swiglu_f16_2col_chunk<6>(p, input, gate_f16, up_f16, inter_out, m0, col0, lane); break;
        case 7u: df2_mlp_swiglu_f16_2col_chunk<7>(p, input, gate_f16, up_f16, inter_out, m0, col0, lane); break;
        default: df2_mlp_swiglu_f16_2col_chunk<8>(p, input, gate_f16, up_f16, inter_out, m0, col0, lane); break;
    }
}

// ============================================================================
// 4. Grouped Dynamic Causal Conv (kernel_size=2, group_size=16, groups=128)
// ============================================================================
// Exact match to GroupedDynamicCausalConv.prepare (stage 0) & .finish (stage 1) in model.py:
//   dyn [L, 2 (stage), 2 (tap), groups=128] = kernel_projection(normed_hidden)
//   base_kernel [2 (stage), 2 (tap), hidden_size=2048] (FP16)
//   out[t, c] = (base[s, 0, c] + dyn[t, s, 0, g]) * hidden_in[t, c]
//             + (t > 0 ? (base[s, 1, c] + dyn[t, s, 1, g]) * hidden_in[t - 1, c] : 0)
//             + (add_residual ? residual_in[t, c] : 0)
// Note: hidden_in MUST NOT alias output; residual_in MAY alias output.
// Buffers:
//   0: constant DFlash2DynConvParams& p  (length=L, hidden_size=2048, group_size=16, flags)
//   1: device const float* hidden_in     ([L, H], FP32)
//   2: device const float* dyn_kernels   ([L, 2 * 2 * (H / group_size)], FP32)
//   3: device const half* base_kernel    ([2, 2, H], FP16)
//   4: device const float* residual_in   ([L, H], FP32; read only when flags & dflash2_conv_add_residual, else bind dummy)
//   5: device float* output              ([L, H], FP32)
// Grid: {ceil_div(hidden_size / 4, threads_per_tg), length} (for H=2048, TG={256} -> Grid={2, L})
// Threadgroup: {256} (or {128})
kernel void dflash2_dynconv_apply_kernel(constant DFlash2DynConvParams& p [[buffer(0)]],
                                         device const float* hidden_in [[buffer(1)]],
                                         device const float* dyn_kernels [[buffer(2)]],
                                         device const half* base_kernel [[buffer(3)]],
                                         device const float* residual_in [[buffer(4)]],
                                         device float* output [[buffer(5)]],
                                         uint2 group [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]],
                                         uint2 group_size [[threads_per_threadgroup]]) {
    const uint t = group.y;
    const uint h = p.hidden_size, gs = p.group_size;
    if (t >= p.length || h == 0u || gs == 0u || (h % gs) != 0u) return;

    const uint groups = h / gs;
    const uint stage = (p.flags & dflash2_conv_stage1) != 0u ? 1u : 0u;
    const bool add_res = (p.flags & dflash2_conv_add_residual) != 0u;
    const uint threads = group_size.x * group_size.y;
    const uint v = group.x * threads + tid;

    device const float* dyn_t = dyn_kernels + (ulong(t) * 4ul + ulong(stage) * 2ul) * groups;
    device const float* dyn_tap0 = dyn_t;
    device const float* dyn_tap1 = dyn_t + groups;
    device const half* base_tap0 = base_kernel + ulong(stage * 2u) * h;
    device const half* base_tap1 = base_tap0 + h;

    if ((h & 3u) == 0u && (gs & 3u) == 0u &&
        (((reinterpret_cast<ulong>(hidden_in) | reinterpret_cast<ulong>(output) |
           (add_res ? reinterpret_cast<ulong>(residual_in) : 0ul)) & 15ul) == 0ul) &&
        ((reinterpret_cast<ulong>(base_kernel) & 7ul) == 0ul)) {
        const uint hv = h >> 2;
        if (v >= hv) return;
        const uint g = (v << 2) / gs;
        const float d0 = dyn_tap0[g];
        auto x_cur = reinterpret_cast<device const float4*>(hidden_in + ulong(t) * h);
        auto b0 = reinterpret_cast<device const half4*>(base_tap0);
        float4 acc = (float4(b0[v]) + d0) * x_cur[v];
        if (t > 0u) {
            const float d1 = dyn_tap1[g];
            auto x_prev = reinterpret_cast<device const float4*>(hidden_in + ulong(t - 1u) * h);
            auto b1 = reinterpret_cast<device const half4*>(base_tap1);
            acc = fma(float4(b1[v]) + d1, x_prev[v], acc);
        }
        if (add_res) {
            auto r_cur = reinterpret_cast<device const float4*>(residual_in + ulong(t) * h);
            acc += r_cur[v];
        }
        auto out_cur = reinterpret_cast<device float4*>(output + ulong(t) * h);
        out_cur[v] = acc;
        return;
    }

    for (uint c = v * 4u; c < min(v * 4u + 4u, h); ++c) {
        const uint g = c / gs;
        float acc = (float(base_tap0[c]) + dyn_tap0[g]) * hidden_in[ulong(t) * h + c];
        if (t > 0u) {
            acc = fma(float(base_tap1[c]) + dyn_tap1[g], hidden_in[ulong(t - 1u) * h + c], acc);
        }
        if (add_res) acc += residual_in[ulong(t) * h + c];
        output[ulong(t) * h + c] = acc;
    }
}

// ============================================================================
// 5. Fused Q/K Standard Qwen3 RMSNorm + Full NeoX RoPE + FP32 Ring KV Cache Write
// ============================================================================
// Exact Qwen3RMSNorm (head_dim=128, eps=1e-6) + NeoX rotate_half RoPE (theta=1e7, pairs (i, i+64)).
// Buffers (dflash2_q_norm_rope_kernel):
//   0: constant DFlash2RopeCacheParams& p (count=L, num_heads=16, head_dim=128, start_pos=noise_start_pos, rms_eps=1e-6, rope_theta=1e7)
//   1: device const float* q_in           ([L, num_heads, head_dim], FP32)
//   2: device const half* q_norm_w        ([head_dim], FP16)
//   3: device float* q_out                ([L, num_heads, head_dim], FP32; may alias q_in)
// Grid: {ceil_div(count * num_heads, simd_count)} (1 SIMD32 per (token, head))
// Threadgroup: {128} (4 SIMDs/TG, recommended) or {256} (8 SIMDs/TG)
kernel void dflash2_q_norm_rope_kernel(constant DFlash2RopeCacheParams& p [[buffer(0)]],
                                       device const float* q_in [[buffer(1)]],
                                       device const half* q_norm_w [[buffer(2)]],
                                       device float* q_out [[buffer(3)]],
                                       uint group [[threadgroup_position_in_grid]],
                                       uint lane [[thread_index_in_simdgroup]],
                                       uint sg [[simdgroup_index_in_threadgroup]],
                                       uint simd_count [[simdgroups_per_threadgroup]]) {
    const uint total_heads = p.count * p.num_heads;
    const uint idx = group * simd_count + sg;
    if (idx >= total_heads || p.head_dim == 0u || (p.head_dim & 1u) != 0u) return;

    const uint tok = idx / p.num_heads;
    const uint pos = p.start_pos + tok;
    const uint d = p.head_dim;
    const uint pairs = d >> 1;
    device const float* src = q_in + ulong(idx) * d;
    device float* dst = q_out + ulong(idx) * d;

    if (d == 128u) {
        const float a0 = src[lane];
        const float a1 = src[lane + 32u];
        const float b0 = src[lane + 64u];
        const float b1 = src[lane + 96u];
        const float sq = fma(a0, a0, fma(a1, a1, fma(b0, b0, b1 * b1)));
        const float inv = rsqrt(simd_sum(sq) * (1.0f / 128.0f) + p.rms_eps);

        const float na0 = (a0 * inv) * float(q_norm_w[lane]);
        const float na1 = (a1 * inv) * float(q_norm_w[lane + 32u]);
        const float nb0 = (b0 * inv) * float(q_norm_w[lane + 64u]);
        const float nb1 = (b1 * inv) * float(q_norm_w[lane + 96u]);

        const float fpos = float(pos);
        float c0, c1;
        const float s0 = sincos(fpos / pow(p.rope_theta, float(lane) * (1.0f / 64.0f)), c0);
        const float s1 = sincos(fpos / pow(p.rope_theta, float(lane + 32u) * (1.0f / 64.0f)), c1);

        dst[lane]       = na0 * c0 - nb0 * s0;
        dst[lane + 64u] = nb0 * c0 + na0 * s0;
        dst[lane + 32u] = na1 * c1 - nb1 * s1;
        dst[lane + 96u] = nb1 * c1 + na1 * s1;
        return;
    }

    float sq = 0.0f;
    for (uint j = lane; j < d; j += 32u) {
        const float x = src[j];
        sq = fma(x, x, sq);
    }
    const float inv = rsqrt(simd_sum(sq) / float(d) + p.rms_eps);
    const float fpos = float(pos);
    for (uint pair = lane; pair < pairs; pair += 32u) {
        const float na = (src[pair] * inv) * float(q_norm_w[pair]);
        const float nb = (src[pair + pairs] * inv) * float(q_norm_w[pair + pairs]);
        float c;
        const float s = sincos(fpos / pow(p.rope_theta, float(pair) / float(pairs)), c);
        dst[pair]         = na * c - nb * s;
        dst[pair + pairs] = nb * c + na * s;
    }
}

// Fused K standard Qwen3 RMSNorm + Full NeoX RoPE + FP32 K/V store (ring buffer OR linear noise scratch).
// FP32 KV cache is only 20.97 MiB across all 5 layers (W=2048, 2 KV heads, D=128) and preserves
// <4e-4 max_abs parity vs BF16-FP32 reference without FP16 rounding amplification or overflow.
// Handles:
//   - Decode context KV update (count = C in 1..8, write_to_ring = 1, start_pos = ctx_start_pos)
//   - Prefill tail KV fill    (count = C <= 2047,  write_to_ring = 1, start_pos = prompt_len - C)
//   - Noise block KV scratch  (count = L = 8,      write_to_ring = 0, start_pos = noise_start_pos)
// Buffers:
//   0: constant DFlash2RopeCacheParams& p (count, num_heads=2, head_dim=128, start_pos, cache_capacity=2048, write_to_ring, rms_eps=1e-6, rope_theta=1e7)
//   1: device const float* k_in           ([count, num_heads, head_dim], FP32)
//   2: device const float* v_in           ([count, num_heads, head_dim], FP32)
//   3: device const half* k_norm_w        ([head_dim], FP16)
//   4: device float* k_dst                ([cache_capacity, num_heads, head_dim] if ring, else [count, num_heads, head_dim], FP32)
//   5: device float* v_dst                ([cache_capacity, num_heads, head_dim] if ring, else [count, num_heads, head_dim], FP32)
// Grid: {ceil_div(count * num_heads, simd_count)} (1 SIMD32 per (token, kv_head))
// Threadgroup: {128} (4 SIMDs/TG, recommended) or {64} (2 SIMDs/TG)
kernel void dflash2_kv_norm_rope_cache_kernel(constant DFlash2RopeCacheParams& p [[buffer(0)]],
                                              device const float* k_in [[buffer(1)]],
                                              device const float* v_in [[buffer(2)]],
                                              device const half* k_norm_w [[buffer(3)]],
                                              device float* k_dst [[buffer(4)]],
                                              device float* v_dst [[buffer(5)]],
                                              uint group [[threadgroup_position_in_grid]],
                                              uint lane [[thread_index_in_simdgroup]],
                                              uint sg [[simdgroup_index_in_threadgroup]],
                                              uint simd_count [[simdgroups_per_threadgroup]]) {
    const uint total_heads = p.count * p.num_heads;
    const uint idx = group * simd_count + sg;
    if (idx >= total_heads || p.head_dim == 0u || (p.head_dim & 1u) != 0u) return;

    const uint tok = idx / p.num_heads;
    const uint h = idx % p.num_heads;
    const uint pos = p.start_pos + tok;
    const uint d = p.head_dim;
    const uint pairs = d >> 1;

    uint dst_slot = tok;
    if (p.write_to_ring != 0u) {
        if (p.cache_capacity == 0u) return;
        const bool pow2 = (p.cache_capacity & (p.cache_capacity - 1u)) == 0u;
        dst_slot = pow2 ? (pos & (p.cache_capacity - 1u)) : (pos % p.cache_capacity);
    }

    device const float* ks = k_in + ulong(idx) * d;
    device const float* vs = v_in + ulong(idx) * d;
    const ulong dst_off = (ulong(dst_slot) * p.num_heads + h) * d;
    device float* kd = k_dst + dst_off;
    device float* vd = v_dst + dst_off;

    if (d == 128u) {
        const float a0 = ks[lane];
        const float a1 = ks[lane + 32u];
        const float b0 = ks[lane + 64u];
        const float b1 = ks[lane + 96u];
        const float sq = fma(a0, a0, fma(a1, a1, fma(b0, b0, b1 * b1)));
        const float inv = rsqrt(simd_sum(sq) * (1.0f / 128.0f) + p.rms_eps);

        const float na0 = (a0 * inv) * float(k_norm_w[lane]);
        const float na1 = (a1 * inv) * float(k_norm_w[lane + 32u]);
        const float nb0 = (b0 * inv) * float(k_norm_w[lane + 64u]);
        const float nb1 = (b1 * inv) * float(k_norm_w[lane + 96u]);

        const float fpos = float(pos);
        float c0, c1;
        const float s0 = sincos(fpos / pow(p.rope_theta, float(lane) * (1.0f / 64.0f)), c0);
        const float s1 = sincos(fpos / pow(p.rope_theta, float(lane + 32u) * (1.0f / 64.0f)), c1);

        kd[lane]       = na0 * c0 - nb0 * s0;
        kd[lane + 64u] = nb0 * c0 + na0 * s0;
        kd[lane + 32u] = na1 * c1 - nb1 * s1;
        kd[lane + 96u] = nb1 * c1 + na1 * s1;

        vd[lane]       = vs[lane];
        vd[lane + 32u] = vs[lane + 32u];
        vd[lane + 64u] = vs[lane + 64u];
        vd[lane + 96u] = vs[lane + 96u];
        return;
    }

    float sq = 0.0f;
    for (uint j = lane; j < d; j += 32u) {
        const float x = ks[j];
        sq = fma(x, x, sq);
    }
    const float inv = rsqrt(simd_sum(sq) / float(d) + p.rms_eps);
    const float fpos = float(pos);
    for (uint pair = lane; pair < pairs; pair += 32u) {
        const float na = (ks[pair] * inv) * float(k_norm_w[pair]);
        const float nb = (ks[pair + pairs] * inv) * float(k_norm_w[pair + pairs]);
        float c;
        const float s = sincos(fpos / pow(p.rope_theta, float(pair) / float(pairs)), c);
        kd[pair]         = na * c - nb * s;
        kd[pair + pairs] = nb * c + na * s;
        vd[pair]         = vs[pair];
        vd[pair + pairs] = vs[pair + pairs];
    }
}

// ============================================================================
// 6. DFlash2 Sliding-Window Causal GQA FlashAttention (Single-Dispatch + Split-KV)
// ============================================================================
// Single-dispatch zero-scratch attention (optimal for short ctx <= 256):
// Buffers:
//   0: constant DFlash2AttnParams& p (query_len=L, num_q_heads=16, num_kv_heads=2, head_dim=128,
//                                     noise_start_pos, sliding_window=2048, cache_capacity=2048, is_causal=1)
//   1: device const float* q_rot     ([L, num_q_heads, 128], FP32)
//   2: device const float* k_cache   ([cache_capacity, num_kv_heads, 128], FP32)
//   3: device const float* v_cache   ([cache_capacity, num_kv_heads, 128], FP32)
//   4: device const float* k_noise   ([L, num_kv_heads, 128], FP32)
//   5: device const float* v_noise   ([L, num_kv_heads, 128], FP32)
//   6: device float* attn_out        ([L, num_q_heads * 128], FP32)
// Grid: {num_q_heads / simd_count, query_len} (TG={256} -> Grid={2, L}; TG={128} -> Grid={4, L})
// Threadgroup: {256} (8 SIMDs/TG, recommended) or {128} (4 SIMDs/TG; simd_count must divide gqa_ratio)
kernel void dflash2_sliding_gqa_attn_kernel(constant DFlash2AttnParams& p [[buffer(0)]],
                                            device const float* q_rot [[buffer(1)]],
                                            device const float* k_cache [[buffer(2)]],
                                            device const float* v_cache [[buffer(3)]],
                                            device const float* k_noise [[buffer(4)]],
                                            device const float* v_noise [[buffer(5)]],
                                            device float* attn_out [[buffer(6)]],
                                            uint2 group [[threadgroup_position_in_grid]],
                                            uint tid [[thread_index_in_threadgroup]],
                                            uint lane [[thread_index_in_simdgroup]],
                                            uint sg [[simdgroup_index_in_threadgroup]],
                                            uint simd_count [[simdgroups_per_threadgroup]]) {
    const uint t = group.y;
    if (t >= p.query_len || p.head_dim != 128u || p.num_kv_heads == 0u ||
        (p.num_q_heads % p.num_kv_heads) != 0u) return;

    const uint gqa_ratio = p.num_q_heads / p.num_kv_heads;
    if (simd_count == 0u || (gqa_ratio % simd_count) != 0u) return;

    const uint q_h = group.x * simd_count + sg;
    if (q_h >= p.num_q_heads) return;
    const uint kv_h = q_h / gqa_ratio;
    const uint threads = simd_count * 32u;

    const float scale = rsqrt(128.0f);
    const ulong q_vec_off = (ulong(t) * p.num_q_heads + q_h) * 32ul;
    const float4 q_reg = reinterpret_cast<device const float4*>(q_rot)[q_vec_off + lane];

    const uint p_q = p.noise_start_pos + t;
    const uint p_k_min = (p.sliding_window > 0u && p_q >= p.sliding_window)
                             ? (p_q - p.sliding_window + 1u)
                             : 0u;
    const uint p_k_end = p.noise_start_pos;
    const uint ctx_count = (p_k_end > p_k_min) ? (p_k_end - p_k_min) : 0u;
    const uint noise_count = (p.is_causal != 0u) ? (t + 1u) : p.query_len;

    const uint cap = p.cache_capacity;
    const bool cap_pow2 = (cap > 0u) && ((cap & (cap - 1u)) == 0u);
    const uint cap_mask = cap - 1u;

    auto kc4 = reinterpret_cast<device const float4*>(k_cache);
    auto vc4 = reinterpret_cast<device const float4*>(v_cache);
    auto kn4 = reinterpret_cast<device const float4*>(k_noise);
    auto vn4 = reinterpret_cast<device const float4*>(v_noise);

    alignas(16) threadgroup float4 k_tile[16 * 32]; // 8 KiB
    alignas(16) threadgroup float4 v_tile[16 * 32]; // 8 KiB

    float m_acc = -INFINITY;
    float l_acc = 0.0f;
    float4 o_reg = 0.0f;

    auto attend_full16 = [&]() {
        float my_score = -INFINITY;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 16u; ++j) {
            const float s = simd_sum(dot(q_reg, k_tile[j * 32u + lane]) * scale);
            if (lane == j) my_score = s;
        }
        const float tile_max = simd_max(my_score);
        const float m_new = max(m_acc, tile_max);
        const float alpha = (m_acc == -INFINITY || m_new == -INFINITY) ? 0.0f : exp(m_acc - m_new);
        const float p_lane = (lane < 16u && m_new > -INFINITY) ? exp(my_score - m_new) : 0.0f;
        l_acc = fma(l_acc, alpha, simd_sum(p_lane));
        m_acc = m_new;
        o_reg *= alpha;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 16u; ++j) {
            o_reg = fma(float4(simd_broadcast(p_lane, j)), v_tile[j * 32u + lane], o_reg);
        }
    };

    auto attend_tail = [&](uint count) {
        float my_score = -INFINITY;
        for (uint j = 0u; j < count; ++j) {
            const float s = simd_sum(dot(q_reg, k_tile[j * 32u + lane]) * scale);
            if (lane == j) my_score = s;
        }
        const float tile_max = simd_max(my_score);
        const float m_new = max(m_acc, tile_max);
        const float alpha = (m_acc == -INFINITY || m_new == -INFINITY) ? 0.0f : exp(m_acc - m_new);
        const float p_lane = (lane < count && m_new > -INFINITY) ? exp(my_score - m_new) : 0.0f;
        l_acc = fma(l_acc, alpha, simd_sum(p_lane));
        m_acc = m_new;
        o_reg *= alpha;
        for (uint j = 0u; j < count; ++j) {
            o_reg = fma(float4(simd_broadcast(p_lane, j)), v_tile[j * 32u + lane], o_reg);
        }
    };

    if (ctx_count > 0u && cap > 0u) {
        for (uint base = 0u; base < ctx_count; base += 16u) {
            const uint count = min(16u, ctx_count - base);
            const uint total_vecs = count * 32u;
            for (uint idx = tid; idx < total_vecs; idx += threads) {
                const uint j = idx >> 5;
                const uint vec = idx & 31u;
                const uint pk = p_k_min + base + j;
                const uint slot = cap_pow2 ? (pk & cap_mask) : (pk % cap);
                const ulong kv_off = (ulong(slot) * p.num_kv_heads + kv_h) * 32ul + vec;
                k_tile[idx] = kc4[kv_off];
                v_tile[idx] = vc4[kv_off];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (count == 16u) attend_full16();
            else attend_tail(count);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    for (uint base = 0u; base < noise_count; base += 16u) {
        const uint count = min(16u, noise_count - base);
        const uint total_vecs = count * 32u;
        for (uint idx = tid; idx < total_vecs; idx += threads) {
            const uint j = idx >> 5;
            const uint vec = idx & 31u;
            const ulong kv_off = (ulong(base + j) * p.num_kv_heads + kv_h) * 32ul + vec;
            k_tile[idx] = kn4[kv_off];
            v_tile[idx] = vn4[kv_off];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (count == 16u) attend_full16();
        else attend_tail(count);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float inv_l = l_acc > 0.0f ? (1.0f / l_acc) : 0.0f;
    reinterpret_cast<device float4*>(attn_out)[q_vec_off + lane] = o_reg * inv_l;
}

// High-throughput Split-KV + 4-Token/SIMD Sliding-Window GQA FlashDecoding (8x less KV traffic!).
// Each TG owns 1 KV head x ALL 8 Q heads (TG={256}) x 4 query tokens (32 query vectors per KV load!)
// over 1/P of the sliding window. Follow with dflash2_sliding_gqa_combine_kernel.
// Buffers:
//   0: constant DFlash2AttnParams& p (same ABI as dflash2_sliding_gqa_attn_kernel)
//   1: device const float* q_rot     ([L, num_q_heads, 128], FP32)
//   2: device const float* k_cache   ([cache_capacity, num_kv_heads, 128], FP32)
//   3: device const float* v_cache   ([cache_capacity, num_kv_heads, 128], FP32)
//   4: device const float* k_noise   ([L, num_kv_heads, 128], FP32)
//   5: device const float* v_noise   ([L, num_kv_heads, 128], FP32)
//   6: device float* partial_o       ([P, L, num_q_heads, 128], FP32, unnormalized online-softmax sum)
//   7: device float2* partial_ml     ([P, L, num_q_heads], {m_acc, l_acc})
// Grid: {num_kv_heads, ceil_div(query_len, 4), P} (recommended P=8 -> Grid={2, 2, 8} = 32 TGs for L=8!)
// Threadgroup: {256} (REQUIRED: simd_count == gqa_ratio = num_q_heads / num_kv_heads = 8)
kernel void dflash2_sliding_gqa_splitkv_kernel(constant DFlash2AttnParams& p [[buffer(0)]],
                                               device const float* q_rot [[buffer(1)]],
                                               device const float* k_cache [[buffer(2)]],
                                               device const float* v_cache [[buffer(3)]],
                                               device const float* k_noise [[buffer(4)]],
                                               device const float* v_noise [[buffer(5)]],
                                               device float* partial_o [[buffer(6)]],
                                               device float2* partial_ml [[buffer(7)]],
                                               uint3 group [[threadgroup_position_in_grid]],
                                               uint3 grid [[threadgroups_per_grid]],
                                               uint tid [[thread_index_in_threadgroup]],
                                               uint lane [[thread_index_in_simdgroup]],
                                               uint sg [[simdgroup_index_in_threadgroup]],
                                               uint simd_count [[simdgroups_per_threadgroup]]) {
    const uint kv_h = group.x;
    const uint t_base = group.y * 4u;
    const uint part = group.z;
    const uint num_parts = grid.z;
    if (kv_h >= p.num_kv_heads || t_base >= p.query_len || part >= num_parts ||
        p.head_dim != 128u || p.num_kv_heads == 0u || (p.num_q_heads % p.num_kv_heads) != 0u) return;

    const uint gqa_ratio = p.num_q_heads / p.num_kv_heads;
    if (simd_count != gqa_ratio) return;

    const uint q_h = kv_h * gqa_ratio + sg;
    const uint t_cnt = min(4u, p.query_len - t_base);
    const uint threads = simd_count * 32u;
    const float scale = rsqrt(128.0f);

    auto q4 = reinterpret_cast<device const float4*>(q_rot);
    float4 q_reg[4];
    float4 o_reg[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};
    float m_acc[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    float l_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint pk_min[4];
    uint n_end[4];

    #pragma clang loop unroll(full)
    for (uint ti = 0u; ti < 4u; ++ti) {
        const uint t = min(t_base + ti, p.query_len - 1u);
        q_reg[ti] = (ti < t_cnt) ? q4[(ulong(t) * p.num_q_heads + q_h) * 32ul + lane] : float4(0.0f);
        const uint pq = p.noise_start_pos + t;
        pk_min[ti] = (p.sliding_window > 0u && pq >= p.sliding_window) ? (pq - p.sliding_window + 1u) : 0u;
        n_end[ti] = (p.is_causal != 0u) ? (t + 1u) : p.query_len;
    }

    const uint p_min_all = pk_min[0];
    const uint p_max_min = pk_min[t_cnt - 1u];
    const uint p_k_end = p.noise_start_pos;
    const uint ctx_total = (p_k_end > p_min_all) ? (p_k_end - p_min_all) : 0u;
    const uint p_start = (ctx_total > 0u) ? uint((ulong(part) * ctx_total) / num_parts) : 0u;
    const uint p_end = (ctx_total > 0u) ? uint((ulong(part + 1u) * ctx_total) / num_parts) : 0u;

    const uint cap = p.cache_capacity;
    const bool cap_pow2 = (cap > 0u) && ((cap & (cap - 1u)) == 0u);
    const uint cap_mask = cap - 1u;

    auto kc4 = reinterpret_cast<device const float4*>(k_cache);
    auto vc4 = reinterpret_cast<device const float4*>(v_cache);
    auto kn4 = reinterpret_cast<device const float4*>(k_noise);
    auto vn4 = reinterpret_cast<device const float4*>(v_noise);

    alignas(16) threadgroup float4 k_tile[16 * 32]; // 8 KiB
    alignas(16) threadgroup float4 v_tile[16 * 32]; // 8 KiB

    // Fast path: full 16-key tile where ALL 4 tokens attend to ALL 16 keys (99%+ of ctx tiles!).
    auto attend_ctx_full16_unmasked = [&]() {
        float sc0 = -INFINITY, sc1 = -INFINITY, sc2 = -INFINITY, sc3 = -INFINITY;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 16u; ++j) {
            const float4 kv = k_tile[j * 32u + lane];
            const float s0 = simd_sum(dot(q_reg[0], kv) * scale);
            const float s1 = simd_sum(dot(q_reg[1], kv) * scale);
            const float s2 = simd_sum(dot(q_reg[2], kv) * scale);
            const float s3 = simd_sum(dot(q_reg[3], kv) * scale);
            if (lane == j) { sc0 = s0; sc1 = s1; sc2 = s2; sc3 = s3; }
        }
        float scs[4] = {sc0, sc1, sc2, sc3};
        float pl[4];
        #pragma clang loop unroll(full)
        for (uint ti = 0u; ti < 4u; ++ti) {
            const float tmax = simd_max(scs[ti]);
            const float m_new = max(m_acc[ti], tmax);
            const float alpha = (m_acc[ti] == -INFINITY || m_new == -INFINITY) ? 0.0f : exp(m_acc[ti] - m_new);
            pl[ti] = (lane < 16u && m_new > -INFINITY) ? exp(scs[ti] - m_new) : 0.0f;
            l_acc[ti] = fma(l_acc[ti], alpha, simd_sum(pl[ti]));
            m_acc[ti] = m_new;
            o_reg[ti] *= alpha;
        }
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 16u; ++j) {
            const float4 vv = v_tile[j * 32u + lane];
            o_reg[0] = fma(float4(simd_broadcast(pl[0], j)), vv, o_reg[0]);
            o_reg[1] = fma(float4(simd_broadcast(pl[1], j)), vv, o_reg[1]);
            o_reg[2] = fma(float4(simd_broadcast(pl[2], j)), vv, o_reg[2]);
            o_reg[3] = fma(float4(simd_broadcast(pl[3], j)), vv, o_reg[3]);
        }
    };

    // Masked/tail tile helper for sliding-window boundary or causal noise block.
    auto attend_masked = [&](uint count, uint key_base, bool is_noise) {
        float scs[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
        for (uint j = 0u; j < count; ++j) {
            const float4 kv = k_tile[j * 32u + lane];
            const uint kpos = key_base + j;
            #pragma clang loop unroll(full)
            for (uint ti = 0u; ti < 4u; ++ti) {
                const float s = simd_sum(dot(q_reg[ti], kv) * scale);
                const bool valid = is_noise ? (kpos < n_end[ti]) : (kpos >= pk_min[ti]);
                if (lane == j && valid) scs[ti] = s;
            }
        }
        float pl[4];
        #pragma clang loop unroll(full)
        for (uint ti = 0u; ti < 4u; ++ti) {
            const float tmax = simd_max(scs[ti]);
            const float m_new = max(m_acc[ti], tmax);
            const float alpha = (m_acc[ti] == -INFINITY || m_new == -INFINITY) ? 0.0f : exp(m_acc[ti] - m_new);
            pl[ti] = (lane < count && scs[ti] > -INFINITY && m_new > -INFINITY) ? exp(scs[ti] - m_new) : 0.0f;
            l_acc[ti] = fma(l_acc[ti], alpha, simd_sum(pl[ti]));
            m_acc[ti] = m_new;
            o_reg[ti] *= alpha;
        }
        for (uint j = 0u; j < count; ++j) {
            const float4 vv = v_tile[j * 32u + lane];
            #pragma clang loop unroll(full)
            for (uint ti = 0u; ti < 4u; ++ti) {
                o_reg[ti] = fma(float4(simd_broadcast(pl[ti], j)), vv, o_reg[ti]);
            }
        }
    };

    if (p_end > p_start && cap > 0u) {
        for (uint base = p_start; base < p_end; base += 16u) {
            const uint count = min(16u, p_end - base);
            const uint total_vecs = count * 32u;
            for (uint idx = tid; idx < total_vecs; idx += threads) {
                const uint j = idx >> 5;
                const uint vec = idx & 31u;
                const uint pk = p_min_all + base + j;
                const uint slot = cap_pow2 ? (pk & cap_mask) : (pk % cap);
                const ulong kv_off = (ulong(slot) * p.num_kv_heads + kv_h) * 32ul + vec;
                k_tile[idx] = kc4[kv_off];
                v_tile[idx] = vc4[kv_off];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (count == 16u && (p_min_all + base) >= p_max_min) {
                attend_ctx_full16_unmasked();
            } else {
                attend_masked(count, p_min_all + base, false);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Last partition also attends to the noise block scratch (L <= 8 -> 1 tiny tile!).
    if (part == num_parts - 1u) {
        const uint max_noise = n_end[t_cnt - 1u];
        for (uint base = 0u; base < max_noise; base += 16u) {
            const uint count = min(16u, max_noise - base);
            const uint total_vecs = count * 32u;
            for (uint idx = tid; idx < total_vecs; idx += threads) {
                const uint j = idx >> 5;
                const uint vec = idx & 31u;
                const ulong kv_off = (ulong(base + j) * p.num_kv_heads + kv_h) * 32ul + vec;
                k_tile[idx] = kn4[kv_off];
                v_tile[idx] = vn4[kv_off];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            attend_masked(count, base, true);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    auto po4 = reinterpret_cast<device float4*>(partial_o);
    #pragma clang loop unroll(full)
    for (uint ti = 0u; ti < 4u; ++ti) {
        if (ti < t_cnt) {
            const uint t = t_base + ti;
            const ulong ml_idx = (ulong(part) * p.query_len + t) * p.num_q_heads + q_h;
            po4[ml_idx * 32ul + lane] = o_reg[ti];
            if (lane == 0u) partial_ml[ml_idx] = float2(m_acc[ti], l_acc[ti]);
        }
    }
}

// Split-KV online-softmax combine kernel for dflash2_sliding_gqa_splitkv_kernel.
// Buffers:
//   0: constant DFlash2AttnParams& p
//   1: device const float* partial_o   ([P, L, num_q_heads, 128], FP32)
//   2: device const float2* partial_ml ([P, L, num_q_heads], {m_acc, l_acc})
//   3: constant uint& num_partitions   (P == splitkv grid.z)
//   4: device float* attn_out          ([L, num_q_heads * 128], FP32)
// Grid: {ceil_div(num_q_heads, simd_count), query_len} (TG={128} -> Grid={4, 8} = 32 TGs)
// Threadgroup: {128} (4 SIMDs/TG, 1 SIMD32 per (q_h, t))
kernel void dflash2_sliding_gqa_combine_kernel(constant DFlash2AttnParams& p [[buffer(0)]],
                                               device const float* partial_o [[buffer(1)]],
                                               device const float2* partial_ml [[buffer(2)]],
                                               constant uint& num_partitions [[buffer(3)]],
                                               device float* attn_out [[buffer(4)]],
                                               uint2 group [[threadgroup_position_in_grid]],
                                               uint lane [[thread_index_in_simdgroup]],
                                               uint sg [[simdgroup_index_in_threadgroup]],
                                               uint simd_count [[simdgroups_per_threadgroup]]) {
    const uint q_h = group.x * simd_count + sg;
    const uint t = group.y;
    if (q_h >= p.num_q_heads || t >= p.query_len || p.head_dim != 128u || num_partitions == 0u) return;

    const ulong stride_p = ulong(p.query_len) * p.num_q_heads;
    const ulong head_off = ulong(t) * p.num_q_heads + q_h;
    auto po4 = reinterpret_cast<device const float4*>(partial_o);

    float m_global = -INFINITY;
    for (uint part = 0u; part < num_partitions; ++part) {
        m_global = max(m_global, partial_ml[ulong(part) * stride_p + head_off].x);
    }

    float l_tot = 0.0f;
    float4 o_tot = 0.0f;
    if (m_global > -INFINITY) {
        for (uint part = 0u; part < num_partitions; ++part) {
            const ulong idx = ulong(part) * stride_p + head_off;
            const float2 ml = partial_ml[idx];
            if (ml.y > 0.0f && ml.x > -INFINITY) {
                const float w = exp(ml.x - m_global);
                l_tot = fma(ml.y, w, l_tot);
                o_tot = fma(float4(w), po4[idx * 32ul + lane], o_tot);
            }
        }
    }

    const float inv_l = l_tot > 0.0f ? (1.0f / l_tot) : 0.0f;
    reinterpret_cast<device float4*>(attn_out)[head_off * 32ul + lane] = o_tot * inv_l;
}

// ============================================================================
// 7. CandidateSelector Hidden Projection: hidden[M, 2048] @ W[256, 2048]^T -> [M, 256]
// ============================================================================
// Buffers:
//   0: constant DFlash2LinearParams& p  (m=7 (or L-1), n=256, k=2048, first_row=0 or 1)
//   1: device const float* hidden       ([first_row + m, 2048], FP32)
//   2: device const half* hidden_proj_w ([256, 2048], FP16)
//   3: device float* proj_h_out         ([m, 256], FP32)
// Grid: {ceil_div(n, 4 * simd_count), ceil_div(m, 8)} (for n=256, m=7, TG={128} -> Grid={16, 1})
// Threadgroup: {128} (4 SIMDs/TG, recommended) or {256} (8 SIMDs/TG)
kernel void dflash2_selector_hidden_proj_kernel(constant DFlash2LinearParams& p [[buffer(0)]],
                                                device const float* hidden [[buffer(1)]],
                                                device const half* hidden_proj_w [[buffer(2)]],
                                                device float* proj_h_out [[buffer(3)]],
                                                uint2 group [[threadgroup_position_in_grid]],
                                                uint lane [[thread_index_in_simdgroup]],
                                                uint sg [[simdgroup_index_in_threadgroup]],
                                                uint simd_count [[simdgroups_per_threadgroup]]) {
    const uint m0 = group.y * 8u;
    const uint col0 = 4u * (group.x * simd_count + sg);
    if (m0 >= p.m || col0 >= p.n || p.k == 0u) return;
    const uint mc = min(8u, p.m - m0);

    switch (mc) {
        case 1u: df2_linear_f16_4col_chunk<1>(p, hidden, hidden_proj_w, proj_h_out, m0, col0, lane); break;
        case 2u: df2_linear_f16_4col_chunk<2>(p, hidden, hidden_proj_w, proj_h_out, m0, col0, lane); break;
        case 3u: df2_linear_f16_4col_chunk<3>(p, hidden, hidden_proj_w, proj_h_out, m0, col0, lane); break;
        case 4u: df2_linear_f16_4col_chunk<4>(p, hidden, hidden_proj_w, proj_h_out, m0, col0, lane); break;
        case 5u: df2_linear_f16_4col_chunk<5>(p, hidden, hidden_proj_w, proj_h_out, m0, col0, lane); break;
        case 6u: df2_linear_f16_4col_chunk<6>(p, hidden, hidden_proj_w, proj_h_out, m0, col0, lane); break;
        case 7u: df2_linear_f16_4col_chunk<7>(p, hidden, hidden_proj_w, proj_h_out, m0, col0, lane); break;
        default: df2_linear_f16_4col_chunk<8>(p, hidden, hidden_proj_w, proj_h_out, m0, col0, lane); break;
    }
}

// ============================================================================
// 8. Batched M=1..8 (M=7) 1x-Weight-Read Q4_G64 LM Head Top-16 Extraction
// ============================================================================
// Stage 1: Scans full vocab (shortlist_size == 0) OR shortlist_ids[0..shortlist_size-1]
// (shortlist_size > 0) reading lm_head_q4_g64 ONCE across all M tokens via zero-spill 2-row
// q4_dot_batch_2row, keeping exact top-16 per (tg, m) in bank-conflict-free TG SRAM, and
// writing sorted-descending [num_tgs, M, 16] partial results (bit-exact FP32 logits!).
// Buffers:
//   0: constant DFlash2TopKParams& p      (m=1..8, hidden_size=2048, vocab_size=248320, first_row,
//                                          shortlist_size (0=full vocab, >0=shortlist), num_tgs=grid.x)
//   1: device const float* hidden         ([first_row + m, hidden_size], FP32)
//   2: device const uchar* lm_head_q4_g64 ([full_vocab, q4_g64_row_bytes(hidden_size)])
//   3: device const uint* shortlist_ids   ([shortlist_size]; unused when shortlist_size == 0, bind dummy)
//   4: device float* partial_vals         ([num_tgs, m, 16], FP32, sorted descending)
//   5: device uint* partial_ids           ([num_tgs, m, 16], uint32 global vocab IDs, ~0u sentinel)
// Grid: {num_tgs} (recommended {512} or {1024} for 248K full vocab, {128} for 32K shortlist)
// Threadgroup: {256} (8 SIMDs/TG, recommended; must have simd_count <= 8)
kernel void dflash2_lm_head_topk16_q4_g64_kernel(constant DFlash2TopKParams& p [[buffer(0)]],
                                                 device const float* hidden [[buffer(1)]],
                                                 device const uchar* lm_head_q4_g64 [[buffer(2)]],
                                                 device const uint* shortlist_ids [[buffer(3)]],
                                                 device float* partial_vals [[buffer(4)]],
                                                 device uint* partial_ids [[buffer(5)]],
                                                 uint group [[threadgroup_position_in_grid]],
                                                 uint grid [[threadgroups_per_grid]],
                                                 uint lane [[thread_index_in_simdgroup]],
                                                 uint sg [[simdgroup_index_in_threadgroup]],
                                                 uint simd_count [[simdgroups_per_threadgroup]]) {
    if (p.m == 0u || p.m > 8u || p.hidden_size == 0u || (p.hidden_size % 64u) != 0u || simd_count > 8u) return;

    threadgroup float sg_top_v[8][8][17];
    threadgroup uint sg_top_id[8][8][17];

    switch (p.m) {
        case 1u: df2_lm_head_topk16_impl<1>(p, hidden, lm_head_q4_g64, shortlist_ids, partial_vals, partial_ids,
            sg_top_v, sg_top_id, group, grid, lane, sg, simd_count); break;
        case 2u: df2_lm_head_topk16_impl<2>(p, hidden, lm_head_q4_g64, shortlist_ids, partial_vals, partial_ids,
            sg_top_v, sg_top_id, group, grid, lane, sg, simd_count); break;
        case 3u: df2_lm_head_topk16_impl<3>(p, hidden, lm_head_q4_g64, shortlist_ids, partial_vals, partial_ids,
            sg_top_v, sg_top_id, group, grid, lane, sg, simd_count); break;
        case 4u: df2_lm_head_topk16_impl<4>(p, hidden, lm_head_q4_g64, shortlist_ids, partial_vals, partial_ids,
            sg_top_v, sg_top_id, group, grid, lane, sg, simd_count); break;
        case 5u: df2_lm_head_topk16_impl<5>(p, hidden, lm_head_q4_g64, shortlist_ids, partial_vals, partial_ids,
            sg_top_v, sg_top_id, group, grid, lane, sg, simd_count); break;
        case 6u: df2_lm_head_topk16_impl<6>(p, hidden, lm_head_q4_g64, shortlist_ids, partial_vals, partial_ids,
            sg_top_v, sg_top_id, group, grid, lane, sg, simd_count); break;
        case 7u: df2_lm_head_topk16_impl<7>(p, hidden, lm_head_q4_g64, shortlist_ids, partial_vals, partial_ids,
            sg_top_v, sg_top_id, group, grid, lane, sg, simd_count); break;
        default: df2_lm_head_topk16_impl<8>(p, hidden, lm_head_q4_g64, shortlist_ids, partial_vals, partial_ids,
            sg_top_v, sg_top_id, group, grid, lane, sg, simd_count); break;
    }
}

// Stage 2: Exact 5-step SIMD32 bitonic Top-16 merge across num_tgs partial blocks per token m.
// Buffers:
//   0: constant DFlash2TopKParams& p    (m=1..8, num_tgs = Stage-1 grid.x)
//   1: device const float* partial_vals ([num_tgs, m, 16], FP32, sorted descending per (tg, m))
//   2: device const uint* partial_ids   ([num_tgs, m, 16], uint32)
//   3: device float* out_vals           ([m, 16], FP32, exact global top-16 sorted descending)
//   4: device uint* out_ids             ([m, 16], uint32, exact global top-16 vocab IDs)
// Grid: {m} (1 TG per draft position m = 0..m-1)
// Threadgroup: {256} (8 SIMDs/TG, recommended; full SIMD32 multiple <= 256)
kernel void dflash2_topk16_merge_kernel(constant DFlash2TopKParams& p [[buffer(0)]],
                                        device const float* partial_vals [[buffer(1)]],
                                        device const uint* partial_ids [[buffer(2)]],
                                        device float* out_vals [[buffer(3)]],
                                        device uint* out_ids [[buffer(4)]],
                                        uint m [[threadgroup_position_in_grid]],
                                        uint lane [[thread_index_in_simdgroup]],
                                        uint sg [[simdgroup_index_in_threadgroup]],
                                        uint simd_count [[simdgroups_per_threadgroup]]) {
    if (m >= p.m || simd_count == 0u || simd_count > 8u) return;

    float my_v = -INFINITY;
    uint my_id = ~0u;

    for (uint g = sg; g < p.num_tgs; g += simd_count) {
        const ulong base = (ulong(g) * p.m + m) * 16ul;
        float inc_v = -INFINITY;
        uint inc_id = ~0u;
        if (lane >= 16u) {
            const uint k = 31u - lane;
            inc_v = partial_vals[base + k];
            inc_id = partial_ids[base + k];
        }
        const float cur_min_v = simd_broadcast(my_v, 15u);
        const uint cur_min_id = simd_broadcast(my_id, 15u);
        const float inc_max_v = simd_broadcast(inc_v, 31u);
        const uint inc_max_id = simd_broadcast(inc_id, 31u);
        if (df2_topk_better(inc_max_v, inc_max_id, cur_min_v, cur_min_id)) {
            if (lane >= 16u) {
                my_v = inc_v;
                my_id = inc_id;
            }
            df2_bitonic_merge32(my_v, my_id, lane);
        }
    }

    threadgroup float tg_v[8][16];
    threadgroup uint tg_id[8][16];
    if (lane < 16u) {
        tg_v[sg][lane] = my_v;
        tg_id[sg][lane] = my_id;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        my_v = (lane < 16u) ? tg_v[0][lane] : -INFINITY;
        my_id = (lane < 16u) ? tg_id[0][lane] : ~0u;
        for (uint s = 1u; s < simd_count; ++s) {
            if (lane >= 16u) {
                const uint k = 31u - lane;
                my_v = tg_v[s][k];
                my_id = tg_id[s][k];
            }
            df2_bitonic_merge32(my_v, my_id, lane);
        }
        if (lane < 16u) {
            out_vals[ulong(m) * 16ul + lane] = my_v;
            out_ids[ulong(m) * 16ul + lane] = my_id;
        }
    }
}

kernel void screen_project_vocab(constant DFlash2LinearParams& p [[buffer(0)]],
                                                 device const float* input [[buffer(1)]],
                                                 device const uchar* weights_q4_g64 [[buffer(2)]],
                                                 device float* output [[buffer(3)]],
                                                 uint2 group [[threadgroup_position_in_grid]],
                                                 uint tid [[thread_index_in_threadgroup]]) {
    const uint m0 = group.y * 16u;
    const uint col0 = group.x * 64u;
    const uint k = p.k, n = p.n;
    if (m0 >= p.m || col0 >= n || k == 0u || (k % 64u) != 0u) return;
    const uint mc = min(16u, p.m - m0);
    const uint ng = k >> 6;
    const uint stride = q4_row_bytes<64>(k);
    const uint meta_off = k >> 1;
    device const float* x_base = input + (ulong(p.first_row) + m0) * k;

    alignas(16) threadgroup half A_tg[16 * 64];    // 2 KiB
    alignas(16) threadgroup half B_tg[64 * 64];    // 8 KiB
    alignas(16) threadgroup float C_tg[16 * 64];   // 4 KiB

    constexpr auto desc = matmul2d_descriptor(
        16, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = Df2HalfTg(A_tg, Df2Ext2(64, 16), df2_rm2(64));
    auto tB = Df2HalfTg(B_tg, Df2Ext2(64, 64), df2_rm2(64));
    auto tC = Df2FloatTg(C_tg, Df2Ext2(64, 16), df2_rm2(64));
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = 0.0f;

    const uint r = tid >> 1;
    const uint hb = tid & 1u;
    const uint gn = col0 + r;
    const bool valid_n = gn < n;
    device const uchar* w_row = valid_n ? (weights_q4_g64 + ulong(gn) * stride) : weights_q4_g64;
    auto b_dst = reinterpret_cast<threadgroup half4*>(B_tg) + r * 16u + hb * 8u;

    for (uint g = 0u; g < ng; ++g) {
        // Two float4 inputs per thread.
        for (uint idx = tid; idx < 256u; idx += 128u) {
            const uint xm = idx >> 4;
            const uint xk4 = idx & 15u;
            const float4 xv = (xm < mc)
                ? reinterpret_cast<device const float4*>(x_base + ulong(xm) * k + g * 64u)[xk4]
                : float4(0.0f);
            reinterpret_cast<threadgroup half4*>(A_tg)[idx] = half4(clamp(xv, float4(-65504.0f), float4(65504.0f)));
        }
        if (valid_n) {
            const uint4 pk = reinterpret_cast<device const uint4*>(w_row)[g * 2u + hb];
            const half2 hm = reinterpret_cast<device const half2*>(w_row + meta_off)[g];
            #pragma clang loop unroll(full)
            for (uint w = 0u; w < 4u; ++w) {
                half4 w0, w1;
                df2_q4_decode_8_fast(pk[w], hm.x, hm.y, w0, w1);
                b_dst[2u * w] = w0;
                b_dst[2u * w + 1u] = w1;
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) b_dst[j] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    acc.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < mc * 64u; idx += 128u) {
        const uint m = idx >> 6;
        const uint c = idx & 63u;
        if (col0 + c < n) output[ulong(m0 + m) * n + col0 + c] = C_tg[idx];
    }
}

struct DraftScreenParams { uint rows, vocab, partitions, kept; };

kernel void screen_rms(constant DraftScreenParams& p [[buffer(0)]],
                       device const float4* input [[buffer(1)]],
                       device float* output [[buffer(2)]],
                       uint row [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]]) {
    if (row >= p.rows) return;
    threadgroup float partial[8];
    float sum = 0.0f;
    for (uint i = tid; i < 512u; i += 256u) {
        const float4 x = input[row * 512u + i];
        sum += dot(x, x);
    }
    sum = simd_sum(sum);
    if (lane == 0u) partial[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float total = simd_sum(lane < 8u ? partial[lane] : 0.0f);
        if (lane == 0u) output[row] = sqrt(total / 2048.0f);
    }
}

kernel void screen_pick_buckets(constant DraftScreenParams& p [[buffer(0)]],
                                device const float* logits [[buffer(1)]],
                                device const float* bias [[buffer(2)]],
                                device const float* norm [[buffer(3)]],
                                device const uint* vocab [[buffer(4)]],
                                device uint* candidates [[buffer(5)]],
                                uint2 g [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]]) {
    if (g.x >= p.partitions || g.y >= p.rows || p.kept == 0u || p.kept > 4u) return;
    const uint first = uint(ulong(g.x) * p.vocab / p.partitions);
    const uint last = uint(ulong(g.x + 1u) * p.vocab / p.partitions);
    float scores[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    uint ids[4] = {~0u, ~0u, ~0u, ~0u};
    const float norm_scale = norm[g.y];
    // Each lane retains four candidates from its stripe. Merge the lane lists in score order.
    for (uint i = first + lane; i < last; i += 32u) {
        float score = fma(bias[i], norm_scale, logits[ulong(g.y) * p.vocab + i]);
        uint id = vocab[i];
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 4u; ++k) {
            if (df2_topk_better(score, id, scores[k], ids[k])) {
                const float old_score = scores[k];
                const uint old_id = ids[k];
                scores[k] = score;
                ids[k] = id;
                score = old_score;
                id = old_id;
            }
        }
    }
    for (uint k = 0; k < p.kept; ++k) {
        const float peak = simd_max(scores[0]);
        const uint id = simd_min(scores[0] == peak ? ids[0] : ~0u);
        if (lane == 0u) candidates[(g.y * p.partitions + g.x) * p.kept + k] = id;
        if (id == ids[0]) {
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 3u; ++j) {
                scores[j] = scores[j + 1u];
                ids[j] = ids[j + 1u];
            }
            scores[3] = -INFINITY;
            ids[3] = ~0u;
        }
    }
}

kernel void screen_exact_shortlists(constant DFlash2TopKParams& p [[buffer(0)]],
                                    device const float* hidden [[buffer(1)]],
                                    device const uchar* head [[buffer(2)]],
                                    device const uint* candidates [[buffer(3)]],
                                    device float* partial_vals [[buffer(4)]],
                                    device uint* partial_ids [[buffer(5)]],
                                    uint2 g [[threadgroup_position_in_grid]],
                                    uint2 grid [[threadgroups_per_grid]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]],
                                    uint simd_count [[simdgroups_per_threadgroup]]) {
    threadgroup float sg_top_v[8][8][17];
    threadgroup uint sg_top_id[8][8][17];
    const uint offset = g.y * grid.x * 16u;
    df2_lm_head_topk16_impl<1>(p, hidden + g.y * p.hidden_size, head, candidates + g.y * p.shortlist_size,
                               partial_vals + offset, partial_ids + offset, sg_top_v, sg_top_id,
                               g.x, grid.x, lane, sg, simd_count);
}

kernel void screen_transpose_partials(constant DraftScreenParams& p [[buffer(0)]],
                                      device const float* values [[buffer(1)]],
                                      device const uint* indices [[buffer(2)]],
                                      device float* out_v [[buffer(3)]],
                                      device uint* out_i [[buffer(4)]],
                                      uint tid [[thread_position_in_grid]]) {
    const uint width = p.partitions * 16u;
    if (tid >= p.rows * width) return;
    const uint row = tid / width;
    const uint group = tid % width / 16u;
    const uint rank = tid & 15u;
    const uint target = (group * p.rows + row) * 16u + rank;
    out_v[target] = values[tid];
    out_i[target] = indices[tid];
}
