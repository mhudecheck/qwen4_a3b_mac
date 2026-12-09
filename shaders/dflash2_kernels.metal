#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "qwen4/shader_types.h"

#define QWEN4_Q4_HELPERS_ONLY
#include "common.metal"
#undef QWEN4_Q4_HELPERS_ONLY

using namespace metal;
using namespace qwen4::shader;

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

// 2-row 1x-weight-read FP16 dot across M tokens (1 <= M <= 8), 16B coalesced half4x2 loads/lane.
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
            const half4 w0a = w0_4[j];
            const half4 w0b = w0_4[j + 1u];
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

template <uint M>
inline void df2_linear_q4_chunk(constant DFlash2LinearParams& p,
                                device const float* input,
                                device const uchar* weights_q4_g64,
                                device float* output,
                                uint base_row, uint col0, uint col1, uint stride, uint lane) {
    const uint k = p.k, n = p.n;
    const bool has_col1 = col1 < n;
    device const float* x_base = input + (ulong(p.first_row) + base_row) * k;
    device const uchar* w0 = weights_q4_g64 + ulong(col0) * stride;
    device const uchar* w1 = has_col1 ? (w0 + stride) : w0;
    const bool x_aligned = ((reinterpret_cast<ulong>(x_base) | ulong(k * 4u)) & 15ul) == 0ul;
    const bool w_aligned = ((ulong(stride) | reinterpret_cast<ulong>(weights_q4_g64)) & 15ul) == 0ul;

    float y0[M], y1[M];
    if (k >= 1024u && x_aligned && w_aligned) {
        const BatchAlignedFloatIn ax{reinterpret_cast<device const float4*>(x_base), k / 4u};
        if (has_col1) {
            q4_dot_batch_2row<64, M, 1>(ax, w0, w1, k, lane, y0, y1);
        } else {
            q4_dot_batch_1row<64, M, 32, 1, true>(ax, w0, k, lane, y0);
        }
    } else {
        const BatchUnalignedFloatIn ux{x_base, k};
        q4_dot_batch_fallback<64, M>(ux, w0, k, lane, y0);
        if (has_col1) q4_dot_batch_fallback<64, M>(ux, w1, k, lane, y1);
    }
    if (lane == 0u) {
        #pragma clang loop unroll(full)
        for (uint m = 0u; m < M; ++m) {
            device float* dst = output + ulong(base_row + m) * n;
            dst[col0] = y0[m];
            if (has_col1) dst[col1] = y1[m];
        }
    }
}

template <uint M>
inline void df2_linear_f16_chunk(constant DFlash2LinearParams& p,
                                 device const float* input,
                                 device const half* weights_f16,
                                 device float* output,
                                 uint base_row, uint col0, uint col1, uint lane) {
    const uint k = p.k, n = p.n;
    const bool has_col1 = col1 < n;
    device const float* x_base = input + (ulong(p.first_row) + base_row) * k;
    device const half* w0 = weights_f16 + ulong(col0) * k;
    device const half* w1 = has_col1 ? (w0 + k) : w0;
    float y0[M], y1[M];
    df2_f16_dot_2row<M>(x_base, w0, w1, k, has_col1, lane, y0, y1);
    if (lane == 0u) {
        #pragma clang loop unroll(full)
        for (uint m = 0u; m < M; ++m) {
            device float* dst = output + ulong(base_row + m) * n;
            dst[col0] = y0[m];
            if (has_col1) dst[col1] = y1[m];
        }
    }
}

template <uint M>
inline void df2_mlp_swiglu_q4_chunk(constant DFlash2LinearParams& p,
                                    device const float* input,
                                    device const uchar* gate_q4_g64,
                                    device const uchar* up_q4_g64,
                                    device float* inter_out,
                                    uint base_row, uint col, uint stride, uint lane) {
    const uint k = p.k, n = p.n;
    device const float* x_base = input + (ulong(p.first_row) + base_row) * k;
    device const uchar* wg = gate_q4_g64 + ulong(col) * stride;
    device const uchar* wu = up_q4_g64 + ulong(col) * stride;
    const bool x_aligned = ((reinterpret_cast<ulong>(x_base) | ulong(k * 4u)) & 15ul) == 0ul;
    const bool w_aligned = ((ulong(stride) | reinterpret_cast<ulong>(wg) | reinterpret_cast<ulong>(wu)) & 15ul) == 0ul;

    float g[M], u[M];
    if (k >= 1024u && x_aligned && w_aligned) {
        const BatchAlignedFloatIn ax{reinterpret_cast<device const float4*>(x_base), k / 4u};
        q4_dot_batch_2row<64, M, 1>(ax, wg, wu, k, lane, g, u);
    } else {
        const BatchUnalignedFloatIn ux{x_base, k};
        q4_dot_batch_fallback<64, M>(ux, wg, k, lane, g);
        q4_dot_batch_fallback<64, M>(ux, wu, k, lane, u);
    }
    if (lane == 0u) {
        #pragma clang loop unroll(full)
        for (uint m = 0u; m < M; ++m) {
            inter_out[ulong(base_row + m) * n + col] = df2_swiglu(g[m], u[m]);
        }
    }
}

template <uint M>
inline void df2_mlp_swiglu_f16_chunk(constant DFlash2LinearParams& p,
                                     device const float* input,
                                     device const half* gate_f16,
                                     device const half* up_f16,
                                     device float* inter_out,
                                     uint base_row, uint col, uint lane) {
    const uint k = p.k, n = p.n;
    device const float* x_base = input + (ulong(p.first_row) + base_row) * k;
    device const half* wg = gate_f16 + ulong(col) * k;
    device const half* wu = up_f16 + ulong(col) * k;
    float g[M], u[M];
    df2_f16_dot_2row<M>(x_base, wg, wu, k, true, lane, g, u);
    if (lane == 0u) {
        #pragma clang loop unroll(full)
        for (uint m = 0u; m < M; ++m) {
            inter_out[ulong(base_row + m) * n + col] = df2_swiglu(g[m], u[m]);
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
    // Re-find the worst (16th-best) slot among the 16 entries in TG SRAM.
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

    // Initialize per-(sg, m) top-16 in TG SRAM (stride 17 avoids bank conflicts).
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
            if (has_s1) {
                q4_dot_batch_2row<64, M, 1>(ax, w0, w1, k, lane, v0, v1);
            } else {
                q4_dot_batch_1row<64, M, 32, 1, true>(ax, w0, k, lane, v0);
            }
        } else {
            q4_dot_batch_fallback<64, M>(ux, w0, k, lane, v0);
            if (has_s1) q4_dot_batch_fallback<64, M>(ux, w1, k, lane, v1);
        }

        if (lane < M) {
            const float r0 = q4_pick_m<M>(v0, lane);
            df2_topk16_insert(sg_top_v[sg][lane], sg_top_id[sg][lane], r0, id0, min_v, min_id, min_slot);
            if (has_s1) {
                const float r1 = q4_pick_m<M>(v1, lane);
                df2_topk16_insert(sg_top_v[sg][lane], sg_top_id[sg][lane], r1, id1, min_v, min_id, min_slot);
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel TG reduction: SIMD sg owns token m = sg (loop handles simd_count < M).
    // Merges simd_count * 16 <= 128 candidates into exact sorted-descending top-16.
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
// 2. DFlash2 Linear Projections: Q4_G64 and FP16 (1x weight read for M=1..8, chunked for M>8)
// ============================================================================
// Buffers (dflash2_linear_q4_g64_kernel):
//   0: constant DFlash2LinearParams& p    (m, n, k (k % 64 == 0), first_row)
//   1: device const float* input          ([first_row + m, k], FP32)
//   2: device const uchar* weights_q4_g64 ([n, q4_g64_row_bytes(k)])
//   3: device float* output               ([m, n], FP32)
// Grid: {ceil_div(n, 2 * simd_count), ceil_div(m, 8)} (grid.y == 1 for m <= 8!)
// Threadgroup: {128} (4 SIMDs/TG, recommended) or {256} (8 SIMDs/TG)
kernel void dflash2_linear_q4_g64_kernel(constant DFlash2LinearParams& p [[buffer(0)]],
                                         device const float* input [[buffer(1)]],
                                         device const uchar* weights_q4_g64 [[buffer(2)]],
                                         device float* output [[buffer(3)]],
                                         uint2 group [[threadgroup_position_in_grid]],
                                         uint lane [[thread_index_in_simdgroup]],
                                         uint sg [[simdgroup_index_in_threadgroup]],
                                         uint simd_count [[simdgroups_per_threadgroup]]) {
    const uint m0 = group.y * 8u;
    const uint col0 = 2u * (group.x * simd_count + sg);
    if (m0 >= p.m || col0 >= p.n || p.k == 0u || (p.k % 64u) != 0u) return;
    const uint mc = min(8u, p.m - m0);
    const uint col1 = col0 + 1u;
    const uint stride = q4_row_bytes<64>(p.k);

    switch (mc) {
        case 1u: df2_linear_q4_chunk<1>(p, input, weights_q4_g64, output, m0, col0, col1, stride, lane); break;
        case 2u: df2_linear_q4_chunk<2>(p, input, weights_q4_g64, output, m0, col0, col1, stride, lane); break;
        case 3u: df2_linear_q4_chunk<3>(p, input, weights_q4_g64, output, m0, col0, col1, stride, lane); break;
        case 4u: df2_linear_q4_chunk<4>(p, input, weights_q4_g64, output, m0, col0, col1, stride, lane); break;
        case 5u: df2_linear_q4_chunk<5>(p, input, weights_q4_g64, output, m0, col0, col1, stride, lane); break;
        case 6u: df2_linear_q4_chunk<6>(p, input, weights_q4_g64, output, m0, col0, col1, stride, lane); break;
        case 7u: df2_linear_q4_chunk<7>(p, input, weights_q4_g64, output, m0, col0, col1, stride, lane); break;
        default: df2_linear_q4_chunk<8>(p, input, weights_q4_g64, output, m0, col0, col1, stride, lane); break;
    }
}

// Buffers (dflash2_linear_f16_kernel):
//   0: constant DFlash2LinearParams& p  (m, n, k, first_row)
//   1: device const float* input        ([first_row + m, k], FP32)
//   2: device const half* weights_f16   ([n, k], FP16)
//   3: device float* output             ([m, n], FP32)
// Grid: {ceil_div(n, 2 * simd_count), ceil_div(m, 8)} (grid.y == 1 for m <= 8!)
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
    const uint col0 = 2u * (group.x * simd_count + sg);
    if (m0 >= p.m || col0 >= p.n || p.k == 0u) return;
    const uint mc = min(8u, p.m - m0);
    const uint col1 = col0 + 1u;

    switch (mc) {
        case 1u: df2_linear_f16_chunk<1>(p, input, weights_f16, output, m0, col0, col1, lane); break;
        case 2u: df2_linear_f16_chunk<2>(p, input, weights_f16, output, m0, col0, col1, lane); break;
        case 3u: df2_linear_f16_chunk<3>(p, input, weights_f16, output, m0, col0, col1, lane); break;
        case 4u: df2_linear_f16_chunk<4>(p, input, weights_f16, output, m0, col0, col1, lane); break;
        case 5u: df2_linear_f16_chunk<5>(p, input, weights_f16, output, m0, col0, col1, lane); break;
        case 6u: df2_linear_f16_chunk<6>(p, input, weights_f16, output, m0, col0, col1, lane); break;
        case 7u: df2_linear_f16_chunk<7>(p, input, weights_f16, output, m0, col0, col1, lane); break;
        default: df2_linear_f16_chunk<8>(p, input, weights_f16, output, m0, col0, col1, lane); break;
    }
}

// ============================================================================
// 3. Fused DFlash2 SwiGLU MLP Gate+Up (Q4_G64 and FP16, 1x weight + 1x input read)
// ============================================================================
// Computes inter_out[m, col] = silu(dot(x[m], gate[col])) * dot(x[m], up[col]).
// Buffers:
//   0: constant DFlash2LinearParams& p (m=L, n=6144, k=2048, first_row=0)
//   1: device const float* input       ([first_row + m, k], FP32)
//   2: device const uchar* gate_q4_g64 ([n, q4_g64_row_bytes(k)])
//   3: device const uchar* up_q4_g64   ([n, q4_g64_row_bytes(k)])
//   4: device float* inter_out         ([m, n], FP32)
// Grid: {ceil_div(n, simd_count), ceil_div(m, 8)} (1 SIMD per output col pair (gate, up))
// Threadgroup: {128} (4 SIMDs/TG, recommended) or {256} (8 SIMDs/TG)
kernel void dflash2_mlp_gate_up_swiglu_q4_g64_kernel(constant DFlash2LinearParams& p [[buffer(0)]],
                                                     device const float* input [[buffer(1)]],
                                                     device const uchar* gate_q4_g64 [[buffer(2)]],
                                                     device const uchar* up_q4_g64 [[buffer(3)]],
                                                     device float* inter_out [[buffer(4)]],
                                                     uint2 group [[threadgroup_position_in_grid]],
                                                     uint lane [[thread_index_in_simdgroup]],
                                                     uint sg [[simdgroup_index_in_threadgroup]],
                                                     uint simd_count [[simdgroups_per_threadgroup]]) {
    const uint m0 = group.y * 8u;
    const uint col = group.x * simd_count + sg;
    if (m0 >= p.m || col >= p.n || p.k == 0u || (p.k % 64u) != 0u) return;
    const uint mc = min(8u, p.m - m0);
    const uint stride = q4_row_bytes<64>(p.k);

    switch (mc) {
        case 1u: df2_mlp_swiglu_q4_chunk<1>(p, input, gate_q4_g64, up_q4_g64, inter_out, m0, col, stride, lane); break;
        case 2u: df2_mlp_swiglu_q4_chunk<2>(p, input, gate_q4_g64, up_q4_g64, inter_out, m0, col, stride, lane); break;
        case 3u: df2_mlp_swiglu_q4_chunk<3>(p, input, gate_q4_g64, up_q4_g64, inter_out, m0, col, stride, lane); break;
        case 4u: df2_mlp_swiglu_q4_chunk<4>(p, input, gate_q4_g64, up_q4_g64, inter_out, m0, col, stride, lane); break;
        case 5u: df2_mlp_swiglu_q4_chunk<5>(p, input, gate_q4_g64, up_q4_g64, inter_out, m0, col, stride, lane); break;
        case 6u: df2_mlp_swiglu_q4_chunk<6>(p, input, gate_q4_g64, up_q4_g64, inter_out, m0, col, stride, lane); break;
        case 7u: df2_mlp_swiglu_q4_chunk<7>(p, input, gate_q4_g64, up_q4_g64, inter_out, m0, col, stride, lane); break;
        default: df2_mlp_swiglu_q4_chunk<8>(p, input, gate_q4_g64, up_q4_g64, inter_out, m0, col, stride, lane); break;
    }
}

// FP16 weight twin of dflash2_mlp_gate_up_swiglu_q4_g64_kernel (same ABI/Grid/TG).
// Buffers:
//   0: constant DFlash2LinearParams& p (m=L, n=6144, k=2048, first_row=0)
//   1: device const float* input       ([first_row + m, k], FP32)
//   2: device const half* gate_f16     ([n, k], FP16)
//   3: device const half* up_f16       ([n, k], FP16)
//   4: device float* inter_out         ([m, n], FP32)
// Grid: {ceil_div(n, simd_count), ceil_div(m, 8)}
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
    const uint col = group.x * simd_count + sg;
    if (m0 >= p.m || col >= p.n || p.k == 0u) return;
    const uint mc = min(8u, p.m - m0);

    switch (mc) {
        case 1u: df2_mlp_swiglu_f16_chunk<1>(p, input, gate_f16, up_f16, inter_out, m0, col, lane); break;
        case 2u: df2_mlp_swiglu_f16_chunk<2>(p, input, gate_f16, up_f16, inter_out, m0, col, lane); break;
        case 3u: df2_mlp_swiglu_f16_chunk<3>(p, input, gate_f16, up_f16, inter_out, m0, col, lane); break;
        case 4u: df2_mlp_swiglu_f16_chunk<4>(p, input, gate_f16, up_f16, inter_out, m0, col, lane); break;
        case 5u: df2_mlp_swiglu_f16_chunk<5>(p, input, gate_f16, up_f16, inter_out, m0, col, lane); break;
        case 6u: df2_mlp_swiglu_f16_chunk<6>(p, input, gate_f16, up_f16, inter_out, m0, col, lane); break;
        case 7u: df2_mlp_swiglu_f16_chunk<7>(p, input, gate_f16, up_f16, inter_out, m0, col, lane); break;
        default: df2_mlp_swiglu_f16_chunk<8>(p, input, gate_f16, up_f16, inter_out, m0, col, lane); break;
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

    // Scalar fallback for unaligned or non-multiple-of-4 group_size.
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
// 5. Fused Q/K Standard Qwen3 RMSNorm + Full NeoX RoPE + Ring KV Cache Write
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
        // Fast path: 32 lanes x 4 elements = 128; lane owns NeoX pairs (lane, lane+64) and (lane+32, lane+96).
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
// <1e-4 max_abs parity vs BF16-FP32 reference without FP16 rounding amplification or overflow.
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
// 6. DFlash2 Sliding-Window Causal GQA FlashAttention (16 Q / 2 KV, D=128, W=2048)
// ============================================================================
// Query t in 0..L-1 at absolute position p_q = noise_start_pos + t attends to:
//   1. Committed context positions p_k in [max(0, p_q - sliding_window + 1) .. noise_start_pos - 1]
//      read from FP32 ring buffer k_cache/v_cache[p_k % cache_capacity, kv_h, 0..127]
//   2. Noise block positions j in 0..t (if is_causal != 0) else 0..L-1
//      read from FP32 scratch k_noise/v_noise[j, kv_h, 0..127] (never committed to ring!)
// Tiles 16 KV vectors into 16 KiB TG SRAM (k_tile + v_tile, float4) shared across all Q heads in the TG,
// and performs parallel SIMD-lane online softmax (1 exp/key across 16 lanes, 1 rescale per 16 keys).
// Buffers:
//   0: constant DFlash2AttnParams& p (query_len=L, num_q_heads=16, num_kv_heads=2, head_dim=128,
//                                     noise_start_pos, sliding_window=2048, cache_capacity=2048, is_causal=1)
//   1: device const float* q_rot     ([L, num_q_heads, 128], FP32)
//   2: device const float* k_cache   ([cache_capacity, num_kv_heads, 128], FP32)
//   3: device const float* v_cache   ([cache_capacity, num_kv_heads, 128], FP32)
//   4: device const float* k_noise   ([L, num_kv_heads, 128], FP32)
//   5: device const float* v_noise   ([L, num_kv_heads, 128], FP32)
//   6: device float* attn_out        ([L, num_q_heads * 128], FP32)
// Grid: {num_q_heads / simd_count, query_len}
//   - Recommended TG={128} (4 SIMDs/TG -> Grid={4, L} = {4, 8} = 32 TGs) or TG={256} (8 SIMDs/TG -> Grid={2, L})
//   - Requirement: simd_count must divide gqa_ratio = num_q_heads / num_kv_heads (e.g. 1, 2, 4, or 8 for gqa_ratio=8)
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

    auto attend_tile = [&](uint count) {
        float my_score = -INFINITY;
        for (uint j = 0u; j < count; ++j) {
            const float d = dot(q_reg, k_tile[j * 32u + lane]) * scale;
            const float s = simd_sum(d);
            if (lane == j) my_score = s;
        }
        const float tile_max = simd_max(my_score);
        const float m_new = max(m_acc, tile_max);
        const float alpha = (m_acc == -INFINITY || m_new == -INFINITY) ? 0.0f : exp(m_acc - m_new);
        const float p_lane = (lane < count && m_new > -INFINITY) ? exp(my_score - m_new) : 0.0f;
        const float tile_l = simd_sum(p_lane);
        l_acc = fma(l_acc, alpha, tile_l);
        m_acc = m_new;
        o_reg *= alpha;
        for (uint j = 0u; j < count; ++j) {
            const float pj = simd_broadcast(p_lane, j);
            o_reg = fma(float4(pj), v_tile[j * 32u + lane], o_reg);
        }
    };

    // 1. Committed context KV ring-buffer tiles (16 tokens/tile).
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
            attend_tile(count);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // 2. Noise block KV scratch tiles (16 tokens/tile; 1 tile for L <= 16).
    for (uint base = 0u; base < noise_count; base += 16u) {
        const uint count = min(16u, noise_count - base);
        const uint total_vecs = count * 32u;
        for (uint idx = tid; idx < total_vecs; idx += threads) {
            const uint j = idx >> 5;
            const uint vec = idx & 31u;
            const uint n_idx = base + j;
            const ulong kv_off = (ulong(n_idx) * p.num_kv_heads + kv_h) * 32ul + vec;
            k_tile[idx] = kn4[kv_off];
            v_tile[idx] = vn4[kv_off];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        attend_tile(count);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float inv_l = l_acc > 0.0f ? (1.0f / l_acc) : 0.0f;
    reinterpret_cast<device float4*>(attn_out)[q_vec_off + lane] = o_reg * inv_l;
}

// ============================================================================
// 7. CandidateSelector Hidden Projection: hidden[M, 2048] @ W[256, 2048]^T -> [M, 256]
// ============================================================================
// Buffers:
//   0: constant DFlash2LinearParams& p  (m=7 (or L-1), n=256, k=2048, first_row=0 or 1)
//   1: device const float* hidden       ([first_row + m, 2048], FP32)
//   2: device const half* hidden_proj_w ([256, 2048], FP16)
//   3: device float* proj_h_out         ([m, 256], FP32)
// Grid: {ceil_div(n, 2 * simd_count), ceil_div(m, 8)} (for n=256, m=7, TG={128} -> Grid={32, 1})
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
    const uint col0 = 2u * (group.x * simd_count + sg);
    if (m0 >= p.m || col0 >= p.n || p.k == 0u) return;
    const uint mc = min(8u, p.m - m0);
    const uint col1 = col0 + 1u;

    switch (mc) {
        case 1u: df2_linear_f16_chunk<1>(p, hidden, hidden_proj_w, proj_h_out, m0, col0, col1, lane); break;
        case 2u: df2_linear_f16_chunk<2>(p, hidden, hidden_proj_w, proj_h_out, m0, col0, col1, lane); break;
        case 3u: df2_linear_f16_chunk<3>(p, hidden, hidden_proj_w, proj_h_out, m0, col0, col1, lane); break;
        case 4u: df2_linear_f16_chunk<4>(p, hidden, hidden_proj_w, proj_h_out, m0, col0, col1, lane); break;
        case 5u: df2_linear_f16_chunk<5>(p, hidden, hidden_proj_w, proj_h_out, m0, col0, col1, lane); break;
        case 6u: df2_linear_f16_chunk<6>(p, hidden, hidden_proj_w, proj_h_out, m0, col0, col1, lane); break;
        case 7u: df2_linear_f16_chunk<7>(p, hidden, hidden_proj_w, proj_h_out, m0, col0, col1, lane); break;
        default: df2_linear_f16_chunk<8>(p, hidden, hidden_proj_w, proj_h_out, m0, col0, col1, lane); break;
    }
}

// ============================================================================
// 8. Batched M=1..8 (M=7) 1x-Weight-Read Q4_G64 LM Head Top-16 Extraction
// ============================================================================
// Stage 1: Scans full vocab (shortlist_size == 0) OR shortlist_ids[0..shortlist_size-1]
// (shortlist_size > 0) reading lm_head_q4_g64 ONCE across all M tokens, keeping exact
// top-16 per (tg, m) in bank-conflict-free TG SRAM, and writing sorted-descending
// [num_tgs, M, 16] partial results.
// Buffers:
//   0: constant DFlash2TopKParams& p      (m=1..8, hidden_size=2048, vocab_size=248320, first_row,
//                                          shortlist_size (0=full vocab, >0=shortlist), num_tgs=grid.x)
//   1: device const float* hidden         ([first_row + m, hidden_size], FP32)
//   2: device const uchar* lm_head_q4_g64 ([full_vocab, q4_g64_row_bytes(hidden_size)])
//   3: device const uint* shortlist_ids   ([shortlist_size]; unused when shortlist_size == 0, bind dummy)
//   4: device float* partial_vals         ([num_tgs, m, 16], FP32, sorted descending)
//   5: device uint* partial_ids           ([num_tgs, m, 16], uint32 global vocab IDs, ~0u sentinel)
// Grid: {num_tgs} (recommended {512} for 248K full vocab, {128} for 32K shortlist)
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
            const uint k = 31u - lane; // reverse -> ascending in lanes 16..31 for bitonic merge!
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
