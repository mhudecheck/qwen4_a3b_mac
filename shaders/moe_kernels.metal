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

namespace {
constant constexpr uint moe_max_hidden = 2048;
constant constexpr uint moe_max_intermediate = 512;
constant constexpr uint moe_max_experts = 256;
constant constexpr uint moe_max_topk = 8;
constant constexpr int mpp_tile = 32;
constant constexpr int mpp_simdgroups = 4;

struct MoeQ4Block32 { half scale; uchar packed[16]; };
static_assert(sizeof(MoeQ4Block32) == 18);

inline float moe_swiglu(float gate, float up) { return (gate * qwen_sigmoid<true>(gate)) * up; }

inline float shared_half_dot(threadgroup const float* x, device const half* w, uint k,
                             uint lane, uint simd_width) {
    if ((k & 3u) == 0 && (reinterpret_cast<ulong>(w) & 7ul) == 0) {
        auto xv = reinterpret_cast<threadgroup const float4*>(x);
        auto wv = reinterpret_cast<device const half4*>(w);
        float4 sum = 0.0f;
        #pragma clang loop unroll_count(2)
        for (uint j = lane; j < k / 4; j += simd_width) sum = fma(xv[j], float4(wv[j]), sum);
        return simd_sum((sum.x + sum.y) + (sum.z + sum.w));
    }
    float sum = 0.0f;
    for (uint j = lane; j < k; j += simd_width) sum = fma(x[j], float(w[j]), sum);
    return simd_sum(sum);
}

inline half2 q4_to_biased_half2(uint bits) {
    return as_type<half2>((bits & 0x000f000fu) | 0x64006400u);
}

inline float q4_word_dot(float4 x0, float4 x1, device const MoeQ4Block32& w, uint word) {
    // The 18-byte stride guarantees 2-byte, but not 4-byte, alignment.
    const uint bits = as_type<uint>(ushort2(*reinterpret_cast<device const packed_ushort2*>(w.packed + 4 * word)));
    // Flip the sign bit to bias [-8,7] to [0,15], then put two biased
    // nibbles in the mantissas of two half values. 0x6400 is 1024 with
    // unit spacing; subtracting 1032 gives exact signed values before FP32 dot.
    const uint q = bits ^ 0x88888888u;
    const half4 even = half4(q4_to_biased_half2(q), q4_to_biased_half2(q >> 8)) - half(1032.0f);
    const half4 odd = half4(q4_to_biased_half2(q >> 4), q4_to_biased_half2(q >> 12)) - half(1032.0f);
    return dot(float4(x0.x, x1.x, x0.z, x1.z), float4(even)) +
           dot(float4(x0.y, x1.y, x0.w, x1.w), float4(odd));
}

inline float q4_tail_weight(device const MoeQ4Block32& w, uint i) {
    const uint bits = (uint(w.packed[i / 2]) >> (4 * (i & 1))) & 15u;
    return float(int(bits ^ 8u) - 8) * float(w.scale);
}

template <bool Pair>
inline float2 shared_q4_dot(threadgroup const float* x, device const MoeQ4Block32* w,
                            device const MoeQ4Block32* up, uint k, uint lane, uint simd_width) {
    // Four lanes cover all 16 packed bytes of a block, so a SIMD32 group
    // consumes eight blocks per iteration instead of looping over them serially.
    auto xv = reinterpret_cast<threadgroup const float4*>(x);
    const uint word = lane & 3u;
    const uint blocks = k / 32;
    float2 sum = 0.0f;
    #pragma clang loop unroll_count(8)
    for (uint b = lane / 4; b < blocks; b += simd_width / 4) {
        const uint j = b * 8 + word * 2;
        const float4 x0 = xv[j], x1 = xv[j + 1];
        sum.x = fma(q4_word_dot(x0, x1, w[b], word), float(w[b].scale), sum.x);
        if constexpr (Pair) sum.y = fma(q4_word_dot(x0, x1, up[b], word), float(up[b].scale), sum.y);
    }
    // The final block may be padded in the weights, but not in the input.
    for (uint j = blocks * 32 + lane; j < k; j += simd_width) {
        const float v = x[j];
        sum.x = fma(v, q4_tail_weight(w[blocks], j & 31u), sum.x);
        if constexpr (Pair) sum.y = fma(v, q4_tail_weight(up[blocks], j & 31u), sum.y);
    }
    return float2(simd_sum(sum.x), Pair ? simd_sum(sum.y) : 0.0f);
}

inline uint moe_q3_code(device const uint* packed, uint word, uint shift) {
    // A code crosses a word boundary only at offsets 30 and 31.
    const uint hi = shift > 29 ? packed[word + 1] << (32 - shift) : 0u;
    return ((packed[word] >> shift) | hi) & 7u;
}

inline float moe_q3_accumulate(float acc, device const uint* block, uint word, uint shift,
                               float x0, float x1) {
    const uint affine = block[0];
    const float scale = float(as_type<half>(ushort(affine & 0xffffu)));
    const float bias = float(as_type<half>(ushort(affine >> 16)));
    const float q0 = float(moe_q3_code(block + 1, word, shift));
    const float q1 = float(moe_q3_code(block + 4, word, shift));
    acc = fma(x0, q0 * scale + bias, acc);
    return fma(x1, q1 * scale + bias, acc);
}

template <bool Pair>
inline float2 shared_q3_dot(threadgroup const float* x, device const uint* w,
                            device const uint* up, uint k, uint lane) {
    // Q3Block64 is seven uints (28 bytes), with just 4-byte alignment.
    const uint bit = 3 * lane, word = bit / 32, shift = bit % 32;
    float2 sum = 0.0f;
    for (uint b = 0; b < k / 64; ++b) {
        const float x0 = x[b * 64 + lane], x1 = x[b * 64 + 32 + lane];
        sum.x = moe_q3_accumulate(sum.x, w + b * 7, word, shift, x0, x1);
        if constexpr (Pair) sum.y = moe_q3_accumulate(sum.y, up + b * 7, word, shift, x0, x1);
    }
    return float2(simd_sum(sum.x), Pair ? simd_sum(sum.y) : 0.0f);
}

using MppExt2 = dextents<int, 2>;
using MppHalf = tensor<device half, MppExt2>;
using MppInt4 = tensor<device int4b_format, MppExt2>;
// The MPP operand type traits require unqualified half. These views are only read.
using MppHalfInline = tensor<device half, MppExt2, tensor_inline>;
using MppFloatInline = tensor<device float, MppExt2, tensor_inline>;

inline array<int, 2> row_major_mpp(uint stride) { return {1, int(stride)}; }

// The SDK orders tensor coordinates as [column, row]. Descriptors use [M,N,K].
// Static extents are safe only for interior tiles; edge slices retain bounds.
template <size_t X, size_t Y, bool Full, typename T>
inline auto mpp_slice(thread T& t, int x, int y) {
    if constexpr (Full) return t.template slice<X, Y>(x, y);
    else return t.slice(x, y);
}

template <bool TA, bool TB, bool Full>
inline void matmul_half_tile_impl(constant MatMul2dParams& p, device half* a, device half* b,
                                  device float* c, uint row, uint col) {
    constexpr auto descriptor = matmul2d_descriptor(mpp_tile, mpp_tile, int(dynamic_extent), TA, TB);
    matmul2d<descriptor, execution_simdgroups<mpp_simdgroups>> op;
    auto A = MppHalfInline(a, MppExt2(TA ? p.m : p.k, TA ? p.k : p.m), row_major_mpp(p.lda));
    auto B = MppHalfInline(b, MppExt2(TB ? p.k : p.n, TB ? p.n : p.k), row_major_mpp(p.ldb));
    constexpr size_t dyn = dynamic_extent;
    auto sa = mpp_slice<TA ? mpp_tile : dyn, TA ? dyn : mpp_tile, Full>(A, TA ? int(row) : 0, TA ? 0 : int(row));
    auto sb = mpp_slice<TB ? dyn : mpp_tile, TB ? mpp_tile : dyn, Full>(B, TB ? 0 : int(col), TB ? int(col) : 0);
    auto prod = op.template get_destination_cooperative_tensor<decltype(sa), decltype(sb), float>();
    op.run(sa, sb, prod);
    if ((p.flags & matmul_accumulate) == 0) {
        auto C = MppFloatInline(c, MppExt2(p.n, p.m), row_major_mpp(p.ldc));
        auto sc = mpp_slice<mpp_tile, mpp_tile, Full>(C, int(col), int(row));
        prod.store(sc);
    } else {
        for (auto it = prod.begin(); it != prod.end(); ++it) {
            const auto coord = it.get_multidimensional_index();
            const uint x = col + uint(coord[0]), y = row + uint(coord[1]);
            if (x < p.n && y < p.m) c[ulong(y) * p.ldc + x] += *it;
        }
    }
}

template <bool TA, bool TB>
inline void matmul_half_tile(constant MatMul2dParams& p, device half* a, device half* b,
                             device float* c, uint row, uint col) {
    if (p.m - row >= mpp_tile && p.n - col >= mpp_tile)
        matmul_half_tile_impl<TA, TB, true>(p, a, b, c, row, col);
    else
        matmul_half_tile_impl<TA, TB, false>(p, a, b, c, row, col);
}

template <bool TA, bool TB, bool Full>
inline void matmul_int4_tile_impl(constant MatMul2dParams& p, thread MppHalf& A, thread MppInt4& B,
                                  device const half* scales, device float* c, uint row, uint col,
                                  uint blocks) {
    // There is one independent scale for (output column, 32-value K block).
    // A wider K reduction would mix differently scaled partials before the epilogue.
    constexpr int bk = 32;
    constexpr auto descriptor = matmul2d_descriptor(mpp_tile, mpp_tile, bk, TA, TB);
    matmul2d<descriptor, execution_simdgroups<mpp_simdgroups>> op;
    using ABlock = decltype(mpp_slice<TA ? mpp_tile : bk, TA ? bk : mpp_tile, Full>(A, 0, 0));
    using BBlock = decltype(mpp_slice<TB ? bk : mpp_tile, TB ? mpp_tile : bk, Full>(B, 0, 0));
    auto partial = op.template get_destination_cooperative_tensor<ABlock, BBlock, float>();
    auto accum = op.template get_destination_cooperative_tensor<ABlock, BBlock, float>();

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < accum.get_capacity(); ++i) {
        if (accum.is_valid_element(i)) accum[i] = 0.0f;
    }
    for (uint block = 0; block < blocks; ++block) {
        const int k = int(block * bk);
        auto sa = mpp_slice<TA ? mpp_tile : bk, TA ? bk : mpp_tile, Full>(A, TA ? int(row) : k, TA ? k : int(row));
        auto sb = mpp_slice<TB ? bk : mpp_tile, TB ? mpp_tile : bk, Full>(B, TB ? k : int(col), TB ? int(col) : k);
        op.run(sa, sb, partial);
        // Both cooperative tensors have the same per-thread fragment layout.
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < partial.get_capacity(); ++i) {
            if (!partial.is_valid_element(i)) continue;
            const uint x = col + uint(partial.get_multidimensional_index(i)[0]);
            if (Full || x < p.n) accum[i] = fma(partial[i], float(scales[ulong(x) * blocks + block]), accum[i]);
        }
    }

    auto C = MppFloatInline(c, MppExt2(p.n, p.m), row_major_mpp(p.ldc));
    auto sc = mpp_slice<mpp_tile, mpp_tile, Full>(C, int(col), int(row));
    if ((p.flags & matmul_accumulate) != 0) {
        auto prior = op.template get_destination_cooperative_tensor<ABlock, BBlock, float>();
        prior.load(sc);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < accum.get_capacity(); ++i) {
            if (accum.is_valid_element(i)) accum[i] += prior[i];
        }
    }
    accum.store(sc);
}

template <bool TA, bool TB>
inline void matmul_int4_tile(constant MatMul2dParams& p, thread MppHalf& A, thread MppInt4& B,
                             device const half* scales, device float* c, uint row, uint col) {
    const uint blocks = p.k / 32 + uint(p.k % 32 != 0);
    const ulong padded_k = ulong(blocks) * 32;
    if (uint(A.get_extent(TA ? 0 : 1)) < p.m || uint(B.get_extent(TB ? 1 : 0)) < p.n ||
        uint(A.get_extent(TA ? 1 : 0)) < padded_k || uint(B.get_extent(TB ? 0 : 1)) < padded_k) return;
    if (p.m - row >= mpp_tile && p.n - col >= mpp_tile)
        matmul_int4_tile_impl<TA, TB, true>(p, A, B, scales, c, row, col, blocks);
    else
        matmul_int4_tile_impl<TA, TB, false>(p, A, B, scales, c, row, col, blocks);
}
} // namespace

// One threadgroup per token, full SIMD groups. Hidden/route probabilities are
// FP32, router_w is FP16 [experts,H], topk_indices is int32 [rows,top_k].
kernel void moe_router_topk_kernel(constant MoEParams& p [[buffer(0)]],
                                    device const float* hidden [[buffer(1)]],
                                    device const half* router_w [[buffer(2)]],
                                    device int* topk_indices [[buffer(3)]],
                                    device float* topk_weights [[buffer(4)]],
                                    uint row [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]],
                                    uint simd_count [[simdgroups_per_threadgroup]],
                                    uint simd_width [[threads_per_simdgroup]],
                                    uint group_width [[threads_per_threadgroup]]) {
    if (row >= p.rows || p.hidden_size == 0 || p.hidden_size > moe_max_hidden || p.num_experts > moe_max_experts ||
        p.top_k == 0 || p.top_k > moe_max_topk || p.top_k > p.num_experts) return;
    alignas(16) threadgroup float x[moe_max_hidden];
    threadgroup float logits[moe_max_experts];
    for (uint j = tid; j < p.hidden_size; j += group_width) x[j] = hidden[ulong(row) * p.hidden_size + j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = sg; e < p.num_experts; e += simd_count) {
        const float dot = shared_half_dot(x, router_w + ulong(e) * p.hidden_size, p.hidden_size, lane, simd_width);
        if (lane == 0) logits[e] = dot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Top-k by logit is equivalent to top-k by softmax. Select stable ties by
    // expert ID and normalize either over the winners or over all experts.
    if (tid == 0) {
        float scores[moe_max_topk];
        int ids[moe_max_topk];
        for (uint i = 0; i < p.top_k; ++i) { scores[i] = -INFINITY; ids[i] = -1; }
        for (uint e = 0; e < p.num_experts; ++e) {
            const float score = logits[e];
            for (uint i = 0; i < p.top_k; ++i) {
                if (ids[i] < 0 || score > scores[i]) {
                    for (uint j = p.top_k - 1; j > i; --j) { scores[j] = scores[j - 1]; ids[j] = ids[j - 1]; }
                    scores[i] = score;
                    ids[i] = int(e);
                    break;
                }
            }
        }
        const float max_logit = scores[0];
        float denom = 0.0f;
        if (p.norm_topk_prob != 0) {
            for (uint i = 0; i < p.top_k; ++i) denom += exp(scores[i] - max_logit);
        } else {
            for (uint e = 0; e < p.num_experts; ++e) denom += exp(logits[e] - max_logit);
        }
        for (uint i = 0; i < p.top_k; ++i) {
            const ulong index = ulong(row) * p.top_k + i;
            topk_indices[index] = ids[i];
            topk_weights[index] = exp(scores[i] - max_logit) / denom;
        }
    }
}

// Grid [rows, output_splits], full SIMD groups. Small grids cannot fill the GPU;
// more output splits improve occupancy at the cost of redundant gate/up work.
// Each group keeps x, one expert's SwiGLU activations, and its accumulator local.
// Routed weights are Q4_BLOCK32 [E,2*I,H] and [E,H,I]. Shared weights are FP16.
kernel void moe_decode_fused_kernel(constant MoEParams& p [[buffer(0)]],
                                     device const float* hidden [[buffer(1)]],
                                     device const int* topk_indices [[buffer(2)]],
                                     device const float* topk_weights [[buffer(3)]],
                                     device const uchar* experts_gate_up_q4 [[buffer(4)]],
                                     device const uchar* experts_down_q4 [[buffer(5)]],
                                     device const half* shared_gate_w [[buffer(6)]],
                                     device const half* shared_up_w [[buffer(7)]],
                                     device const half* shared_down_w [[buffer(8)]],
                                     device const half* shared_gate_proj_w [[buffer(9)]],
                                     device float* output [[buffer(10)]],
                                     uint2 group [[threadgroup_position_in_grid]],
                                     uint2 grid [[threadgroups_per_grid]],
                                     uint tid [[thread_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]],
                                     uint simd_count [[simdgroups_per_threadgroup]],
                                     uint simd_width [[threads_per_simdgroup]],
                                     uint2 group_size [[threads_per_threadgroup]]) {
    const uint group_width = group_size.x * group_size.y;
    const uint row = group.x, h = p.hidden_size, mid = p.intermediate_size, shared = p.shared_intermediate_size;
    if (row >= p.rows || h == 0 || h > moe_max_hidden || mid == 0 || mid > moe_max_intermediate ||
        shared == 0 || shared > moe_max_intermediate || p.top_k > moe_max_topk) return;
    const uint tile_width = (h + grid.y - 1) / grid.y;
    const uint begin = group.y * tile_width;
    if (begin >= h) return;
    const uint count = min(tile_width, h - begin);
    const uint h_blocks = (h + 31) / 32, mid_blocks = (mid + 31) / 32;
    device const auto* gate_up_blocks = reinterpret_cast<device const MoeQ4Block32*>(experts_gate_up_q4);
    device const auto* down_blocks = reinterpret_cast<device const MoeQ4Block32*>(experts_down_q4);

    alignas(16) threadgroup float x[moe_max_hidden];
    alignas(16) threadgroup float activation[moe_max_intermediate];
    threadgroup float accum[moe_max_hidden];
    threadgroup int ids[moe_max_topk];
    threadgroup float weights[moe_max_topk];
    threadgroup float shared_weight;
    for (uint j = tid; j < h; j += group_width) x[j] = hidden[ulong(row) * h + j];
    for (uint j = tid; j < count; j += group_width) accum[j] = 0.0f;
    if (tid == 0) {
        // Match the reference's expert-ID order for the floating-point reduction.
        for (uint i = 0; i < p.top_k; ++i) {
            const ulong index = ulong(row) * p.top_k + i;
            const int id = topk_indices[index];
            uint j = i;
            for (; j != 0 && ids[j - 1] > id; --j) { ids[j] = ids[j - 1]; weights[j] = weights[j - 1]; }
            ids[j] = id;
            weights[j] = topk_weights[index];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // The shared sigmoid gate is from the input, not the SwiGLU activation.
    if (sg == 0) {
        const float gate = shared_half_dot(x, shared_gate_proj_w, h, lane, simd_width);
        if (lane == 0) shared_weight = qwen_sigmoid<true>(gate);
    }
    for (uint r = 0; r < p.top_k; ++r) {
        const int e = ids[r];
        if (e < 0 || uint(e) >= p.num_experts) continue;
        device const MoeQ4Block32* w = gate_up_blocks + ulong(e) * (2 * mid) * h_blocks;
        for (uint j = sg; j < mid; j += simd_count) {
            device const auto* gate = w + ulong(j) * h_blocks;
            const float2 gu = shared_q4_dot<true>(x, gate, gate + ulong(mid) * h_blocks, h, lane, simd_width);
            if (lane == 0) activation[j] = moe_swiglu(gu.x, gu.y);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device const MoeQ4Block32* down = down_blocks + (ulong(e) * h + begin) * mid_blocks;
        for (uint j = sg; j < count; j += simd_count) {
            const float value = shared_q4_dot<false>(activation, down + ulong(j) * mid_blocks,
                                                      nullptr, mid, lane, simd_width).x;
            if (lane == 0) accum[j] = fma(weights[r], value, accum[j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint j = sg; j < shared; j += simd_count) {
        const float gate = shared_half_dot(x, shared_gate_w + ulong(j) * h, h, lane, simd_width);
        const float up = shared_half_dot(x, shared_up_w + ulong(j) * h, h, lane, simd_width);
        if (lane == 0) activation[j] = moe_swiglu(gate, up);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = sg; j < count; j += simd_count) {
        const float value = shared_half_dot(activation, shared_down_w + ulong(begin + j) * shared,
                                            shared, lane, simd_width);
        if (lane == 0) output[ulong(row) * h + begin + j] = fma(shared_weight, value, accum[j]);
    }
}

// Same [rows, output_splits] grid as moe_decode_fused_kernel, with full SIMD32
// groups. Routed weights are Q3_G64 [E,2*I,H] and [E,H,I]; shared weights are FP16.
kernel void moe_decode_fused_q3_kernel(constant MoEParams& p [[buffer(0)]],
                                        device const float* hidden [[buffer(1)]],
                                        device const int* topk_indices [[buffer(2)]],
                                        device const float* topk_weights [[buffer(3)]],
                                        device const uint* experts_gate_up_q3 [[buffer(4)]],
                                        device const uint* experts_down_q3 [[buffer(5)]],
                                        device const half* shared_gate_w [[buffer(6)]],
                                        device const half* shared_up_w [[buffer(7)]],
                                        device const half* shared_down_w [[buffer(8)]],
                                        device const half* shared_gate_proj_w [[buffer(9)]],
                                        device float* output [[buffer(10)]],
                                        uint2 group [[threadgroup_position_in_grid]],
                                        uint2 grid [[threadgroups_per_grid]],
                                        uint tid [[thread_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]],
                                        uint sg [[simdgroup_index_in_threadgroup]],
                                        uint simd_count [[simdgroups_per_threadgroup]],
                                        uint simd_width [[threads_per_simdgroup]],
                                        uint2 group_size [[threads_per_threadgroup]]) {
    const uint group_width = group_size.x * group_size.y;
    const uint row = group.x, h = p.hidden_size, mid = p.intermediate_size, shared = p.shared_intermediate_size;
    if (row >= p.rows || h == 0 || h > moe_max_hidden || mid == 0 || mid > moe_max_intermediate ||
        shared == 0 || shared > moe_max_intermediate || p.top_k > moe_max_topk ||
        h % 64 != 0 || mid % 64 != 0 || simd_width != 32) return;
    const uint tile_width = (h + grid.y - 1) / grid.y;
    const uint begin = group.y * tile_width;
    if (begin >= h) return;
    const uint count = min(tile_width, h - begin);
    const uint h_words = (h / 64) * 7, mid_words = (mid / 64) * 7;

    alignas(16) threadgroup float x[moe_max_hidden];
    alignas(16) threadgroup float activation[moe_max_intermediate];
    threadgroup float accum[moe_max_hidden];
    threadgroup int ids[moe_max_topk];
    threadgroup float weights[moe_max_topk];
    threadgroup float shared_weight;
    for (uint j = tid; j < h; j += group_width) x[j] = hidden[ulong(row) * h + j];
    for (uint j = tid; j < count; j += group_width) accum[j] = 0.0f;
    if (tid == 0) {
        // Match the reference's expert-ID order for the floating-point reduction.
        for (uint i = 0; i < p.top_k; ++i) {
            const ulong index = ulong(row) * p.top_k + i;
            const int id = topk_indices[index];
            uint j = i;
            for (; j != 0 && ids[j - 1] > id; --j) { ids[j] = ids[j - 1]; weights[j] = weights[j - 1]; }
            ids[j] = id;
            weights[j] = topk_weights[index];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // The shared sigmoid gate is from the input, not the SwiGLU activation.
    if (sg == 0) {
        const float gate = shared_half_dot(x, shared_gate_proj_w, h, lane, simd_width);
        if (lane == 0) shared_weight = qwen_sigmoid<true>(gate);
    }
    for (uint r = 0; r < p.top_k; ++r) {
        const int e = ids[r];
        if (e < 0 || uint(e) >= p.num_experts) continue;
        device const uint* w = experts_gate_up_q3 + ulong(e) * (2 * mid) * h_words;
        for (uint j = sg; j < mid; j += simd_count) {
            device const uint* gate = w + ulong(j) * h_words;
            const float2 gu = shared_q3_dot<true>(x, gate, gate + ulong(mid) * h_words, h, lane);
            if (lane == 0) activation[j] = moe_swiglu(gu.x, gu.y);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device const uint* down = experts_down_q3 + (ulong(e) * h + begin) * mid_words;
        for (uint j = sg; j < count; j += simd_count) {
            const float value = shared_q3_dot<false>(activation, down + ulong(j) * mid_words,
                                                      nullptr, mid, lane).x;
            if (lane == 0) accum[j] = fma(weights[r], value, accum[j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint j = sg; j < shared; j += simd_count) {
        const float gate = shared_half_dot(x, shared_gate_w + ulong(j) * h, h, lane, simd_width);
        const float up = shared_half_dot(x, shared_up_w + ulong(j) * h, h, lane, simd_width);
        if (lane == 0) activation[j] = moe_swiglu(gate, up);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = sg; j < count; j += simd_count) {
        const float value = shared_half_dot(activation, shared_down_w + ulong(begin + j) * shared,
                                            shared, lane, simd_width);
        if (lane == 0) output[ulong(row) * h + begin + j] = fma(shared_weight, value, accum[j]);
    }
}

// MPP entries require 4 full SIMD groups (128x1x1 on M5). Grid X tiles N,
// grid Y tiles M. Half A/B and float C are ordinary buffer bindings.
kernel void mpp_matmul2d_half_kernel(constant MatMul2dParams& p [[buffer(0)]],
                                     device half* A [[buffer(1)]],
                                     device half* B [[buffer(2)]],
                                     device float* C [[buffer(3)]],
                                     uint2 group [[threadgroup_position_in_grid]],
                                     uint simd_count [[simdgroups_per_threadgroup]]) {
    const uint row = group.y * mpp_tile, col = group.x * mpp_tile;
    if (row >= p.m || col >= p.n || simd_count != mpp_simdgroups) return;
    if ((p.flags & matmul_transpose_a) != 0) {
        if ((p.flags & matmul_transpose_b) != 0) matmul_half_tile<true, true>(p, A, B, C, row, col);
        else matmul_half_tile<true, false>(p, A, B, C, row, col);
    } else {
        if ((p.flags & matmul_transpose_b) != 0) matmul_half_tile<false, true>(p, A, B, C, row, col);
        else matmul_half_tile<false, false>(p, A, B, C, row, col);
    }
}

// Bind A and B as MTLTensor views (not buffers); their strides are in the views.
// B contains SDK int4 elements, not wire tiles. C is FP32; scales are FP16
// [n,ceil(k/32)] irrespective of B orientation. Round K up to a multiple of
// 32 in both views; zero the padded elements of B (or A). Follow MTLTensor's
// sub-byte extent and stride alignment requirements when creating the B view.
kernel void mpp_matmul2d_int4_kernel(constant MatMul2dParams& p [[buffer(0)]],
                                     MppHalf A [[buffer(1)]],
                                     MppInt4 B [[buffer(2)]],
                                     device const half* scales [[buffer(3)]],
                                     device float* C [[buffer(4)]],
                                     uint2 group [[threadgroup_position_in_grid]],
                                     uint simd_count [[simdgroups_per_threadgroup]]) {
    const uint row = group.y * mpp_tile, col = group.x * mpp_tile;
    if (row >= p.m || col >= p.n || simd_count != mpp_simdgroups) return;
    if ((p.flags & matmul_transpose_a) != 0) {
        if ((p.flags & matmul_transpose_b) != 0) matmul_int4_tile<true, true>(p, A, B, scales, C, row, col);
        else matmul_int4_tile<true, false>(p, A, B, scales, C, row, col);
    } else {
        if ((p.flags & matmul_transpose_b) != 0) matmul_int4_tile<false, true>(p, A, B, scales, C, row, col);
        else matmul_int4_tile<false, false>(p, A, B, scales, C, row, col);
    }
}

// Grouped gate/up projection: slots 1 and 2 hold FP16 gathered tokens
// [p.rows,H] and FP16 gate/up weights [E,2*I,H]. Slot 3 is uint offsets[E+1]
// into the gathered tokens (including the final row count). Each group.z owns
// one expert. Grid [ceil(I/32), ceil(max_tokens_for_one_expert/32), E].
// Slot 4 emits FP16 [p.rows,I] for the subsequent expert down projection.
kernel void moe_prefill_gemm_kernel(constant MoEParams& p [[buffer(0)]],
                                    device half* grouped_hidden [[buffer(1)]],
                                    device half* expert_gate_up [[buffer(2)]],
                                    device const uint* offsets [[buffer(3)]],
                                    device half* activation_out [[buffer(4)]],
                                    uint3 group [[threadgroup_position_in_grid]],
                                    uint simd_count [[simdgroups_per_threadgroup]]) {
    const uint e = group.z, row = group.y * mpp_tile, col = group.x * mpp_tile;
    const uint h = p.hidden_size, mid = p.intermediate_size;
    if (e >= p.num_experts || col >= mid || h == 0 || simd_count != mpp_simdgroups) return;
    const uint first = offsets[e], end = offsets[e + 1];
    if (end <= first || end > p.rows || row >= end - first) return;
    const uint rows = end - first;
    device half* tokens = grouped_hidden + ulong(first) * h;
    device half* weights = expert_gate_up + ulong(e) * 2 * mid * h;
    auto A = MppHalfInline(tokens, MppExt2(h, rows), row_major_mpp(h));
    auto G = MppHalfInline(weights, MppExt2(h, mid), row_major_mpp(h));
    auto U = MppHalfInline(weights + ulong(mid) * h, MppExt2(h, mid), row_major_mpp(h));

    constexpr auto descriptor = matmul2d_descriptor(mpp_tile, mpp_tile, int(dynamic_extent), false, true);
    matmul2d<descriptor, execution_simdgroups<mpp_simdgroups>> op;
    auto sa = A.slice(0, int(row));
    auto sg = G.slice(0, int(col));
    auto su = U.slice(0, int(col));
    auto gate = op.get_destination_cooperative_tensor<decltype(sa), decltype(sg), float>();
    auto up = op.get_destination_cooperative_tensor<decltype(sa), decltype(su), float>();
    op.run(sa, sg, gate);
    op.run(sa, su, up);
    auto ui = up.begin();
    for (auto gi = gate.begin(); gi != gate.end(); ++gi, ++ui) {
        const auto coord = gi.get_multidimensional_index();
        const uint x = col + uint(coord[0]), y = row + uint(coord[1]);
        if (x < mid && y < rows) activation_out[ulong(first + y) * mid + x] = half(moe_swiglu(*gi, *ui));
    }
}

// Grid [ceil(max(I, shared_I) / SIMD groups), top_k + 1, rows]. One SIMD
// owns both weight rows for a SwiGLU element. Each routed slot stays in top-k order.
// Store the FP32 SwiGLU result as FP16 for the down projection.
kernel void moe_q4_gate_up_swiglu_kernel(constant MoEParams& p [[buffer(0)]],
                                         device const float* hidden [[buffer(1)]],
                                         device const int* topk_indices [[buffer(2)]],
                                         device const uchar* experts_gate_up_q4_g128 [[buffer(3)]],
                                         device const uchar* shared_gate_q4_g64 [[buffer(4)]],
                                         device const uchar* shared_up_q4_g64 [[buffer(5)]],
                                         device const uchar* shared_gate_proj_q4_g64 [[buffer(6)]],
                                         device half* inter_out [[buffer(7)]],
                                         device float* shared_weight_out [[buffer(8)]],
                                         uint3 group [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]],
                                         uint lane [[thread_index_in_simdgroup]],
                                         uint sg [[simdgroup_index_in_threadgroup]],
                                         uint simd_count [[simdgroups_per_threadgroup]]) {
    const uint row = group.z, slot = group.y, h = p.hidden_size;
    const uint mid = p.intermediate_size, shared = p.shared_intermediate_size, stride = max(mid, shared);
    const bool is_shared = slot == p.top_k;
    if (row >= p.rows || slot > p.top_k || h == 0 || h % (is_shared ? 64u : 128u) != 0) return;
    const uint width = is_shared ? shared : mid;
    const uint col = group.x * simd_count + sg;
    device half* dst = inter_out + (ulong(row) * (ulong(p.top_k) + 1) + slot) * stride;
    device const float* x = hidden + ulong(row) * h;
    alignas(16) threadgroup float cache[moe_max_hidden];
    threadgroup int expert;
    const bool cached = h <= moe_max_hidden;
    if (group.x * simd_count < width || (is_shared && group.x == 0)) {
        if (tid == 0 && !is_shared) expert = topk_indices[ulong(row) * p.top_k + slot];
        if (cached) q4_cache_input(cache, x, h, tid, simd_count * 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (is_shared && group.x == 0 && sg == 0) {
            const float gate = cached ? q4_dot<64>(cache, shared_gate_proj_q4_g64, nullptr, h, lane).x
                                      : q4_dot<64>(x, shared_gate_proj_q4_g64, nullptr, h, lane).x;
            if (lane == 0) shared_weight_out[row] = qwen_sigmoid<true>(gate);
        }
        if (col < width) {
            float2 gu = 0.0f;
            if (is_shared) {
                const ulong offset = ulong(col) * q4_row_bytes<64>(h);
                device const uchar* g = shared_gate_q4_g64 + offset;
                device const uchar* u = shared_up_q4_g64 + offset;
                if (h == 2048 && ((reinterpret_cast<ulong>(g) | reinterpret_cast<ulong>(u)) & 15ul) == 0)
                    gu = q4_dot_words<64, 4, true>(cache, g, u, 2048, lane);
                else if (cached) gu = q4_dot<64, true, true>(cache, g, u, h, lane);
                else gu = q4_dot<64, true, true>(x, g, u, h, lane);
            } else if (expert >= 0 && uint(expert) < p.num_experts) {
                const uint bytes = q4_row_bytes<128>(h);
                device const uchar* g = experts_gate_up_q4_g128 + (ulong(expert) * 2 * mid + col) * bytes;
                device const uchar* u = g + ulong(mid) * bytes;
                if (h == 2048 && (reinterpret_cast<ulong>(g) & 15ul) == 0)
                    gu = q4_dot_words<128, 4, true>(cache, g, u, 2048, lane);
                else if (cached) gu = q4_dot<128, true, true>(cache, g, u, h, lane);
                else gu = q4_dot<128, true, true>(x, g, u, h, lane);
            }
            if (lane == 0) dst[col] = half(moe_swiglu(gu.x, gu.y));
            return;
        }
    }
    if (lane == 0 && col < stride) dst[col] = half(0.0f);
}

namespace {
constant constexpr uint moe_q4_inter_cache = (moe_max_topk + 1) * moe_max_intermediate;

struct Q4Route { int expert; uint slot; float weight; };

// Only for top_k beyond the model's eight cached routes. Select the next
// (expert, slot) without imposing a shape limit or allocating more SRAM.
inline Q4Route q4_next_route(device const int* ids, device const float* weights,
                             uint count, Q4Route prev) {
    Q4Route next = {0, count, 0.0f};
    for (uint slot = 0; slot < count; ++slot) {
        const int expert = ids[slot];
        if (expert < prev.expert || (expert == prev.expert && slot <= prev.slot)) continue;
        if (next.slot == count || expert < next.expert) next = {expert, slot, 0.0f};
    }
    if (next.slot != count) next.weight = weights[next.slot];
    return next;
}
} // namespace

// Grid [ceil(H / SIMD groups), rows]. At aligned K=512 two rows share a SIMD,
// so excess groups exit before staging. The sorted route table preserves the
// reference's expert order for FP32 accumulation over the FP16 activations.
kernel void moe_q4_down_reduce_kernel(constant MoEParams& p [[buffer(0)]],
                                       device const half* inter_in [[buffer(1)]],
                                       device const int* topk_indices [[buffer(2)]],
                                       device const float* topk_weights [[buffer(3)]],
                                       device const float* shared_weight [[buffer(4)]],
                                       device const uchar* experts_down_q4_g128 [[buffer(5)]],
                                       device const uchar* shared_down_q4_g64 [[buffer(6)]],
                                       device float* output [[buffer(7)]],
                                       device const float* inject_weights [[buffer(8)]],
                                       uint2 group [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]],
                                       uint sg [[simdgroup_index_in_threadgroup]],
                                       uint simd_count [[simdgroups_per_threadgroup]]) {
    const uint row = group.y, h = p.hidden_size;
    const uint mid = p.intermediate_size, shared = p.shared_intermediate_size, stride = max(mid, shared);
    if (row >= p.rows || shared == 0 || shared % 64 != 0 ||
        (p.top_k != 0 && (mid == 0 || mid % 128 != 0))) return;
    const ulong weight_addr = reinterpret_cast<ulong>(experts_down_q4_g128) |
                              reinterpret_cast<ulong>(shared_down_q4_g64);
    const bool split = p.top_k <= moe_max_topk && mid == 512 && shared == 512 && (weight_addr & 15ul) == 0;
    const ulong base_col = ulong(group.x) * simd_count * (split ? 2 : 1);
    if (base_col >= h) return;
    const ulong col = base_col + (split ? 2 * sg + lane / 16 : sg);
    const ulong slots = ulong(p.top_k) + 1;
    device const half* x = inter_in + ulong(row) * slots * stride;
    device const int* ids = topk_indices + ulong(row) * p.top_k;
    device const float* weights = topk_weights + ulong(row) * p.top_k;
    const bool cached = slots * stride <= moe_q4_inter_cache;
    const bool cache_routes = p.top_k <= moe_max_topk;
    alignas(16) threadgroup half inter_tg[moe_q4_inter_cache];
    threadgroup Q4Route routes[moe_max_topk];
    threadgroup uint valid_routes;
    threadgroup float shared_scale;
    if (cached && shared == mid && stride % 256 == 0) {
        // The swizzle repeats every 256 elements, so the usual 512-wide slots
        // can be staged as one contiguous slab without per-vector slot math.
        q4_cache_input(inter_tg, x, uint(slots) * stride, tid, simd_count * 32);
    } else if (cached) {
        // Swizzle within each slot and avoid reading unused slot padding.
        auto dst = reinterpret_cast<threadgroup half4*>(inter_tg);
        auto src = reinterpret_cast<device const packed_half4*>(x);
        const uint vecs = stride / 4;
        for (uint i = tid; i < uint(slots) * vecs; i += simd_count * 32) {
            const uint slot = i / vecs, v = i % vecs;
            if (v < (slot == p.top_k ? shared : mid) / 4) dst[slot * vecs + q4_cache_index(v)] = half4(src[i]);
        }
    }
    if (tid == 0) {
        shared_scale = shared_weight[row];
        if (cache_routes) {
            uint count = 0;
            for (uint r = 0; r < p.top_k; ++r) {
                const int expert = ids[r];
                if (expert < 0 || uint(expert) >= p.num_experts) continue;
                const Q4Route route = {expert, r, weights[r]};
                uint i = count++;
                for (; i != 0 && routes[i - 1].expert > route.expert; --i) routes[i] = routes[i - 1];
                routes[i] = route;
            }
            valid_routes = count;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (col >= h) return;

    float sum = 0.0f;
    if (split) {
        // Sixteen uint4s cover one row at K=512. Two adjacent rows share
        // each SIMD and the threadgroup's staged activation slab.
        #pragma clang loop unroll_count(8)
        for (uint r = 0; r < valid_routes; ++r) {
            const Q4Route route = routes[r];
            device const uchar* w = experts_down_q4_g128 + (ulong(route.expert) * h + col) * q4_row_bytes<128>(512);
            const float value = q4_dot_words<128, 4, false, 16, 1, false>(inter_tg + route.slot * 512, w, nullptr, 512, lane).x;
            sum = fma(route.weight, value, sum);
        }
        device const uchar* w = shared_down_q4_g64 + col * q4_row_bytes<64>(512);
        const float y = q4_dot_words<64, 4, false, 16, 1, false>(inter_tg + p.top_k * 512, w, nullptr, 512, lane).x;
        // Route weights are uniform across each 16-lane row. Reduce the
        // weighted FP32 partials once after adding the shared expert.
        sum = q4_sum<16>(fma(shared_scale, y, sum));
    } else {
        const uint down_bytes = q4_row_bytes<128>(mid);
        Q4Route route = {-1, 0, 0.0f};
        const uint count = cache_routes ? valid_routes : p.top_k;
        for (uint r = 0; r < count; ++r) {
            route = cache_routes ? routes[r] : q4_next_route(ids, weights, count, route);
            if (route.slot == p.top_k) break;
            if (route.expert < 0 || uint(route.expert) >= p.num_experts) continue;
            device const uchar* w = experts_down_q4_g128 + (ulong(route.expert) * h + col) * down_bytes;
            const ulong offset = ulong(route.slot) * stride;
            const float value = cached ? q4_dot<128, false, true>(inter_tg + offset, w, nullptr, mid, lane).x
                                       : q4_dot<128, false, true>(x + offset, w, nullptr, mid, lane).x;
            if (lane == 0) sum = fma(route.weight, value, sum);
        }
        device const uchar* w = shared_down_q4_g64 + ulong(col) * q4_row_bytes<64>(shared);
        const ulong offset = ulong(p.top_k) * stride;
        const float y = cached ? q4_dot<64, false, true>(inter_tg + offset, w, nullptr, shared, lane).x
                               : q4_dot<64, false, true>(x + offset, w, nullptr, shared, lane).x;
        if (lane == 0) sum = fma(shared_scale, y, sum);
    }
    if ((split ? lane % 16 : lane) == 0) {
        if ((p.reserved & 1u) == 0) {
            output[ulong(row) * h + col] = sum;
        } else {
            #pragma clang loop unroll(full)
            for (uint s = 0; s < 4; ++s) {
                const ulong stream = ulong(row) * 4 + s, j = stream * h + col;
                output[j] = fma(inject_weights[stream], sum, output[j]);
            }
        }
    }
}

// Grid [ceil(N / SIMD groups), rows]; packed weights plus metadata are read
// once per dot. Unlike the MoE down path, this always prefers uint4 at K=512.
kernel void q4_bw_bench_kernel(constant LmHeadParams& p [[buffer(0)]],
                                device const float* input [[buffer(1)]],
                                device const uchar* weights [[buffer(2)]],
                                device float* output [[buffer(3)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]],
                                uint simd_count [[simdgroups_per_threadgroup]]) {
    const uint row = group.y, k = p.hidden_size, col = group.x * simd_count + sg;
    if (row >= p.rows || k == 0 || k % 128 != 0) return;
    device const float* x = input + (ulong(p.first_row) + row) * k;
    if (k == 512 && (reinterpret_cast<ulong>(weights) & 15ul) == 0) {
        // Sixteen uint4s fill one short row. Split the SIMD into two 16-lane
        // reductions to keep both halves busy; surplus grid groups exit here.
        const ulong j = 2 * ulong(col) + lane / 16;
        if (j < p.vocab_size) {
            device const uchar* w = weights + j * q4_row_bytes<128>(512);
            const float y = q4_dot_words<128, 4, false, 16>(x, w, nullptr, 512, lane).x;
            if (lane % 16 == 0) output[ulong(row) * p.vocab_size + j] = y;
        }
        return;
    }
    alignas(16) threadgroup float cache[moe_max_hidden];
    const bool cached = k > 512 && k <= moe_max_hidden;
    if (cached) {
        q4_cache_input(cache, x, k, tid, simd_count * 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (col >= p.vocab_size) return;
    device const uchar* w = weights + ulong(col) * q4_row_bytes<128>(k);
    const float y = cached ? q4_dot<128>(cache, w, nullptr, k, lane).x : q4_dot<128>(x, w, nullptr, k, lane).x;
    if (lane == 0) output[ulong(row) * p.vocab_size + col] = y;
}

// ============================================================================
// P2.2 + P2.5 + P2.1 + C9 Optimized MoE v2 Kernels (Zero-TG-Copy)
// ============================================================================

// P2.2 + P2.5: Zero-TG-copy 2-SwiGLU-pairs/SIMD MoE gate/up + optional fused Top-K router prologue.
// Drops the 8 KB cache[2048] TG copy (reads hidden[H] via L1/L2), uses 4-row quad Q4 dots
// (Unroll=2, shared activation reads & x_sum), supports both interleaved [E, I, 2, H]
// (moe_flag_interleaved_gate_up) and legacy [E, 2*I, H] layouts, and optionally runs
// inline 256-thread Top-K selection from router_logits (moe_flag_fuse_router_topk) with
// TG (0, 0, row) persisting topk_indices & topk_weights for moe_down_v2.
// Buffers:
//   0: constant MoEParams& p                    (flags in reserved: moe_flag_interleaved_gate_up, moe_flag_fuse_router_topk)
//   1: device const float* hidden               ([rows, H])
//   2: device const float* router_logits        ([rows, num_experts]; read when moe_flag_fuse_router_topk is set, else unused)
//   3: device int* topk_indices                 ([rows, top_k]; written by TG (0,0,row) when fused router set, else read)
//   4: device float* topk_weights               ([rows, top_k]; written by TG (0,0,row) when fused router set, else unused)
//   5: device const uchar* experts_gate_up_q4_g128 ([E, I, 2, H] if interleaved flag set, else [E, 2*I, H])
//   6: device const uchar* shared_gate_q4_g64   ([shared_I, H])
//   7: device const uchar* shared_up_q4_g64     ([shared_I, H])
//   8: device const uchar* shared_gate_proj_q4_g64 ([1, H])
//   9: device half* inter_out                   ([rows, top_k + 1, max(I, shared_I)])
//  10: device float* shared_weight_out          ([rows])
// Grid: {ceil_div(max(p.intermediate_size, p.shared_intermediate_size), 2 * simd_count), p.top_k + 1, p.rows}
// Threadgroup: {256} (8 SIMDs/TG, 1 thread/expert for inline Top-K; also supports {128} = 4 SIMDs/TG)
kernel void moe_q4_gate_up_swiglu_v2_kernel(constant MoEParams& p [[buffer(0)]],
                                            device const float* hidden [[buffer(1)]],
                                            device const float* router_logits [[buffer(2)]],
                                            device int* topk_indices [[buffer(3)]],
                                            device float* topk_weights [[buffer(4)]],
                                            device const uchar* experts_gate_up_q4_g128 [[buffer(5)]],
                                            device const uchar* shared_gate_q4_g64 [[buffer(6)]],
                                            device const uchar* shared_up_q4_g64 [[buffer(7)]],
                                            device const uchar* shared_gate_proj_q4_g64 [[buffer(8)]],
                                            device half* inter_out [[buffer(9)]],
                                            device float* shared_weight_out [[buffer(10)]],
                                            uint3 group [[threadgroup_position_in_grid]],
                                            uint lane [[thread_index_in_simdgroup]],
                                            uint sg [[simdgroup_index_in_threadgroup]],
                                            uint simd_count [[simdgroups_per_threadgroup]]) {
    const uint row = group.z, slot = group.y, h = p.hidden_size;
    const uint mid = p.intermediate_size, shared = p.shared_intermediate_size, stride = max(mid, shared);
    const bool is_shared = slot == p.top_k;
    if (row >= p.rows || slot > p.top_k || h == 0 || h % (is_shared ? 64u : 128u) != 0) return;

    const bool fuse_router = (p.reserved & moe_flag_fuse_router_topk) != 0;
    const bool interleaved = (p.reserved & moe_flag_interleaved_gate_up) != 0;

    // 544 bytes TG SRAM only (vs 8,192 B cache[2048] in v1).
    threadgroup float candidates[8][8];
    threadgroup uint experts_tg[8][8];
    threadgroup float partial[8];

    int expert = -1;
    if (!is_shared) {
        if (fuse_router) {
            if (p.top_k == 0 || p.top_k > moe_max_topk || p.num_experts == 0 ||
                p.num_experts > moe_max_experts || p.top_k > p.num_experts) return;
            const bool need_weights = (group.x == 0 && slot == 0);
            // Non-persisting TGs only need up to slot+1 (avg 4.5 vs 8; 1 for slot 0!).
            const uint k_need = need_weights ? p.top_k : (slot + 1u);
            const uint num_chunks = (p.num_experts + 31u) / 32u;
            device const float* row_logits = router_logits + ulong(row) * p.num_experts;
            for (uint chunk = sg; chunk < num_chunks; chunk += simd_count) {
                const uint idx0 = chunk * 32u + lane;
                const float score = idx0 < p.num_experts ? row_logits[idx0] : -INFINITY;
                uint index = idx0 < p.num_experts ? idx0 : ~0u;
                float value = score;
                for (uint i = 0; i < k_need; ++i) {
                    const float best = simd_max(value);
                    const uint exp_id = simd_min(value == best ? index : ~0u);
                    if (lane == 0) { candidates[chunk][i] = best; experts_tg[chunk][i] = exp_id; }
                    if (index == exp_id) { value = -INFINITY; index = ~0u; }
                    if (need_weights && i == 0 && p.norm_topk_prob == 0) {
                        const float mass = simd_sum(best == -INFINITY ? 0.0f : exp(score - best));
                        if (lane == 0) partial[chunk] = mass;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // Every SIMD runs the tiny k_need-step merge locally in lanes 0..num_chunks-1,
            // eliminating the second threadgroup_barrier completely!
            uint next = 0u, selected = ~0u;
            float local_mass = 0.0f;
            const float first = (need_weights && sg == 0)
                ? simd_max(lane < num_chunks ? candidates[lane][0] : -INFINITY) : 0.0f;
            for (uint i = 0; i < k_need; ++i) {
                const bool valid = lane < num_chunks && next < k_need;
                const float v = valid ? candidates[lane][next] : -INFINITY;
                const uint id = valid ? experts_tg[lane][next] : ~0u;
                const float best = simd_max(v);
                const uint winner = simd_min(v == best ? id : ~0u);
                if (id == winner && v == best) ++next;
                if (i == slot) expert = int(winner);
                if (need_weights && sg == 0 && lane == i) {
                    selected = winner;
                    local_mass = (best == -INFINITY) ? 0.0f : exp(best - first);
                }
            }
            if (need_weights && sg == 0) {
                float denom_term = 0.0f;
                if (p.norm_topk_prob != 0) {
                    denom_term = lane < p.top_k ? local_mass : 0.0f;
                } else if (lane < num_chunks) {
                    const float c0 = candidates[lane][0];
                    denom_term = c0 == -INFINITY ? 0.0f : partial[lane] * exp(c0 - first);
                }
                const float denom = simd_sum(denom_term);
                if (lane < p.top_k) {
                    const ulong offset = ulong(row) * p.top_k + lane;
                    topk_indices[offset] = int(selected);
                    topk_weights[offset] = local_mass / denom;
                }
            }
        } else {
            expert = topk_indices[ulong(row) * p.top_k + slot];
        }
    }

    device const float* x = hidden + ulong(row) * h;
    const bool x_aligned = (reinterpret_cast<ulong>(x) & 15ul) == 0ul;
    device half* dst = inter_out + (ulong(row) * (ulong(p.top_k) + 1ul) + slot) * stride;
    const uint width = is_shared ? shared : mid;
    const uint col0 = 2u * (group.x * simd_count + sg);
    const uint col1 = col0 + 1u;

    if (is_shared && group.x == 0 && sg == 0) {
        const float gate = (h == 2048u && x_aligned && (reinterpret_cast<ulong>(shared_gate_proj_q4_g64) & 15ul) == 0)
            ? q4_dot_words<64, 4, false, 32, 2>(AlignedFloatIn{reinterpret_cast<device const float4*>(x)},
                                                shared_gate_proj_q4_g64, nullptr, 2048u, lane).x
            : q4_dot_fallback<64>(x, shared_gate_proj_q4_g64, h, lane);
        if (lane == 0) shared_weight_out[row] = qwen_sigmoid<true>(gate);
    }

    if (col0 < width) {
        const bool has_col1 = col1 < width;
        float2 gu0 = 0.0f, gu1 = 0.0f;
        if (is_shared) {
            const uint bytes = q4_row_bytes<64>(h);
            device const uchar* g0 = shared_gate_q4_g64 + ulong(col0) * bytes;
            device const uchar* u0 = shared_up_q4_g64 + ulong(col0) * bytes;
            if (has_col1) {
                device const uchar* g1 = g0 + bytes;
                device const uchar* u1 = u0 + bytes;
                const ulong addr = reinterpret_cast<ulong>(g0) | reinterpret_cast<ulong>(u0) |
                                   reinterpret_cast<ulong>(g1) | reinterpret_cast<ulong>(u1);
                if (h == 2048u && x_aligned && (addr & 15ul) == 0) {
                    const float4 q = q4_dot_quad_words<64, 2>(AlignedFloatIn{reinterpret_cast<device const float4*>(x)},
                                                              g0, u0, g1, u1, 2048u, lane);
                    gu0 = q.xy;
                    gu1 = q.zw;
                } else {
                    gu0 = float2(q4_dot_fallback<64>(x, g0, h, lane), q4_dot_fallback<64>(x, u0, h, lane));
                    gu1 = float2(q4_dot_fallback<64>(x, g1, h, lane), q4_dot_fallback<64>(x, u1, h, lane));
                }
            } else {
                gu0 = float2(q4_dot_fallback<64>(x, g0, h, lane), q4_dot_fallback<64>(x, u0, h, lane));
            }
        } else if (expert >= 0 && uint(expert) < p.num_experts) {
            const uint bytes = q4_row_bytes<128>(h);
            device const uchar* base_e = experts_gate_up_q4_g128 + ulong(expert) * (2ul * mid) * bytes;
            device const uchar* g0 = interleaved ? base_e + ulong(2u * col0) * bytes
                                                 : base_e + ulong(col0) * bytes;
            device const uchar* u0 = interleaved ? g0 + bytes
                                                 : g0 + ulong(mid) * bytes;
            if (has_col1) {
                device const uchar* g1 = interleaved ? g0 + 2ul * bytes : g0 + bytes;
                device const uchar* u1 = interleaved ? g0 + 3ul * bytes : u0 + bytes;
                const ulong addr = reinterpret_cast<ulong>(g0) | reinterpret_cast<ulong>(u0) |
                                   reinterpret_cast<ulong>(g1) | reinterpret_cast<ulong>(u1);
                if (h == 2048u && x_aligned && (addr & 15ul) == 0) {
                    const float4 q = q4_dot_quad_words<128, 2>(AlignedFloatIn{reinterpret_cast<device const float4*>(x)},
                                                               g0, u0, g1, u1, 2048u, lane);
                    gu0 = q.xy;
                    gu1 = q.zw;
                } else {
                    gu0 = float2(q4_dot_fallback<128>(x, g0, h, lane), q4_dot_fallback<128>(x, u0, h, lane));
                    gu1 = float2(q4_dot_fallback<128>(x, g1, h, lane), q4_dot_fallback<128>(x, u1, h, lane));
                }
            } else {
                gu0 = float2(q4_dot_fallback<128>(x, g0, h, lane), q4_dot_fallback<128>(x, u0, h, lane));
            }
        }
        if (lane == 0) {
            dst[col0] = half(moe_swiglu(gu0.x, gu0.y));
            if (has_col1) dst[col1] = half(moe_swiglu(gu1.x, gu1.y));
            else if (col1 < stride) dst[col1] = half(0.0f);
        }
        return;
    }
    if (lane == 0) {
        if (col0 < stride) dst[col0] = half(0.0f);
        if (col1 < stride) dst[col1] = half(0.0f);
    }
}

// P2.2 + P2.1 + C9: Zero-TG-copy 4-expert software-pipelined MoE down + optional HC inject & stream_sq.
// Drops the 9 KB inter_tg[4608] TG copy (reads L1/L2-hot inter_in directly via aligned half4 loads),
// always processes 2 output columns/SIMD so host grid ceil_div(H, 2 * simd_count) has ZERO dead
// threadgroups (fixes C9), specializes valid_routes == 8 at K=512 with a low-register 4-deep
// software-pipelined uint4 loader for maximum LPDDR5X MLP in exact ascending expert-ID order, and
// optionally fuses HC inject + stream_sq[4] atomics.
// Buffers:
//   0: constant MoEParams& p                    (flags in reserved: moe_flag_fuse_hc_inject, moe_flag_accum_stream_sq)
//   1: device const half* inter_in              ([rows, top_k + 1, max(I, shared_I)])
//   2: device const int* topk_indices           ([rows, top_k])
//   3: device const float* topk_weights         ([rows, top_k])
//   4: device const float* shared_weight        ([rows])
//   5: device const uchar* experts_down_q4_g128 ([E, H, q4_g128_row_bytes(I)])
//   6: device const uchar* shared_down_q4_g64   ([H, q4_g64_row_bytes(shared_I)])
//   7: device float* output                     ([rows, H], or [rows, 4, H] when moe_flag_fuse_hc_inject is set)
//   8: device const float* inject_weights       ([rows, 4]; read when moe_flag_fuse_hc_inject is set)
//   9: device atomic_float* stream_sq_out       ([rows, 4]; accumulated when moe_flag_fuse_hc_inject & moe_flag_accum_stream_sq; MUST be zeroed prior to launch)
// Grid: {ceil_div(p.hidden_size, 2 * simd_count), p.rows}
// Threadgroup: {64} (2 SIMDs/TG, recommended -> Grid={512, rows} for H=2048) or {128} (4 SIMDs/TG)
kernel void moe_q4_down_reduce_v2_kernel(constant MoEParams& p [[buffer(0)]],
                                         device const half* inter_in [[buffer(1)]],
                                         device const int* topk_indices [[buffer(2)]],
                                         device const float* topk_weights [[buffer(3)]],
                                         device const float* shared_weight [[buffer(4)]],
                                         device const uchar* experts_down_q4_g128 [[buffer(5)]],
                                         device const uchar* shared_down_q4_g64 [[buffer(6)]],
                                         device float* output [[buffer(7)]],
                                         device const float* inject_weights [[buffer(8)]],
                                         device atomic_float* stream_sq_out [[buffer(9)]],
                                         uint2 group [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]],
                                         uint lane [[thread_index_in_simdgroup]],
                                         uint sg [[simdgroup_index_in_threadgroup]],
                                         uint simd_count [[simdgroups_per_threadgroup]]) {
    const uint row = group.y, h = p.hidden_size;
    const uint mid = p.intermediate_size, shared = p.shared_intermediate_size, stride = max(mid, shared);
    if (row >= p.rows || shared == 0 || shared % 64 != 0 ||
        (p.top_k != 0 && (mid == 0 || mid % 128 != 0))) return;

    const ulong base_col = ulong(group.x) * simd_count * 2ul;
    if (base_col >= h) return;

    const ulong weight_addr = reinterpret_cast<ulong>(experts_down_q4_g128) |
                              reinterpret_cast<ulong>(shared_down_q4_g64);
    const bool split = p.top_k <= moe_max_topk && mid == 512u && shared == 512u && (weight_addr & 15ul) == 0;
    const bool cache_routes = p.top_k <= moe_max_topk;
    const ulong slots = ulong(p.top_k) + 1ul;
    device const half* x = inter_in + ulong(row) * slots * stride;
    const bool x_aligned = (reinterpret_cast<ulong>(x) & 7ul) == 0ul;
    device const int* ids = topk_indices + ulong(row) * p.top_k;
    device const float* weights = topk_weights + ulong(row) * p.top_k;

    threadgroup Q4Route routes[moe_max_topk];
    threadgroup uint valid_routes;
    threadgroup float shared_scale;
    threadgroup float sq_tg[32 * 4];

    if (tid == 0) {
        shared_scale = shared_weight[row];
        if (cache_routes) {
            uint count = 0u;
            for (uint r = 0; r < p.top_k; ++r) {
                const int expert = ids[r];
                if (expert < 0 || uint(expert) >= p.num_experts) continue;
                const Q4Route route = {expert, r, weights[r]};
                uint i = count++;
                for (; i != 0 && routes[i - 1].expert > route.expert; --i) routes[i] = routes[i - 1];
                routes[i] = route;
            }
            valid_routes = count;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint col0 = uint(base_col) + 2u * sg;
    const uint col1 = col0 + 1u;
    float y0 = 0.0f, y1 = 0.0f;

    if (split) {
        const uint col = col0 + (lane >> 4);
        const uint lane16 = lane & 15u;
        const uint grp128 = lane16 >> 2;
        const uint grp64 = lane16 >> 1;
        const uint vec_base = lane16 * 8u;
        float sum = 0.0f;
        if (col < h) {
            constexpr ulong dn_stride = 272ul; // q4_row_bytes<128>(512)
            constexpr ulong sh_stride = 288ul; // q4_row_bytes<64>(512)
            const ulong expert_stride = ulong(h) * dn_stride;
            device const uchar* dn_base = experts_down_q4_g128 + ulong(col) * dn_stride;
            device const uchar* ws = shared_down_q4_g64 + ulong(col) * sh_stride;
            const uint vr = valid_routes;
            if (vr == 8u && x_aligned) {
                // Zero-spill compile-time-unrolled 4-expert software-pipelined loader:
                // keeps 4 random DRAM uint4+half2 gathers in flight simultaneously while reading
                // routes[] on demand from TG SRAM (avoiding holding 8 pointers/routes in registers).
                auto x_slot = [&](uint sl) {
                    return AlignedHalfIn{reinterpret_cast<device const half4*>(x + ulong(sl) * 512u)};
                };
                device const uchar* w = dn_base + ulong(routes[0].expert) * expert_stride;
                uint4 p0 = reinterpret_cast<device const uint4*>(w)[lane16];
                half2 h0 = reinterpret_cast<device const half2*>(w + 256)[grp128];

                w = dn_base + ulong(routes[1].expert) * expert_stride;
                uint4 p1 = reinterpret_cast<device const uint4*>(w)[lane16];
                half2 h1 = reinterpret_cast<device const half2*>(w + 256)[grp128];

                w = dn_base + ulong(routes[2].expert) * expert_stride;
                uint4 p2 = reinterpret_cast<device const uint4*>(w)[lane16];
                half2 h2 = reinterpret_cast<device const half2*>(w + 256)[grp128];

                w = dn_base + ulong(routes[3].expert) * expert_stride;
                uint4 p3 = reinterpret_cast<device const uint4*>(w)[lane16];
                half2 h3 = reinterpret_cast<device const half2*>(w + 256)[grp128];

                sum = fma(routes[0].weight, q4_dot_uint4_preloaded(x_slot(routes[0].slot), vec_base, p0, float2(h0)), sum);
                w = dn_base + ulong(routes[4].expert) * expert_stride;
                p0 = reinterpret_cast<device const uint4*>(w)[lane16];
                h0 = reinterpret_cast<device const half2*>(w + 256)[grp128];

                sum = fma(routes[1].weight, q4_dot_uint4_preloaded(x_slot(routes[1].slot), vec_base, p1, float2(h1)), sum);
                w = dn_base + ulong(routes[5].expert) * expert_stride;
                p1 = reinterpret_cast<device const uint4*>(w)[lane16];
                h1 = reinterpret_cast<device const half2*>(w + 256)[grp128];

                sum = fma(routes[2].weight, q4_dot_uint4_preloaded(x_slot(routes[2].slot), vec_base, p2, float2(h2)), sum);
                w = dn_base + ulong(routes[6].expert) * expert_stride;
                p2 = reinterpret_cast<device const uint4*>(w)[lane16];
                h2 = reinterpret_cast<device const half2*>(w + 256)[grp128];

                sum = fma(routes[3].weight, q4_dot_uint4_preloaded(x_slot(routes[3].slot), vec_base, p3, float2(h3)), sum);
                w = dn_base + ulong(routes[7].expert) * expert_stride;
                p3 = reinterpret_cast<device const uint4*>(w)[lane16];
                h3 = reinterpret_cast<device const half2*>(w + 256)[grp128];

                sum = fma(routes[4].weight, q4_dot_uint4_preloaded(x_slot(routes[4].slot), vec_base, p0, float2(h0)), sum);
                const uint4 ps = reinterpret_cast<device const uint4*>(ws)[lane16];
                const half2 hs = reinterpret_cast<device const half2*>(ws + 256)[grp64];

                sum = fma(routes[5].weight, q4_dot_uint4_preloaded(x_slot(routes[5].slot), vec_base, p1, float2(h1)), sum);
                sum = fma(routes[6].weight, q4_dot_uint4_preloaded(x_slot(routes[6].slot), vec_base, p2, float2(h2)), sum);
                sum = fma(routes[7].weight, q4_dot_uint4_preloaded(x_slot(routes[7].slot), vec_base, p3, float2(h3)), sum);
                sum = fma(shared_scale, q4_dot_uint4_preloaded(x_slot(p.top_k), vec_base, ps, float2(hs)), sum);
            } else {
                for (uint r = 0; r < vr; ++r) {
                    const Q4Route route = routes[r];
                    device const uchar* w = dn_base + ulong(route.expert) * expert_stride;
                    const uint4 pk = reinterpret_cast<device const uint4*>(w)[lane16];
                    const float2 sb = float2(reinterpret_cast<device const half2*>(w + 256)[grp128]);
                    sum = fma(route.weight, q4_dot_uint4_preloaded(x + ulong(route.slot) * 512u, vec_base, pk, sb), sum);
                }
                const uint4 ps = reinterpret_cast<device const uint4*>(ws)[lane16];
                const float2 sbs = float2(reinterpret_cast<device const half2*>(ws + 256)[grp64]);
                sum = fma(shared_scale, q4_dot_uint4_preloaded(x + ulong(p.top_k) * 512u, vec_base, ps, sbs), sum);
            }
            sum = q4_sum<16>(sum);
        }
        y0 = simd_broadcast(sum, 0);
        y1 = simd_broadcast(sum, 16);
    } else {
        const uint down_bytes = q4_row_bytes<128>(mid);
        const uint sh_bytes = q4_row_bytes<64>(shared);
        const uint count = cache_routes ? valid_routes : p.top_k;
        for (uint d = 0; d < 2; ++d) {
            const uint col = col0 + d;
            if (col >= h) continue;
            float sum = 0.0f;
            Q4Route route = {-1, 0, 0.0f};
            for (uint r = 0; r < count; ++r) {
                route = cache_routes ? routes[r] : q4_next_route(ids, weights, count, route);
                if (route.slot == p.top_k) break;
                if (route.expert < 0 || uint(route.expert) >= p.num_experts) continue;
                device const uchar* w = experts_down_q4_g128 + (ulong(route.expert) * h + col) * down_bytes;
                const float value = q4_dot_fallback<128>(x + ulong(route.slot) * stride, w, mid, lane);
                if (lane == 0) sum = fma(route.weight, value, sum);
            }
            device const uchar* ws = shared_down_q4_g64 + ulong(col) * sh_bytes;
            const float y = q4_dot_fallback<64>(x + ulong(p.top_k) * stride, ws, shared, lane);
            if (lane == 0) sum = fma(shared_scale, y, sum);
            const float bsum = simd_broadcast(sum, 0);
            if (d == 0) y0 = bsum;
            else y1 = bsum;
        }
    }

    const bool fuse_inject = (p.reserved & moe_flag_fuse_hc_inject) != 0;
    const bool accum_sq = fuse_inject && (p.reserved & moe_flag_accum_stream_sq) != 0;
    if (accum_sq) {
        hc_inject_sq_2col(output, inject_weights, stream_sq_out, sq_tg,
                          row, h, col0, col1, y0, y1, lane, sg, simd_count);
    } else if (fuse_inject) {
        if (lane < 4 && col0 < h) {
            const ulong stream = ulong(row) * 4u + lane;
            const float inj = inject_weights[stream];
            const ulong off0 = stream * h + col0;
            output[off0] = fma(inj, y0, output[off0]);
            if (col1 < h) output[off0 + 1] = fma(inj, y1, output[off0 + 1]);
        }
    } else {
        if (lane == 0 && col0 < h) {
            output[ulong(row) * h + col0] = y0;
            if (col1 < h) output[ulong(row) * h + col1] = y1;
        }
    }
}

// ============================================================================
// Part C (P4): Unique-Expert Deduplicated Batched M=1..8 MoE Verification
// ============================================================================
namespace {
constant constexpr uint moe_max_batch = 8;
constant constexpr uint moe_max_unique = moe_max_topk * moe_max_batch; // 64

template <uint M, bool Compact = false>
inline void moe_router_proj_batch_chunk(constant MoEParams& p,
                                        device const float* hidden,
                                        device const half* router_w,
                                        device float* router_logits,
                                        uint base_row, uint e0, uint e1, uint lane) {
    const uint h = p.hidden_size, ne = p.num_experts;
    const bool has_e1 = e1 < ne;
    device const float* x_base = hidden + ulong(base_row) * h;
    device const half* r0 = router_w + ulong(e0) * h;
    device const half* r1 = has_e1 ? (router_w + ulong(e1) * h) : r0;

    const bool vec4_ok = ((h & 3u) == 0u) &&
                         (((reinterpret_cast<ulong>(x_base) | ulong(h * 4u)) & 15ul) == 0ul) &&
                         (((reinterpret_cast<ulong>(r0) | reinterpret_cast<ulong>(r1)) & 7ul) == 0ul);
    float s0[M], s1[M];
    if (vec4_ok) {
        const uint hv = h / 4u;
        auto x4 = reinterpret_cast<device const float4*>(x_base);
        auto w0 = reinterpret_cast<device const half4*>(r0);
        auto w1 = reinterpret_cast<device const half4*>(r1);
        if constexpr (M <= 4u && !Compact) {
            float4 a0[M], a1[M];
            #pragma clang loop unroll(full)
            for (uint m = 0; m < M; ++m) { a0[m] = 0.0f; a1[m] = 0.0f; }

            #pragma clang loop unroll_count(2)
            for (uint i = lane; i < hv; i += 32u) {
                const float4 fw0 = float4(w0[i]);
                const float4 fw1 = has_e1 ? float4(w1[i]) : float4(0.0f);
                #pragma clang loop unroll(full)
                for (uint m = 0; m < M; ++m) {
                    const float4 xm = x4[ulong(m) * hv + i];
                    a0[m] = fma(xm, fw0, a0[m]);
                    if (has_e1) a1[m] = fma(xm, fw1, a1[m]);
                }
            }
            #pragma clang loop unroll(full)
            for (uint m = 0; m < M; ++m) {
                s0[m] = simd_sum((a0[m].x + a0[m].y) + (a0[m].z + a0[m].w));
                s1[m] = has_e1 ? simd_sum((a1[m].x + a1[m].y) + (a1[m].z + a1[m].w)) : 0.0f;
            }
        } else {
            // Compact float2 accumulators for M=5..8 (<= 32 float regs vs 64 -> zero spill!).
            float2 a0[M], a1[M];
            #pragma clang loop unroll(full)
            for (uint m = 0; m < M; ++m) { a0[m] = 0.0f; a1[m] = 0.0f; }

            #pragma clang loop unroll_count(2)
            for (uint i = lane; i < hv; i += 32u) {
                const float4 fw0 = float4(w0[i]);
                const float4 fw1 = has_e1 ? float4(w1[i]) : float4(0.0f);
                #pragma clang loop unroll(full)
                for (uint m = 0; m < M; ++m) {
                    const float4 xm = x4[ulong(m) * hv + i];
                    a0[m] = fma(xm.xy, fw0.xy, fma(xm.zw, fw0.zw, a0[m]));
                    if (has_e1) a1[m] = fma(xm.xy, fw1.xy, fma(xm.zw, fw1.zw, a1[m]));
                }
            }
            #pragma clang loop unroll(full)
            for (uint m = 0; m < M; ++m) {
                s0[m] = simd_sum(a0[m].x + a0[m].y);
                s1[m] = has_e1 ? simd_sum(a1[m].x + a1[m].y) : 0.0f;
            }
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint m = 0; m < M; ++m) { s0[m] = 0.0f; s1[m] = 0.0f; }
        for (uint j = lane; j < h; j += 32u) {
            const float fw0 = float(r0[j]);
            const float fw1 = has_e1 ? float(r1[j]) : 0.0f;
            #pragma clang loop unroll(full)
            for (uint m = 0; m < M; ++m) {
                const float xm = x_base[ulong(m) * h + j];
                s0[m] = fma(xm, fw0, s0[m]);
                if (has_e1) s1[m] = fma(xm, fw1, s1[m]);
            }
        }
        #pragma clang loop unroll(full)
        for (uint m = 0; m < M; ++m) {
            s0[m] = simd_sum(s0[m]);
            s1[m] = has_e1 ? simd_sum(s1[m]) : 0.0f;
        }
    }
    if (lane == 0) {
        #pragma clang loop unroll(full)
        for (uint m = 0; m < M; ++m) {
            device float* dst = router_logits + ulong(base_row + m) * ne;
            dst[e0] = s0[m];
            if (has_e1) dst[e1] = s1[m];
        }
    }
}

// Compute 1 SwiGLU column (g, u) for M active tokens reading Q4 weights ONCE.
template <uint Group, uint M, typename AlignedBatchT, typename UnalignedBatchT>
inline void moe_gu_1col_batch(AlignedBatchT ax, UnalignedBatchT ux, bool x_aligned,
                              device const uchar* g, device const uchar* u,
                              uint h, uint lane, thread float sw[M]) {
    const ulong addr = reinterpret_cast<ulong>(g) | reinterpret_cast<ulong>(u);
    const bool fast_aligned = (h >= 1024u) && x_aligned && ((addr & 15ul) == 0ul);
    float gv[M], uv[M];
    if (fast_aligned) {
        q4_dot_batch_2row<Group, M, 1>(ax, g, u, h, lane, gv, uv);
    } else {
        q4_dot_batch_fallback<Group, M>(ux, g, h, lane, gv);
        q4_dot_batch_fallback<Group, M>(ux, u, h, lane, uv);
    }
    #pragma clang loop unroll(full)
    for (uint m = 0; m < M; ++m) sw[m] = moe_swiglu(gv[m], uv[m]);
}

template <uint M>
inline void moe_gu_shared_batch(constant MoEParams& p, device const float* hidden,
                                device const uchar* shared_gate_q4_g64,
                                device const uchar* shared_up_q4_g64,
                                device const uchar* shared_gate_proj_q4_g64,
                                device half* inter_out, device float* shared_weight_out,
                                uint col0, uint col1, uint stride, uint group_x, uint sg, uint lane) {
    const uint h = p.hidden_size, shared = p.shared_intermediate_size;
    const bool x_aligned = ((reinterpret_cast<ulong>(hidden) | ulong(h * 4u)) & 15ul) == 0ul;
    const BatchAlignedFloatIn ax{reinterpret_cast<device const float4*>(hidden), h / 4u};
    const BatchUnalignedFloatIn ux{hidden, h};

    if (group_x == 0 && sg == 0) {
        float gate_v[M];
        if (h >= 1024u && x_aligned && (reinterpret_cast<ulong>(shared_gate_proj_q4_g64) & 15ul) == 0ul) {
            q4_dot_batch_1row<64, M, 32, 1, true>(ax, shared_gate_proj_q4_g64, h, lane, gate_v);
        } else {
            q4_dot_batch_fallback<64, M>(ux, shared_gate_proj_q4_g64, h, lane, gate_v);
        }
        if (lane == 0) {
            #pragma clang loop unroll(full)
            for (uint m = 0; m < M; ++m) shared_weight_out[m] = qwen_sigmoid<true>(gate_v[m]);
        }
    }

    const ulong tok_stride = (ulong(p.top_k) + 1ul) * stride;
    const ulong sh_slot_off = ulong(p.top_k) * stride;
    if (col0 < shared) {
        const bool has_col1 = col1 < shared;
        const uint bytes = q4_row_bytes<64>(h);
        device const uchar* g0 = shared_gate_q4_g64 + ulong(col0) * bytes;
        device const uchar* u0 = shared_up_q4_g64 + ulong(col0) * bytes;
        device const uchar* g1 = has_col1 ? (g0 + bytes) : g0;
        device const uchar* u1 = has_col1 ? (u0 + bytes) : u0;

        if constexpr (M == 1) {
            const ulong addr = reinterpret_cast<ulong>(g0) | reinterpret_cast<ulong>(u0) |
                               reinterpret_cast<ulong>(g1) | reinterpret_cast<ulong>(u1);
            if (has_col1 && h == 2048u && x_aligned && (addr & 15ul) == 0ul) {
                const float4 q = q4_dot_quad_words<64, 1>(AlignedFloatIn{reinterpret_cast<device const float4*>(hidden)},
                                                          g0, u0, g1, u1, 2048u, lane);
                if (lane == 0) {
                    device half* dst = inter_out + sh_slot_off;
                    dst[col0] = half(moe_swiglu(q.x, q.y));
                    dst[col1] = half(moe_swiglu(q.z, q.w));
                }
                return;
            }
        }
        // Compute & store col0 FIRST, then col1 (zero live sw0/gv0/uv0 across col1!).
        float sw[M];
        moe_gu_1col_batch<64, M>(ax, ux, x_aligned, g0, u0, h, lane, sw);
        if (lane == 0) {
            #pragma clang loop unroll(full)
            for (uint m = 0; m < M; ++m) {
                inter_out[ulong(m) * tok_stride + sh_slot_off + col0] = half(sw[m]);
            }
        }
        if (has_col1) {
            moe_gu_1col_batch<64, M>(ax, ux, x_aligned, g1, u1, h, lane, sw);
            if (lane == 0) {
                #pragma clang loop unroll(full)
                for (uint m = 0; m < M; ++m) {
                    inter_out[ulong(m) * tok_stride + sh_slot_off + col1] = half(sw[m]);
                }
            }
        } else if (lane == 0 && col1 < stride) {
            #pragma clang loop unroll(full)
            for (uint m = 0; m < M; ++m) {
                inter_out[ulong(m) * tok_stride + sh_slot_off + col1] = half(0.0f);
            }
        }
    } else if (lane == 0) {
        #pragma clang loop unroll(full)
        for (uint m = 0; m < M; ++m) {
            device half* dst = inter_out + ulong(m) * tok_stride + sh_slot_off;
            if (col0 < stride) dst[col0] = half(0.0f);
            if (col1 < stride) dst[col1] = half(0.0f);
        }
    }
}

inline uint q2_g64_row_bytes(uint k) { return (k / 64u) * 20u; }

// Expand all 16 LSB-first affine weights before visiting the active tokens.
inline float4x4 moe_q2_decode_word(uint packed, half2 meta) {
    float4x4 w;
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 4u; ++j) {
        const uint4 codes = (uint4(packed >> (8u * j)) >> uint4(0, 2, 4, 6)) & 3u;
        w[j] = fma(float4(codes), float4(meta.x), float4(meta.y));
    }
    return w;
}

template <typename X>
inline float moe_q2_word_dot(X x, uint vec, float4x4 w) {
    return (dot(q4_input4(x, vec), w[0]) + dot(q4_input4(x, vec + 1u), w[1])) +
           (dot(q4_input4(x, vec + 2u), w[2]) + dot(q4_input4(x, vec + 3u), w[3]));
}

template <uint Cnt, bool Q2>
inline void moe_gu_routed_dedup_batch(constant MoEParams& p, device const float* hidden,
                                      uint expert, thread const uint toks[8], thread const int slots_m[8],
                                      device const uchar* experts_gate_up,
                                      device half* inter_out,
                                      uint col0, uint col1, uint stride, bool interleaved, uint lane) {
    const uint h = p.hidden_size, mid = p.intermediate_size;
    const ulong tok_stride = (ulong(p.top_k) + 1ul) * stride;
    if (col0 >= mid) {
        if (lane == 0) {
            #pragma clang loop unroll(full)
            for (uint a = 0; a < Cnt; ++a) {
                device half* dst = inter_out + ulong(toks[a]) * tok_stride + ulong(uint(slots_m[a])) * stride;
                if (col0 < stride) dst[col0] = half(0.0f);
                if (col1 < stride) dst[col1] = half(0.0f);
            }
        }
        return;
    }

    const bool has_col1 = col1 < mid;
    const bool x_aligned = ((reinterpret_cast<ulong>(hidden) | ulong(h * 4u)) & 15ul) == 0ul;
    const uint bytes = Q2 ? q2_g64_row_bytes(h) : q4_row_bytes<128>(h);
    device const uchar* base_e = experts_gate_up + ulong(expert) * (2ul * mid) * bytes;
    device const uchar* g0 = interleaved ? base_e + ulong(2u * col0) * bytes : base_e + ulong(col0) * bytes;
    device const uchar* u0 = interleaved ? g0 + bytes : g0 + ulong(mid) * bytes;
    device const uchar* g1 = has_col1 ? (interleaved ? g0 + 2ul * bytes : g0 + bytes) : g0;
    device const uchar* u1 = has_col1 ? (interleaved ? g0 + 3ul * bytes : u0 + bytes) : u0;

    if constexpr (Q2) {
        for (uint col = col0; col <= col1 && col < mid; ++col) {
            auto g = col == col0 ? g0 : g1;
            auto u = col == col0 ? u0 : u1;
            auto gm = reinterpret_cast<device const half2*>(g + h / 4u);
            auto um = reinterpret_cast<device const half2*>(u + h / 4u);
            float2 gu[Cnt] = {};
            for (uint i = lane; i < h / 16u; i += 32u) {
                const auto gw = moe_q2_decode_word(reinterpret_cast<device const uint*>(g)[i], gm[i >> 2]);
                const auto uw = moe_q2_decode_word(reinterpret_cast<device const uint*>(u)[i], um[i >> 2]);
                #pragma clang loop unroll(full)
                for (uint m = 0; m < Cnt; ++m) {
                    auto x = hidden + ulong(toks[m]) * h;
                    gu[m] += float2(moe_q2_word_dot(x, 4u * i, gw), moe_q2_word_dot(x, 4u * i, uw));
                }
            }
            #pragma clang loop unroll(full)
            for (uint m = 0; m < Cnt; ++m) {
                const float2 v = simd_sum(gu[m]);
                if (lane == 0) {
                    auto dst = inter_out + ulong(toks[m]) * tok_stride + ulong(uint(slots_m[m])) * stride;
                    dst[col] = half(moe_swiglu(v.x, v.y));
                    if (!has_col1 && col1 < stride) dst[col1] = 0.0h;
                }
            }
        }
        return;
    }

    if constexpr (Cnt == 1) {
        device const float* xm = hidden + ulong(toks[0]) * h;
        const ulong addr = reinterpret_cast<ulong>(g0) | reinterpret_cast<ulong>(u0) |
                           reinterpret_cast<ulong>(g1) | reinterpret_cast<ulong>(u1);
        if (has_col1 && h == 2048u && x_aligned && (addr & 15ul) == 0ul) {
            const float4 q = q4_dot_quad_words<128, 1>(AlignedFloatIn{reinterpret_cast<device const float4*>(xm)},
                                                       g0, u0, g1, u1, 2048u, lane);
            if (lane == 0) {
                device half* dst = inter_out + ulong(toks[0]) * tok_stride + ulong(uint(slots_m[0])) * stride;
                dst[col0] = half(moe_swiglu(q.x, q.y));
                dst[col1] = half(moe_swiglu(q.z, q.w));
            }
            return;
        }
    }

    BatchIndexedAlignedFloatIn ax{reinterpret_cast<device const float4*>(hidden), h / 4u,
                                  {toks[0], toks[1], toks[2], toks[3], toks[4], toks[5], toks[6], toks[7]}};
    BatchIndexedUnalignedFloatIn ux{hidden, h, {toks[0], toks[1], toks[2], toks[3], toks[4], toks[5], toks[6], toks[7]}};
    float sw[Cnt];
    moe_gu_1col_batch<128, Cnt>(ax, ux, x_aligned, g0, u0, h, lane, sw);
    if (lane == 0) {
        #pragma clang loop unroll(full)
        for (uint a = 0; a < Cnt; ++a) {
            inter_out[ulong(toks[a]) * tok_stride + ulong(uint(slots_m[a])) * stride + col0] = half(sw[a]);
        }
    }
    if (has_col1) {
        moe_gu_1col_batch<128, Cnt>(ax, ux, x_aligned, g1, u1, h, lane, sw);
        if (lane == 0) {
            #pragma clang loop unroll(full)
            for (uint a = 0; a < Cnt; ++a) {
                inter_out[ulong(toks[a]) * tok_stride + ulong(uint(slots_m[a])) * stride + col1] = half(sw[a]);
            }
        }
    } else if (lane == 0 && col1 < stride) {
        #pragma clang loop unroll(full)
        for (uint a = 0; a < Cnt; ++a) {
            inter_out[ulong(toks[a]) * tok_stride + ulong(uint(slots_m[a])) * stride + col1] = half(0.0f);
        }
    }
}

// Accumulate a preloaded Q4 uint4+half2 weight chunk across ONLY active tokens in uniform mask.
// Uses uniform branch per token m (constant-indexed sum[m], zero ctz/fcsel) + 13-bit-op half4 weights!
template <uint M>
inline void moe_down_accum_preloaded_mask(device const half4* inter_base, uint tok_stride_vecs,
                                          uint vec_base, uint4 packed, half2 hm,
                                          uint mask, threadgroup const char* slots_u,
                                          threadgroup const float* weights_u,
                                          thread float sum[M]) {
    const half sc = hm.x;
    const half bias8 = half(fma(8.0f, float(hm.x), float(hm.y)));
    #pragma clang loop unroll(full)
    for (uint m = 0; m < M; ++m) {
        if ((mask & (1u << m)) != 0u) {
            const ulong slot_off = ulong(m) * tok_stride_vecs + ulong(uint(slots_u[m])) * 128ul + vec_base;
            float a0 = 0.0f, a1 = 0.0f;
            #pragma clang loop unroll(full)
            for (uint word = 0; word < 4u; ++word) {
                half4 w0, w1;
                q4_decode_word_f16(packed[word], sc, bias8, w0, w1);
                const half4 x0 = inter_base[slot_off + 2u * word];
                a0 = fma(float(x0.x), float(w0.x), a0);
                a1 = fma(float(x0.y), float(w0.y), a1);
                a0 = fma(float(x0.z), float(w0.z), a0);
                a1 = fma(float(x0.w), float(w0.w), a1);
                const half4 x1 = inter_base[slot_off + 2u * word + 1u];
                a0 = fma(float(x1.x), float(w1.x), a0);
                a1 = fma(float(x1.y), float(w1.y), a1);
                a0 = fma(float(x1.z), float(w1.z), a0);
                a1 = fma(float(x1.w), float(w1.w), a1);
            }
            sum[m] = fma(weights_u[m], a0 + a1, sum[m]);
        }
    }
}

template <uint M>
inline void moe_down_accum_preloaded_shared(device const half4* inter_base, uint tok_stride_vecs,
                                            uint shared_slot_vecs, uint vec_base,
                                            uint4 packed, half2 hm,
                                            threadgroup const float* shared_w,
                                            thread float sum[M]) {
    const half sc = hm.x;
    const half bias8 = half(fma(8.0f, float(hm.x), float(hm.y)));
    float dot_m[M];
    #pragma clang loop unroll(full)
    for (uint m = 0; m < M; ++m) dot_m[m] = 0.0f;

    #pragma clang loop unroll(full)
    for (uint word = 0; word < 4u; ++word) {
        half4 w0, w1;
        q4_decode_word_f16(packed[word], sc, bias8, w0, w1);
        const uint j = vec_base + 2u * word;
        #pragma clang loop unroll(full)
        for (uint m = 0; m < M; ++m) {
            const ulong slot_off = ulong(m) * tok_stride_vecs + shared_slot_vecs + j;
            const half4 x0 = inter_base[slot_off];
            dot_m[m] = fma(float(x0.x), float(w0.x), dot_m[m]);
            dot_m[m] = fma(float(x0.y), float(w0.y), dot_m[m]);
            dot_m[m] = fma(float(x0.z), float(w0.z), dot_m[m]);
            dot_m[m] = fma(float(x0.w), float(w0.w), dot_m[m]);
            const half4 x1 = inter_base[slot_off + 1u];
            dot_m[m] = fma(float(x1.x), float(w1.x), dot_m[m]);
            dot_m[m] = fma(float(x1.y), float(w1.y), dot_m[m]);
            dot_m[m] = fma(float(x1.z), float(w1.z), dot_m[m]);
            dot_m[m] = fma(float(x1.w), float(w1.w), dot_m[m]);
        }
    }
    #pragma clang loop unroll(full)
    for (uint m = 0; m < M; ++m) {
        sum[m] = fma(shared_w[m], dot_m[m], sum[m]);
    }
}

template <uint M>
inline void moe_q2_down_word(device const half* inter, ulong tok_stride, uint stride,
                             uint vec, uint packed, half2 meta, uint mask,
                             threadgroup const char* slots, threadgroup const float* weights,
                             thread float sum[M]) {
    const auto w = moe_q2_decode_word(packed, meta);
    #pragma clang loop unroll(full)
    for (uint m = 0; m < M; ++m) {
        if (mask & (1u << m)) {
            auto x = inter + ulong(m) * tok_stride + ulong(uint(slots[m])) * stride;
            sum[m] = fma(weights[m], moe_q2_word_dot(x, vec, w), sum[m]);
        }
    }
}

template <uint M, bool Q2>
inline void moe_down_dedup_impl(constant MoEParams& p,
                                device const half* inter_in,
                                device const uchar* experts_down,
                                device const uchar* shared_down_q4_g64,
                                device float* output,
                                device const float* inject_weights,
                                device atomic_float* stream_sq_out,
                                threadgroup const ushort* tg_expert,
                                threadgroup const uchar* tg_mask,
                                threadgroup const char tg_slot[moe_max_unique][moe_max_batch],
                                threadgroup const float tg_weight[moe_max_unique][moe_max_batch],
                                threadgroup const float* tg_shared_w,
                                threadgroup float* sq_tg,
                                uint U, uint col0, uint col1, bool split,
                                uint lane, uint sg, uint simd_count) {
    const uint h = p.hidden_size, mid = p.intermediate_size, shared = p.shared_intermediate_size;
    const uint stride = max(mid, shared);
    const uint slots = p.top_k + 1u;

    float sum[M];
    #pragma clang loop unroll(full)
    for (uint m = 0; m < M; ++m) sum[m] = 0.0f;

    if (split) {
        const uint col = col0 + (lane >> 4);
        const uint lane16 = lane & 15u;
        const uint grp128 = lane16 >> 2;
        const uint grp64 = lane16 >> 1;
        const uint vec_base = lane16 * 8u;

        if (col < h) {
            constexpr ulong dn_stride = Q2 ? 160ul : 272ul;
            constexpr ulong sh_stride = 288ul; // q4_row_bytes<64>(512)
            const ulong expert_stride = ulong(h) * dn_stride;
            device const uchar* dn_base = experts_down + ulong(col) * dn_stride;
            device const uchar* ws = shared_down_q4_g64 + ulong(col) * sh_stride;
            auto inter4 = reinterpret_cast<device const half4*>(inter_in);
            const uint tok_stride_vecs = slots * 128u;
            const uint shared_slot_vecs = p.top_k * 128u;

            auto load_u = [&](uint idx, thread uint4& pk, thread half2& hm) {
                device const uchar* w = dn_base + ulong(tg_expert[idx]) * expert_stride;
                if constexpr (Q2) {
                    pk.xy = reinterpret_cast<device const uint2*>(w)[lane16];
                    hm = reinterpret_cast<device const half2*>(w + 128)[grp64];
                } else {
                    pk = reinterpret_cast<device const uint4*>(w)[lane16];
                    hm = reinterpret_cast<device const half2*>(w + 256)[grp128];
                }
            };

            // Compact 2-deep rotating software pipeline (1 inlined body -> tiny I-cache + minimal regs!).
            uint4 p_cur = 0u, ps = 0u;
            half2 h_cur = 0.0h, hs = 0.0h;
            if (U > 0u) {
                load_u(0u, p_cur, h_cur);
                for (uint u = 0u; u < U; ++u) {
                    uint4 p_nxt = 0u;
                    half2 h_nxt = 0.0h;
                    if (u + 1u < U) {
                        load_u(u + 1u, p_nxt, h_nxt);
                    } else {
                        ps = reinterpret_cast<device const uint4*>(ws)[lane16];
                        hs = reinterpret_cast<device const half2*>(ws + 256)[grp64];
                    }
                    if constexpr (Q2) {
                        #pragma clang loop unroll(full)
                        for (uint j = 0; j < 2u; ++j)
                            moe_q2_down_word<M>(inter_in, slots * 512u, 512u, vec_base + 4u * j,
                                                p_cur[j], h_cur, tg_mask[u], tg_slot[u], tg_weight[u], sum);
                    } else {
                        moe_down_accum_preloaded_mask<M>(inter4, tok_stride_vecs, vec_base, p_cur, h_cur,
                                                         tg_mask[u], tg_slot[u], tg_weight[u], sum);
                    }
                    p_cur = p_nxt;
                    h_cur = h_nxt;
                }
            } else {
                ps = reinterpret_cast<device const uint4*>(ws)[lane16];
                hs = reinterpret_cast<device const half2*>(ws + 256)[grp64];
            }
            moe_down_accum_preloaded_shared<M>(inter4, tok_stride_vecs, shared_slot_vecs, vec_base,
                                               ps, hs, tg_shared_w, sum);

            #pragma clang loop unroll(full)
            for (uint m = 0; m < M; ++m) sum[m] = q4_sum<16>(sum[m]);
        }

        // Epilogue directly from sum[M] (NO persistent y0[M]/y1[M] arrays alive during main loop!).
        const bool fuse_inject = (p.reserved & moe_flag_fuse_hc_inject) != 0;
        const bool accum_sq = fuse_inject && (p.reserved & moe_flag_accum_stream_sq) != 0;
        if (fuse_inject) {
            constexpr uint total_lanes = 4u * M;
            float my_y0 = 0.0f, my_y1 = 0.0f;
            #pragma clang loop unroll(full)
            for (uint m = 0; m < M; ++m) {
                const float b0 = simd_broadcast(sum[m], 0);
                const float b1 = simd_broadcast(sum[m], 16);
                if ((lane >> 2) == m) { my_y0 = b0; my_y1 = b1; }
            }
            float sq_ms = 0.0f;
            if (lane < total_lanes && col0 < h) {
                const uint m = lane >> 2;
                const uint s = lane & 3u;
                const ulong stream = ulong(m) * 4ul + s;
                const float inj = inject_weights[stream];
                const ulong off0 = stream * h + col0;
                const float v0 = fma(inj, my_y0, output[off0]);
                output[off0] = v0;
                sq_ms = v0 * v0;
                if (col1 < h) {
                    const ulong off1 = off0 + 1ul;
                    const float v1 = fma(inj, my_y1, output[off1]);
                    output[off1] = v1;
                    sq_ms = fma(v1, v1, sq_ms);
                }
            }
            if (accum_sq) {
                if (simd_count <= 8u) {
                    if (lane < total_lanes) sq_tg[sg * 32u + lane] = sq_ms;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg == 0 && lane < total_lanes) {
                        float tot = 0.0f;
                        for (uint g = 0; g < simd_count; ++g) tot += sq_tg[g * 32u + lane];
                        if (tot != 0.0f) {
                            atomic_fetch_add_explicit(&stream_sq_out[lane], tot, memory_order_relaxed);
                        }
                    }
                } else if (lane < total_lanes && sq_ms != 0.0f) {
                    atomic_fetch_add_explicit(&stream_sq_out[lane], sq_ms, memory_order_relaxed);
                }
            }
        } else if (col0 < h) {
            const uint col = col0 + (lane >> 4);
            if ((lane & 15u) == 0u && col < h) {
                #pragma clang loop unroll(full)
                for (uint m = 0; m < M; ++m) output[ulong(m) * h + col] = sum[m];
            }
        }
        return;
    }

    // General fallback for arbitrary mid % 128 == 0, shared % 64 == 0, or unaligned pointers.
    float y0[M], y1[M];
    #pragma clang loop unroll(full)
    for (uint m = 0; m < M; ++m) { y0[m] = 0.0f; y1[m] = 0.0f; }
    {
        const uint down_bytes = Q2 ? q2_g64_row_bytes(mid) : q4_row_bytes<128>(mid);
        const uint sh_bytes = q4_row_bytes<64>(shared);
        const ulong tok_stride_elems = ulong(slots) * stride;
        for (uint d = 0; d < 2u; ++d) {
            const uint col = col0 + d;
            if (col >= h) continue;
            float fsum[M];
            #pragma clang loop unroll(full)
            for (uint m = 0; m < M; ++m) fsum[m] = 0.0f;

            for (uint u = 0; u < U; ++u) {
                const uint mask = tg_mask[u];
                device const uchar* w = experts_down + (ulong(tg_expert[u]) * h + col) * down_bytes;
                if constexpr (Q2) {
                    auto meta = reinterpret_cast<device const half2*>(w + mid / 4u);
                    for (uint i = lane; i < mid / 16u; i += 32u)
                        moe_q2_down_word<M>(inter_in, tok_stride_elems, stride, 4u * i,
                                            reinterpret_cast<device const uint*>(w)[i], meta[i >> 2],
                                            mask, tg_slot[u], tg_weight[u], fsum);
                    continue;
                }
                #pragma clang loop unroll(full)
                for (uint m = 0; m < M; ++m) {
                    if ((mask & (1u << m)) != 0u) {
                        device const half* xm = inter_in + ulong(m) * tok_stride_elems + ulong(uint(tg_slot[u][m])) * stride;
                        const float v = q4_dot_fallback<128>(xm, w, mid, lane);
                        if (lane == 0) fsum[m] = fma(tg_weight[u][m], v, fsum[m]);
                    }
                }
            }
            if constexpr (Q2) {
                #pragma clang loop unroll(full)
                for (uint m = 0; m < M; ++m) fsum[m] = simd_sum(fsum[m]);
            }
            device const uchar* ws = shared_down_q4_g64 + ulong(col) * sh_bytes;
            #pragma clang loop unroll(full)
            for (uint m = 0; m < M; ++m) {
                device const half* xm = inter_in + ulong(m) * tok_stride_elems + ulong(p.top_k) * stride;
                const float v = q4_dot_fallback<64>(xm, ws, shared, lane);
                if (lane == 0) fsum[m] = fma(tg_shared_w[m], v, fsum[m]);
            }
            #pragma clang loop unroll(full)
            for (uint m = 0; m < M; ++m) {
                const float bsum = simd_broadcast(fsum[m], 0);
                if (d == 0) y0[m] = bsum;
                else y1[m] = bsum;
            }
        }
    }

    const bool fuse_inject = (p.reserved & moe_flag_fuse_hc_inject) != 0;
    const bool accum_sq = fuse_inject && (p.reserved & moe_flag_accum_stream_sq) != 0;
    if (accum_sq) {
        hc_inject_sq_2col_batch<M>(output, inject_weights, stream_sq_out, sq_tg,
                                   0u, h, col0, col1, y0, y1, lane, sg, simd_count);
    } else if (fuse_inject) {
        if (lane < 4u * M && col0 < h) {
            const uint m = lane >> 2;
            const uint s = lane & 3u;
            const ulong stream = ulong(m) * 4ul + s;
            const float inj = inject_weights[stream];
            const ulong off0 = stream * h + col0;
            output[off0] = fma(inj, q4_pick_m<M>(y0, m), output[off0]);
            if (col1 < h) output[off0 + 1ul] = fma(inj, q4_pick_m<M>(y1, m), output[off0 + 1ul]);
        }
    } else {
        if (lane == 0 && col0 < h) {
            #pragma clang loop unroll(full)
            for (uint m = 0; m < M; ++m) {
                device float* dst = output + ulong(m) * h;
                dst[col0] = y0[m];
                if (col1 < h) dst[col1] = y1[m];
            }
        }
    }
}
} // namespace

// Part C (P4): Batched M=1..8 1x-weight-read FP16 MoE router projection (2 experts/SIMD).
// Reads FP16 router_w [E, H] ONCE across all M tokens and writes router_logits [M, E].
// Buffers:
//   0: constant MoEParams& p        (rows=M, hidden_size=H, num_experts=E)
//   1: device const float* hidden   ([M, H], FP32)
//   2: device const half* router_w  ([E, H], FP16)
//   3: device float* router_logits  ([M, E], FP32)
// Grid: {ceil_div(E, 2 * simd_count)} ({32} for E=256, TG={128}; or {64} for TG={64})
// Threadgroup: {128} (4 SIMDs/TG, recommended) or {64} (2 SIMDs/TG)
template <bool Compact>
inline void moe_router_proj_batch(constant MoEParams& p,
                                         device const float* hidden,
                                         device const half* router_w,
                                         device float* router_logits,
                                         uint group,
                                         uint lane,
                                         uint sg,
                                         uint simd_count) {
    if (p.rows == 0 || p.hidden_size == 0 || p.num_experts == 0) return;
    const uint e0 = 2u * (group * simd_count + sg);
    if (e0 >= p.num_experts) return;
    const uint e1 = e0 + 1u;

    for (uint m0 = 0; m0 < p.rows; m0 += moe_max_batch) {
        const uint mc = min(moe_max_batch, p.rows - m0);
        switch (mc) {
            case 1u: moe_router_proj_batch_chunk<1, Compact>(p, hidden, router_w, router_logits, m0, e0, e1, lane); break;
            case 2u: moe_router_proj_batch_chunk<2, Compact>(p, hidden, router_w, router_logits, m0, e0, e1, lane); break;
            case 3u: moe_router_proj_batch_chunk<3, Compact>(p, hidden, router_w, router_logits, m0, e0, e1, lane); break;
            case 4u: moe_router_proj_batch_chunk<4, Compact>(p, hidden, router_w, router_logits, m0, e0, e1, lane); break;
            case 5u: moe_router_proj_batch_chunk<5, Compact>(p, hidden, router_w, router_logits, m0, e0, e1, lane); break;
            case 6u: moe_router_proj_batch_chunk<6, Compact>(p, hidden, router_w, router_logits, m0, e0, e1, lane); break;
            case 7u: moe_router_proj_batch_chunk<7, Compact>(p, hidden, router_w, router_logits, m0, e0, e1, lane); break;
            default: moe_router_proj_batch_chunk<8, Compact>(p, hidden, router_w, router_logits, m0, e0, e1, lane); break;
        }
    }
}

kernel void moe_router_proj_batch_kernel(constant MoEParams& p [[buffer(0)]],
                                         device const float* hidden [[buffer(1)]],
                                         device const half* router_w [[buffer(2)]],
                                         device float* router_logits [[buffer(3)]],
                                         uint group [[threadgroup_position_in_grid]],
                                         uint lane [[thread_index_in_simdgroup]],
                                         uint sg [[simdgroup_index_in_threadgroup]],
                                         uint simd_count [[simdgroups_per_threadgroup]]) {
    moe_router_proj_batch<false>(p, hidden, router_w, router_logits, group, lane, sg, simd_count);
}

kernel void moe_router_proj_compact_kernel(constant MoEParams& p [[buffer(0)]],
                                         device const float* hidden [[buffer(1)]],
                                         device const half* router_w [[buffer(2)]],
                                         device float* router_logits [[buffer(3)]],
                                         uint group [[threadgroup_position_in_grid]],
                                         uint lane [[thread_index_in_simdgroup]],
                                         uint sg [[simdgroup_index_in_threadgroup]],
                                         uint simd_count [[simdgroups_per_threadgroup]]) {
    moe_router_proj_batch<true>(p, hidden, router_w, router_logits, group, lane, sg, simd_count);
}

// Each SIMD group routes one token. Keeping its eight winning scores in lanes 0..7
// preserves the softmax reduction order used by the general planner.
inline void moe_route_normalized_token(constant MoEParams& p, device const float* logits,
                                       device int* indices, device float* weights,
                                       threadgroup char (&slots)[moe_max_experts][moe_max_batch],
                                       uint token, uint lane) {
    float scores[8];
    uint ids[8];
    for (uint i = 0; i < 8; ++i) {
        const uint expert = lane + i * 32;
        scores[i] = expert < p.num_experts ? logits[token * p.num_experts + expert] : -INFINITY;
        ids[i] = expert < p.num_experts ? expert : ~0u;
    }

    uint winner = ~0u;
    float first = 0.0f, mass = 0.0f;
    for (uint k = 0; k < p.top_k; ++k) {
        float best = -INFINITY;
        uint expert = ~0u, local_index = 0;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 8; ++i) {
            if (scores[i] > best || (scores[i] == best && ids[i] < expert)) {
                best = scores[i];
                expert = ids[i];
                local_index = i;
            }
        }
        const float global_best = simd_max(best);
        const uint selected = simd_min(best == global_best ? expert : ~0u);
        if (k == 0) first = global_best;
        if (expert == selected) {
            scores[local_index] = -INFINITY;
            ids[local_index] = ~0u;
        }
        if (lane == k) {
            winner = selected;
            mass = global_best == -INFINITY ? 0.0f : exp(global_best - first);
        }
    }
    const float denom = simd_sum(mass);
    if (lane < p.top_k) {
        indices[token * p.top_k + lane] = int(winner);
        weights[token * p.top_k + lane] = mass / denom;
        if (winner < p.num_experts) slots[winner][token] = char(lane);
    }
}

// Part C (P4): Single-TG GPU Top-K softmax + Unique-Expert Deduplication Planner (1 <= M <= 8).
// Runs exact Top-K softmax per token m=0..M-1 (matching moe_router_topk_kernel tie-breaks & norm_topk_prob),
// compacts active experts in strictly ascending expert-ID order via parallel 256-thread prefix sum,
// and emits MTLDispatchThreadgroupsIndirectArguments {grid_x, U + 1, 1} for moe_q{3,4}_gate_up_dedup_kernel.
// Buffers:
//   0: constant MoEParams& p                (rows=M<=8, num_experts<=256, top_k<=8, I, shared_I, norm_topk_prob;
//                                            optional (reserved >> 16) sets indirect grid_x, else ceil_div(max(I,shared_I), 16))
//   1: device const float* router_logits    ([M, num_experts], FP32)
//   2: device int* topk_indices             ([M, top_k], int32 out)
//   3: device float* topk_weights           ([M, top_k], FP32 out)
//   4: device uint* unique_count            ([1], U <= top_k * M <= 64)
//   5: device uint* unique_expert_ids       ([64], strictly ascending active expert IDs e_u; [40] sufficient for M<=5)
//   6: device uint* unique_token_mask       ([64], bit m set if token m routes to e_u; [40] sufficient for M<=5)
//   7: device int* unique_slot_map          ([U, M], [u * M + m] = slot 0..top_k-1 in token m, or -1; max 64*8=512 ints, <=200 for M<=5)
//   8: device uint* indirect_dispatch_args  ([3]: {grid_x, U + 1, 1} = MTLDispatchThreadgroupsIndirectArguments)
// Grid: {1}
// Threadgroup: {256} (EXACTLY 256 threads = 8 SIMDs, 1 thread per expert up to 256)
kernel void moe_dedup_plan_kernel(constant MoEParams& p [[buffer(0)]],
                                  device const float* router_logits [[buffer(1)]],
                                  device int* topk_indices [[buffer(2)]],
                                  device float* topk_weights [[buffer(3)]],
                                  device uint* unique_count [[buffer(4)]],
                                  device uint* unique_expert_ids [[buffer(5)]],
                                  device uint* unique_token_mask [[buffer(6)]],
                                  device int* unique_slot_map [[buffer(7)]],
                                  device uint* indirect_dispatch_args [[buffer(8)]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint stride = max(p.intermediate_size, p.shared_intermediate_size);
    const uint custom_gx = p.reserved >> 16;
    const uint grid_x = custom_gx != 0u ? custom_gx : ((stride + 15u) / 16u);
    if (p.rows == 0 || p.rows > moe_max_batch || p.top_k == 0 || p.top_k > moe_max_topk ||
        p.num_experts == 0 || p.num_experts > moe_max_experts || p.top_k > p.num_experts) {
        if (tid == 0) {
            unique_count[0] = 0u;
            indirect_dispatch_args[0] = grid_x;
            indirect_dispatch_args[1] = 1u;
            indirect_dispatch_args[2] = 1u;
        }
        return;
    }

    threadgroup float candidates[8][8];
    threadgroup uint experts_tg[8][8];
    threadgroup float partial[8];
    threadgroup uint expert_mask[moe_max_experts];
    threadgroup char expert_slot[moe_max_experts][moe_max_batch];
    threadgroup uint sg_counts[8];
    threadgroup uint sg_offsets[8];

    expert_mask[tid] = 0u;
    #pragma clang loop unroll(full)
    for (uint m = 0; m < moe_max_batch; ++m) expert_slot[tid][m] = char(-1);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool route_by_token = p.rows > 1 && p.norm_topk_prob != 0;
    if (route_by_token) {
        if (sg < p.rows) {
            moe_route_normalized_token(p, router_logits, topk_indices, topk_weights, expert_slot, sg, lane);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint mask = 0u;
        for (uint m = 0; m < p.rows; ++m) mask |= uint(expert_slot[tid][m] >= 0) << m;
        expert_mask[tid] = mask;
    }

    const uint num_chunks = (p.num_experts + 31u) / 32u;
    for (uint m = 0; !route_by_token && m < p.rows; ++m) {
        if (sg < num_chunks) {
            const float score = tid < p.num_experts ? router_logits[ulong(m) * p.num_experts + tid] : -INFINITY;
            uint index = tid < p.num_experts ? tid : ~0u;
            float value = score;
            for (uint i = 0; i < p.top_k; ++i) {
                const float best = simd_max(value);
                const uint exp_id = simd_min(value == best ? index : ~0u);
                if (lane == 0) {
                    candidates[sg][i] = best;
                    experts_tg[sg][i] = exp_id;
                }
                if (index == exp_id) {
                    value = -INFINITY;
                    index = ~0u;
                }
                if (i == 0 && p.norm_topk_prob == 0) {
                    const float mass = simd_sum(best == -INFINITY ? 0.0f : exp(score - best));
                    if (lane == 0) partial[sg] = mass;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0) {
            uint next = 0u, selected = ~0u;
            float local_mass = 0.0f;
            const float first = simd_max(lane < num_chunks ? candidates[lane][0] : -INFINITY);
            for (uint i = 0; i < p.top_k; ++i) {
                const bool valid = lane < num_chunks && next < p.top_k;
                const float v = valid ? candidates[lane][next] : -INFINITY;
                const uint id = valid ? experts_tg[lane][next] : ~0u;
                const float best = simd_max(v);
                const uint winner = simd_min(v == best ? id : ~0u);
                if (id == winner && v == best) ++next;
                if (lane == i) {
                    selected = winner;
                    local_mass = (best == -INFINITY) ? 0.0f : exp(best - first);
                }
            }
            float denom_term = 0.0f;
            if (p.norm_topk_prob != 0) {
                denom_term = lane < p.top_k ? local_mass : 0.0f;
            } else if (lane < num_chunks) {
                const float c0 = candidates[lane][0];
                denom_term = c0 == -INFINITY ? 0.0f : partial[lane] * exp(c0 - first);
            }
            const float denom = simd_sum(denom_term);
            if (lane < p.top_k) {
                const ulong offset = ulong(m) * p.top_k + lane;
                topk_indices[offset] = int(selected);
                topk_weights[offset] = local_mass / denom;
                if (selected < p.num_experts) {
                    expert_mask[selected] |= (1u << m);
                    expert_slot[selected][m] = char(lane);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Parallel prefix-sum compaction over 256 experts (automatically emits strictly ascending IDs!).
    const uint mask = tid < p.num_experts ? expert_mask[tid] : 0u;
    const uint active = mask != 0u ? 1u : 0u;
    const uint local_off = simd_prefix_exclusive_sum(active);
    const uint sg_tot = simd_sum(active);
    if (lane == 0) sg_counts[sg] = sg_tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        const uint c = lane < 8u ? sg_counts[lane] : 0u;
        const uint base = simd_prefix_exclusive_sum(c);
        const uint total_u = simd_sum(c);
        if (lane < 8u) sg_offsets[lane] = base;
        if (lane == 0) {
            unique_count[0] = total_u;
            indirect_dispatch_args[0] = grid_x;
            indirect_dispatch_args[1] = total_u + 1u;
            indirect_dispatch_args[2] = 1u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (active != 0u) {
        const uint u = sg_offsets[sg] + local_off;
        unique_expert_ids[u] = tid;
        unique_token_mask[u] = mask;
        for (uint m = 0; m < p.rows; ++m) {
            unique_slot_map[u * p.rows + m] = int(expert_slot[tid][m]);
        }
    }
}

// The biased half values decode to 0..3 exactly. Keep scale, bias and all
// products in FP32 so this matches moe_q2_decode_word for every packed word.
inline float4x4 moe_q2_gate_decode_word(uint packed, half2 meta) {
    float4x4 w;
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 2u; ++j) {
        const uint p = packed >> (8u * j);
        const half2 v0 = as_type<half2>((p & 0x00030003u) | 0x64006400u) - half2(1024.0h);
        const half2 v1 = as_type<half2>((p & 0x000c000cu) | 0x5c005c00u) - half2(256.0h);
        const half2 v2 = as_type<half2>((p & 0x00300030u) | 0x54005400u) - half2(64.0h);
        const half2 v3 = as_type<half2>((p & 0x00c000c0u) | 0x4c004c00u) - half2(16.0h);
        w[j] = fma(float4(v0.x, v1.x, v2.x, v3.x), float4(meta.x), float4(meta.y));
        w[j + 2u] = fma(float4(v0.y, v1.y, v2.y, v3.y), float4(meta.x), float4(meta.y));
    }
    return w;
}

// Interleaved Q2 gate/up for H=2048, I=512 and top_k=8. Keep the general
// kernel's 16-element words, dot tree and SIMD reduction order. Each active
// lane writes one token, even when the slots differ across the same expert.
template <uint Cnt>
inline void moe_q2_gu_native(device const float4* x, device const uchar* base,
                             device half* out, uint mask, device const int* slots,
                             uint col0, uint lane) {
    uint tokens[Cnt];
    uint token = 0, slot = 0;
    #pragma clang loop unroll(full)
    for (uint m = 0; m < Cnt; ++m) {
        const uint row = ctz(mask);
        tokens[m] = row;
        if (lane == m) { token = row; slot = uint(slots[row]); }
        mask &= mask - 1u;
    }
    constexpr uint row_bytes = 640u;
    #pragma clang loop unroll(disable)
    for (uint col = col0; col < col0 + 2u; ++col) {
        auto g = base + col * (2u * row_bytes);
        auto u = g + row_bytes;
        auto gm = reinterpret_cast<device const half2*>(g + 512u);
        auto um = reinterpret_cast<device const half2*>(u + 512u);
        float2 gu[Cnt] = {};
        #pragma clang loop unroll(disable)
        for (uint i = lane; i < 128u; i += 32u) {
            const auto gw = moe_q2_gate_decode_word(reinterpret_cast<device const uint*>(g)[i], gm[i >> 2]);
            const auto uw = moe_q2_gate_decode_word(reinterpret_cast<device const uint*>(u)[i], um[i >> 2]);
            #pragma clang loop unroll(full)
            for (uint m = 0; m < Cnt; ++m) {
                const AlignedFloatIn row{x + tokens[m] * 512u};
                gu[m] += float2(moe_q2_word_dot(row, 4u * i, gw), moe_q2_word_dot(row, 4u * i, uw));
            }
        }
        float2 value = 0.0f;
        #pragma clang loop unroll(full)
        for (uint m = 0; m < Cnt; ++m) {
            const float2 v = simd_sum(gu[m]);
            if (lane == m) value = v;
        }
        if (lane < Cnt && slot < 8u) {
            out[(token * 9u + slot) * 512u + col] = half(moe_swiglu(value.x, value.y));
        }
    }
}

// Part C (P4): Unique-Expert Deduplicated Batched M=1..8 MoE Gate+Up+SwiGLU Kernel.
//   group.y == 0:    Shared expert (Q4_G64), reads shared_gate/up/gate_proj ONCE across all M tokens.
//   group.y == 1..U: Unique routed expert e = unique_expert_ids[group.y - 1] (Q4_G128), reads weights ONCE
//                    and computes SwiGLU ONLY for active tokens in unique_token_mask[group.y - 1]!
// Supports BOTH indirect dispatch (indirect_dispatch_args from moe_dedup_plan_kernel) AND fixed ICB-compatible
// dispatch with grid.y = top_k * M + 1 (slots > unique_count[0] exit in 1 instruction).
// Buffers:
//   0: constant MoEParams& p                      (rows=M<=8, H, E, top_k, I, shared_I; reserved bit 1 = interleaved)
//   1: device const float* hidden                 ([M, H], FP32)
//   2: device const uint* unique_count            ([1])
//   3: device const uint* unique_expert_ids       ([64]; [40] sufficient for M<=5)
//   4: device const uint* unique_token_mask       ([64]; [40] sufficient for M<=5)
//   5: device const int* unique_slot_map          ([U, M], stride = M = p.rows)
//   6: device const uchar* experts_gate_up_q4_g128 ([E, I, 2, H] if interleaved flag set, else [E, 2*I, H])
//   7: device const uchar* shared_gate_q4_g64     ([shared_I, H])
//   8: device const uchar* shared_up_q4_g64       ([shared_I, H])
//   9: device const uchar* shared_gate_proj_q4_g64 ([1, H])
//  10: device half* inter_out                     ([M, top_k + 1, max(I, shared_I)], FP16)
//  11: device float* shared_weight_out            ([M], FP32)
// Grid: {ceil_div(max(I, shared_I), 2 * simd_count), U + 1} (indirect) or {..., top_k * M + 1} (fixed)
// Threadgroup: {256} (8 SIMDs/TG -> grid.x = 32 for I=512, matches default indirect_dispatch_args[0]) or {128}
template <bool Q2, bool NativeQ2 = false>
kernel void moe_gate_up_dedup(constant MoEParams& p [[buffer(0)]],
                                        device const float* hidden [[buffer(1)]],
                                        device const uint* unique_count [[buffer(2)]],
                                        device const uint* unique_expert_ids [[buffer(3)]],
                                        device const uint* unique_token_mask [[buffer(4)]],
                                        device const int* unique_slot_map [[buffer(5)]],
                                        device const uchar* experts_gate_up [[buffer(6)]],
                                        device const uchar* shared_gate_q4_g64 [[buffer(7)]],
                                        device const uchar* shared_up_q4_g64 [[buffer(8)]],
                                        device const uchar* shared_gate_proj_q4_g64 [[buffer(9)]],
                                        device half* inter_out [[buffer(10)]],
                                        device float* shared_weight_out [[buffer(11)]],
                                        uint2 group [[threadgroup_position_in_grid]],
                                        uint lane [[thread_index_in_simdgroup]],
                                        uint sg [[simdgroup_index_in_threadgroup]],
                                        uint simd_count [[simdgroups_per_threadgroup]]) {
    const uint slot = group.y;
    if (p.rows == 0 || p.rows > moe_max_batch || p.top_k > moe_max_topk || p.hidden_size == 0) return;
    if (slot > min(unique_count[0], p.rows * p.top_k)) return;

    const bool is_shared = (slot == 0u);
    if (p.hidden_size % (is_shared || Q2 ? 64u : 128u) != 0u) return;

    const uint stride = max(p.intermediate_size, p.shared_intermediate_size);
    const uint col0 = 2u * (group.x * simd_count + sg);
    const uint col1 = col0 + 1u;

    if constexpr (NativeQ2) {
        if (p.hidden_size != 2048u || p.intermediate_size != 512u || p.shared_intermediate_size != 512u ||
            p.top_k != 8u || !(p.reserved & moe_flag_interleaved_gate_up) || col0 >= 512u) return;
    }
    if (is_shared) {
        switch (p.rows) {
            case 1u: moe_gu_shared_batch<1>(p, hidden, shared_gate_q4_g64, shared_up_q4_g64, shared_gate_proj_q4_g64,
                inter_out, shared_weight_out, col0, col1, stride, group.x, sg, lane); break;
            case 2u: moe_gu_shared_batch<2>(p, hidden, shared_gate_q4_g64, shared_up_q4_g64, shared_gate_proj_q4_g64,
                inter_out, shared_weight_out, col0, col1, stride, group.x, sg, lane); break;
            case 3u: moe_gu_shared_batch<3>(p, hidden, shared_gate_q4_g64, shared_up_q4_g64, shared_gate_proj_q4_g64,
                inter_out, shared_weight_out, col0, col1, stride, group.x, sg, lane); break;
            case 4u: moe_gu_shared_batch<4>(p, hidden, shared_gate_q4_g64, shared_up_q4_g64, shared_gate_proj_q4_g64,
                inter_out, shared_weight_out, col0, col1, stride, group.x, sg, lane); break;
            case 5u: moe_gu_shared_batch<5>(p, hidden, shared_gate_q4_g64, shared_up_q4_g64, shared_gate_proj_q4_g64,
                inter_out, shared_weight_out, col0, col1, stride, group.x, sg, lane); break;
            case 6u: moe_gu_shared_batch<6>(p, hidden, shared_gate_q4_g64, shared_up_q4_g64, shared_gate_proj_q4_g64,
                inter_out, shared_weight_out, col0, col1, stride, group.x, sg, lane); break;
            case 7u: moe_gu_shared_batch<7>(p, hidden, shared_gate_q4_g64, shared_up_q4_g64, shared_gate_proj_q4_g64,
                inter_out, shared_weight_out, col0, col1, stride, group.x, sg, lane); break;
            default: moe_gu_shared_batch<8>(p, hidden, shared_gate_q4_g64, shared_up_q4_g64, shared_gate_proj_q4_g64,
                inter_out, shared_weight_out, col0, col1, stride, group.x, sg, lane); break;
        }
        return;
    }

    const uint u = slot - 1u;
    const uint expert = unique_expert_ids[u];
    const uint mask = unique_token_mask[u] & ((1u << p.rows) - 1u);
    if (expert >= p.num_experts || mask == 0u) return;

    if constexpr (NativeQ2) {
        auto x = reinterpret_cast<device const float4*>(hidden);
        auto base = experts_gate_up + ulong(expert) * 1024ul * 640ul;
        auto slots = unique_slot_map + u * p.rows;
        switch (popcount(mask)) {
            case 1u: moe_q2_gu_native<1>(x, base, inter_out, mask, slots, col0, lane); break;
            case 2u: moe_q2_gu_native<2>(x, base, inter_out, mask, slots, col0, lane); break;
            case 3u: moe_q2_gu_native<3>(x, base, inter_out, mask, slots, col0, lane); break;
            case 4u: moe_q2_gu_native<4>(x, base, inter_out, mask, slots, col0, lane); break;
            case 5u: moe_q2_gu_native<5>(x, base, inter_out, mask, slots, col0, lane); break;
            case 6u: moe_q2_gu_native<6>(x, base, inter_out, mask, slots, col0, lane); break;
            case 7u: moe_q2_gu_native<7>(x, base, inter_out, mask, slots, col0, lane); break;
            case 8u: moe_q2_gu_native<8>(x, base, inter_out, mask, slots, col0, lane); break;
        }
        return;
    }

    uint toks[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    int slots_m[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint cnt = 0u;
    uint tmp = mask;
    while (tmp != 0u && cnt < moe_max_batch) {
        const uint m = ctz(tmp);
        const int route = unique_slot_map[u * p.rows + m];
        if (uint(route) < p.top_k) {
            toks[cnt] = m;
            slots_m[cnt] = route;
            ++cnt;
        }
        tmp &= (tmp - 1u);
    }
    if (!cnt) return;
    const bool interleaved = (p.reserved & moe_flag_interleaved_gate_up) != 0u;
    switch (cnt) {
        case 1u: moe_gu_routed_dedup_batch<1, Q2>(p, hidden, expert, toks, slots_m, experts_gate_up,
            inter_out, col0, col1, stride, interleaved, lane); break;
        case 2u: moe_gu_routed_dedup_batch<2, Q2>(p, hidden, expert, toks, slots_m, experts_gate_up,
            inter_out, col0, col1, stride, interleaved, lane); break;
        case 3u: moe_gu_routed_dedup_batch<3, Q2>(p, hidden, expert, toks, slots_m, experts_gate_up,
            inter_out, col0, col1, stride, interleaved, lane); break;
        case 4u: moe_gu_routed_dedup_batch<4, Q2>(p, hidden, expert, toks, slots_m, experts_gate_up,
            inter_out, col0, col1, stride, interleaved, lane); break;
        case 5u: moe_gu_routed_dedup_batch<5, Q2>(p, hidden, expert, toks, slots_m, experts_gate_up,
            inter_out, col0, col1, stride, interleaved, lane); break;
        case 6u: moe_gu_routed_dedup_batch<6, Q2>(p, hidden, expert, toks, slots_m, experts_gate_up,
            inter_out, col0, col1, stride, interleaved, lane); break;
        case 7u: moe_gu_routed_dedup_batch<7, Q2>(p, hidden, expert, toks, slots_m, experts_gate_up,
            inter_out, col0, col1, stride, interleaved, lane); break;
        default: moe_gu_routed_dedup_batch<8, Q2>(p, hidden, expert, toks, slots_m, experts_gate_up,
            inter_out, col0, col1, stride, interleaved, lane); break;
    }
}

template [[host_name("moe_q4_gate_up_dedup_kernel")]]
kernel void moe_gate_up_dedup<false>(constant MoEParams&, device const float*,
    device const uint*, device const uint*, device const uint*, device const int*,
    device const uchar*, device const uchar*, device const uchar*, device const uchar*,
    device half*, device float*, uint2, uint, uint, uint);
template [[host_name("moe_q2_gate_up_dedup_kernel")]]
kernel void moe_gate_up_dedup<true>(constant MoEParams&, device const float*,
    device const uint*, device const uint*, device const uint*, device const int*,
    device const uchar*, device const uchar*, device const uchar*, device const uchar*,
    device half*, device float*, uint2, uint, uint, uint);

template [[host_name("moe_q2_gate_up_native_kernel")]]
kernel void moe_gate_up_dedup<true, true>(constant MoEParams&, device const float*,
    device const uint*, device const uint*, device const uint*, device const int*,
    device const uchar*, device const uchar*, device const uchar*, device const uchar*,
    device half*, device float*, uint2, uint, uint, uint);

// Grid {top_k, rows}, 256 threads. A zero shared width denotes dense grouped
// prefill pairs; the usual row-major layout has one extra, unrotated slot.
kernel void moe_fwht512_inter_kernel(constant MoEParams& p [[buffer(0)]],
                                     device half* inter_in [[buffer(1)]],
                                     uint2 group [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]]) {
    if (group.x >= p.top_k || group.y >= p.rows || p.intermediate_size != 512u) return;
    const uint slots = p.top_k + uint(p.shared_intermediate_size != 0u);
    auto x = inter_in + (ulong(group.y) * slots + group.x) * max(512u, p.shared_intermediate_size);
    // A lane owns one element from each half. Keep the first five butterflies
    // in registers, in the same increasing-distance order as the CPU packer.
    float2 v = float2(x[tid], x[tid + 256u]);
    #pragma clang loop unroll(full)
    for (uint d = 1u; d < 32u; d <<= 1u) {
        const float2 other = simd_shuffle_xor(v, d);
        v = (tid & d) ? other - v : v + other;
    }
    // Transpose eight SIMD groups so XOR distances 1, 2 and 4 are now
    // original distances 32, 64 and 128. Padding prevents a 32-wide stride.
    threadgroup float2 tile[8][33];
    tile[tid >> 5][tid & 31u] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    v = tile[tid & 7u][tid >> 3];
    #pragma clang loop unroll(full)
    for (uint d = 1u; d < 8u; d <<= 1u) {
        const float2 other = simd_shuffle_xor(v, d);
        v = (tid & d) ? other - v : v + other;
    }
    const uint i = (tid & 7u) * 32u + (tid >> 3);
    const float scale = 1.0f / sqrt(512.0f);
    x[i] = half((v.x + v.y) * scale);
    x[i + 256u] = half((v.x - v.y) * scale);
}

// Part C (P4): Unique-Expert Deduplicated Batched M=1..8 MoE Down Projection + HC Inject + stream_sq[M, 4].
// Loops u = 0..U-1 in strictly ascending expert-ID order (2-deep software-pipelined uint4 gathers at K=512),
// reading each unique routed expert's down weights EXACTLY ONCE and accumulating into every token m with
// bit m set in unique_token_mask[u], then reading shared_down_q4_g64 ONCE for all M tokens.
// Zero dead threadgroups (2 output cols/SIMD) and optional fused HC inject + stream_sq[M, 4] atomics.
// Buffers:
//   0: constant MoEParams& p                    (rows=M<=8, H, E, top_k, I, shared_I; reserved: fuse_hc_inject | accum_stream_sq)
//   1: device const half* inter_in              ([M, top_k + 1, max(I, shared_I)], FP16)
//   2: device const uint* unique_count          ([1])
//   3: device const uint* unique_expert_ids     ([64]; [40] sufficient for M<=5)
//   4: device const uint* unique_token_mask     ([64]; [40] sufficient for M<=5)
//   5: device const int* unique_slot_map        ([U, M], stride = M = p.rows)
//   6: device const float* topk_weights         ([M, top_k], FP32)
//   7: device const float* shared_weight        ([M], FP32)
//   8: device const uchar* experts_down_q4_g128 ([E, H, q4_g128_row_bytes(I)])
//   9: device const uchar* shared_down_q4_g64   ([H, q4_g64_row_bytes(shared_I)])
//  10: device float* output                     ([M, H], or [M, 4, H] when moe_flag_fuse_hc_inject is set)
//  11: device const float* inject_weights       ([M, 4]; read when moe_flag_fuse_hc_inject is set)
//  12: device atomic_float* stream_sq_out       ([M, 4]; accumulated when fuse_hc_inject & accum_stream_sq; MUST be zeroed prior)
// Grid: {ceil_div(p.hidden_size, 2 * simd_count)} (1D; ZERO dead TGs)
// Threadgroup: {64} (2 SIMDs/TG -> Grid={512} for H=2048, recommended) or {128} (4 SIMDs/TG -> Grid={256})
template <bool Q2>
kernel void moe_down_dedup(constant MoEParams& p [[buffer(0)]],
                                     device const half* inter_in [[buffer(1)]],
                                     device const uint* unique_count [[buffer(2)]],
                                     device const uint* unique_expert_ids [[buffer(3)]],
                                     device const uint* unique_token_mask [[buffer(4)]],
                                     device const int* unique_slot_map [[buffer(5)]],
                                     device const float* topk_weights [[buffer(6)]],
                                     device const float* shared_weight [[buffer(7)]],
                                     device const uchar* experts_down [[buffer(8)]],
                                     device const uchar* shared_down_q4_g64 [[buffer(9)]],
                                     device float* output [[buffer(10)]],
                                     device const float* inject_weights [[buffer(11)]],
                                     device atomic_float* stream_sq_out [[buffer(12)]],
                                     uint group [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]],
                                     uint simd_count [[simdgroups_per_threadgroup]]) {
    const uint h = p.hidden_size, mid = p.intermediate_size, shared = p.shared_intermediate_size;
    if (p.rows == 0 || p.rows > moe_max_batch || p.top_k > moe_max_topk || shared == 0 ||
        shared % 64u != 0u || (p.top_k != 0 && (mid == 0 || mid % (Q2 ? 64u : 128u) != 0u))) return;

    const ulong base_col = ulong(group) * simd_count * 2ul;
    if (base_col >= h) return;
    const uint col0 = uint(base_col) + 2u * sg;
    const uint col1 = col0 + 1u;

    const uint U = min(unique_count[0], p.rows * p.top_k);
    threadgroup ushort tg_expert[moe_max_unique];
    threadgroup uchar tg_mask[moe_max_unique];
    threadgroup char tg_slot[moe_max_unique][moe_max_batch];
    threadgroup float tg_weight[moe_max_unique][moe_max_batch];
    threadgroup float tg_shared_w[moe_max_batch];
    threadgroup float sq_tg[8 * 32];

    // Parallel load of compact unique-expert routing table (~3.7 KiB TG SRAM -> full TG occupancy!).
    const uint threads = simd_count * 32u;
    for (uint u = tid; u < U; u += threads) {
        const uint expert = uint(unique_expert_ids[u]);
        tg_expert[u] = ushort(expert < p.num_experts ? expert : 0u);
        uint mask = expert < p.num_experts ? uint(unique_token_mask[u]) : 0u;
        #pragma clang loop unroll(full)
        for (uint m = 0; m < moe_max_batch; ++m) {
            const int s = m < p.rows ? unique_slot_map[u * p.rows + m] : -1;
            const bool valid = s >= 0 && uint(s) < p.top_k;
            tg_slot[u][m] = valid ? char(s) : 0;
            tg_weight[u][m] = valid ? topk_weights[ulong(m) * p.top_k + uint(s)] : 0.0f;
            if (!valid) mask &= ~(1u << m);
        }
        tg_mask[u] = uchar(mask);
    }
    if (tid < p.rows) tg_shared_w[tid] = shared_weight[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong weight_addr = reinterpret_cast<ulong>(experts_down) |
                              reinterpret_cast<ulong>(shared_down_q4_g64);
    const bool split = (p.top_k <= moe_max_topk) && (mid == 512u) && (shared == 512u) &&
                       ((weight_addr & 15ul) == 0ul) && ((reinterpret_cast<ulong>(inter_in) & 7ul) == 0ul);

    switch (p.rows) {
        case 1u: moe_down_dedup_impl<1, Q2>(p, inter_in, experts_down, shared_down_q4_g64, output,
            inject_weights, stream_sq_out, tg_expert, tg_mask, tg_slot, tg_weight, tg_shared_w, sq_tg,
            U, col0, col1, split, lane, sg, simd_count); break;
        case 2u: moe_down_dedup_impl<2, Q2>(p, inter_in, experts_down, shared_down_q4_g64, output,
            inject_weights, stream_sq_out, tg_expert, tg_mask, tg_slot, tg_weight, tg_shared_w, sq_tg,
            U, col0, col1, split, lane, sg, simd_count); break;
        case 3u: moe_down_dedup_impl<3, Q2>(p, inter_in, experts_down, shared_down_q4_g64, output,
            inject_weights, stream_sq_out, tg_expert, tg_mask, tg_slot, tg_weight, tg_shared_w, sq_tg,
            U, col0, col1, split, lane, sg, simd_count); break;
        case 4u: moe_down_dedup_impl<4, Q2>(p, inter_in, experts_down, shared_down_q4_g64, output,
            inject_weights, stream_sq_out, tg_expert, tg_mask, tg_slot, tg_weight, tg_shared_w, sq_tg,
            U, col0, col1, split, lane, sg, simd_count); break;
        case 5u: moe_down_dedup_impl<5, Q2>(p, inter_in, experts_down, shared_down_q4_g64, output,
            inject_weights, stream_sq_out, tg_expert, tg_mask, tg_slot, tg_weight, tg_shared_w, sq_tg,
            U, col0, col1, split, lane, sg, simd_count); break;
        case 6u: moe_down_dedup_impl<6, Q2>(p, inter_in, experts_down, shared_down_q4_g64, output,
            inject_weights, stream_sq_out, tg_expert, tg_mask, tg_slot, tg_weight, tg_shared_w, sq_tg,
            U, col0, col1, split, lane, sg, simd_count); break;
        case 7u: moe_down_dedup_impl<7, Q2>(p, inter_in, experts_down, shared_down_q4_g64, output,
            inject_weights, stream_sq_out, tg_expert, tg_mask, tg_slot, tg_weight, tg_shared_w, sq_tg,
            U, col0, col1, split, lane, sg, simd_count); break;
        default: moe_down_dedup_impl<8, Q2>(p, inter_in, experts_down, shared_down_q4_g64, output,
            inject_weights, stream_sq_out, tg_expert, tg_mask, tg_slot, tg_weight, tg_shared_w, sq_tg,
            U, col0, col1, split, lane, sg, simd_count); break;
    }
}

template [[host_name("moe_q4_down_dedup_kernel")]]
kernel void moe_down_dedup<false>(constant MoEParams&, device const half*,
    device const uint*, device const uint*, device const uint*, device const int*,
    device const float*, device const float*, device const uchar*, device const uchar*,
    device float*, device const float*, device atomic_float*, uint, uint, uint, uint, uint);
template [[host_name("moe_q2_down_dedup_kernel")]]
kernel void moe_down_dedup<true>(constant MoEParams&, device const half*,
    device const uint*, device const uint*, device const uint*, device const int*,
    device const float*, device const float*, device const uchar*, device const uchar*,
    device float*, device const float*, device atomic_float*, uint, uint, uint, uint, uint);

// ============================================================================
// Q2_G64 per-row MoE kernels (2.50 bpw, 16-byte aligned at H=2048 and I=512)
// ============================================================================
namespace {
// Extract 16 unsigned 2-bit codes from packed uint32_t (LSB-first) as exact FP16
// values centered by -1 (in {-1, 0, 1, 2}) using IEEE binary16 mantissa placement:
//   bits 0..1, 16..17 -> exp 2^10 (0x6400) - 1025.0h => (q0-1, q8-1)
//   bits 2..3, 18..19 -> exp 2^8  (0x5c00) -  257.0h => (q1-1, q9-1)
//   bits 4..5, 20..21 -> exp 2^6  (0x5400) -   65.0h => (q2-1, q10-1)
//   bits 6..7, 22..23 -> exp 2^4  (0x4c00) -   17.0h => (q3-1, q11-1)
// Single shift p8 = packed >> 8 unpacks q4..q7, q12..q15 with the exact same masks.
inline void q2_word_accum1(uint packed, float4 x0, float4 x1, float4 x2, float4 x3,
                           thread float4& acc) {
    const half2 q0_8  = as_type<half2>((packed & 0x00030003u) | 0x64006400u) - half2(1025.0h);
    const half2 q1_9  = as_type<half2>((packed & 0x000c000cu) | 0x5c005c00u) - half2(257.0h);
    const half2 q2_10 = as_type<half2>((packed & 0x00300030u) | 0x54005400u) - half2(65.0h);
    const half2 q3_11 = as_type<half2>((packed & 0x00c000c0u) | 0x4c004c00u) - half2(17.0h);
    const uint p8 = packed >> 8;
    const half2 q4_12 = as_type<half2>((p8 & 0x00030003u) | 0x64006400u) - half2(1025.0h);
    const half2 q5_13 = as_type<half2>((p8 & 0x000c000cu) | 0x5c005c00u) - half2(257.0h);
    const half2 q6_14 = as_type<half2>((p8 & 0x00300030u) | 0x54005400u) - half2(65.0h);
    const half2 q7_15 = as_type<half2>((p8 & 0x00c000c0u) | 0x4c004c00u) - half2(17.0h);
    acc.x = fma(x0.x, float(q0_8.x),  acc.x);
    acc.y = fma(x0.y, float(q1_9.x),  acc.y);
    acc.z = fma(x0.z, float(q2_10.x), acc.z);
    acc.w = fma(x0.w, float(q3_11.x), acc.w);
    acc.x = fma(x1.x, float(q4_12.x), acc.x);
    acc.y = fma(x1.y, float(q5_13.x), acc.y);
    acc.z = fma(x1.z, float(q6_14.x), acc.z);
    acc.w = fma(x1.w, float(q7_15.x), acc.w);
    acc.x = fma(x2.x, float(q0_8.y),  acc.x);
    acc.y = fma(x2.y, float(q1_9.y),  acc.y);
    acc.z = fma(x2.z, float(q2_10.y), acc.z);
    acc.w = fma(x2.w, float(q3_11.y), acc.w);
    acc.x = fma(x3.x, float(q4_12.y), acc.x);
    acc.y = fma(x3.y, float(q5_13.y), acc.y);
    acc.z = fma(x3.z, float(q6_14.y), acc.z);
    acc.w = fma(x3.w, float(q7_15.y), acc.w);
}

// 4-row SIMD32 affine Q2_G64 dot sharing one activation load stream and x_sum.
// At k = 2048, k / 64 == 32 so EVERY lane owns exactly 1 complete 64-weight group
// via 1 coalesced uint4 load + 1 coalesced half2 load (zero outer K loop, zero shuffles!).
template <typename X>
inline float4 q2_dot_quad_words(X x, device const uchar* w0, device const uchar* w1,
                                device const uchar* w2, device const uchar* w3,
                                uint k, uint lane) {
    auto m0 = reinterpret_cast<device const half2*>(w0 + k / 4u);
    auto m1 = reinterpret_cast<device const half2*>(w1 + k / 4u);
    auto m2 = reinterpret_cast<device const half2*>(w2 + k / 4u);
    auto m3 = reinterpret_cast<device const half2*>(w3 + k / 4u);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint i = lane; i < k / 64u; i += 32u) {
        const uint4 p0 = reinterpret_cast<device const uint4*>(w0)[i];
        const uint4 p1 = reinterpret_cast<device const uint4*>(w1)[i];
        const uint4 p2 = reinterpret_cast<device const uint4*>(w2)[i];
        const uint4 p3 = reinterpret_cast<device const uint4*>(w3)[i];
        const float2 sb0 = float2(m0[i]);
        const float2 sb1 = float2(m1[i]);
        const float2 sb2 = float2(m2[i]);
        const float2 sb3 = float2(m3[i]);
        float4 q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f, xsum = 0.0f;
        #pragma clang loop unroll(full)
        for (uint word = 0; word < 4u; ++word) {
            const uint j = i * 16u + 4u * word;
            const float4 x0 = q4_input4(x, j);
            const float4 x1 = q4_input4(x, j + 1u);
            const float4 x2 = q4_input4(x, j + 2u);
            const float4 x3 = q4_input4(x, j + 3u);
            xsum += (x0 + x1) + (x2 + x3);
            q2_word_accum1(p0[word], x0, x1, x2, x3, q0);
            q2_word_accum1(p1[word], x0, x1, x2, x3, q1);
            q2_word_accum1(p2[word], x0, x1, x2, x3, q2);
            q2_word_accum1(p3[word], x0, x1, x2, x3, q3);
        }
        const float xs = (xsum.x + xsum.y) + (xsum.z + xsum.w);
        a0 = fma((q0.x + q0.y) + (q0.z + q0.w), sb0.x, fma(xs, sb0.x + sb0.y, a0));
        a1 = fma((q1.x + q1.y) + (q1.z + q1.w), sb1.x, fma(xs, sb1.x + sb1.y, a1));
        a2 = fma((q2.x + q2.y) + (q2.z + q2.w), sb2.x, fma(xs, sb2.x + sb2.y, a2));
        a3 = fma((q3.x + q3.y) + (q3.z + q3.w), sb3.x, fma(xs, sb3.x + sb3.y, a3));
    }
    return float4(simd_sum(a0), simd_sum(a1), simd_sum(a2), simd_sum(a3));
}

// Preloaded 32-weight (half-group) Q2_G64 dot for split-SIMD16 down projection at I=512.
template <typename X>
inline float q2_dot_uint2_preloaded(X x, uint vec_base, uint2 packed, float2 sb) {
    float4 q = 0.0f, xsum = 0.0f;
    #pragma clang loop unroll(full)
    for (uint word = 0; word < 2u; ++word) {
        const uint j = vec_base + 4u * word;
        const float4 x0 = q4_input4(x, j);
        const float4 x1 = q4_input4(x, j + 1u);
        const float4 x2 = q4_input4(x, j + 2u);
        const float4 x3 = q4_input4(x, j + 3u);
        xsum += (x0 + x1) + (x2 + x3);
        q2_word_accum1(packed[word], x0, x1, x2, x3, q);
    }
    const float xs = (xsum.x + xsum.y) + (xsum.z + xsum.w);
    const float qs = (q.x + q.y) + (q.z + q.w);
    return fma(qs, sb.x, xs * (sb.x + sb.y));
}

// General fallback affine Q2_G64 dot (4-byte aligned) for arbitrary k % 64 == 0.
template <typename X>
inline float q2_dot_fallback(X x, device const uchar* w, uint k, uint lane) {
    auto meta = reinterpret_cast<device const half2*>(w + k / 4u);
    auto packed_w = reinterpret_cast<device const uint*>(w);
    float acc = 0.0f;
    for (uint i = lane; i < k / 16u; i += 32u) {
        const uint word = packed_w[i];
        const float2 sb = float2(meta[i >> 2]);
        const uint j = 4u * i;
        const float4 x0 = q4_input4(x, j);
        const float4 x1 = q4_input4(x, j + 1u);
        const float4 x2 = q4_input4(x, j + 2u);
        const float4 x3 = q4_input4(x, j + 3u);
        float4 q = 0.0f;
        q2_word_accum1(word, x0, x1, x2, x3, q);
        const float4 xs4 = (x0 + x1) + (x2 + x3);
        const float xs = (xs4.x + xs4.y) + (xs4.z + xs4.w);
        const float qs = (q.x + q.y) + (q.z + q.w);
        acc = fma(qs, sb.x, fma(xs, sb.x + sb.y, acc));
    }
    return simd_sum(acc);
}
} // namespace

// Identical ABI, grid, and TG contract to moe_q4_gate_up_swiglu_v2_kernel, with
// routed experts packed in Q2_G64 (640 B/row at H=2048) and shared expert in Q4_G64.
kernel void moe_q2_gate_up_swiglu_v2_kernel(constant MoEParams& p [[buffer(0)]],
                                            device const float* hidden [[buffer(1)]],
                                            device const float* router_logits [[buffer(2)]],
                                            device int* topk_indices [[buffer(3)]],
                                            device float* topk_weights [[buffer(4)]],
                                            device const uchar* experts_gate_up_q2_g64 [[buffer(5)]],
                                            device const uchar* shared_gate_q4_g64 [[buffer(6)]],
                                            device const uchar* shared_up_q4_g64 [[buffer(7)]],
                                            device const uchar* shared_gate_proj_q4_g64 [[buffer(8)]],
                                            device half* inter_out [[buffer(9)]],
                                            device float* shared_weight_out [[buffer(10)]],
                                            uint3 group [[threadgroup_position_in_grid]],
                                            uint lane [[thread_index_in_simdgroup]],
                                            uint sg [[simdgroup_index_in_threadgroup]],
                                            uint simd_count [[simdgroups_per_threadgroup]]) {
    const uint row = group.z, slot = group.y, h = p.hidden_size;
    const uint mid = p.intermediate_size, shared = p.shared_intermediate_size, stride = max(mid, shared);
    const bool is_shared = slot == p.top_k;
    if (row >= p.rows || slot > p.top_k || h == 0 || (h % 64u) != 0u) return;

    const bool fuse_router = (p.reserved & moe_flag_fuse_router_topk) != 0;
    const bool interleaved = (p.reserved & moe_flag_interleaved_gate_up) != 0;

    threadgroup float candidates[8][8];
    threadgroup uint experts_tg[8][8];
    threadgroup float partial[8];

    int expert = -1;
    if (!is_shared) {
        if (fuse_router) {
            if (p.top_k == 0 || p.top_k > moe_max_topk || p.num_experts == 0 ||
                p.num_experts > moe_max_experts || p.top_k > p.num_experts) return;
            const bool need_weights = (group.x == 0 && slot == 0);
            const uint k_need = need_weights ? p.top_k : (slot + 1u);
            const uint num_chunks = (p.num_experts + 31u) / 32u;
            device const float* row_logits = router_logits + ulong(row) * p.num_experts;
            for (uint chunk = sg; chunk < num_chunks; chunk += simd_count) {
                const uint idx0 = chunk * 32u + lane;
                const float score = idx0 < p.num_experts ? row_logits[idx0] : -INFINITY;
                uint index = idx0 < p.num_experts ? idx0 : ~0u;
                float value = score;
                for (uint i = 0; i < k_need; ++i) {
                    const float best = simd_max(value);
                    const uint exp_id = simd_min(value == best ? index : ~0u);
                    if (lane == 0) { candidates[chunk][i] = best; experts_tg[chunk][i] = exp_id; }
                    if (index == exp_id) { value = -INFINITY; index = ~0u; }
                    if (need_weights && i == 0 && p.norm_topk_prob == 0) {
                        const float mass = simd_sum(best == -INFINITY ? 0.0f : exp(score - best));
                        if (lane == 0) partial[chunk] = mass;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint next = 0u, selected = ~0u;
            float local_mass = 0.0f;
            const float first = (need_weights && sg == 0)
                ? simd_max(lane < num_chunks ? candidates[lane][0] : -INFINITY) : 0.0f;
            for (uint i = 0; i < k_need; ++i) {
                const bool valid = lane < num_chunks && next < k_need;
                const float v = valid ? candidates[lane][next] : -INFINITY;
                const uint id = valid ? experts_tg[lane][next] : ~0u;
                const float best = simd_max(v);
                const uint winner = simd_min(v == best ? id : ~0u);
                if (id == winner && v == best) ++next;
                if (i == slot) expert = int(winner);
                if (need_weights && sg == 0 && lane == i) {
                    selected = winner;
                    local_mass = (best == -INFINITY) ? 0.0f : exp(best - first);
                }
            }
            if (need_weights && sg == 0) {
                float denom_term = 0.0f;
                if (p.norm_topk_prob != 0) {
                    denom_term = lane < p.top_k ? local_mass : 0.0f;
                } else if (lane < num_chunks) {
                    const float c0 = candidates[lane][0];
                    denom_term = c0 == -INFINITY ? 0.0f : partial[lane] * exp(c0 - first);
                }
                const float denom = simd_sum(denom_term);
                if (lane < p.top_k) {
                    const ulong offset = ulong(row) * p.top_k + lane;
                    topk_indices[offset] = int(selected);
                    topk_weights[offset] = local_mass / denom;
                }
            }
        } else {
            expert = topk_indices[ulong(row) * p.top_k + slot];
        }
    }

    device const float* x = hidden + ulong(row) * h;
    const bool x_aligned = (reinterpret_cast<ulong>(x) & 15ul) == 0ul;
    device half* dst = inter_out + (ulong(row) * (ulong(p.top_k) + 1ul) + slot) * stride;
    const uint width = is_shared ? shared : mid;
    const uint col0 = 2u * (group.x * simd_count + sg);
    const uint col1 = col0 + 1u;

    if (is_shared && group.x == 0 && sg == 0) {
        const float gate = (h == 2048u && x_aligned && (reinterpret_cast<ulong>(shared_gate_proj_q4_g64) & 15ul) == 0)
            ? q4_dot_words<64, 4, false, 32, 2>(AlignedFloatIn{reinterpret_cast<device const float4*>(x)},
                                                shared_gate_proj_q4_g64, nullptr, 2048u, lane).x
            : q4_dot_fallback<64>(x, shared_gate_proj_q4_g64, h, lane);
        if (lane == 0) shared_weight_out[row] = qwen_sigmoid<true>(gate);
    }

    if (col0 < width) {
        const bool has_col1 = col1 < width;
        float2 gu0 = 0.0f, gu1 = 0.0f;
        if (is_shared) {
            const uint bytes = q4_row_bytes<64>(h);
            device const uchar* g0 = shared_gate_q4_g64 + ulong(col0) * bytes;
            device const uchar* u0 = shared_up_q4_g64 + ulong(col0) * bytes;
            if (has_col1) {
                device const uchar* g1 = g0 + bytes;
                device const uchar* u1 = u0 + bytes;
                const ulong addr = reinterpret_cast<ulong>(g0) | reinterpret_cast<ulong>(u0) |
                                   reinterpret_cast<ulong>(g1) | reinterpret_cast<ulong>(u1);
                if (h == 2048u && x_aligned && (addr & 15ul) == 0) {
                    const float4 q = q4_dot_quad_words<64, 2>(AlignedFloatIn{reinterpret_cast<device const float4*>(x)},
                                                              g0, u0, g1, u1, 2048u, lane);
                    gu0 = q.xy;
                    gu1 = q.zw;
                } else {
                    gu0 = float2(q4_dot_fallback<64>(x, g0, h, lane), q4_dot_fallback<64>(x, u0, h, lane));
                    gu1 = float2(q4_dot_fallback<64>(x, g1, h, lane), q4_dot_fallback<64>(x, u1, h, lane));
                }
            } else {
                gu0 = float2(q4_dot_fallback<64>(x, g0, h, lane), q4_dot_fallback<64>(x, u0, h, lane));
            }
        } else if (expert >= 0 && uint(expert) < p.num_experts) {
            const uint bytes = q2_g64_row_bytes(h);
            device const uchar* base_e = experts_gate_up_q2_g64 + ulong(expert) * (2ul * mid) * bytes;
            device const uchar* g0 = interleaved ? base_e + ulong(2u * col0) * bytes
                                                 : base_e + ulong(col0) * bytes;
            device const uchar* u0 = interleaved ? g0 + bytes
                                                 : g0 + ulong(mid) * bytes;
            if (has_col1) {
                device const uchar* g1 = interleaved ? g0 + 2ul * bytes : g0 + bytes;
                device const uchar* u1 = interleaved ? g0 + 3ul * bytes : u0 + bytes;
                const ulong addr = reinterpret_cast<ulong>(g0) | reinterpret_cast<ulong>(u0) |
                                   reinterpret_cast<ulong>(g1) | reinterpret_cast<ulong>(u1);
                if (h == 2048u && x_aligned && (addr & 15ul) == 0) {
                    const float4 q = q2_dot_quad_words(AlignedFloatIn{reinterpret_cast<device const float4*>(x)},
                                                       g0, u0, g1, u1, 2048u, lane);
                    gu0 = q.xy;
                    gu1 = q.zw;
                } else {
                    gu0 = float2(q2_dot_fallback(x, g0, h, lane), q2_dot_fallback(x, u0, h, lane));
                    gu1 = float2(q2_dot_fallback(x, g1, h, lane), q2_dot_fallback(x, u1, h, lane));
                }
            } else {
                gu0 = float2(q2_dot_fallback(x, g0, h, lane), q2_dot_fallback(x, u0, h, lane));
            }
        }
        if (lane == 0) {
            dst[col0] = half(moe_swiglu(gu0.x, gu0.y));
            if (has_col1) dst[col1] = half(moe_swiglu(gu1.x, gu1.y));
            else if (col1 < stride) dst[col1] = half(0.0f);
        }
        return;
    }
    if (lane == 0) {
        if (col0 < stride) dst[col0] = half(0.0f);
        if (col1 < stride) dst[col1] = half(0.0f);
    }
}

// Identical ABI, grid, and TG contract to moe_q4_down_reduce_v2_kernel, with
// routed experts packed in Q2_G64 (160 B/row at I=512, 16-byte aligned) and
// shared expert in Q4_G64 + fused HC inject & stream_sq atomics.
kernel void moe_q2_down_reduce_v2_kernel(constant MoEParams& p [[buffer(0)]],
                                         device const half* inter_in [[buffer(1)]],
                                         device const int* topk_indices [[buffer(2)]],
                                         device const float* topk_weights [[buffer(3)]],
                                         device const float* shared_weight [[buffer(4)]],
                                         device const uchar* experts_down_q2_g64 [[buffer(5)]],
                                         device const uchar* shared_down_q4_g64 [[buffer(6)]],
                                         device float* output [[buffer(7)]],
                                         device const float* inject_weights [[buffer(8)]],
                                         device atomic_float* stream_sq_out [[buffer(9)]],
                                         uint2 group [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]],
                                         uint lane [[thread_index_in_simdgroup]],
                                         uint sg [[simdgroup_index_in_threadgroup]],
                                         uint simd_count [[simdgroups_per_threadgroup]]) {
    const uint row = group.y, h = p.hidden_size;
    const uint mid = p.intermediate_size, shared = p.shared_intermediate_size, stride = max(mid, shared);
    if (row >= p.rows || shared == 0 || shared % 64u != 0u ||
        (p.top_k != 0 && (mid == 0 || mid % 64u != 0u))) return;

    const ulong base_col = ulong(group.x) * simd_count * 2ul;
    if (base_col >= h) return;

    const ulong weight_addr = reinterpret_cast<ulong>(experts_down_q2_g64) |
                              reinterpret_cast<ulong>(shared_down_q4_g64);
    const bool split = p.top_k <= moe_max_topk && mid == 512u && shared == 512u && (weight_addr & 15ul) == 0ul;
    const bool cache_routes = p.top_k <= moe_max_topk;
    const ulong slots = ulong(p.top_k) + 1ul;
    device const half* x = inter_in + ulong(row) * slots * stride;
    const bool x_aligned = (reinterpret_cast<ulong>(x) & 7ul) == 0ul;
    device const int* ids = topk_indices + ulong(row) * p.top_k;
    device const float* weights = topk_weights + ulong(row) * p.top_k;

    threadgroup Q4Route routes[moe_max_topk];
    threadgroup uint valid_routes;
    threadgroup float shared_scale;
    threadgroup float sq_tg[32 * 4];

    if (tid == 0) {
        shared_scale = shared_weight[row];
        if (cache_routes) {
            uint count = 0u;
            for (uint r = 0; r < p.top_k; ++r) {
                const int expert = ids[r];
                if (expert < 0 || uint(expert) >= p.num_experts) continue;
                const Q4Route route = {expert, r, weights[r]};
                uint i = count++;
                for (; i != 0 && routes[i - 1].expert > route.expert; --i) routes[i] = routes[i - 1];
                routes[i] = route;
            }
            valid_routes = count;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint col0 = uint(base_col) + 2u * sg;
    const uint col1 = col0 + 1u;
    float y0 = 0.0f, y1 = 0.0f;

    if (split) {
        const uint col = col0 + (lane >> 4);
        const uint lane16 = lane & 15u;
        const uint grp64 = lane16 >> 1;
        const uint vec_base = lane16 * 8u;
        float sum = 0.0f;
        if (col < h) {
            constexpr ulong dn_stride = 160ul; // q2_g64_row_bytes(512)
            constexpr ulong sh_stride = 288ul; // q4_row_bytes<64>(512)
            const ulong expert_stride = ulong(h) * dn_stride;
            device const uchar* dn_base = experts_down_q2_g64 + ulong(col) * dn_stride;
            device const uchar* ws = shared_down_q4_g64 + ulong(col) * sh_stride;
            const uint vr = valid_routes;
            if (vr == 8u && x_aligned) {
                auto x_slot = [&](uint sl) {
                    return AlignedHalfIn{reinterpret_cast<device const half4*>(x + ulong(sl) * 512u)};
                };
                // 4-deep software-pipelined uint2 (128B coalesced across 16 lanes) + half2 loader.
                device const uchar* w = dn_base + ulong(routes[0].expert) * expert_stride;
                uint2 p0 = reinterpret_cast<device const uint2*>(w)[lane16];
                half2 h0 = reinterpret_cast<device const half2*>(w + 128)[grp64];

                w = dn_base + ulong(routes[1].expert) * expert_stride;
                uint2 p1 = reinterpret_cast<device const uint2*>(w)[lane16];
                half2 h1 = reinterpret_cast<device const half2*>(w + 128)[grp64];

                w = dn_base + ulong(routes[2].expert) * expert_stride;
                uint2 p2 = reinterpret_cast<device const uint2*>(w)[lane16];
                half2 h2 = reinterpret_cast<device const half2*>(w + 128)[grp64];

                w = dn_base + ulong(routes[3].expert) * expert_stride;
                uint2 p3 = reinterpret_cast<device const uint2*>(w)[lane16];
                half2 h3 = reinterpret_cast<device const half2*>(w + 128)[grp64];

                sum = fma(routes[0].weight, q2_dot_uint2_preloaded(x_slot(routes[0].slot), vec_base, p0, float2(h0)), sum);
                w = dn_base + ulong(routes[4].expert) * expert_stride;
                p0 = reinterpret_cast<device const uint2*>(w)[lane16];
                h0 = reinterpret_cast<device const half2*>(w + 128)[grp64];

                sum = fma(routes[1].weight, q2_dot_uint2_preloaded(x_slot(routes[1].slot), vec_base, p1, float2(h1)), sum);
                w = dn_base + ulong(routes[5].expert) * expert_stride;
                p1 = reinterpret_cast<device const uint2*>(w)[lane16];
                h1 = reinterpret_cast<device const half2*>(w + 128)[grp64];

                sum = fma(routes[2].weight, q2_dot_uint2_preloaded(x_slot(routes[2].slot), vec_base, p2, float2(h2)), sum);
                w = dn_base + ulong(routes[6].expert) * expert_stride;
                p2 = reinterpret_cast<device const uint2*>(w)[lane16];
                h2 = reinterpret_cast<device const half2*>(w + 128)[grp64];

                sum = fma(routes[3].weight, q2_dot_uint2_preloaded(x_slot(routes[3].slot), vec_base, p3, float2(h3)), sum);
                w = dn_base + ulong(routes[7].expert) * expert_stride;
                p3 = reinterpret_cast<device const uint2*>(w)[lane16];
                h3 = reinterpret_cast<device const half2*>(w + 128)[grp64];

                sum = fma(routes[4].weight, q2_dot_uint2_preloaded(x_slot(routes[4].slot), vec_base, p0, float2(h0)), sum);
                const uint4 ps = reinterpret_cast<device const uint4*>(ws)[lane16];
                const half2 hs = reinterpret_cast<device const half2*>(ws + 256)[grp64];

                sum = fma(routes[5].weight, q2_dot_uint2_preloaded(x_slot(routes[5].slot), vec_base, p1, float2(h1)), sum);
                sum = fma(routes[6].weight, q2_dot_uint2_preloaded(x_slot(routes[6].slot), vec_base, p2, float2(h2)), sum);
                sum = fma(routes[7].weight, q2_dot_uint2_preloaded(x_slot(routes[7].slot), vec_base, p3, float2(h3)), sum);
                sum = fma(shared_scale, q4_dot_uint4_preloaded(x_slot(p.top_k), vec_base, ps, float2(hs)), sum);
            } else {
                for (uint r = 0; r < vr; ++r) {
                    const Q4Route route = routes[r];
                    device const uchar* w = dn_base + ulong(route.expert) * expert_stride;
                    const uint2 pk = reinterpret_cast<device const uint2*>(w)[lane16];
                    const float2 sb = float2(reinterpret_cast<device const half2*>(w + 128)[grp64]);
                    sum = fma(route.weight, q2_dot_uint2_preloaded(x + ulong(route.slot) * 512u, vec_base, pk, sb), sum);
                }
                const uint4 ps = reinterpret_cast<device const uint4*>(ws)[lane16];
                const float2 sbs = float2(reinterpret_cast<device const half2*>(ws + 256)[grp64]);
                sum = fma(shared_scale, q4_dot_uint4_preloaded(x + ulong(p.top_k) * 512u, vec_base, ps, sbs), sum);
            }
            sum = q4_sum<16>(sum);
        }
        y0 = simd_broadcast(sum, 0);
        y1 = simd_broadcast(sum, 16);
    } else {
        const uint down_bytes = q2_g64_row_bytes(mid);
        const uint sh_bytes = q4_row_bytes<64>(shared);
        const uint count = cache_routes ? valid_routes : p.top_k;
        for (uint d = 0; d < 2u; ++d) {
            const uint col = col0 + d;
            if (col >= h) continue;
            float sum = 0.0f;
            Q4Route route = {-1, 0, 0.0f};
            for (uint r = 0; r < count; ++r) {
                route = cache_routes ? routes[r] : q4_next_route(ids, weights, count, route);
                if (route.slot == p.top_k) break;
                if (route.expert < 0 || uint(route.expert) >= p.num_experts) continue;
                device const uchar* w = experts_down_q2_g64 + (ulong(route.expert) * h + col) * down_bytes;
                const float value = q2_dot_fallback(x + ulong(route.slot) * stride, w, mid, lane);
                if (lane == 0) sum = fma(route.weight, value, sum);
            }
            device const uchar* ws = shared_down_q4_g64 + ulong(col) * sh_bytes;
            const float y = q4_dot_fallback<64>(x + ulong(p.top_k) * stride, ws, shared, lane);
            if (lane == 0) sum = fma(shared_scale, y, sum);
            const float bsum = simd_broadcast(sum, 0);
            if (d == 0) y0 = bsum;
            else y1 = bsum;
        }
    }

    const bool fuse_inject = (p.reserved & moe_flag_fuse_hc_inject) != 0;
    const bool accum_sq = fuse_inject && (p.reserved & moe_flag_accum_stream_sq) != 0;
    if (accum_sq) {
        hc_inject_sq_2col(output, inject_weights, stream_sq_out, sq_tg,
                          row, h, col0, col1, y0, y1, lane, sg, simd_count);
    } else if (fuse_inject) {
        if (lane < 4 && col0 < h) {
            const ulong stream = ulong(row) * 4u + lane;
            const float inj = inject_weights[stream];
            const ulong off0 = stream * h + col0;
            output[off0] = fma(inj, y0, output[off0]);
            if (col1 < h) output[off0 + 1] = fma(inj, y1, output[off0 + 1]);
        }
    } else {
        if (lane == 0 && col0 < h) {
            output[ulong(row) * h + col0] = y0;
            if (col1 < h) output[ulong(row) * h + col1] = y1;
        }
    }
}

// ============================================================================
// Wave 1A (Part 2): High-Speed Q3_G64 Routed MoE Decode (v2) & Dedup (M=1..8)
// ============================================================================
// Wire layout (format::Q3Block64): 28 bytes (7 uint32_t) per 64-weight group:
//   word 0:      half2 {scale, bias}
//   words 1..3:  96 bits = 32 x 3-bit unsigned codes q[0..31] (LSB-first)
//   words 4..6:  96 bits = 32 x 3-bit unsigned codes q[32..63] (LSB-first)
// Row strides: H=2048 -> 32 * 28 = 896 B (16B-aligned), I=512 -> 8 * 28 = 224 B (16B-aligned).
namespace {
inline uint q3_g64_row_bytes(uint k) { return (k / 64u) * 28u; }
inline uint q3_g64_row_words(uint k) { return (k / 64u) * 7u; }

// Realign 3 packed uint32s (32 x 3-bit LSB-first codes) into 4 x 24-bit words
// holding 8 consecutive 3-bit codes each in bits [0..23] (zero branch boundaries).
inline uint4 q3_split32(uint3 p3) {
    return uint4(
        p3.x,
        (p3.x >> 24) | (p3.y << 8),
        (p3.y >> 16) | (p3.z << 16),
        p3.z >> 8
    );
}

// Extract 8 unsigned 3-bit codes from bits [0..23] of u centered by -4 (in [-4, +3])
// via IEEE binary16 mantissa placement:
//   p = (u & 0x00000fffu) | ((u << 4) & 0x0fff0000u)
//   lo16(p) -> q0(0..2), q1(3..5), q2(6..8), q3(9..11)
//   hi16(p) -> q4(16..18), q5(19..21), q6(22..24), q7(25..27)
inline void q3_24b_accum1(uint u, float4 x0, float4 x1, thread float4& acc) {
    const uint p = (u & 0x00000fffu) | ((u << 4) & 0x0fff0000u);
    const half2 q04 = as_type<half2>((p & 0x00070007u) | 0x64006400u) - half2(1028.0h);
    const half2 q15 = as_type<half2>((p & 0x00380038u) | 0x58005800u) - half2(132.0h);
    const half2 q26 = as_type<half2>((p & 0x01c001c0u) | 0x4c004c00u) - half2(20.0h);
    const half2 q37 = as_type<half2>(((p >> 9) & 0x00070007u) | 0x64006400u) - half2(1028.0h);
    acc.x = fma(x0.x, float(q04.x), acc.x);
    acc.y = fma(x0.y, float(q15.x), acc.y);
    acc.z = fma(x0.z, float(q26.x), acc.z);
    acc.w = fma(x0.w, float(q37.x), acc.w);
    acc.x = fma(x1.x, float(q04.y), acc.x);
    acc.y = fma(x1.y, float(q15.y), acc.y);
    acc.z = fma(x1.z, float(q26.y), acc.z);
    acc.w = fma(x1.w, float(q37.y), acc.w);
}

inline void q3_decode_24b_f16(uint u, half scale, half bias4,
                              thread half4& w0, thread half4& w1) {
    const uint p = (u & 0x00000fffu) | ((u << 4) & 0x0fff0000u);
    const half2 q04 = fma(as_type<half2>((p & 0x00070007u) | 0x64006400u) - half2(1028.0h), scale, bias4);
    const half2 q15 = fma(as_type<half2>((p & 0x00380038u) | 0x58005800u) - half2(132.0h),  scale, bias4);
    const half2 q26 = fma(as_type<half2>((p & 0x01c001c0u) | 0x4c004c00u) - half2(20.0h),   scale, bias4);
    const half2 q37 = fma(as_type<half2>(((p >> 9) & 0x00070007u) | 0x64006400u) - half2(1028.0h), scale, bias4);
    w0 = half4(q04.x, q15.x, q26.x, q37.x);
    w1 = half4(q04.y, q15.y, q26.y, q37.y);
}

// Preloaded 32-weight (half-block) Q3_G64 dot for split-SIMD16 down projection at I=512.
template <typename X>
inline float q3_dot_uint3_preloaded(X x, uint vec_base, uint3 p3, float2 sb) {
    const uint4 u = q3_split32(p3);
    float4 q = 0.0f, xsum = 0.0f;
    #pragma clang loop unroll(full)
    for (uint word = 0u; word < 4u; ++word) {
        const float4 x0 = q4_input4(x, vec_base + 2u * word);
        const float4 x1 = q4_input4(x, vec_base + 2u * word + 1u);
        xsum += x0 + x1;
        q3_24b_accum1(u[word], x0, x1, q);
    }
    const float xs = (xsum.x + xsum.y) + (xsum.z + xsum.w);
    const float qs = (q.x + q.y) + (q.z + q.w);
    return fma(qs, sb.x, xs * fma(4.0f, sb.x, sb.y));
}

// Preloaded complete 64-weight Q3Block64 dot: f = {affine, p0, p1, p2}, g = {p3, p4, p5}.
template <bool CachedSum = false, typename X>
inline float q3_dot_block64_preloaded(X x, uint vec_base64, uint4 f, uint3 g, float xs = 0.0f) {
    const float2 sb = float2(as_type<half2>(f.x));
    const uint4 ua = q3_split32(uint3(f.y, f.z, f.w));
    const uint4 ub = q3_split32(g);
    float4 q = 0.0f, xsum = 0.0f;
    #pragma clang loop unroll(full)
    for (uint word = 0u; word < 4u; ++word) {
        const float4 x0 = q4_input4(x, vec_base64 + 2u * word);
        const float4 x1 = q4_input4(x, vec_base64 + 2u * word + 1u);
        if constexpr (!CachedSum) xsum += x0 + x1;
        q3_24b_accum1(ua[word], x0, x1, q);
    }
    #pragma clang loop unroll(full)
    for (uint word = 0u; word < 4u; ++word) {
        const float4 x0 = q4_input4(x, vec_base64 + 8u + 2u * word);
        const float4 x1 = q4_input4(x, vec_base64 + 8u + 2u * word + 1u);
        if constexpr (!CachedSum) xsum += x0 + x1;
        q3_24b_accum1(ub[word], x0, x1, q);
    }
    if constexpr (!CachedSum) xs = (xsum.x + xsum.y) + (xsum.z + xsum.w);
    const float qs = (q.x + q.y) + (q.z + q.w);
    return fma(qs, sb.x, xs * fma(4.0f, sb.x, sb.y));
}

// 2-row SIMD32 affine Q3_G64 dot (gate + up pair): at k=2048 (32 blocks = 32 lanes!),
// every lane owns 1 complete 64-weight Q3Block64 and pre-issues BOTH packed_uint4 + packed_uint3
// for both rows upfront (ONLY 14 weight regs -> maximum M5 Pro occupancy + full DRAM MLP!).
template <typename X>
inline float2 q3_dot_pair_words(X x, device const uchar* w0, device const uchar* w1,
                                uint k, uint lane) {
    auto r0 = reinterpret_cast<device const uint*>(w0);
    auto r1 = reinterpret_cast<device const uint*>(w1);
    float a0 = 0.0f, a1 = 0.0f;
    for (uint blk = lane; blk < k / 64u; blk += 32u) {
        const uint boff = blk * 7u;
        const uint4 f0 = uint4(*reinterpret_cast<device const packed_uint4*>(r0 + boff));
        const uint3 g0 = uint3(*reinterpret_cast<device const packed_uint3*>(r0 + boff + 4u));
        const uint4 f1 = uint4(*reinterpret_cast<device const packed_uint4*>(r1 + boff));
        const uint3 g1 = uint3(*reinterpret_cast<device const packed_uint3*>(r1 + boff + 4u));

        const uint4 u0a = q3_split32(uint3(f0.y, f0.z, f0.w));
        const uint4 u1a = q3_split32(uint3(f1.y, f1.z, f1.w));
        float4 q0 = 0.0f, q1 = 0.0f, xsum = 0.0f;
        const uint j0 = blk * 16u;
        #pragma clang loop unroll(full)
        for (uint word = 0u; word < 4u; ++word) {
            const float4 x0 = q4_input4(x, j0 + 2u * word);
            const float4 x1 = q4_input4(x, j0 + 2u * word + 1u);
            xsum += x0 + x1;
            q3_24b_accum1(u0a[word], x0, x1, q0);
            q3_24b_accum1(u1a[word], x0, x1, q1);
        }

        const uint4 u0b = q3_split32(g0);
        const uint4 u1b = q3_split32(g1);
        const uint j1 = j0 + 8u;
        #pragma clang loop unroll(full)
        for (uint word = 0u; word < 4u; ++word) {
            const float4 x0 = q4_input4(x, j1 + 2u * word);
            const float4 x1 = q4_input4(x, j1 + 2u * word + 1u);
            xsum += x0 + x1;
            q3_24b_accum1(u0b[word], x0, x1, q0);
            q3_24b_accum1(u1b[word], x0, x1, q1);
        }

        const float xs = (xsum.x + xsum.y) + (xsum.z + xsum.w);
        const float2 sb0 = float2(as_type<half2>(f0.x));
        const float2 sb1 = float2(as_type<half2>(f1.x));
        a0 = fma((q0.x + q0.y) + (q0.z + q0.w), sb0.x, fma(xs, fma(4.0f, sb0.x, sb0.y), a0));
        a1 = fma((q1.x + q1.y) + (q1.z + q1.w), sb1.x, fma(xs, fma(4.0f, sb1.x, sb1.y), a1));
    }
    return float2(simd_sum(a0), simd_sum(a1));
}

// 4-row SIMD32 affine Q3_G64 dot: runs two ultra-low-register 2-row pairs (peak ~34 regs -> max occupancy!).
template <typename X>
inline float4 q3_dot_quad_words(X x, device const uchar* w0, device const uchar* w1,
                                device const uchar* w2, device const uchar* w3,
                                uint k, uint lane) {
    const float2 ab = q3_dot_pair_words(x, w0, w1, k, lane);
    const float2 cd = q3_dot_pair_words(x, w2, w3, k, lane);
    return float4(ab, cd);
}

// General fallback affine Q3_G64 dot (4-byte aligned) for arbitrary k % 64 == 0.
template <typename X>
inline float q3_dot_fallback(X x, device const uchar* w, uint k, uint lane) {
    auto wu = reinterpret_cast<device const uint*>(w);
    const uint hb = lane & 1u;
    const uint leader = lane & ~1u;
    const uint woff = 1u + 3u * hb;
    float acc = 0.0f;
    for (uint hi = lane; hi < k / 32u; hi += 32u) {
        const uint blk_off = (hi >> 1) * 7u;
        const uint b = (hb == 0u) ? wu[blk_off] : 0u;
        const float2 sb = float2(as_type<half2>(simd_shuffle(b, leader)));
        const uint p_off = blk_off + woff;
        const uint3 p3 = uint3(wu[p_off], wu[p_off + 1u], wu[p_off + 2u]);
        acc += q3_dot_uint3_preloaded(x, hi * 8u, p3, sb);
    }
    return simd_sum(acc);
}

// Helper: load one 32-weight half-block (hb in {0,1}) of Q3Block64 unconditionally
// with ZERO branch divergence and ZERO simd_shuffle stall (preserves 4-deep DRAM MLP!).
inline void q3_load_half_vec(device const uint* row_u32, uint blk_off, uint hb,
                             thread half2& sb, thread uint3& p3) {
    sb = as_type<half2>(row_u32[blk_off]);
    p3 = uint3(*reinterpret_cast<device const packed_uint3*>(row_u32 + blk_off + 1u + 3u * hb));
}

// 2-row batched Q3_G64 dot: reads w0 and w1 ONCE across all M tokens while sharing
// activation loads across both rows with compact single-body packed vector loads
// + anti-hoist 1-word subloop (tiny I-cache, ZERO register spill even at M=5!).
template <uint M, typename BatchX>
inline void q3_dot_batch_2row(BatchX x, device const uchar* w0, device const uchar* w1,
                              uint k, uint lane,
                              thread float out0[M], thread float out1[M]) {
    auto r0 = reinterpret_cast<device const uint*>(w0);
    auto r1 = reinterpret_cast<device const uint*>(w1);
    const uint hb = lane & 1u;
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < M; ++m) { out0[m] = 0.0f; out1[m] = 0.0f; }

    #pragma clang loop unroll(disable)
    for (uint hi = lane; hi < k / 32u; hi += 32u) {
        const uint blk_off = (hi >> 1) * 7u;
        half2 h0, h1;
        uint3 p0, p1;
        q3_load_half_vec(r0, blk_off, hb, h0, p0);
        q3_load_half_vec(r1, blk_off, hb, h1, p1);
        const half s0 = h0.x, bias0 = half(fma(4.0f, float(h0.x), float(h0.y)));
        const half s1 = h1.x, bias1 = half(fma(4.0f, float(h1.x), float(h1.y)));
        const uint4 u0v = q3_split32(p0);
        const uint4 u1v = q3_split32(p1);

        const auto accumulate_word = [&](uint word) {
            const uint u0 = (word == 0u) ? u0v.x : ((word == 1u) ? u0v.y : ((word == 2u) ? u0v.z : u0v.w));
            const uint u1 = (word == 0u) ? u1v.x : ((word == 1u) ? u1v.y : ((word == 2u) ? u1v.z : u1v.w));
            half4 w0a, w0b, w1a, w1b;
            q3_decode_24b_f16(u0, s0, bias0, w0a, w0b);
            q3_decode_24b_f16(u1, s1, bias1, w1a, w1b);
            const uint j = hi * 8u + 2u * word;
            #pragma clang loop unroll(full)
            for (uint m = 0u; m < M; ++m) {
                const float4 x0 = q4_batch_input4(x, m, j);
                out0[m] = q4_fma_dot4_h(x0, w0a, out0[m]);
                out1[m] = q4_fma_dot4_h(x0, w1a, out1[m]);
                const float4 x1 = q4_batch_input4(x, m, j + 1u);
                out0[m] = q4_fma_dot4_h(x1, w0b, out0[m]);
                out1[m] = q4_fma_dot4_h(x1, w1b, out1[m]);
            }
        };
        if constexpr (M == 1u) {
            #pragma clang loop unroll(full)
            for (uint word = 0u; word < 4u; ++word) accumulate_word(word);
        } else {
            #pragma clang loop unroll(disable)
            for (uint word = 0u; word < 4u; ++word) accumulate_word(word);
        }
    }
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < M; ++m) {
        out0[m] = simd_sum(out0[m]);
        out1[m] = simd_sum(out1[m]);
    }
}

template <uint Cnt, bool Native>
inline void moe_gu_q3_routed_dedup_batch(constant MoEParams& p, device const float* hidden,
                                         uint expert, uint mask, device const int* slot_map,
                                         device const uchar* experts_gate_up_q3_g64,
                                         device half* inter_out,
                                         uint col0, uint col1, uint stride, bool interleaved, uint lane) {
    const uint h = Native ? 2048u : p.hidden_size, mid = Native ? 512u : p.intermediate_size;
    uint toks[moe_max_batch] = {};
    int slots_m[Cnt];
    // Compile route expansion with the same count as the dot products.
    #pragma clang loop unroll(full)
    for (uint i = 0; i < Cnt; ++i) {
        const uint token = ctz(mask);
        toks[i] = token;
        slots_m[i] = slot_map[token];
        mask &= mask - 1u;
    }
    const ulong tok_stride = Native ? 9ul * 512ul : (ulong(p.top_k) + 1ul) * stride;
    if (!Native && col0 >= mid) {
        if (lane == 0) {
            #pragma clang loop unroll(full)
            for (uint a = 0u; a < Cnt; ++a) {
                device half* dst = inter_out + ulong(toks[a]) * tok_stride + ulong(uint(slots_m[a])) * stride;
                if (col0 < stride) dst[col0] = half(0.0f);
                if (col1 < stride) dst[col1] = half(0.0f);
            }
        }
        return;
    }

    const bool has_col1 = Native || col1 < mid;
    const bool x_aligned = Native || ((reinterpret_cast<ulong>(hidden) | ulong(h * 4u)) & 15ul) == 0ul;
    if constexpr (Native) interleaved = true;
    const uint bytes = q3_g64_row_bytes(h);
    device const uchar* base_e = experts_gate_up_q3_g64 + ulong(expert) * (2ul * mid) * bytes;
    device const uchar* g0 = interleaved ? base_e + ulong(2u * col0) * bytes : base_e + ulong(col0) * bytes;
    device const uchar* u0 = interleaved ? g0 + bytes : g0 + ulong(mid) * bytes;
    device const uchar* g1 = has_col1 ? (interleaved ? g0 + 2ul * bytes : g0 + bytes) : g0;
    device const uchar* u1 = has_col1 ? (interleaved ? g0 + 3ul * bytes : u0 + bytes) : u0;

    // Expert sharing across verifier rows must preserve the same dequantization
    // and FP32 accumulation when another token begins routing to this expert.
    BatchIndexedAlignedFloatIn ax{reinterpret_cast<device const float4*>(hidden), h / 4u,
                                  {toks[0], toks[1], toks[2], toks[3], toks[4], toks[5], toks[6], toks[7]}};
    BatchIndexedUnalignedFloatIn ux{hidden, h, {toks[0], toks[1], toks[2], toks[3], toks[4], toks[5], toks[6], toks[7]}};
    float gv[Cnt], uv[Cnt];
    if constexpr (Native) {
        // simd_sum broadcasts both dots. Let lane a handle activation and
        // scatter for the a-th token that actually routes to this expert.
        uint token = 0, slot = 0;
        #pragma clang loop unroll(full)
        for (uint a = 0; a < Cnt; ++a) {
            if (lane == a) { token = toks[a]; slot = uint(slots_m[a]); }
        }
        device half* dst = inter_out + ulong(token) * tok_stride + ulong(slot) * stride;
        const auto project = [&](device const uchar* gate, device const uchar* up, uint col) {
            q3_dot_batch_2row<Cnt>(ax, gate, up, h, lane, gv, uv);
            float v = 0.0f, w = 0.0f;
            #pragma clang loop unroll(full)
            for (uint a = 0; a < Cnt; ++a) {
                if (lane == a) { v = gv[a]; w = uv[a]; }
            }
            if (lane < Cnt) dst[col] = half(moe_swiglu(v, w));
        };
        project(g0, u0, col0);
        project(g1, u1, col1);
        return;
    }
    if (x_aligned) q3_dot_batch_2row<Cnt>(ax, g0, u0, h, lane, gv, uv);
    else q3_dot_batch_2row<Cnt>(ux, g0, u0, h, lane, gv, uv);
    if (lane == 0) {
        #pragma clang loop unroll(full)
        for (uint a = 0u; a < Cnt; ++a) {
            inter_out[ulong(toks[a]) * tok_stride + ulong(uint(slots_m[a])) * stride + col0] =
                half(moe_swiglu(gv[a], uv[a]));
        }
    }
    if (has_col1) {
        if (x_aligned) q3_dot_batch_2row<Cnt>(ax, g1, u1, h, lane, gv, uv);
        else q3_dot_batch_2row<Cnt>(ux, g1, u1, h, lane, gv, uv);
        if (lane == 0) {
            #pragma clang loop unroll(full)
            for (uint a = 0u; a < Cnt; ++a) {
                inter_out[ulong(toks[a]) * tok_stride + ulong(uint(slots_m[a])) * stride + col1] =
                    half(moe_swiglu(gv[a], uv[a]));
            }
        }
    } else if (lane == 0 && col1 < stride) {
        #pragma clang loop unroll(full)
        for (uint a = 0u; a < Cnt; ++a) {
            inter_out[ulong(toks[a]) * tok_stride + ulong(uint(slots_m[a])) * stride + col1] = half(0.0f);
        }
    }
}
// Accumulate a preloaded Q3_G64 32-weight half-block (uint3 + half2) across ONLY active tokens in mask.
template <uint M>
inline void moe_q3_down_accum_preloaded_mask(device const half4* inter_base, uint tok_stride_vecs,
                                             uint vec_base, uint3 p3, half2 hm,
                                             uint mask, threadgroup const char* slots_u,
                                             threadgroup const float* weights_u,
                                             thread float sum[M]) {
    const uint4 uv = q3_split32(p3);
    const half sc = hm.x;
    const half bias4 = half(fma(4.0f, float(hm.x), float(hm.y)));
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < M; ++m) {
        if ((mask & (1u << m)) != 0u) {
            const ulong slot_off = ulong(m) * tok_stride_vecs + ulong(uint(slots_u[m])) * 128ul + vec_base;
            float a0 = 0.0f, a1 = 0.0f;
            #pragma clang loop unroll(full)
            for (uint word = 0u; word < 4u; ++word) {
                half4 w0, w1;
                q3_decode_24b_f16(uv[word], sc, bias4, w0, w1);
                const half4 x0 = inter_base[slot_off + 2u * word];
                a0 = fma(float(x0.x), float(w0.x), a0);
                a1 = fma(float(x0.y), float(w0.y), a1);
                a0 = fma(float(x0.z), float(w0.z), a0);
                a1 = fma(float(x0.w), float(w0.w), a1);
                const half4 x1 = inter_base[slot_off + 2u * word + 1u];
                a0 = fma(float(x1.x), float(w1.x), a0);
                a1 = fma(float(x1.y), float(w1.y), a1);
                a0 = fma(float(x1.z), float(w1.z), a0);
                a1 = fma(float(x1.w), float(w1.w), a1);
            }
            sum[m] = fma(weights_u[m], a0 + a1, sum[m]);
        }
    }
}

template <uint M>
inline void moe_q3_down_dedup_impl(constant MoEParams& p,
                                   device const half* inter_in,
                                   device const uchar* experts_down_q3_g64,
                                   device const uchar* shared_down_q4_g64,
                                   device float* output,
                                   device const float* inject_weights,
                                   device atomic_float* stream_sq_out,
                                   threadgroup const ushort* tg_expert,
                                   threadgroup const uchar* tg_mask,
                                   threadgroup const char tg_slot[moe_max_unique][moe_max_batch],
                                   threadgroup const float tg_weight[moe_max_unique][moe_max_batch],
                                   threadgroup const float* tg_shared_w,
                                   threadgroup float* sq_tg,
                                   uint U, uint col0, uint col1, bool split,
                                   uint lane, uint sg, uint simd_count) {
    const uint h = p.hidden_size, mid = p.intermediate_size, shared = p.shared_intermediate_size;
    const uint stride = max(mid, shared);
    const uint slots = p.top_k + 1u;

    float sum[M];
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < M; ++m) sum[m] = 0.0f;

    if (split) {
        const uint col = col0 + (lane >> 4);
        const uint lane16 = lane & 15u;
        const uint grp64 = lane16 >> 1;
        const uint hb = lane16 & 1u;
        const uint blk_off = grp64 * 7u;
        const uint vec_base = lane16 * 8u;

        if (col < h) {
            constexpr ulong dn_words = 56ul; // q3_g64_row_words(512) = 8 * 7 = 56 uints (224 B)
            constexpr ulong sh_stride = 288ul; // q4_row_bytes<64>(512)
            const ulong expert_words = ulong(h) * dn_words;
            device const uint* dn_base = reinterpret_cast<device const uint*>(experts_down_q3_g64) + ulong(col) * dn_words;
            device const uchar* ws = shared_down_q4_g64 + ulong(col) * sh_stride;
            auto inter4 = reinterpret_cast<device const half4*>(inter_in);
            const uint tok_stride_vecs = slots * 128u;
            const uint shared_slot_vecs = p.top_k * 128u;

            auto load_u = [&](uint idx, thread uint3& pk, thread half2& hm) {
                device const uint* w = dn_base + ulong(tg_expert[idx]) * expert_words;
                q3_load_half_vec(w, blk_off, hb, hm, pk);
            };

            // Uniform split-SIMD16 2-deep rotating pipeline: ALL 32 lanes process the SAME u
            // -> 100% uniform tg_mask[u] (ZERO mask divergence!) + minimal registers (ZERO spill!).
            uint3 p_cur = 0u;
            half2 h_cur = 0.0h;
            uint4 ps = 0u;
            half2 hs = 0.0h;
            if (U > 0u) {
                load_u(0u, p_cur, h_cur);
                for (uint u = 0u; u < U; ++u) {
                    uint3 p_nxt = 0u;
                    half2 h_nxt = 0.0h;
                    if (u + 1u < U) {
                        load_u(u + 1u, p_nxt, h_nxt);
                    } else {
                        ps = reinterpret_cast<device const uint4*>(ws)[lane16];
                        hs = reinterpret_cast<device const half2*>(ws + 256)[grp64];
                    }
                    moe_q3_down_accum_preloaded_mask<M>(inter4, tok_stride_vecs, vec_base, p_cur, h_cur,
                                                        tg_mask[u], tg_slot[u], tg_weight[u], sum);
                    p_cur = p_nxt;
                    h_cur = h_nxt;
                }
            } else {
                ps = reinterpret_cast<device const uint4*>(ws)[lane16];
                hs = reinterpret_cast<device const half2*>(ws + 256)[grp64];
            }
            moe_down_accum_preloaded_shared<M>(inter4, tok_stride_vecs, shared_slot_vecs, vec_base,
                                               ps, hs, tg_shared_w, sum);

            #pragma clang loop unroll(full)
            for (uint m = 0u; m < M; ++m) sum[m] = q4_sum<16>(sum[m]);
        }

        const bool fuse_inject = (p.reserved & moe_flag_fuse_hc_inject) != 0;
        const bool accum_sq = fuse_inject && (p.reserved & moe_flag_accum_stream_sq) != 0;
        if (fuse_inject) {
            constexpr uint total_lanes = 4u * M;
            float my_y0 = 0.0f, my_y1 = 0.0f;
            #pragma clang loop unroll(full)
            for (uint m = 0u; m < M; ++m) {
                const float b0 = simd_broadcast(sum[m], 0);
                const float b1 = simd_broadcast(sum[m], 16);
                if ((lane >> 2) == m) { my_y0 = b0; my_y1 = b1; }
            }
            float sq_ms = 0.0f;
            if (lane < total_lanes && col0 < h) {
                const uint m = lane >> 2;
                const uint s = lane & 3u;
                const ulong stream = ulong(m) * 4ul + s;
                const float inj = inject_weights[stream];
                const ulong off0 = stream * h + col0;
                const float v0 = fma(inj, my_y0, output[off0]);
                output[off0] = v0;
                sq_ms = v0 * v0;
                if (col1 < h) {
                    const ulong off1 = off0 + 1ul;
                    const float v1 = fma(inj, my_y1, output[off1]);
                    output[off1] = v1;
                    sq_ms = fma(v1, v1, sq_ms);
                }
            }
            if (accum_sq) {
                if (simd_count <= 8u) {
                    if (lane < total_lanes) sq_tg[sg * 32u + lane] = sq_ms;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg == 0 && lane < total_lanes) {
                        float tot = 0.0f;
                        for (uint g = 0; g < simd_count; ++g) tot += sq_tg[g * 32u + lane];
                        if (tot != 0.0f) {
                            atomic_fetch_add_explicit(&stream_sq_out[lane], tot, memory_order_relaxed);
                        }
                    }
                } else if (lane < total_lanes && sq_ms != 0.0f) {
                    atomic_fetch_add_explicit(&stream_sq_out[lane], sq_ms, memory_order_relaxed);
                }
            }
        } else if (col0 < h) {
            const uint col = col0 + (lane >> 4);
            if ((lane & 15u) == 0u && col < h) {
                #pragma clang loop unroll(full)
                for (uint m = 0u; m < M; ++m) output[ulong(m) * h + col] = sum[m];
            }
        }
        return;
    }

    // General fallback for arbitrary mid % 64 == 0, shared % 64 == 0, or unaligned pointers.
    float y0[M], y1[M];
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < M; ++m) { y0[m] = 0.0f; y1[m] = 0.0f; }
    {
        const uint down_bytes = q3_g64_row_bytes(mid);
        const uint sh_bytes = q4_row_bytes<64>(shared);
        const ulong tok_stride_elems = ulong(slots) * stride;
        for (uint d = 0u; d < 2u; ++d) {
            const uint col = col0 + d;
            if (col >= h) continue;
            float fsum[M];
            #pragma clang loop unroll(full)
            for (uint m = 0u; m < M; ++m) fsum[m] = 0.0f;

            for (uint u = 0u; u < U; ++u) {
                const uint mask = tg_mask[u];
                device const uchar* w = experts_down_q3_g64 + (ulong(tg_expert[u]) * h + col) * down_bytes;
                #pragma clang loop unroll(full)
                for (uint m = 0u; m < M; ++m) {
                    if ((mask & (1u << m)) != 0u) {
                        device const half* xm = inter_in + ulong(m) * tok_stride_elems + ulong(uint(tg_slot[u][m])) * stride;
                        const float v = q3_dot_fallback(xm, w, mid, lane);
                        if (lane == 0) fsum[m] = fma(tg_weight[u][m], v, fsum[m]);
                    }
                }
            }
            device const uchar* ws = shared_down_q4_g64 + ulong(col) * sh_bytes;
            #pragma clang loop unroll(full)
            for (uint m = 0u; m < M; ++m) {
                device const half* xm = inter_in + ulong(m) * tok_stride_elems + ulong(p.top_k) * stride;
                const float v = q4_dot_fallback<64>(xm, ws, shared, lane);
                if (lane == 0) fsum[m] = fma(tg_shared_w[m], v, fsum[m]);
            }
            #pragma clang loop unroll(full)
            for (uint m = 0u; m < M; ++m) {
                const float bsum = simd_broadcast(fsum[m], 0);
                if (d == 0u) y0[m] = bsum;
                else y1[m] = bsum;
            }
        }
    }

    const bool fuse_inject = (p.reserved & moe_flag_fuse_hc_inject) != 0;
    const bool accum_sq = fuse_inject && (p.reserved & moe_flag_accum_stream_sq) != 0;
    if (accum_sq) {
        hc_inject_sq_2col_batch<M>(output, inject_weights, stream_sq_out, sq_tg,
                                   0u, h, col0, col1, y0, y1, lane, sg, simd_count);
    } else if (fuse_inject) {
        if (lane < 4u * M && col0 < h) {
            const uint m = lane >> 2;
            const uint s = lane & 3u;
            const ulong stream = ulong(m) * 4ul + s;
            const float inj = inject_weights[stream];
            const ulong off0 = stream * h + col0;
            output[off0] = fma(inj, q4_pick_m<M>(y0, m), output[off0]);
            if (col1 < h) output[off0 + 1ul] = fma(inj, q4_pick_m<M>(y1, m), output[off0 + 1ul]);
        }
    } else {
        if (lane == 0 && col0 < h) {
            #pragma clang loop unroll(full)
            for (uint m = 0u; m < M; ++m) {
                device float* dst = output + ulong(m) * h;
                dst[col0] = y0[m];
                if (col1 < h) dst[col1] = y1[m];
            }
        }
    }
}
} // namespace

// Wave 1A: High-speed Q3_G64 M=1 fused MoE Gate+Up+SwiGLU v2 (exact same ABI/grid/TG as moe_q4_gate_up_swiglu_v2_kernel).
// Routed experts use DType::Q3_G64 (896 B/row at H=2048, interleaved [E, I, 2, H] when moe_flag_interleaved_gate_up is set);
// shared expert stays Q4_G64. Supports inline 256-thread Top-K selection when moe_flag_fuse_router_topk is set.
// Buffers:
//   0: constant MoEParams& p                     (flags in reserved: moe_flag_interleaved_gate_up, moe_flag_fuse_router_topk)
//   1: device const float* hidden                ([rows, H])
//   2: device const float* router_logits         ([rows, num_experts]; read when moe_flag_fuse_router_topk is set)
//   3: device int* topk_indices                  ([rows, top_k]; written by TG (0,0,row) when fused router set, else read)
//   4: device float* topk_weights                ([rows, top_k]; written by TG (0,0,row) when fused router set, else unused)
//   5: device const uchar* experts_gate_up_q3_g64 ([E, I, 2, H] if interleaved flag set, else [E, 2*I, H]; 28 B/64-group)
//   6: device const uchar* shared_gate_q4_g64    ([shared_I, H])
//   7: device const uchar* shared_up_q4_g64      ([shared_I, H])
//   8: device const uchar* shared_gate_proj_q4_g64 ([1, H])
//   9: device half* inter_out                    ([rows, top_k + 1, max(I, shared_I)])
//  10: device float* shared_weight_out           ([rows])
// Grid: {ceil_div(max(p.intermediate_size, p.shared_intermediate_size), 2 * simd_count), p.top_k + 1, p.rows}
// Threadgroup: {256} (8 SIMDs/TG, 1 thread/expert for inline Top-K; also supports {128} = 4 SIMDs/TG)
kernel void moe_q3_gate_up_swiglu_v2_kernel(constant MoEParams& p [[buffer(0)]],
                                            device const float* hidden [[buffer(1)]],
                                            device const float* router_logits [[buffer(2)]],
                                            device int* topk_indices [[buffer(3)]],
                                            device float* topk_weights [[buffer(4)]],
                                            device const uchar* experts_gate_up_q3_g64 [[buffer(5)]],
                                            device const uchar* shared_gate_q4_g64 [[buffer(6)]],
                                            device const uchar* shared_up_q4_g64 [[buffer(7)]],
                                            device const uchar* shared_gate_proj_q4_g64 [[buffer(8)]],
                                            device half* inter_out [[buffer(9)]],
                                            device float* shared_weight_out [[buffer(10)]],
                                            uint3 group [[threadgroup_position_in_grid]],
                                            uint lane [[thread_index_in_simdgroup]],
                                            uint sg [[simdgroup_index_in_threadgroup]],
                                            uint simd_count [[simdgroups_per_threadgroup]]) {
    const uint row = group.z, slot = group.y, h = p.hidden_size;
    const uint mid = p.intermediate_size, shared = p.shared_intermediate_size, stride = max(mid, shared);
    const bool is_shared = slot == p.top_k;
    if (row >= p.rows || slot > p.top_k || h == 0 || (h % 64u) != 0u) return;

    const bool fuse_router = (p.reserved & moe_flag_fuse_router_topk) != 0;
    const bool interleaved = (p.reserved & moe_flag_interleaved_gate_up) != 0;

    threadgroup float candidates[8][8];
    threadgroup uint experts_tg[8][8];
    threadgroup float partial[8];

    int expert = -1;
    if (!is_shared) {
        if (fuse_router) {
            if (p.top_k == 0 || p.top_k > moe_max_topk || p.num_experts == 0 ||
                p.num_experts > moe_max_experts || p.top_k > p.num_experts) return;
            const bool need_weights = (group.x == 0 && slot == 0);
            const uint k_need = need_weights ? p.top_k : (slot + 1u);
            const uint num_chunks = (p.num_experts + 31u) / 32u;
            device const float* row_logits = router_logits + ulong(row) * p.num_experts;
            for (uint chunk = sg; chunk < num_chunks; chunk += simd_count) {
                const uint idx0 = chunk * 32u + lane;
                const float score = idx0 < p.num_experts ? row_logits[idx0] : -INFINITY;
                uint index = idx0 < p.num_experts ? idx0 : ~0u;
                float value = score;
                for (uint i = 0; i < k_need; ++i) {
                    const float best = simd_max(value);
                    const uint exp_id = simd_min(value == best ? index : ~0u);
                    if (lane == 0) { candidates[chunk][i] = best; experts_tg[chunk][i] = exp_id; }
                    if (index == exp_id) { value = -INFINITY; index = ~0u; }
                    if (need_weights && i == 0 && p.norm_topk_prob == 0) {
                        const float mass = simd_sum(best == -INFINITY ? 0.0f : exp(score - best));
                        if (lane == 0) partial[chunk] = mass;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint next = 0u, selected = ~0u;
            float local_mass = 0.0f;
            const float first = (need_weights && sg == 0)
                ? simd_max(lane < num_chunks ? candidates[lane][0] : -INFINITY) : 0.0f;
            for (uint i = 0; i < k_need; ++i) {
                const bool valid = lane < num_chunks && next < k_need;
                const float v = valid ? candidates[lane][next] : -INFINITY;
                const uint id = valid ? experts_tg[lane][next] : ~0u;
                const float best = simd_max(v);
                const uint winner = simd_min(v == best ? id : ~0u);
                if (id == winner && v == best) ++next;
                if (i == slot) expert = int(winner);
                if (need_weights && sg == 0 && lane == i) {
                    selected = winner;
                    local_mass = (best == -INFINITY) ? 0.0f : exp(best - first);
                }
            }
            if (need_weights && sg == 0) {
                float denom_term = 0.0f;
                if (p.norm_topk_prob != 0) {
                    denom_term = lane < p.top_k ? local_mass : 0.0f;
                } else if (lane < num_chunks) {
                    const float c0 = candidates[lane][0];
                    denom_term = c0 == -INFINITY ? 0.0f : partial[lane] * exp(c0 - first);
                }
                const float denom = simd_sum(denom_term);
                if (lane < p.top_k) {
                    const ulong offset = ulong(row) * p.top_k + lane;
                    topk_indices[offset] = int(selected);
                    topk_weights[offset] = local_mass / denom;
                }
            }
        } else {
            expert = topk_indices[ulong(row) * p.top_k + slot];
        }
    }

    device const float* x = hidden + ulong(row) * h;
    const bool x_aligned = (reinterpret_cast<ulong>(x) & 15ul) == 0ul;
    device half* dst = inter_out + (ulong(row) * (ulong(p.top_k) + 1ul) + slot) * stride;
    const uint width = is_shared ? shared : mid;
    const uint col0 = 2u * (group.x * simd_count + sg);
    const uint col1 = col0 + 1u;

    if (is_shared && group.x == 0 && sg == 0) {
        const float gate = (h == 2048u && x_aligned && (reinterpret_cast<ulong>(shared_gate_proj_q4_g64) & 15ul) == 0)
            ? q4_dot_words<64, 4, false, 32, 2>(AlignedFloatIn{reinterpret_cast<device const float4*>(x)},
                                                shared_gate_proj_q4_g64, nullptr, 2048u, lane).x
            : q4_dot_fallback<64>(x, shared_gate_proj_q4_g64, h, lane);
        if (lane == 0) shared_weight_out[row] = qwen_sigmoid<true>(gate);
    }

    if (col0 < width) {
        const bool has_col1 = col1 < width;
        float2 gu0 = 0.0f, gu1 = 0.0f;
        if (is_shared) {
            const uint bytes = q4_row_bytes<64>(h);
            device const uchar* g0 = shared_gate_q4_g64 + ulong(col0) * bytes;
            device const uchar* u0 = shared_up_q4_g64 + ulong(col0) * bytes;
            if (has_col1) {
                device const uchar* g1 = g0 + bytes;
                device const uchar* u1 = u0 + bytes;
                const ulong addr = reinterpret_cast<ulong>(g0) | reinterpret_cast<ulong>(u0) |
                                   reinterpret_cast<ulong>(g1) | reinterpret_cast<ulong>(u1);
                if (h == 2048u && x_aligned && (addr & 15ul) == 0) {
                    const float4 q = q4_dot_quad_words<64, 2>(AlignedFloatIn{reinterpret_cast<device const float4*>(x)},
                                                              g0, u0, g1, u1, 2048u, lane);
                    gu0 = q.xy;
                    gu1 = q.zw;
                } else {
                    gu0 = float2(q4_dot_fallback<64>(x, g0, h, lane), q4_dot_fallback<64>(x, u0, h, lane));
                    gu1 = float2(q4_dot_fallback<64>(x, g1, h, lane), q4_dot_fallback<64>(x, u1, h, lane));
                }
            } else {
                gu0 = float2(q4_dot_fallback<64>(x, g0, h, lane), q4_dot_fallback<64>(x, u0, h, lane));
            }
        } else if (expert >= 0 && uint(expert) < p.num_experts) {
            const uint bytes = q3_g64_row_bytes(h);
            device const uchar* base_e = experts_gate_up_q3_g64 + ulong(expert) * (2ul * mid) * bytes;
            device const uchar* g0 = interleaved ? base_e + ulong(2u * col0) * bytes
                                                 : base_e + ulong(col0) * bytes;
            device const uchar* u0 = interleaved ? g0 + bytes
                                                 : g0 + ulong(mid) * bytes;
            if (has_col1) {
                device const uchar* g1 = interleaved ? g0 + 2ul * bytes : g0 + bytes;
                device const uchar* u1 = interleaved ? g0 + 3ul * bytes : u0 + bytes;
                const ulong addr = reinterpret_cast<ulong>(g0) | reinterpret_cast<ulong>(u0) |
                                   reinterpret_cast<ulong>(g1) | reinterpret_cast<ulong>(u1);
                if (h == 2048u && x_aligned && (addr & 15ul) == 0ul) {
                    const float4 q = q3_dot_quad_words(AlignedFloatIn{reinterpret_cast<device const float4*>(x)},
                                                       g0, u0, g1, u1, 2048u, lane);
                    gu0 = q.xy;
                    gu1 = q.zw;
                } else {
                    gu0 = float2(q3_dot_fallback(x, g0, h, lane), q3_dot_fallback(x, u0, h, lane));
                    gu1 = float2(q3_dot_fallback(x, g1, h, lane), q3_dot_fallback(x, u1, h, lane));
                }
            } else {
                gu0 = float2(q3_dot_fallback(x, g0, h, lane), q3_dot_fallback(x, u0, h, lane));
            }
        }
        if (lane == 0) {
            dst[col0] = half(moe_swiglu(gu0.x, gu0.y));
            if (has_col1) dst[col1] = half(moe_swiglu(gu1.x, gu1.y));
            else if (col1 < stride) dst[col1] = half(0.0f);
        }
        return;
    }
    if (lane == 0) {
        if (col0 < stride) dst[col0] = half(0.0f);
        if (col1 < stride) dst[col1] = half(0.0f);
    }
}

// Wave 1A: High-speed Q3_G64 M=1 4-deep software-pipelined MoE Down + optional HC inject & stream_sq v2.
// Exact same ABI, grid, and TG contract as moe_q4_down_reduce_v2_kernel; routed experts are DType::Q3_G64
// (224 B/row at I=512 = 8 Q3Block64 blocks -> split-SIMD16, 2 lanes/block, 2 cols/SIMD, ZERO dead TGs),
// shared expert stays Q4_G64.
// Buffers:
//   0: constant MoEParams& p                    (flags in reserved: moe_flag_fuse_hc_inject, moe_flag_accum_stream_sq)
//   1: device const half* inter_in              ([rows, top_k + 1, max(I, shared_I)])
//   2: device const int* topk_indices           ([rows, top_k])
//   3: device const float* topk_weights         ([rows, top_k])
//   4: device const float* shared_weight        ([rows])
//   5: device const uchar* experts_down_q3_g64  ([E, H, q3_g64_row_bytes(I)])
//   6: device const uchar* shared_down_q4_g64   ([H, q4_g64_row_bytes(shared_I)])
//   7: device float* output                     ([rows, H], or [rows, 4, H] when moe_flag_fuse_hc_inject is set)
//   8: device const float* inject_weights       ([rows, 4]; read when moe_flag_fuse_hc_inject is set)
//   9: device atomic_float* stream_sq_out       ([rows, 4]; accumulated when fuse_hc_inject & accum_stream_sq; MUST be zeroed prior)
// Grid: {ceil_div(p.hidden_size, 2 * simd_count), p.rows}
// Threadgroup: {64} (2 SIMDs/TG -> Grid={512, rows} for H=2048, recommended) or {128} (4 SIMDs/TG)
kernel void moe_q3_down_reduce_v2_kernel(constant MoEParams& p [[buffer(0)]],
                                         device const half* inter_in [[buffer(1)]],
                                         device const int* topk_indices [[buffer(2)]],
                                         device const float* topk_weights [[buffer(3)]],
                                         device const float* shared_weight [[buffer(4)]],
                                         device const uchar* experts_down_q3_g64 [[buffer(5)]],
                                         device const uchar* shared_down_q4_g64 [[buffer(6)]],
                                         device float* output [[buffer(7)]],
                                         device const float* inject_weights [[buffer(8)]],
                                         device atomic_float* stream_sq_out [[buffer(9)]],
                                         uint2 group [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]],
                                         uint lane [[thread_index_in_simdgroup]],
                                         uint sg [[simdgroup_index_in_threadgroup]],
                                         uint simd_count [[simdgroups_per_threadgroup]]) {
    const uint row = group.y, h = p.hidden_size;
    const uint mid = p.intermediate_size, shared = p.shared_intermediate_size, stride = max(mid, shared);
    if (row >= p.rows || shared == 0 || shared % 64u != 0u ||
        (p.top_k != 0 && (mid == 0 || mid % 64u != 0u))) return;

    const ulong base_col = ulong(group.x) * simd_count * 2ul;
    if (base_col >= h) return;

    const bool split = p.top_k <= moe_max_topk && mid == 512u && shared == 512u &&
                       ((reinterpret_cast<ulong>(experts_down_q3_g64) & 3ul) == 0ul) &&
                       ((reinterpret_cast<ulong>(shared_down_q4_g64) & 15ul) == 0ul);
    const bool cache_routes = p.top_k <= moe_max_topk;
    const ulong slots = ulong(p.top_k) + 1ul;
    device const half* x = inter_in + ulong(row) * slots * stride;
    const bool x_aligned = (reinterpret_cast<ulong>(x) & 7ul) == 0ul;
    device const int* ids = topk_indices + ulong(row) * p.top_k;
    device const float* weights = topk_weights + ulong(row) * p.top_k;

    threadgroup Q4Route routes[moe_max_topk];
    threadgroup uint valid_routes;
    threadgroup float shared_scale;
    threadgroup float sq_tg[32 * 4];

    if (tid == 0) shared_scale = shared_weight[row];
    if (sg == 0 && cache_routes) {
        const int expert = lane < p.top_k ? ids[lane] : -1;
        const bool valid = expert >= 0 && uint(expert) < p.num_experts;
        const uint id = valid ? uint(expert) : ~0u;
        // Match the stable expert order used by the down-projection reduction.
        uint rank = 0u;
        for (uint slot = 0u; slot < moe_max_topk; ++slot) {
            const uint other = simd_shuffle(id, ushort(slot));
            rank += uint(other < id || (other == id && slot < lane));
        }
        const uint count = simd_sum(uint(valid));
        if (valid) routes[rank] = {expert, lane, weights[lane]};
        if (lane == 0) valid_routes = count;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint col0 = uint(base_col) + 2u * sg;
    const uint col1 = col0 + 1u;
    float y0 = 0.0f, y1 = 0.0f;

    if (split) {
        const uint col = col0 + (lane >> 4);
        const uint lane16 = lane & 15u;
        const uint grp64 = lane16 >> 1;
        const uint hb = lane16 & 1u;
        const uint blk_off = grp64 * 7u;
        const uint vec_base = lane16 * 8u;
        float sum = 0.0f;
        if (col < h) {
            constexpr ulong dn_words = 56ul; // q3_g64_row_words(512) = 8 * 7 = 56 uints (224 B)
            constexpr ulong sh_stride = 288ul; // q4_row_bytes<64>(512)
            const ulong expert_words = ulong(h) * dn_words;
            device const uint* dn_base = reinterpret_cast<device const uint*>(experts_down_q3_g64) + ulong(col) * dn_words;
            device const uchar* ws = shared_down_q4_g64 + ulong(col) * sh_stride;
            const uint vr = valid_routes;
            if (vr == 8u && x_aligned) {
                // Split-SIMD8-in-16: 8 lanes = 8 complete Q3Block64 blocks per row (224 B contiguous!),
                // 2 experts processed concurrently per column (parity 0 = routes[0,2,4,6], parity 1 = routes[1,3,5,7])!
                // Keeps 4 experts (2 per parity) in flight simultaneously -> 14 regs live, ZERO affine double-read!
                const uint parity = lane16 >> 3;
                const uint blk = lane16 & 7u;
                const uint boff = blk * 7u;
                const uint vec_base64 = blk * 16u;
                auto x_slot = [&](uint sl) {
                    return AlignedHalfIn{reinterpret_cast<device const half4*>(x + ulong(sl) * 512u)};
                };
                const uint rA = parity;
                const uint rB = 2u + parity;
                const uint rC = 4u + parity;
                const uint rD = 6u + parity;

                device const uint* wA = dn_base + ulong(routes[rA].expert) * expert_words + boff;
                uint4 f0 = uint4(*reinterpret_cast<device const packed_uint4*>(wA));
                uint3 g0 = uint3(*reinterpret_cast<device const packed_uint3*>(wA + 4u));

                device const uint* wB = dn_base + ulong(routes[rB].expert) * expert_words + boff;
                uint4 f1 = uint4(*reinterpret_cast<device const packed_uint4*>(wB));
                uint3 g1 = uint3(*reinterpret_cast<device const packed_uint3*>(wB + 4u));

                sum = fma(routes[rA].weight, q3_dot_block64_preloaded(x_slot(routes[rA].slot), vec_base64, f0, g0), sum);
                device const uint* wC = dn_base + ulong(routes[rC].expert) * expert_words + boff;
                f0 = uint4(*reinterpret_cast<device const packed_uint4*>(wC));
                g0 = uint3(*reinterpret_cast<device const packed_uint3*>(wC + 4u));

                sum = fma(routes[rB].weight, q3_dot_block64_preloaded(x_slot(routes[rB].slot), vec_base64, f1, g1), sum);
                device const uint* wD = dn_base + ulong(routes[rD].expert) * expert_words + boff;
                f1 = uint4(*reinterpret_cast<device const packed_uint4*>(wD));
                g1 = uint3(*reinterpret_cast<device const packed_uint3*>(wD + 4u));

                sum = fma(routes[rC].weight, q3_dot_block64_preloaded(x_slot(routes[rC].slot), vec_base64, f0, g0), sum);
                const uint4 ps = reinterpret_cast<device const uint4*>(ws)[lane16];
                const half2 hs = reinterpret_cast<device const half2*>(ws + 256)[grp64];

                sum = fma(routes[rD].weight, q3_dot_block64_preloaded(x_slot(routes[rD].slot), vec_base64, f1, g1), sum);
                sum = fma(shared_scale, q4_dot_uint4_preloaded(x_slot(p.top_k), vec_base, ps, float2(hs)), sum);
            } else {
                for (uint r = 0u; r < vr; ++r) {
                    const Q4Route route = routes[r];
                    half2 hm; uint3 pk;
                    q3_load_half_vec(dn_base + ulong(route.expert) * expert_words, blk_off, hb, hm, pk);
                    sum = fma(route.weight, q3_dot_uint3_preloaded(x + ulong(route.slot) * 512u, vec_base, pk, float2(hm)), sum);
                }
                const uint4 ps = reinterpret_cast<device const uint4*>(ws)[lane16];
                const float2 sbs = float2(reinterpret_cast<device const half2*>(ws + 256)[grp64]);
                sum = fma(shared_scale, q4_dot_uint4_preloaded(x + ulong(p.top_k) * 512u, vec_base, ps, sbs), sum);
            }
            sum = q4_sum<16>(sum);
        }
        y0 = simd_broadcast(sum, 0);
        y1 = simd_broadcast(sum, 16);
    } else {
        const uint down_bytes = q3_g64_row_bytes(mid);
        const uint sh_bytes = q4_row_bytes<64>(shared);
        const uint count = cache_routes ? valid_routes : p.top_k;
        for (uint d = 0u; d < 2u; ++d) {
            const uint col = col0 + d;
            if (col >= h) continue;
            float sum = 0.0f;
            Q4Route route = {-1, 0, 0.0f};
            for (uint r = 0u; r < count; ++r) {
                route = cache_routes ? routes[r] : q4_next_route(ids, weights, count, route);
                if (route.slot == p.top_k) break;
                if (route.expert < 0 || uint(route.expert) >= p.num_experts) continue;
                device const uchar* w = experts_down_q3_g64 + (ulong(route.expert) * h + col) * down_bytes;
                const float value = q3_dot_fallback(x + ulong(route.slot) * stride, w, mid, lane);
                if (lane == 0) sum = fma(route.weight, value, sum);
            }
            device const uchar* ws = shared_down_q4_g64 + ulong(col) * sh_bytes;
            const float y = q4_dot_fallback<64>(x + ulong(p.top_k) * stride, ws, shared, lane);
            if (lane == 0) sum = fma(shared_scale, y, sum);
            const float bsum = simd_broadcast(sum, 0);
            if (d == 0u) y0 = bsum;
            else y1 = bsum;
        }
    }

    const bool fuse_inject = (p.reserved & moe_flag_fuse_hc_inject) != 0;
    const bool accum_sq = fuse_inject && (p.reserved & moe_flag_accum_stream_sq) != 0;
    if (accum_sq) {
        hc_inject_sq_2col(output, inject_weights, stream_sq_out, sq_tg,
                          row, h, col0, col1, y0, y1, lane, sg, simd_count);
    } else if (fuse_inject) {
        if (lane < 4 && col0 < h) {
            const ulong stream = ulong(row) * 4u + lane;
            const float inj = inject_weights[stream];
            const ulong off0 = stream * h + col0;
            output[off0] = fma(inj, y0, output[off0]);
            if (col1 < h) output[off0 + 1] = fma(inj, y1, output[off0 + 1]);
        }
    } else {
        if (lane == 0 && col0 < h) {
            output[ulong(row) * h + col0] = y0;
            if (col1 < h) output[ulong(row) * h + col1] = y1;
        }
    }
}

// Wave 1A: Unique-Expert Deduplicated Batched M=1..8 Q3_G64 MoE Gate+Up+SwiGLU Kernel.
// Exact same Buffer ABI, Grid, and TG contract as moe_q4_gate_up_dedup_kernel:
//   group.y == 0:    Shared expert (Q4_G64), reads shared_gate/up/gate_proj ONCE across all M tokens.
//   group.y == 1..U: Unique routed expert e = unique_expert_ids[group.y - 1] (Q3_G64), reads weights ONCE
//                    and computes SwiGLU ONLY for active tokens in unique_token_mask[group.y - 1].
// Buffers:
//   0: constant MoEParams& p                      (rows=M<=8, H, E, top_k, I, shared_I; reserved bit 1 = interleaved)
//   1: device const float* hidden                 ([M, H], FP32)
//   2: device const uint* unique_count            ([1])
//   3: device const uint* unique_expert_ids       ([64]; [40] sufficient for M<=5)
//   4: device const uint* unique_token_mask       ([64]; [40] sufficient for M<=5)
//   5: device const int* unique_slot_map          ([U, M], stride = M = p.rows)
//   6: device const uchar* experts_gate_up_q3_g64 ([E, I, 2, H] if interleaved flag set, else [E, 2*I, H])
//   7: device const uchar* shared_gate_q4_g64     ([shared_I, H])
//   8: device const uchar* shared_up_q4_g64       ([shared_I, H])
//   9: device const uchar* shared_gate_proj_q4_g64 ([1, H])
//  10: device half* inter_out                     ([M, top_k + 1, max(I, shared_I)], FP16)
//  11: device float* shared_weight_out            ([M], FP32)
// Grid: {ceil_div(max(I, shared_I), 2 * simd_count), U + 1} (indirect) or {..., top_k * M + 1} (fixed)
// Threadgroup: {256} (8 SIMDs/TG -> grid.x = 32 for I=512, matches default indirect_dispatch_args[0]) or {128}
template <bool Native>
kernel void moe_q3_gate_up_dedup(constant MoEParams& p [[buffer(0)]],
                                        device const float* hidden [[buffer(1)]],
                                        device const uint* unique_count [[buffer(2)]],
                                        device const uint* unique_expert_ids [[buffer(3)]],
                                        device const uint* unique_token_mask [[buffer(4)]],
                                        device const int* unique_slot_map [[buffer(5)]],
                                        device const uchar* experts_gate_up_q3_g64 [[buffer(6)]],
                                        device const uchar* shared_gate_q4_g64 [[buffer(7)]],
                                        device const uchar* shared_up_q4_g64 [[buffer(8)]],
                                        device const uchar* shared_gate_proj_q4_g64 [[buffer(9)]],
                                        device half* inter_out [[buffer(10)]],
                                        device float* shared_weight_out [[buffer(11)]],
                                        uint2 group [[threadgroup_position_in_grid]],
                                        uint lane [[thread_index_in_simdgroup]],
                                        uint sg [[simdgroup_index_in_threadgroup]],
                                        uint simd_count [[simdgroups_per_threadgroup]]) {
    const uint slot = group.y;
    const uint U = unique_count[0];
    if (slot > U || p.rows == 0 || p.rows > moe_max_batch || p.hidden_size == 0 || (p.hidden_size % 64u) != 0u) return;

    const bool is_shared = (slot == 0u);
    const uint stride = max(p.intermediate_size, p.shared_intermediate_size);
    const uint col0 = 2u * (group.x * simd_count + sg);
    const uint col1 = col0 + 1u;

    if (is_shared) {
        switch (p.rows) {
            case 1u: moe_gu_shared_batch<1>(p, hidden, shared_gate_q4_g64, shared_up_q4_g64, shared_gate_proj_q4_g64,
                inter_out, shared_weight_out, col0, col1, stride, group.x, sg, lane); break;
            case 2u: moe_gu_shared_batch<2>(p, hidden, shared_gate_q4_g64, shared_up_q4_g64, shared_gate_proj_q4_g64,
                inter_out, shared_weight_out, col0, col1, stride, group.x, sg, lane); break;
            case 3u: moe_gu_shared_batch<3>(p, hidden, shared_gate_q4_g64, shared_up_q4_g64, shared_gate_proj_q4_g64,
                inter_out, shared_weight_out, col0, col1, stride, group.x, sg, lane); break;
            case 4u: moe_gu_shared_batch<4>(p, hidden, shared_gate_q4_g64, shared_up_q4_g64, shared_gate_proj_q4_g64,
                inter_out, shared_weight_out, col0, col1, stride, group.x, sg, lane); break;
            case 5u: moe_gu_shared_batch<5>(p, hidden, shared_gate_q4_g64, shared_up_q4_g64, shared_gate_proj_q4_g64,
                inter_out, shared_weight_out, col0, col1, stride, group.x, sg, lane); break;
            case 6u: moe_gu_shared_batch<6>(p, hidden, shared_gate_q4_g64, shared_up_q4_g64, shared_gate_proj_q4_g64,
                inter_out, shared_weight_out, col0, col1, stride, group.x, sg, lane); break;
            case 7u: moe_gu_shared_batch<7>(p, hidden, shared_gate_q4_g64, shared_up_q4_g64, shared_gate_proj_q4_g64,
                inter_out, shared_weight_out, col0, col1, stride, group.x, sg, lane); break;
            default: moe_gu_shared_batch<8>(p, hidden, shared_gate_q4_g64, shared_up_q4_g64, shared_gate_proj_q4_g64,
                inter_out, shared_weight_out, col0, col1, stride, group.x, sg, lane); break;
        }
        return;
    }

    const uint u = slot - 1u;
    const uint expert = unique_expert_ids[u];
    const uint mask = unique_token_mask[u];
    if (expert >= p.num_experts || mask == 0u) return;

    device const int* slots = unique_slot_map + u * p.rows;
    const uint cnt = popcount(mask);
    const bool interleaved = (p.reserved & moe_flag_interleaved_gate_up) != 0u;
    switch (cnt) {
        case 1u: moe_gu_q3_routed_dedup_batch<1, Native>(p, hidden, expert, mask, slots, experts_gate_up_q3_g64,
            inter_out, col0, col1, stride, interleaved, lane); break;
        case 2u: moe_gu_q3_routed_dedup_batch<2, Native>(p, hidden, expert, mask, slots, experts_gate_up_q3_g64,
            inter_out, col0, col1, stride, interleaved, lane); break;
        case 3u: moe_gu_q3_routed_dedup_batch<3, Native>(p, hidden, expert, mask, slots, experts_gate_up_q3_g64,
            inter_out, col0, col1, stride, interleaved, lane); break;
        case 4u: moe_gu_q3_routed_dedup_batch<4, Native>(p, hidden, expert, mask, slots, experts_gate_up_q3_g64,
            inter_out, col0, col1, stride, interleaved, lane); break;
        case 5u: moe_gu_q3_routed_dedup_batch<5, Native>(p, hidden, expert, mask, slots, experts_gate_up_q3_g64,
            inter_out, col0, col1, stride, interleaved, lane); break;
        case 6u: moe_gu_q3_routed_dedup_batch<6, Native>(p, hidden, expert, mask, slots, experts_gate_up_q3_g64,
            inter_out, col0, col1, stride, interleaved, lane); break;
        case 7u: moe_gu_q3_routed_dedup_batch<7, Native>(p, hidden, expert, mask, slots, experts_gate_up_q3_g64,
            inter_out, col0, col1, stride, interleaved, lane); break;
        default: moe_gu_q3_routed_dedup_batch<8, Native>(p, hidden, expert, mask, slots, experts_gate_up_q3_g64,
            inter_out, col0, col1, stride, interleaved, lane); break;
    }
}

template [[host_name("moe_q3_gate_up_dedup_kernel")]]
kernel void moe_q3_gate_up_dedup<false>(constant MoEParams&, device const float*,
    device const uint*, device const uint*, device const uint*, device const int*,
    device const uchar*, device const uchar*, device const uchar*, device const uchar*,
    device half*, device float*, uint2, uint, uint, uint);
template [[host_name("moe_q3_gate_up_native_kernel")]]
kernel void moe_q3_gate_up_dedup<true>(constant MoEParams&, device const float*,
    device const uint*, device const uint*, device const uint*, device const int*,
    device const uchar*, device const uchar*, device const uchar*, device const uchar*,
    device half*, device float*, uint2, uint, uint, uint);

// Wave 1A: Unique-Expert Deduplicated Batched M=1..8 Q3_G64 MoE Down + HC Inject + stream_sq[M, 4].
// Exact same Buffer ABI, Grid, and TG contract as moe_q4_down_dedup_kernel; routed experts are Q3_G64
// (2-deep rotating software pipeline, compact ~3.7 KiB TG routing table, ZERO spill), shared expert stays Q4_G64.
// Buffers:
//   0: constant MoEParams& p                   (rows=M<=8, H, E, top_k, I, shared_I; reserved: fuse_hc_inject | accum_stream_sq)
//   1: device const half* inter_in             ([M, top_k + 1, max(I, shared_I)], FP16)
//   2: device const uint* unique_count         ([1])
//   3: device const uint* unique_expert_ids    ([64]; [40] sufficient for M<=5)
//   4: device const uint* unique_token_mask    ([64]; [40] sufficient for M<=5)
//   5: device const int* unique_slot_map       ([U, M], stride = M = p.rows)
//   6: device const float* topk_weights        ([M, top_k], FP32)
//   7: device const float* shared_weight       ([M], FP32)
//   8: device const uchar* experts_down_q3_g64 ([E, H, q3_g64_row_bytes(I)])
//   9: device const uchar* shared_down_q4_g64  ([H, q4_g64_row_bytes(shared_I)])
//  10: device float* output                    ([M, H], or [M, 4, H] when moe_flag_fuse_hc_inject is set)
//  11: device const float* inject_weights      ([M, 4]; read when moe_flag_fuse_hc_inject is set)
//  12: device atomic_float* stream_sq_out      ([M, 4]; accumulated when fuse_hc_inject & accum_stream_sq; MUST be zeroed prior)
// Grid: {ceil_div(p.hidden_size, 2 * simd_count)} (1D; ZERO dead TGs)
// Threadgroup: {64} (2 SIMDs/TG -> Grid={512} for H=2048, recommended) or {128} (4 SIMDs/TG -> Grid={256})
kernel void moe_q3_down_dedup_kernel(constant MoEParams& p [[buffer(0)]],
                                     device const half* inter_in [[buffer(1)]],
                                     device const uint* unique_count [[buffer(2)]],
                                     device const uint* unique_expert_ids [[buffer(3)]],
                                     device const uint* unique_token_mask [[buffer(4)]],
                                     device const int* unique_slot_map [[buffer(5)]],
                                     device const float* topk_weights [[buffer(6)]],
                                     device const float* shared_weight [[buffer(7)]],
                                     device const uchar* experts_down_q3_g64 [[buffer(8)]],
                                     device const uchar* shared_down_q4_g64 [[buffer(9)]],
                                     device float* output [[buffer(10)]],
                                     device const float* inject_weights [[buffer(11)]],
                                     device atomic_float* stream_sq_out [[buffer(12)]],
                                     uint group [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]],
                                     uint simd_count [[simdgroups_per_threadgroup]]) {
    const uint h = p.hidden_size, mid = p.intermediate_size, shared = p.shared_intermediate_size;
    if (p.rows == 0 || p.rows > moe_max_batch || shared == 0 || shared % 64u != 0u ||
        (p.top_k != 0 && (mid == 0 || mid % 64u != 0u))) return;

    const ulong base_col = ulong(group) * simd_count * 2ul;
    if (base_col >= h) return;
    const uint col0 = uint(base_col) + 2u * sg;
    const uint col1 = col0 + 1u;

    const uint U = min(unique_count[0], moe_max_unique);
    threadgroup ushort tg_expert[moe_max_unique];
    threadgroup uchar tg_mask[moe_max_unique];
    threadgroup char tg_slot[moe_max_unique][moe_max_batch];
    threadgroup float tg_weight[moe_max_unique][moe_max_batch];
    threadgroup float tg_shared_w[moe_max_batch];
    threadgroup float sq_tg[8 * 32];

    const uint threads = simd_count * 32u;
    for (uint u = tid; u < U; u += threads) {
        tg_expert[u] = ushort(unique_expert_ids[u]);
        tg_mask[u] = uchar(unique_token_mask[u]);
        #pragma clang loop unroll(full)
        for (uint m = 0u; m < moe_max_batch; ++m) {
            const int s = m < p.rows ? unique_slot_map[u * p.rows + m] : -1;
            tg_slot[u][m] = char(s);
            tg_weight[u][m] = (s >= 0) ? topk_weights[ulong(m) * p.top_k + uint(s)] : 0.0f;
        }
    }
    if (tid < p.rows) tg_shared_w[tid] = shared_weight[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool split = (p.top_k <= moe_max_topk) && (mid == 512u) && (shared == 512u) &&
                       ((reinterpret_cast<ulong>(experts_down_q3_g64) & 3ul) == 0ul) &&
                       ((reinterpret_cast<ulong>(shared_down_q4_g64) & 15ul) == 0ul) &&
                       ((reinterpret_cast<ulong>(inter_in) & 7ul) == 0ul);

    switch (p.rows) {
        case 1u: moe_q3_down_dedup_impl<1>(p, inter_in, experts_down_q3_g64, shared_down_q4_g64, output,
            inject_weights, stream_sq_out, tg_expert, tg_mask, tg_slot, tg_weight, tg_shared_w, sq_tg,
            U, col0, col1, split, lane, sg, simd_count); break;
        case 2u: moe_q3_down_dedup_impl<2>(p, inter_in, experts_down_q3_g64, shared_down_q4_g64, output,
            inject_weights, stream_sq_out, tg_expert, tg_mask, tg_slot, tg_weight, tg_shared_w, sq_tg,
            U, col0, col1, split, lane, sg, simd_count); break;
        case 3u: moe_q3_down_dedup_impl<3>(p, inter_in, experts_down_q3_g64, shared_down_q4_g64, output,
            inject_weights, stream_sq_out, tg_expert, tg_mask, tg_slot, tg_weight, tg_shared_w, sq_tg,
            U, col0, col1, split, lane, sg, simd_count); break;
        case 4u: moe_q3_down_dedup_impl<4>(p, inter_in, experts_down_q3_g64, shared_down_q4_g64, output,
            inject_weights, stream_sq_out, tg_expert, tg_mask, tg_slot, tg_weight, tg_shared_w, sq_tg,
            U, col0, col1, split, lane, sg, simd_count); break;
        case 5u: moe_q3_down_dedup_impl<5>(p, inter_in, experts_down_q3_g64, shared_down_q4_g64, output,
            inject_weights, stream_sq_out, tg_expert, tg_mask, tg_slot, tg_weight, tg_shared_w, sq_tg,
            U, col0, col1, split, lane, sg, simd_count); break;
        case 6u: moe_q3_down_dedup_impl<6>(p, inter_in, experts_down_q3_g64, shared_down_q4_g64, output,
            inject_weights, stream_sq_out, tg_expert, tg_mask, tg_slot, tg_weight, tg_shared_w, sq_tg,
            U, col0, col1, split, lane, sg, simd_count); break;
        case 7u: moe_q3_down_dedup_impl<7>(p, inter_in, experts_down_q3_g64, shared_down_q4_g64, output,
            inject_weights, stream_sq_out, tg_expert, tg_mask, tg_slot, tg_weight, tg_shared_w, sq_tg,
            U, col0, col1, split, lane, sg, simd_count); break;
        default: moe_q3_down_dedup_impl<8>(p, inter_in, experts_down_q3_g64, shared_down_q4_g64, output,
            inject_weights, stream_sq_out, tg_expert, tg_mask, tg_slot, tg_weight, tg_shared_w, sq_tg,
            U, col0, col1, split, lane, sg, simd_count); break;
    }
}

// ============================================================================
// Wave 1A (Part 3): Apple M5 GPU Neural Accelerator (mpp::tensor_ops::matmul2d)
//                   Dense Q4_G64 & Grouped MoE (Q2_G64 / Q3_G64 / Q4_G128) Prefill
// ============================================================================
namespace {
using MppTgHalfInline = tensor<threadgroup half, MppExt2, tensor_inline>;

template <int TileM, int TileN, int SimdGroups, bool TA, bool TB, bool Full>
inline void matmul_half_tile_sized_impl(constant MatMul2dParams& p, device half* a, device half* b,
                                        device float* c, uint row, uint col) {
    constexpr auto descriptor = matmul2d_descriptor(TileM, TileN, int(dynamic_extent), TA, TB);
    matmul2d<descriptor, execution_simdgroups<SimdGroups>> op;
    auto A = MppHalfInline(a, MppExt2(TA ? p.m : p.k, TA ? p.k : p.m), row_major_mpp(p.lda));
    auto B = MppHalfInline(b, MppExt2(TB ? p.k : p.n, TB ? p.n : p.k), row_major_mpp(p.ldb));
    constexpr size_t dyn = dynamic_extent;
    auto sa = mpp_slice<TA ? size_t(TileM) : dyn, TA ? dyn : size_t(TileM), Full>(A, TA ? int(row) : 0, TA ? 0 : int(row));
    auto sb = mpp_slice<TB ? dyn : size_t(TileN), TB ? size_t(TileN) : dyn, Full>(B, TB ? 0 : int(col), TB ? int(col) : 0);
    auto prod = op.template get_destination_cooperative_tensor<decltype(sa), decltype(sb), float>();
    op.run(sa, sb, prod);
    if ((p.flags & matmul_accumulate) == 0) {
        auto C = MppFloatInline(c, MppExt2(p.n, p.m), row_major_mpp(p.ldc));
        auto sc = mpp_slice<size_t(TileN), size_t(TileM), Full>(C, int(col), int(row));
        prod.store(sc);
    } else {
        for (auto it = prod.begin(); it != prod.end(); ++it) {
            const auto coord = it.get_multidimensional_index();
            const uint x = col + uint(coord[0]), y = row + uint(coord[1]);
            if (x < p.n && y < p.m) c[ulong(y) * p.ldc + x] += *it;
        }
    }
}

template <int TileM, int TileN, int SimdGroups, bool TA, bool TB>
inline void matmul_half_tile_sized(constant MatMul2dParams& p, device half* a, device half* b,
                                   device float* c, uint row, uint col) {
    if (p.m - row >= uint(TileM) && p.n - col >= uint(TileN))
        matmul_half_tile_sized_impl<TileM, TileN, SimdGroups, TA, TB, true>(p, a, b, c, row, col);
    else
        matmul_half_tile_sized_impl<TileM, TileN, SimdGroups, TA, TB, false>(p, a, b, c, row, col);
}

// Q2_G64 stores all packed codes before the row's (scale, bias) pairs.
// Each 16-weight word uses the metadata shared by four consecutive words.
inline float4x4 moe_prefill_q2_word(device const uchar* row, uint k, uint word) {
    const uint packed = reinterpret_cast<device const uint*>(row)[word];
    const half2 meta = reinterpret_cast<device const half2*>(row + k / 4u)[word >> 2];
    return moe_q2_decode_word(packed, meta);
}

// For cold experts, share a decoded word across all R tokens in registers.
// Each SIMD covers 512 weights per pass, including a full down row at I=512.
template <uint R, bool GateUp, typename Output>
inline void moe_prefill_q2_small(device const half* input, device const uchar* base_e,
                                device Output* out, uint k, uint n, uint col0,
                                bool interleaved, uint sg, uint lane) {
    const uint bytes = q2_g64_row_bytes(k);
    for (uint d = 0u; d < 8u; ++d) {
        const uint col = col0 + sg * 8u + d;
        if (col >= n) break;
        const ulong idx = (GateUp && interleaved) ? 2ul * col : ulong(col);
        auto row = base_e + idx * bytes;
        float2 acc[R] = {};
        for (uint i = lane; i < k / 16u; i += 32u) {
            const auto w = moe_prefill_q2_word(row, k, i);
            float4x4 up;
            if constexpr (GateUp) {
                auto up_row = row + (interleaved ? 1ul : ulong(n)) * bytes;
                up = moe_prefill_q2_word(up_row, k, i);
            }
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < R; ++r) {
                auto x = input + ulong(r) * k;
                acc[r].x += moe_q2_word_dot(x, 4u * i, w);
                if constexpr (GateUp) acc[r].y += moe_q2_word_dot(x, 4u * i, up);
            }
        }
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < R; ++r) {
            const float2 v = simd_sum(acc[r]);
            if (lane == 0u) {
                if constexpr (GateUp) out[ulong(r) * n + col] = half(moe_swiglu(v.x, v.y));
                else out[ulong(r) * n + col] = v.x;
            }
        }
    }
}

// Also handles G64-aligned widths with a partial final 128-element MPP tile.
template <bool GateUp, typename Output>
inline void moe_prefill_q2_direct(device const half* tokens, device const uchar* base_e,
                                 device Output* out_e, uint rows, uint k, uint n, uint col0,
                                 bool interleaved, uint sg, uint lane) {
    for (uint r = 0u; r < rows; r += 4u) {
        auto x = tokens + ulong(r) * k;
        auto y = out_e + ulong(r) * n;
        switch (rows - r) {
            case 1u: moe_prefill_q2_small<1, GateUp>(x, base_e, y, k, n, col0, interleaved, sg, lane); break;
            case 2u: moe_prefill_q2_small<2, GateUp>(x, base_e, y, k, n, col0, interleaved, sg, lane); break;
            case 3u: moe_prefill_q2_small<3, GateUp>(x, base_e, y, k, n, col0, interleaved, sg, lane); break;
            default: moe_prefill_q2_small<4, GateUp>(x, base_e, y, k, n, col0, interleaved, sg, lane); break;
        }
    }
}

// One MPP lane stages 32 consecutive weights. The two words share a G64 pair.
inline void moe_prefill_q2_stage(device const uchar* row, uint k, uint chunk32, threadgroup half4* dst) {
    const auto meta = reinterpret_cast<device const half2*>(row + k / 4u)[chunk32 >> 1];
    const auto words = reinterpret_cast<device const uint*>(row) + 2u * chunk32;
    #pragma clang loop unroll(full)
    for (uint w = 0u; w < 2u; ++w) {
        const auto decoded = moe_q2_decode_word(words[w], meta);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) dst[w * 4u + j] = half4(decoded[j]);
    }
}

// Direct small-batch (1 <= R <= 4) 1x-weight-read Q3_G64 gate+up SwiGLU micro-kernel
// (zero TG staging, zero barriers) for cold prefill experts.
template <uint R>
inline void moe_prefill_q3_gu_small(device const half* tokens, device const uchar* base_e,
                                    device half* out_e, uint h, uint mid, uint col0,
                                    bool interleaved, uint sg, uint lane) {
    const uint bytes = q3_g64_row_bytes(h);
    const bool x_aligned = ((reinterpret_cast<ulong>(tokens) | ulong(h * 2u)) & 7ul) == 0ul;
    const BatchAlignedHalfIn ax{reinterpret_cast<device const half4*>(tokens), h / 4u};
    const BatchUnalignedHalfIn ux{tokens, h};
    for (uint d = 0u; d < 8u; ++d) {
        const uint col = col0 + sg * 8u + d;
        if (col >= mid) break;
        device const uchar* gw = interleaved ? (base_e + ulong(2u * col) * bytes)
                                             : (base_e + ulong(col) * bytes);
        device const uchar* uw = interleaved ? (gw + bytes)
                                             : (gw + ulong(mid) * bytes);
        float gv[R], uv[R];
        if (x_aligned) q3_dot_batch_2row<R>(ax, gw, uw, h, lane, gv, uv);
        else q3_dot_batch_2row<R>(ux, gw, uw, h, lane, gv, uv);
        if (lane == 0) {
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < R; ++r) {
                out_e[ulong(r) * mid + col] = half(moe_swiglu(gv[r], uv[r]));
            }
        }
    }
}

// Direct small-batch (1 <= R <= 4) 1x-weight-read Q4_G128 gate+up SwiGLU micro-kernel.
template <uint R>
inline void moe_prefill_q4_gu_small(device const half* tokens, device const uchar* base_e,
                                    device half* out_e, uint h, uint mid, uint col0,
                                    bool interleaved, uint sg, uint lane) {
    const uint bytes = q4_row_bytes<128>(h);
    const bool x_aligned = ((reinterpret_cast<ulong>(tokens) | ulong(h * 2u)) & 7ul) == 0ul;
    const BatchAlignedHalfIn ax{reinterpret_cast<device const half4*>(tokens), h / 4u};
    const BatchUnalignedHalfIn ux{tokens, h};
    for (uint d = 0u; d < 8u; ++d) {
        const uint col = col0 + sg * 8u + d;
        if (col >= mid) break;
        device const uchar* gw = interleaved ? (base_e + ulong(2u * col) * bytes)
                                             : (base_e + ulong(col) * bytes);
        device const uchar* uw = interleaved ? (gw + bytes)
                                             : (gw + ulong(mid) * bytes);
        const bool fast = (h >= 1024u) && x_aligned && (((reinterpret_cast<ulong>(gw) | reinterpret_cast<ulong>(uw)) & 15ul) == 0ul);
        float gv[R], uv[R];
        if (fast) {
            q4_dot_batch_2row<128, R, 1>(ax, gw, uw, h, lane, gv, uv);
        } else {
            q4_dot_batch_fallback<128, R>(ux, gw, h, lane, gv);
            q4_dot_batch_fallback<128, R>(ux, uw, h, lane, uv);
        }
        if (lane == 0) {
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < R; ++r) {
                out_e[ulong(r) * mid + col] = half(moe_swiglu(gv[r], uv[r]));
            }
        }
    }
}

// MPP Neural Accelerator grouped gate+up SwiGLU tile (TileM x 32, K_tile = 128, 4 SIMDs/TG).
// Dequantizes 32 gate rows and 32 up rows directly into threadgroup B_tg_g / B_tg_u (16 KiB total)
// in 128-element chunks (half the barriers, exact Q4_G128 group alignment, 2x32 weights/thread!)
// and invokes mpp::tensor_ops::matmul2d (dv_f16 x tg_f16 -> coop_f32 multiply_accumulate).
template <uint Bits, int TileM>
inline void moe_prefill_gu_mpp_rows(device half* tokens, device const uchar* base_e,
                                    device half* out_e, uint rows, uint h, uint mid,
                                    uint col0, bool interleaved, uint tid,
                                    threadgroup half* B_tg_g, threadgroup half* B_tg_u) {
    constexpr auto desc = matmul2d_descriptor(
        TileM, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto A = MppHalfInline(tokens, MppExt2(h, rows), row_major_mpp(h));
    auto tBg = MppTgHalfInline(B_tg_g, MppExt2(128, 32), row_major_mpp(128));
    auto tBu = MppTgHalfInline(B_tg_u, MppExt2(128, 32), row_major_mpp(128));

    // 128 threads cover 32 rows x 4 chunks of 32 weights = 128 weights for gate, then 128 for up!
    const uint r = tid >> 2;          // 0..31 output col in tile
    const uint chunk = tid & 3u;      // 0..3 -> 32-weight chunk within K_tile=128
    const uint gn = col0 + r;
    const bool valid_n = gn < mid;
    auto bg_dst = reinterpret_cast<threadgroup half4*>(B_tg_g) + r * 32u + chunk * 8u;
    auto bu_dst = reinterpret_cast<threadgroup half4*>(B_tg_u) + r * 32u + chunk * 8u;

    const uint row_bytes = Bits == 2 ? q2_g64_row_bytes(h) : Bits == 3 ? q3_g64_row_bytes(h) : q4_row_bytes<128>(h);
    device const uchar* wg_row = nullptr;
    device const uchar* wu_row = nullptr;
    if (valid_n) {
        wg_row = interleaved ? (base_e + ulong(2u * gn) * row_bytes) : (base_e + ulong(gn) * row_bytes);
        wu_row = interleaved ? (wg_row + row_bytes) : (wg_row + ulong(mid) * row_bytes);
    }
    const bool q4_aligned16 = Bits == 4 && (((reinterpret_cast<ulong>(wg_row) | reinterpret_cast<ulong>(wu_row) | ulong(row_bytes)) & 15ul) == 0ul);

    auto dequant_chunk = [&](device const uchar* w_row, threadgroup half4* dst, uint k0) {
        if constexpr (Bits == 2) {
            moe_prefill_q2_stage(w_row, h, (k0 >> 5) + chunk, dst);
        } else if constexpr (Bits == 3) {
            const uint blk = (k0 >> 6) + (chunk >> 1);
            const uint hb = chunk & 1u;
            device const uint* wu = reinterpret_cast<device const uint*>(w_row) + blk * 7u;
            const half2 hm = as_type<half2>(wu[0]);
            const half sc = hm.x;
            const half bias4 = half(fma(4.0f, float(hm.x), float(hm.y)));
            const uint3 p3 = uint3(*reinterpret_cast<device const packed_uint3*>(wu + 1u + 3u * hb));
            const uint4 uv = q3_split32(p3);
            #pragma clang loop unroll(full)
            for (uint word = 0u; word < 4u; ++word) {
                half4 w0, w1;
                q3_decode_24b_f16(uv[word], sc, bias4, w0, w1);
                dst[2u * word] = w0;
                dst[2u * word + 1u] = w1;
            }
        } else {
            const uint g128 = k0 >> 7;
            const uint chunk32 = (k0 >> 5) + chunk;
            uint4 pk;
            if (q4_aligned16) {
                pk = reinterpret_cast<device const uint4*>(w_row)[chunk32];
            } else {
                device const uint* wu = reinterpret_cast<device const uint*>(w_row) + chunk32 * 4u;
                pk = uint4(wu[0], wu[1], wu[2], wu[3]);
            }
            const half2 hm = reinterpret_cast<device const half2*>(w_row + (h >> 1))[g128];
            const half sc = hm.x;
            const half bias8 = half(fma(8.0f, float(hm.x), float(hm.y)));
            #pragma clang loop unroll(full)
            for (uint word = 0u; word < 4u; ++word) {
                half4 w0, w1;
                q4_decode_word_f16(pk[word], sc, bias8, w0, w1);
                dst[2u * word] = w0;
                dst[2u * word + 1u] = w1;
            }
        }
    };

    for (uint r0 = 0u; r0 < rows; r0 += uint(TileM)) {
        const bool full_m = (r0 + uint(TileM) <= rows);
        auto sa_dyn = A.slice(0, int(r0));
        auto gate_acc = op.template get_destination_cooperative_tensor<decltype(sa_dyn), decltype(tBg), float>();
        auto up_acc = op.template get_destination_cooperative_tensor<decltype(sa_dyn), decltype(tBu), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < gate_acc.get_capacity(); ++i) {
            if (gate_acc.is_valid_element(i)) gate_acc[i] = 0.0f;
            if (up_acc.is_valid_element(i)) up_acc[i] = 0.0f;
        }

        for (uint k0 = 0u; k0 < h; k0 += 128u) {
            if (valid_n) {
                dequant_chunk(wg_row, bg_dst, k0);
                dequant_chunk(wu_row, bu_dst, k0);
            } else {
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 8u; ++j) { bg_dst[j] = half4(0.0h); bu_dst[j] = half4(0.0h); }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (full_m) {
                auto sa = A.template slice<128, size_t(TileM)>(int(k0), int(r0));
                op.run(sa, tBg, gate_acc);
                op.run(sa, tBu, up_acc);
            } else {
                auto sa = A.slice(int(k0), int(r0));
                op.run(sa, tBg, gate_acc);
                op.run(sa, tBu, up_acc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        auto ui = up_acc.begin();
        for (auto gi = gate_acc.begin(); gi != gate_acc.end(); ++gi, ++ui) {
            const auto coord = gi.get_multidimensional_index();
            const uint x = col0 + uint(coord[0]);
            const uint y = r0 + uint(coord[1]);
            if (x < mid && y < rows) out_e[ulong(y) * mid + x] = half(moe_swiglu(*gi, *ui));
        }
    }
}

// Direct small-batch (1 <= R <= 4) 1x-weight-read Q3_G64 down micro-kernel (zero TG barriers).
// At mid == 512, uses split-SIMD16 with single packed vector load/col (100% SIMD utilization!).
template <uint R>
inline void moe_prefill_q3_down_small(device const half* inter_e, device const uchar* base_e,
                                      device float* out_e, uint h, uint mid, uint col0,
                                      uint sg, uint lane) {
    const uint bytes = q3_g64_row_bytes(mid);
    const bool x_aligned = ((reinterpret_cast<ulong>(inter_e) | ulong(mid * 2u)) & 7ul) == 0ul;
    const bool split512 = (mid == 512u) && x_aligned && ((reinterpret_cast<ulong>(base_e) & 3ul) == 0ul);
    if (split512) {
        const uint lane16 = lane & 15u;
        const uint grp64 = lane16 >> 1;
        const uint hb = lane16 & 1u;
        const uint blk_off = grp64 * 7u;
        const uint vec_base = lane16 * 8u;
        auto inter4 = reinterpret_cast<device const half4*>(inter_e);
        auto w_u32 = reinterpret_cast<device const uint*>(base_e);
        for (uint d = 0u; d < 8u; d += 2u) {
            const uint col = col0 + sg * 8u + d + (lane >> 4);
            if (col < h) {
                half2 hm; uint3 p3;
                q3_load_half_vec(w_u32 + ulong(col) * 56ul, blk_off, hb, hm, p3);
                const uint4 uv = q3_split32(p3);
                const half sc = hm.x;
                const half bias4 = half(fma(4.0f, float(hm.x), float(hm.y)));
                float acc[R];
                #pragma clang loop unroll(full)
                for (uint r = 0u; r < R; ++r) acc[r] = 0.0f;
                #pragma clang loop unroll(disable)
                for (uint word = 0u; word < 4u; ++word) {
                    const uint u = (word == 0u) ? uv.x : ((word == 1u) ? uv.y : ((word == 2u) ? uv.z : uv.w));
                    half4 w0, w1;
                    q3_decode_24b_f16(u, sc, bias4, w0, w1);
                    const uint j = vec_base + 2u * word;
                    #pragma clang loop unroll(full)
                    for (uint r = 0u; r < R; ++r) {
                        const ulong off = ulong(r) * 128ul + j;
                        acc[r] = q4_fma_dot4_h(float4(inter4[off]), w0, acc[r]);
                        acc[r] = q4_fma_dot4_h(float4(inter4[off + 1u]), w1, acc[r]);
                    }
                }
                #pragma clang loop unroll(full)
                for (uint r = 0u; r < R; ++r) {
                    const float tot = q4_sum<16>(acc[r]);
                    if (lane16 == 0u) out_e[ulong(r) * h + col] = tot;
                }
            }
        }
        return;
    }

    const BatchAlignedHalfIn ax{reinterpret_cast<device const half4*>(inter_e), mid / 4u};
    const BatchUnalignedHalfIn ux{inter_e, mid};
    for (uint d = 0u; d < 8u; d += 2u) {
        const uint c0 = col0 + sg * 8u + d;
        if (c0 >= h) break;
        const uint c1 = c0 + 1u;
        const bool has_c1 = c1 < h;
        device const uchar* w0 = base_e + ulong(c0) * bytes;
        device const uchar* w1 = has_c1 ? (w0 + bytes) : w0;
        float v0[R], v1[R];
        if (x_aligned) q3_dot_batch_2row<R>(ax, w0, w1, mid, lane, v0, v1);
        else q3_dot_batch_2row<R>(ux, w0, w1, mid, lane, v0, v1);
        if (lane == 0) {
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < R; ++r) {
                out_e[ulong(r) * h + c0] = v0[r];
                if (has_c1) out_e[ulong(r) * h + c1] = v1[r];
            }
        }
    }
}

// Direct small-batch (1 <= R <= 4) 1x-weight-read Q4_G128 down micro-kernel (zero TG barriers).
// At mid == 512 & 16B-aligned, uses split-SIMD16 (2 cols/SIMD, 100% lane utilization!).
template <uint R>
inline void moe_prefill_q4_down_small(device const half* inter_e, device const uchar* base_e,
                                      device float* out_e, uint h, uint mid, uint col0,
                                      uint sg, uint lane) {
    const uint bytes = q4_row_bytes<128>(mid);
    const bool x_aligned = ((reinterpret_cast<ulong>(inter_e) | ulong(mid * 2u)) & 7ul) == 0ul;
    const bool split512 = (mid == 512u) && x_aligned && ((reinterpret_cast<ulong>(base_e) & 15ul) == 0ul);
    if (split512) {
        const uint lane16 = lane & 15u;
        const uint grp128 = lane16 >> 2;
        const uint vec_base = lane16 * 8u;
        auto inter4 = reinterpret_cast<device const half4*>(inter_e);
        for (uint d = 0u; d < 8u; d += 2u) {
            const uint col = col0 + sg * 8u + d + (lane >> 4);
            if (col < h) {
                device const uchar* w = base_e + ulong(col) * 272ul;
                const uint4 pk = reinterpret_cast<device const uint4*>(w)[lane16];
                const half2 hm = reinterpret_cast<device const half2*>(w + 256)[grp128];
                const half sc = hm.x;
                const half bias8 = half(fma(8.0f, float(hm.x), float(hm.y)));
                float acc[R];
                #pragma clang loop unroll(full)
                for (uint r = 0u; r < R; ++r) acc[r] = 0.0f;
                #pragma clang loop unroll(disable)
                for (uint word = 0u; word < 4u; ++word) {
                    const uint u = (word == 0u) ? pk.x : ((word == 1u) ? pk.y : ((word == 2u) ? pk.z : pk.w));
                    half4 w0, w1;
                    q4_decode_word_f16(u, sc, bias8, w0, w1);
                    const uint j = vec_base + 2u * word;
                    #pragma clang loop unroll(full)
                    for (uint r = 0u; r < R; ++r) {
                        const ulong off = ulong(r) * 128ul + j;
                        acc[r] = q4_fma_dot4_h(float4(inter4[off]), w0, acc[r]);
                        acc[r] = q4_fma_dot4_h(float4(inter4[off + 1u]), w1, acc[r]);
                    }
                }
                #pragma clang loop unroll(full)
                for (uint r = 0u; r < R; ++r) {
                    const float tot = q4_sum<16>(acc[r]);
                    if (lane16 == 0u) out_e[ulong(r) * h + col] = tot;
                }
            }
        }
        return;
    }

    const BatchAlignedHalfIn ax{reinterpret_cast<device const half4*>(inter_e), mid / 4u};
    const BatchUnalignedHalfIn ux{inter_e, mid};
    for (uint d = 0u; d < 8u; d += 2u) {
        const uint c0 = col0 + sg * 8u + d;
        if (c0 >= h) break;
        const uint c1 = c0 + 1u;
        const bool has_c1 = c1 < h;
        device const uchar* w0 = base_e + ulong(c0) * bytes;
        device const uchar* w1 = has_c1 ? (w0 + bytes) : w0;
        const bool fast = (mid >= 128u) && x_aligned && (((reinterpret_cast<ulong>(w0) | reinterpret_cast<ulong>(w1)) & 15ul) == 0ul);
        float v0[R], v1[R];
        if (fast) {
            q4_dot_batch_2row<128, R, 1>(ax, w0, w1, mid, lane, v0, v1);
        } else {
            q4_dot_batch_fallback<128, R>(ux, w0, mid, lane, v0);
            if (has_c1) q4_dot_batch_fallback<128, R>(ux, w1, mid, lane, v1);
        }
        if (lane == 0) {
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < R; ++r) {
                out_e[ulong(r) * h + c0] = v0[r];
                if (has_c1) out_e[ulong(r) * h + c1] = v1[r];
            }
        }
    }
}

// MPP Neural Accelerator grouped down projection (TileM x 32, K_tile = 128, 4 SIMDs/TG).
// 128 threads = exact 1 thread per 32-weight chunk of B_tg[32][128] (8 KiB SRAM) -> ONLY 4 K-iters at I=512!
template <uint Bits, int TileM>
inline void moe_prefill_down_mpp_rows(device half* inter_e, device const uchar* base_e,
                                      device float* out_e, uint rows, uint h, uint mid,
                                      uint col0, uint tid, threadgroup half* B_tg) {
    constexpr auto desc = matmul2d_descriptor(
        TileM, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto A = MppHalfInline(inter_e, MppExt2(mid, rows), row_major_mpp(mid));
    auto tB = MppTgHalfInline(B_tg, MppExt2(128, 32), row_major_mpp(128));

    const uint r = tid >> 2;          // 0..31 output row within tile
    const uint chunk = tid & 3u;      // 0..3 -> 32-weight chunk within K_tile=128
    const uint gn = col0 + r;
    const bool valid_n = gn < h;
    auto b_dst = reinterpret_cast<threadgroup half4*>(B_tg) + r * 32u + chunk * 8u;

    const uint row_bytes = Bits == 2 ? q2_g64_row_bytes(mid) : Bits == 3 ? q3_g64_row_bytes(mid) : q4_row_bytes<128>(mid);
    device const uchar* w_row = valid_n ? (base_e + ulong(gn) * row_bytes) : nullptr;
    const bool q4_aligned16 = Bits == 4 && (((reinterpret_cast<ulong>(w_row) | ulong(row_bytes)) & 15ul) == 0ul);

    for (uint r0 = 0u; r0 < rows; r0 += uint(TileM)) {
        const bool full_m = (r0 + uint(TileM) <= rows);
        auto sa_dyn = A.slice(0, int(r0));
        auto acc = op.template get_destination_cooperative_tensor<decltype(sa_dyn), decltype(tB), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) acc[i] = 0.0f;
        }

        for (uint k0 = 0u; k0 < mid; k0 += 128u) {
            if (valid_n) {
                if constexpr (Bits == 2) {
                    moe_prefill_q2_stage(w_row, mid, (k0 >> 5) + chunk, b_dst);
                } else if constexpr (Bits == 3) {
                    const uint blk = (k0 >> 6) + (chunk >> 1);
                    const uint hb = chunk & 1u;
                    device const uint* wu = reinterpret_cast<device const uint*>(w_row) + blk * 7u;
                    const half2 hm = as_type<half2>(wu[0]);
                    const half sc = hm.x;
                    const half bias4 = half(fma(4.0f, float(hm.x), float(hm.y)));
                    const uint p_off = 1u + 3u * hb;
                    const uint4 uv = q3_split32(uint3(wu[p_off], wu[p_off + 1u], wu[p_off + 2u]));
                    #pragma clang loop unroll(full)
                    for (uint word = 0u; word < 4u; ++word) {
                        half4 w0, w1;
                        q3_decode_24b_f16(uv[word], sc, bias4, w0, w1);
                        b_dst[2u * word] = w0;
                        b_dst[2u * word + 1u] = w1;
                    }
                } else {
                    const uint g128 = k0 >> 7;
                    const uint chunk32 = (k0 >> 5) + chunk;
                    uint4 pk;
                    if (q4_aligned16) {
                        pk = reinterpret_cast<device const uint4*>(w_row)[chunk32];
                    } else {
                        device const uint* wu = reinterpret_cast<device const uint*>(w_row) + chunk32 * 4u;
                        pk = uint4(wu[0], wu[1], wu[2], wu[3]);
                    }
                    const half2 hm = reinterpret_cast<device const half2*>(w_row + (mid >> 1))[g128];
                    const half sc = hm.x;
                    const half bias8 = half(fma(8.0f, float(hm.x), float(hm.y)));
                    #pragma clang loop unroll(full)
                    for (uint word = 0u; word < 4u; ++word) {
                        half4 w0, w1;
                        q4_decode_word_f16(pk[word], sc, bias8, w0, w1);
                        b_dst[2u * word] = w0;
                        b_dst[2u * word + 1u] = w1;
                    }
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 8u; ++j) b_dst[j] = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (full_m) {
                auto sa = A.template slice<128, size_t(TileM)>(int(k0), int(r0));
                op.run(sa, tB, acc);
            } else {
                auto sa = A.slice(int(k0), int(r0));
                op.run(sa, tB, acc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (full_m && col0 + 32u <= h) {
            auto C = MppFloatInline(out_e, MppExt2(h, rows), row_major_mpp(h));
            auto sc = C.template slice<32, size_t(TileM)>(int(col0), int(r0));
            acc.store(sc);
        } else {
            for (auto it = acc.begin(); it != acc.end(); ++it) {
                const auto coord = it.get_multidimensional_index();
                const uint x = col0 + uint(coord[0]);
                const uint y = r0 + uint(coord[1]);
                if (x < h && y < rows) out_e[ulong(y) * h + x] = *it;
            }
        }
    }
}
} // namespace

// Wave 1A: Full-bandwidth Q4_G64 -> FP16 weight dequantizer (Option A prefill scratch builder).
// Dequantizes [N, q4_g64_row_bytes(K)] into row-major FP16 [N, K] for mpp_matmul2d_half*.
// Buffers:
//   0: constant LmHeadParams& p           (hidden_size=K (K % 64 == 0), vocab_size=N)
//   1: device const uchar* weights_q4_g64 ([N, q4_g64_row_bytes(K)])
//   2: device half* weights_half_out      ([N, K], FP16)
// Grid: {ceil_div(N, simd_count)} (1 SIMD32 per output row; e.g. TG={256} -> Grid={ceil_div(N, 8)})
// Threadgroup: {256} (8 SIMDs/TG, recommended) or {128} (4 SIMDs/TG)
kernel void q4_g64_dequant_to_half_kernel(constant LmHeadParams& p [[buffer(0)]],
                                          device const uchar* weights_q4_g64 [[buffer(1)]],
                                          device half* weights_half_out [[buffer(2)]],
                                          uint group [[threadgroup_position_in_grid]],
                                          uint lane [[thread_index_in_simdgroup]],
                                          uint sg [[simdgroup_index_in_threadgroup]],
                                          uint simd_count [[simdgroups_per_threadgroup]]) {
    const uint k = p.hidden_size, n = p.vocab_size;
    const uint row = group * simd_count + sg;
    if (row >= n || k == 0 || (k % 64u) != 0u) return;

    const uint w_stride = q4_row_bytes<64>(k);
    device const uchar* w = weights_q4_g64 + ulong(row) * w_stride;
    device const half2* meta = reinterpret_cast<device const half2*>(w + (k >> 1));
    device half4* dst4 = reinterpret_cast<device half4*>(weights_half_out + ulong(row) * k);
    const bool aligned16 = (reinterpret_cast<ulong>(w) & 15ul) == 0ul;
    const uint leader = lane & ~1u;

    for (uint i = lane; i < k / 32u; i += 32u) {
        uint4 pk;
        if (aligned16) {
            pk = reinterpret_cast<device const uint4*>(w)[i];
        } else {
            device const uint* wu = reinterpret_cast<device const uint*>(w) + i * 4u;
            pk = uint4(wu[0], wu[1], wu[2], wu[3]);
        }
        const uint bits = (lane == leader) ? as_type<uint>(meta[i >> 1]) : 0u;
        const half2 hm = as_type<half2>(simd_shuffle(bits, leader));
        const half sc = hm.x;
        const half bias8 = half(fma(8.0f, float(hm.x), float(hm.y)));
        const uint base4 = i * 8u;
        #pragma clang loop unroll(full)
        for (uint word = 0u; word < 4u; ++word) {
            half4 w0, w1;
            q4_decode_word_f16(pk[word], sc, bias8, w0, w1);
            dst4[base4 + 2u * word] = w0;
            dst4[base4 + 2u * word + 1u] = w1;
        }
    }
}

// Wave 1A: Vectorized FP32 -> FP16 activation cast helper for Option A MPP prefill.
// Buffers:
//   0: constant LmHeadParams& p   (rows=M, hidden_size=K, first_row)
//   1: device const float* input  ([first_row + M, K], FP32)
//   2: device half* output        ([M, K], FP16)
// Grid: {ceil_div(M * K, 4 * threads_per_tg)} (or {ceil_div(M * K, 1024)} for TG={256})
// Threadgroup: {256}
kernel void cast_float_to_half_kernel(constant LmHeadParams& p [[buffer(0)]],
                                      device const float* input [[buffer(1)]],
                                      device half* output [[buffer(2)]],
                                      uint gid [[thread_position_in_grid]]) {
    const ulong total = ulong(p.rows) * p.hidden_size;
    const ulong idx4 = ulong(gid) * 4ul;
    if (idx4 >= total) return;
    device const float* src = input + ulong(p.first_row) * p.hidden_size;
    if (idx4 + 4ul <= total) {
        const float4 v = float4(*reinterpret_cast<device const packed_float4*>(src + idx4));
        *reinterpret_cast<device packed_half4*>(output + idx4) = packed_half4(half4(v));
    } else {
        for (ulong i = idx4; i < total; ++i) output[i] = half(src[i]);
    }
}

// Wave 1A: High-throughput 64x64 Apple M5 GPU Neural Accelerator GEMM (FP16 x FP16 -> FP32).
// Identical Buffer ABI to mpp_matmul2d_half_kernel, 4x larger output tile for T >= 32 prefill.
// Buffers:
//   0: constant MatMul2dParams& p  (m, n, k, flags, lda, ldb, ldc)
//   1: device half* A              (FP16)
//   2: device half* B              (FP16)
//   3: device float* C             (FP32)
// Grid: {ceil_div(p.n, 64), ceil_div(p.m, 64)}
// Threadgroup: {128} (EXACTLY 4 SIMDs/TG = execution_simdgroups<4>)
kernel void mpp_matmul2d_half_64x64_kernel(constant MatMul2dParams& p [[buffer(0)]],
                                           device half* A [[buffer(1)]],
                                           device half* B [[buffer(2)]],
                                           device float* C [[buffer(3)]],
                                           uint2 group [[threadgroup_position_in_grid]],
                                           uint simd_count [[simdgroups_per_threadgroup]]) {
    const uint row = group.y * 64u, col = group.x * 64u;
    if (row >= p.m || col >= p.n || simd_count != 4u) return;
    if ((p.flags & matmul_transpose_a) != 0) {
        if ((p.flags & matmul_transpose_b) != 0) matmul_half_tile_sized<64, 64, 4, true, true>(p, A, B, C, row, col);
        else matmul_half_tile_sized<64, 64, 4, true, false>(p, A, B, C, row, col);
    } else {
        if ((p.flags & matmul_transpose_b) != 0) matmul_half_tile_sized<64, 64, 4, false, true>(p, A, B, C, row, col);
        else matmul_half_tile_sized<64, 64, 4, false, false>(p, A, B, C, row, col);
    }
}

// Wave 1A: Fused Q4_G64 -> Threadgroup SRAM -> Apple M5 GPU Neural Accelerator Prefill Linear (Option B).
// Reads FP32 input [M, K] and Q4_G64 weights [N, K] directly (ZERO FP16 weight DRAM scratch buffer,
// ZERO activation cast kernel!), stages 64x64 FP16 tiles in 16 KiB TG SRAM, and runs M5 MPP
// 64x64x64 multiply_accumulate -> FP32 output [M, N].
// Buffers (identical ABI to linear_q4_g64_batch_kernel!):
//   0: constant LmHeadParams& p           (rows=M, hidden_size=K (K % 64 == 0), vocab_size=N, first_row)
//   1: device const float* input          ([first_row + M, K], FP32)
//   2: device const uchar* weights_q4_g64 ([N, q4_g64_row_bytes(K)])
//   3: device float* output               ([M, N], FP32)
// Grid: {ceil_div(N, 64), ceil_div(M, 64)}
// Threadgroup: {128} (EXACTLY 4 SIMDs/TG = execution_simdgroups<4>)
kernel void linear_q4_g64_mpp_prefill_kernel(constant LmHeadParams& p [[buffer(0)]],
                                             device const float* input [[buffer(1)]],
                                             device const uchar* weights_q4_g64 [[buffer(2)]],
                                             device float* output [[buffer(3)]],
                                             uint2 group [[threadgroup_position_in_grid]],
                                             uint tid [[thread_index_in_threadgroup]],
                                             uint simd_count [[simdgroups_per_threadgroup]]) {
    const uint m = p.rows, k = p.hidden_size, n = p.vocab_size;
    const uint row0 = group.y * 64u, col0 = group.x * 64u;
    if (row0 >= m || col0 >= n || k == 0 || (k % 64u) != 0u || simd_count != 4u) return;

    alignas(16) threadgroup half A_tg[64 * 64];
    alignas(16) threadgroup half B_tg[64 * 64];

    constexpr auto desc = matmul2d_descriptor(
        64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = MppTgHalfInline(A_tg, MppExt2(64, 64), row_major_mpp(64));
    auto tB = MppTgHalfInline(B_tg, MppExt2(64, 64), row_major_mpp(64));
    auto acc = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    const uint w_stride = q4_row_bytes<64>(k);
    const uint a_col4 = tid & 15u;
    const uint a_r0 = tid >> 4;
    const uint b_r = tid >> 1;
    const uint b_h = tid & 1u;
    const uint gn = col0 + b_r;
    const bool valid_n = gn < n;
    device const uchar* w_row = valid_n ? (weights_q4_g64 + ulong(gn) * w_stride) : nullptr;
    const bool w_aligned16 = valid_n && (((reinterpret_cast<ulong>(w_row) | ulong(w_stride)) & 15ul) == 0ul);
    auto a_tg4 = reinterpret_cast<threadgroup half4*>(A_tg);
    auto b_dst = reinterpret_cast<threadgroup half4*>(B_tg) + b_r * 16u + b_h * 8u;

    for (uint k0 = 0u; k0 < k; k0 += 64u) {
        const uint g = k0 >> 6;
        // Stage FP32 A[row0..row0+64, k0..k0+64] -> FP16 A_tg (8 float4/thread).
        #pragma clang loop unroll(full)
        for (uint r = a_r0; r < 64u; r += 8u) {
            const uint gr = row0 + r;
            half4 v = half4(0.0h);
            if (gr < m) {
                device const float* src = input + (ulong(p.first_row) + gr) * k + k0 + a_col4 * 4u;
                v = half4(float4(*reinterpret_cast<device const packed_float4*>(src)));
            }
            a_tg4[r * 16u + a_col4] = v;
        }
        // Dequantize Q4_G64 B[col0..col0+64, k0..k0+64] -> FP16 B_tg (2 threads/row, 32 weights/thread).
        if (valid_n) {
            uint4 pk;
            if (w_aligned16) {
                pk = *reinterpret_cast<device const uint4*>(w_row + g * 32u + b_h * 16u);
            } else {
                device const uint* wu = reinterpret_cast<device const uint*>(w_row + g * 32u + b_h * 16u);
                pk = uint4(wu[0], wu[1], wu[2], wu[3]);
            }
            const half2 hm = reinterpret_cast<device const half2*>(w_row + (k >> 1))[g];
            const half sc = hm.x;
            const half bias8 = half(fma(8.0f, float(hm.x), float(hm.y)));
            #pragma clang loop unroll(full)
            for (uint word = 0u; word < 4u; ++word) {
                half4 w0, w1;
                q4_decode_word_f16(pk[word], sc, bias8, w0, w1);
                b_dst[2u * word] = w0;
                b_dst[2u * word + 1u] = w1;
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) b_dst[j] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row0 + 64u <= m && col0 + 64u <= n) {
        auto C = MppFloatInline(output, MppExt2(n, m), row_major_mpp(n));
        auto sc = C.template slice<64, 64>(int(col0), int(row0));
        acc.store(sc);
    } else {
        for (auto it = acc.begin(); it != acc.end(); ++it) {
            const auto coord = it.get_multidimensional_index();
            const uint x = col0 + uint(coord[0]), y = row0 + uint(coord[1]);
            if (x < n && y < m) output[ulong(y) * n + x] = *it;
        }
    }
}

// Wave 1A: GPU Grouped MoE Prefill Stage 1 — Histogram, Exclusive Prefix Sum & Pair Scatter (ZERO CPU sync!).
// Works for arbitrary T >= 1 (e.g. T = 64, 128, 256, 1024+) and E <= 256.
// Buffers:
//   0: constant MoEParams& p           (rows=T, num_experts=E<=256, top_k=K<=8)
//   1: device const int* topk_indices  ([T, top_k], int32)
//   2: device const float* topk_weights ([T, top_k], FP32)
//   3: device uint* offsets            ([E + 1], exclusive prefix sum; offsets[E] = total valid pairs)
//   4: device uint* pair_to_token      ([T * top_k], grouped row pos -> token t)
//   5: device float* pair_to_weight    ([T * top_k], grouped row pos -> routing weight)
//   6: device uint* slot_to_pair       ([T * top_k], original (t*top_k + s) -> grouped pos, or ~0u if invalid)
//   7: device uint* active_experts     ([E], strictly ascending active expert IDs)
//   8: device uint* active_count       ([1], number of active experts <= E)
//   9: device uint* max_expert_rows    ([1], max_e (offsets[e+1] - offsets[e]))
// Grid: {1}
// Threadgroup: {256} (EXACTLY 256 threads = 8 SIMDs, 1 thread per expert up to 256)
kernel void moe_prefill_group_plan_kernel(constant MoEParams& p [[buffer(0)]],
                                          device const int* topk_indices [[buffer(1)]],
                                          device const float* topk_weights [[buffer(2)]],
                                          device uint* offsets [[buffer(3)]],
                                          device uint* pair_to_token [[buffer(4)]],
                                          device float* pair_to_weight [[buffer(5)]],
                                          device uint* slot_to_pair [[buffer(6)]],
                                          device uint* active_experts [[buffer(7)]],
                                          device uint* active_count [[buffer(8)]],
                                          device uint* max_expert_rows [[buffer(9)]],
                                          uint tid [[thread_index_in_threadgroup]],
                                          uint lane [[thread_index_in_simdgroup]],
                                          uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint ne = p.num_experts, top_k = p.top_k;
    if (ne == 0 || ne > moe_max_experts || top_k == 0) return;

    threadgroup atomic_uint tg_counts[moe_max_experts];
    threadgroup atomic_uint tg_cursor[moe_max_experts];
    threadgroup uint sg_sums[8];
    threadgroup uint sg_offs[8];
    threadgroup uint sg_act_cnt[8];
    threadgroup uint sg_act_off[8];
    threadgroup uint sg_max[8];

    atomic_store_explicit(&tg_counts[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total_pairs = p.rows * top_k;
    for (uint idx = tid; idx < total_pairs; idx += 256u) {
        const int e = topk_indices[idx];
        if (e >= 0 && uint(e) < ne) {
            atomic_fetch_add_explicit(&tg_counts[uint(e)], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel 256-thread exclusive prefix sum, max count, and active-expert compaction.
    const uint c = tid < ne ? atomic_load_explicit(&tg_counts[tid], memory_order_relaxed) : 0u;
    const uint local_off = simd_prefix_exclusive_sum(c);
    const uint sg_tot = simd_sum(c);
    const uint sg_mx = simd_max(c);
    const uint act = c != 0u ? 1u : 0u;
    const uint local_act_off = simd_prefix_exclusive_sum(act);
    const uint sg_act_tot = simd_sum(act);
    if (lane == 0) {
        sg_sums[sg] = sg_tot;
        sg_max[sg] = sg_mx;
        sg_act_cnt[sg] = sg_act_tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        const uint s = lane < 8u ? sg_sums[lane] : 0u;
        const uint s_off = simd_prefix_exclusive_sum(s);
        const uint total_valid = simd_sum(s);
        const uint g_max = simd_max(lane < 8u ? sg_max[lane] : 0u);
        const uint a = lane < 8u ? sg_act_cnt[lane] : 0u;
        const uint a_off = simd_prefix_exclusive_sum(a);
        const uint total_act = simd_sum(a);
        if (lane < 8u) {
            sg_offs[lane] = s_off;
            sg_act_off[lane] = a_off;
        }
        if (lane == 0) {
            offsets[ne] = total_valid;
            active_count[0] = total_act;
            max_expert_rows[0] = g_max;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint my_off = sg_offs[sg] + local_off;
    if (tid < ne) {
        offsets[tid] = my_off;
        atomic_store_explicit(&tg_cursor[tid], my_off, memory_order_relaxed);
    }
    if (act != 0u) {
        active_experts[sg_act_off[sg] + local_act_off] = tid;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel scatter of (token, slot) pairs into expert-contiguous grouped positions.
    for (uint idx = tid; idx < total_pairs; idx += 256u) {
        const int e = topk_indices[idx];
        if (e >= 0 && uint(e) < ne) {
            const uint pos = atomic_fetch_add_explicit(&tg_cursor[uint(e)], 1u, memory_order_relaxed);
            pair_to_token[pos] = idx / top_k;
            pair_to_weight[pos] = topk_weights[idx];
            slot_to_pair[idx] = pos;
        } else {
            slot_to_pair[idx] = ~0u;
        }
    }
}

// Wave 1A: GPU Grouped MoE Prefill Stage 2 — Gather FP32 hidden [T, H] -> grouped FP16 [total_pairs, H].
// Buffers:
//   0: constant MoEParams& p           (rows=T, hidden_size=H, num_experts=E, top_k)
//   1: device const float* hidden      ([T, H], FP32)
//   2: device const uint* offsets      ([E + 1]; reads offsets[E] as total valid pairs)
//   3: device const uint* pair_to_token ([T * top_k])
//   4: device half* grouped_in         ([T * top_k, H], FP16)
// Grid: {T * top_k} (1 TG per grouped row pos; pos >= offsets[E] exits immediately)
// Threadgroup: {256} (or {128})
kernel void moe_prefill_gather_half_kernel(constant MoEParams& p [[buffer(0)]],
                                           device const float* hidden [[buffer(1)]],
                                           device const uint* offsets [[buffer(2)]],
                                           device const uint* pair_to_token [[buffer(3)]],
                                           device half* grouped_in [[buffer(4)]],
                                           uint pos [[threadgroup_position_in_grid]],
                                           uint tid [[thread_index_in_threadgroup]],
                                           uint group_width [[threads_per_threadgroup]]) {
    const uint total = offsets[p.num_experts];
    const uint h = p.hidden_size;
    if (pos >= total || h == 0) return;
    const uint tok = pair_to_token[pos];
    device const float* src = hidden + ulong(tok) * h;
    device half* dst = grouped_in + ulong(pos) * h;
    if ((h & 3u) == 0u) {
        auto src4 = reinterpret_cast<device const packed_float4*>(src);
        auto dst4 = reinterpret_cast<device packed_half4*>(dst);
        for (uint i = tid; i < h / 4u; i += group_width) {
            dst4[i] = packed_half4(half4(float4(src4[i])));
        }
    } else {
        for (uint i = tid; i < h; i += group_width) dst[i] = half(src[i]);
    }
}

// Q2 grouped prefill shares the plan, gathered activations, FWHT and scatter
// with Q3/Q4. Grid {ceil_div(output_width, 32), E}, four SIMD groups per tile.
kernel void moe_prefill_q2_gate_up_grouped_kernel(constant MoEParams& p [[buffer(0)]],
                                                 device half* grouped_in [[buffer(1)]],
                                                 device const uint* offsets [[buffer(2)]],
                                                 device const uchar* gate_up [[buffer(3)]],
                                                 device half* grouped_inter [[buffer(4)]],
                                                 uint2 group [[threadgroup_position_in_grid]],
                                                 uint tid [[thread_index_in_threadgroup]],
                                                 uint lane [[thread_index_in_simdgroup]],
                                                 uint sg [[simdgroup_index_in_threadgroup]],
                                                 uint simd_count [[simdgroups_per_threadgroup]]) {
    const uint e = group.y, col0 = group.x * 32u;
    const uint h = p.hidden_size, mid = p.intermediate_size;
    if (e >= p.num_experts || col0 >= mid || !h || h % 64u || simd_count != 4u) return;
    const uint first = offsets[e], end = offsets[e + 1u];
    if (end <= first || end > ulong(p.rows) * p.top_k) return;
    const uint rows = end - first;
    const bool interleaved = (p.reserved & moe_flag_interleaved_gate_up) != 0u;
    auto tokens = grouped_in + ulong(first) * h;
    auto base_e = gate_up + ulong(e) * 2ul * mid * q2_g64_row_bytes(h);
    auto out_e = grouped_inter + ulong(first) * mid;
    if (rows <= 4u || h % 128u) {
        moe_prefill_q2_direct<true>(tokens, base_e, out_e, rows, h, mid, col0, interleaved, sg, lane);
        return;
    }
    alignas(16) threadgroup half gate[32 * 128], up[32 * 128];
    moe_prefill_gu_mpp_rows<2, 32>(tokens, base_e, out_e, rows, h, mid, col0, interleaved, tid, gate, up);
}

kernel void moe_prefill_q2_down_grouped_kernel(constant MoEParams& p [[buffer(0)]],
                                              device half* grouped_inter [[buffer(1)]],
                                              device const uint* offsets [[buffer(2)]],
                                              device const uchar* down [[buffer(3)]],
                                              device float* grouped_down [[buffer(4)]],
                                              uint2 group [[threadgroup_position_in_grid]],
                                              uint tid [[thread_index_in_threadgroup]],
                                              uint lane [[thread_index_in_simdgroup]],
                                              uint sg [[simdgroup_index_in_threadgroup]],
                                              uint simd_count [[simdgroups_per_threadgroup]]) {
    const uint e = group.y, col0 = group.x * 32u;
    const uint h = p.hidden_size, mid = p.intermediate_size;
    if (e >= p.num_experts || col0 >= h || !mid || mid % 64u || simd_count != 4u) return;
    const uint first = offsets[e], end = offsets[e + 1u];
    if (end <= first || end > ulong(p.rows) * p.top_k) return;
    const uint rows = end - first;
    auto inter_e = grouped_inter + ulong(first) * mid;
    auto base_e = down + ulong(e) * h * q2_g64_row_bytes(mid);
    auto out_e = grouped_down + ulong(first) * h;
    if (rows <= 4u || mid % 128u) {
        moe_prefill_q2_direct<false>(inter_e, base_e, out_e, rows, mid, h, col0, false, sg, lane);
        return;
    }
    alignas(16) threadgroup half weights[32 * 128];
    moe_prefill_down_mpp_rows<2, 32>(inter_e, base_e, out_e, rows, h, mid, col0, tid, weights);
}

// Wave 1A: GPU Grouped MoE Prefill Stage 3a — 1x-Weight-Read Q3_G64 Gate+Up+SwiGLU via M5 MPP Neural Accelerators.
// Reads expert e's Q3_G64 gate+up weights ONCE across all rows = offsets[e+1] - offsets[e] tokens:
//   rows == 0:     exits in 1 instruction
//   1 <= rows <= 4: zero-barrier direct register-blocked 1x-weight-read micro-kernel
//   rows >= 5:     on-the-fly Q3_G64 -> 8 KiB TG SRAM dequant + M5 MPP matmul2d (16x32 or 32x32) + fused SwiGLU!
// Buffers:
//   0: constant MoEParams& p                      (rows=T, hidden_size=H (H%64==0), num_experts=E, top_k,
//                                                  intermediate_size=I; reserved bit 1 = moe_flag_interleaved_gate_up)
//   1: device half* grouped_in                    ([T * top_k, H], FP16; read-only)
//   2: device const uint* offsets                 ([E + 1])
//   3: device const uchar* experts_gate_up_q3_g64 ([E, I, 2, H] if interleaved, else [E, 2*I, H])
//   4: device half* grouped_inter                 ([T * top_k, I], FP16 SwiGLU output)
// Grid: {ceil_div(I, 32), E} ({16, 256} for I=512, E=256)
// Threadgroup: {128} (EXACTLY 4 SIMDs/TG = execution_simdgroups<4>)
kernel void moe_prefill_q3_gate_up_grouped_kernel(constant MoEParams& p [[buffer(0)]],
                                                  device half* grouped_in [[buffer(1)]],
                                                  device const uint* offsets [[buffer(2)]],
                                                  device const uchar* experts_gate_up_q3_g64 [[buffer(3)]],
                                                  device half* grouped_inter [[buffer(4)]],
                                                  uint2 group [[threadgroup_position_in_grid]],
                                                  uint tid [[thread_index_in_threadgroup]],
                                                  uint lane [[thread_index_in_simdgroup]],
                                                  uint sg [[simdgroup_index_in_threadgroup]],
                                                  uint simd_count [[simdgroups_per_threadgroup]]) {
    const uint e = group.y, col0 = group.x * 32u;
    const uint h = p.hidden_size, mid = p.intermediate_size;
    if (e >= p.num_experts || col0 >= mid || h == 0 || (h % 64u) != 0u || simd_count != 4u) return;
    const uint first = offsets[e], end = offsets[e + 1u];
    if (end <= first) return;
    const uint rows = end - first;
    const bool interleaved = (p.reserved & moe_flag_interleaved_gate_up) != 0u;
    const ulong expert_bytes = ulong(2u * mid) * q3_g64_row_bytes(h);
    device half* tokens = grouped_in + ulong(first) * h;
    device const uchar* base_e = experts_gate_up_q3_g64 + ulong(e) * expert_bytes;
    device half* out_e = grouped_inter + ulong(first) * mid;

    if (rows <= 4u || (h % 128u) != 0u) {
        for (uint r0 = 0u; r0 < rows; r0 += 4u) {
            const uint rc = min(4u, rows - r0);
            device const half* in_r = tokens + ulong(r0) * h;
            device half* out_r = out_e + ulong(r0) * mid;
            switch (rc) {
                case 1u: moe_prefill_q3_gu_small<1>(in_r, base_e, out_r, h, mid, col0, interleaved, sg, lane); break;
                case 2u: moe_prefill_q3_gu_small<2>(in_r, base_e, out_r, h, mid, col0, interleaved, sg, lane); break;
                case 3u: moe_prefill_q3_gu_small<3>(in_r, base_e, out_r, h, mid, col0, interleaved, sg, lane); break;
                default: moe_prefill_q3_gu_small<4>(in_r, base_e, out_r, h, mid, col0, interleaved, sg, lane); break;
            }
        }
        return;
    }

    alignas(16) threadgroup half B_tg_g[32 * 128];
    alignas(16) threadgroup half B_tg_u[32 * 128];
    moe_prefill_gu_mpp_rows<3, 32>(tokens, base_e, out_e, rows, h, mid, col0, interleaved, tid, B_tg_g, B_tg_u);
}

// Wave 1A: GPU Grouped MoE Prefill Stage 3b — 1x-Weight-Read Q4_G128 Gate+Up+SwiGLU via M5 MPP Neural Accelerators.
// Identical Buffer ABI, Grid, and TG contract to moe_prefill_q3_gate_up_grouped_kernel (with Q4_G128 weights, H%128==0).
// Buffers:
//   0: constant MoEParams& p                       (rows=T, hidden_size=H (H%128==0), num_experts=E, top_k,
//                                                   intermediate_size=I; reserved bit 1 = moe_flag_interleaved_gate_up)
//   1: device half* grouped_in                     ([T * top_k, H], FP16; read-only)
//   2: device const uint* offsets                  ([E + 1])
//   3: device const uchar* experts_gate_up_q4_g128 ([E, I, 2, H] if interleaved, else [E, 2*I, H])
//   4: device half* grouped_inter                  ([T * top_k, I], FP16 SwiGLU output)
// Grid: {ceil_div(I, 32), E} ({16, 256} for I=512, E=256)
// Threadgroup: {128} (EXACTLY 4 SIMDs/TG = execution_simdgroups<4>)
kernel void moe_prefill_q4_gate_up_grouped_kernel(constant MoEParams& p [[buffer(0)]],
                                                  device half* grouped_in [[buffer(1)]],
                                                  device const uint* offsets [[buffer(2)]],
                                                  device const uchar* experts_gate_up_q4_g128 [[buffer(3)]],
                                                  device half* grouped_inter [[buffer(4)]],
                                                  uint2 group [[threadgroup_position_in_grid]],
                                                  uint tid [[thread_index_in_threadgroup]],
                                                  uint lane [[thread_index_in_simdgroup]],
                                                  uint sg [[simdgroup_index_in_threadgroup]],
                                                  uint simd_count [[simdgroups_per_threadgroup]]) {
    const uint e = group.y, col0 = group.x * 32u;
    const uint h = p.hidden_size, mid = p.intermediate_size;
    if (e >= p.num_experts || col0 >= mid || h == 0 || (h % 128u) != 0u || simd_count != 4u) return;
    const uint first = offsets[e], end = offsets[e + 1u];
    if (end <= first) return;
    const uint rows = end - first;
    const bool interleaved = (p.reserved & moe_flag_interleaved_gate_up) != 0u;
    const ulong expert_bytes = ulong(2u * mid) * q4_row_bytes<128>(h);
    device half* tokens = grouped_in + ulong(first) * h;
    device const uchar* base_e = experts_gate_up_q4_g128 + ulong(e) * expert_bytes;
    device half* out_e = grouped_inter + ulong(first) * mid;

    if (rows <= 4u) {
        switch (rows) {
            case 1u: moe_prefill_q4_gu_small<1>(tokens, base_e, out_e, h, mid, col0, interleaved, sg, lane); break;
            case 2u: moe_prefill_q4_gu_small<2>(tokens, base_e, out_e, h, mid, col0, interleaved, sg, lane); break;
            case 3u: moe_prefill_q4_gu_small<3>(tokens, base_e, out_e, h, mid, col0, interleaved, sg, lane); break;
            default: moe_prefill_q4_gu_small<4>(tokens, base_e, out_e, h, mid, col0, interleaved, sg, lane); break;
        }
        return;
    }

    alignas(16) threadgroup half B_tg_g[32 * 128];
    alignas(16) threadgroup half B_tg_u[32 * 128];
    moe_prefill_gu_mpp_rows<4, 32>(tokens, base_e, out_e, rows, h, mid, col0, interleaved, tid, B_tg_g, B_tg_u);
}

// Wave 1A: GPU Grouped MoE Prefill Stage 4a — 1x-Weight-Read Q3_G64 Down Projection via M5 MPP Neural Accelerators.
// Reads expert e's Q3_G64 down weights ONCE across all rows = offsets[e+1] - offsets[e] tokens:
//   rows == 0:      exits in 1 instruction
//   1 <= rows <= 4: zero-barrier direct register-blocked micro-kernel
//   rows >= 5:      K_tile = 128 -> 8 KiB B_tg[32][128] (ONLY 4 K-iters at I=512!) + M5 MPP matmul2d -> FP32!
// Buffers:
//   0: constant MoEParams& p                   (rows=T, hidden_size=H, num_experts=E, top_k, intermediate_size=I (I%128==0 for MPP, I%64==0 general))
//   1: device half* grouped_inter              ([T * top_k, I], FP16; read-only)
//   2: device const uint* offsets              ([E + 1])
//   3: device const uchar* experts_down_q3_g64 ([E, H, q3_g64_row_bytes(I)])
//   4: device float* grouped_down              ([T * top_k, H], FP32 output)
// Grid: {ceil_div(H, 32), E} ({64, 256} for H=2048, E=256)
// Threadgroup: {128} (EXACTLY 4 SIMDs/TG = execution_simdgroups<4>)
kernel void moe_prefill_q3_down_grouped_kernel(constant MoEParams& p [[buffer(0)]],
                                               device half* grouped_inter [[buffer(1)]],
                                               device const uint* offsets [[buffer(2)]],
                                               device const uchar* experts_down_q3_g64 [[buffer(3)]],
                                               device float* grouped_down [[buffer(4)]],
                                               uint2 group [[threadgroup_position_in_grid]],
                                               uint tid [[thread_index_in_threadgroup]],
                                               uint lane [[thread_index_in_simdgroup]],
                                               uint sg [[simdgroup_index_in_threadgroup]],
                                               uint simd_count [[simdgroups_per_threadgroup]]) {
    const uint e = group.y, col0 = group.x * 32u;
    const uint h = p.hidden_size, mid = p.intermediate_size;
    if (e >= p.num_experts || col0 >= h || mid == 0 || (mid % 64u) != 0u || simd_count != 4u) return;
    const uint first = offsets[e], end = offsets[e + 1u];
    if (end <= first) return;
    const uint rows = end - first;
    const ulong expert_bytes = ulong(h) * q3_g64_row_bytes(mid);
    device half* inter_e = grouped_inter + ulong(first) * mid;
    device const uchar* base_e = experts_down_q3_g64 + ulong(e) * expert_bytes;
    device float* out_e = grouped_down + ulong(first) * h;

    if (rows <= 4u || (mid % 128u) != 0u) {
        for (uint r0 = 0u; r0 < rows; r0 += 4u) {
            const uint rc = min(4u, rows - r0);
            device const half* in_r = inter_e + ulong(r0) * mid;
            device float* out_r = out_e + ulong(r0) * h;
            switch (rc) {
                case 1u: moe_prefill_q3_down_small<1>(in_r, base_e, out_r, h, mid, col0, sg, lane); break;
                case 2u: moe_prefill_q3_down_small<2>(in_r, base_e, out_r, h, mid, col0, sg, lane); break;
                case 3u: moe_prefill_q3_down_small<3>(in_r, base_e, out_r, h, mid, col0, sg, lane); break;
                default: moe_prefill_q3_down_small<4>(in_r, base_e, out_r, h, mid, col0, sg, lane); break;
            }
        }
        return;
    }

    alignas(16) threadgroup half B_tg[32 * 128];
    moe_prefill_down_mpp_rows<3, 32>(inter_e, base_e, out_e, rows, h, mid, col0, tid, B_tg);
}

// Wave 1A: GPU Grouped MoE Prefill Stage 4b — 1x-Weight-Read Q4_G128 Down Projection via M5 MPP Neural Accelerators.
// Identical Buffer ABI, Grid, and TG contract to moe_prefill_q3_down_grouped_kernel (with Q4_G128 weights, I%128==0).
// Buffers:
//   0: constant MoEParams& p                    (rows=T, hidden_size=H, num_experts=E, top_k, intermediate_size=I (I%128==0))
//   1: device half* grouped_inter               ([T * top_k, I], FP16; read-only)
//   2: device const uint* offsets               ([E + 1])
//   3: device const uchar* experts_down_q4_g128 ([E, H, q4_g128_row_bytes(I)])
//   4: device float* grouped_down               ([T * top_k, H], FP32 output)
// Grid: {ceil_div(H, 32), E} ({64, 256} for H=2048, E=256)
// Threadgroup: {128} (EXACTLY 4 SIMDs/TG = execution_simdgroups<4>)
kernel void moe_prefill_q4_down_grouped_kernel(constant MoEParams& p [[buffer(0)]],
                                               device half* grouped_inter [[buffer(1)]],
                                               device const uint* offsets [[buffer(2)]],
                                               device const uchar* experts_down_q4_g128 [[buffer(3)]],
                                               device float* grouped_down [[buffer(4)]],
                                               uint2 group [[threadgroup_position_in_grid]],
                                               uint tid [[thread_index_in_threadgroup]],
                                               uint lane [[thread_index_in_simdgroup]],
                                               uint sg [[simdgroup_index_in_threadgroup]],
                                               uint simd_count [[simdgroups_per_threadgroup]]) {
    const uint e = group.y, col0 = group.x * 32u;
    const uint h = p.hidden_size, mid = p.intermediate_size;
    if (e >= p.num_experts || col0 >= h || mid == 0 || (mid % 128u) != 0u || simd_count != 4u) return;
    const uint first = offsets[e], end = offsets[e + 1u];
    if (end <= first) return;
    const uint rows = end - first;
    const ulong expert_bytes = ulong(h) * q4_row_bytes<128>(mid);
    device half* inter_e = grouped_inter + ulong(first) * mid;
    device const uchar* base_e = experts_down_q4_g128 + ulong(e) * expert_bytes;
    device float* out_e = grouped_down + ulong(first) * h;

    if (rows <= 4u) {
        switch (rows) {
            case 1u: moe_prefill_q4_down_small<1>(inter_e, base_e, out_e, h, mid, col0, sg, lane); break;
            case 2u: moe_prefill_q4_down_small<2>(inter_e, base_e, out_e, h, mid, col0, sg, lane); break;
            case 3u: moe_prefill_q4_down_small<3>(inter_e, base_e, out_e, h, mid, col0, sg, lane); break;
            default: moe_prefill_q4_down_small<4>(inter_e, base_e, out_e, h, mid, col0, sg, lane); break;
        }
        return;
    }

    alignas(16) threadgroup half B_tg[32 * 128];
    moe_prefill_down_mpp_rows<4, 32>(inter_e, base_e, out_e, rows, h, mid, col0, tid, B_tg);
}

// Wave 1A: GPU Grouped MoE Prefill Stage 4c — Zero-Atomic Weighted Top-K + Shared Reduce (+ optional HC inject & stream_sq).
// Gathers each token's top_k slots via slot_to_pair[t, s], accumulates weighted routed outputs + shared_weight[t] * shared_out[t],
// and writes output [T, H] or fuses HC residual injection into streams [T, 4, H] (+ optional stream_sq_out [T, 4]).
// Buffers:
//   0: constant MoEParams& p             (rows=T, hidden_size=H, top_k<=8; reserved: moe_flag_fuse_hc_inject, moe_flag_accum_stream_sq)
//   1: device const float* grouped_down  ([T * top_k, H], FP32)
//   2: device const uint* slot_to_pair   ([T * top_k], uint32; ~0u if invalid)
//   3: device const float* topk_weights  ([T, top_k], FP32)
//   4: device const float* shared_out    ([T, H], FP32)
//   5: device const float* shared_weight ([T], FP32)
//   6: device float* output              ([T, H], or [T, 4, H] when moe_flag_fuse_hc_inject is set)
//   7: device const float* inject_weights ([T, 4], FP32; read when moe_flag_fuse_hc_inject is set)
//   8: device atomic_float* stream_sq_out ([T, 4], FP32; accumulated when fuse_hc_inject & accum_stream_sq; MUST be zeroed prior)
// Grid: {ceil_div(H, threads_per_tg), T} ({8, T} for H=2048, TG={256})
// Threadgroup: {256} (full SIMD32 multiple <= 256, recommended)
kernel void moe_prefill_scatter_add_kernel(constant MoEParams& p [[buffer(0)]],
                                           device const float* grouped_down [[buffer(1)]],
                                           device const uint* slot_to_pair [[buffer(2)]],
                                           device const float* topk_weights [[buffer(3)]],
                                           device const float* shared_out [[buffer(4)]],
                                           device const float* shared_weight [[buffer(5)]],
                                           device float* output [[buffer(6)]],
                                           device const float* inject_weights [[buffer(7)]],
                                           device atomic_float* stream_sq_out [[buffer(8)]],
                                           uint2 group [[threadgroup_position_in_grid]],
                                           uint tid [[thread_index_in_threadgroup]],
                                           uint lane [[thread_index_in_simdgroup]],
                                           uint sg [[simdgroup_index_in_threadgroup]],
                                           uint simd_count [[simdgroups_per_threadgroup]],
                                           uint2 group_size [[threads_per_threadgroup]]) {
    const uint tok = group.y, h = p.hidden_size, top_k = p.top_k;
    if (tok >= p.rows || h == 0 || top_k > moe_max_topk) return;
    const uint group_width = group_size.x * group_size.y;
    const uint col = group.x * group_width + tid;
    const bool fuse_inject = (p.reserved & moe_flag_fuse_hc_inject) != 0u;
    const bool accum_sq = fuse_inject && ((p.reserved & moe_flag_accum_stream_sq) != 0u);

    threadgroup uint tg_pairs[moe_max_topk];
    threadgroup float tg_w[moe_max_topk];
    threadgroup float tg_sh_w;
    threadgroup float tg_inj[4];
    threadgroup float sq_tg[8][4];

    if (tid < top_k) {
        const ulong idx = ulong(tok) * top_k + tid;
        tg_pairs[tid] = slot_to_pair[idx];
        tg_w[tid] = topk_weights[idx];
    }
    if (tid == 0) tg_sh_w = shared_weight[tok];
    if (fuse_inject && tid < 4u) tg_inj[tid] = inject_weights[ulong(tok) * 4ul + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float acc = 0.0f;
    if (col < h) {
        acc = tg_sh_w * shared_out[ulong(tok) * h + col];
        for (uint s = 0u; s < top_k; ++s) {
            const uint pos = tg_pairs[s];
            if (pos != ~0u) acc = fma(tg_w[s], grouped_down[ulong(pos) * h + col], acc);
        }
    }

    if (!fuse_inject) {
        if (col < h) output[ulong(tok) * h + col] = acc;
        return;
    }

    float4 sq = 0.0f;
    if (col < h) {
        #pragma clang loop unroll(full)
        for (uint s = 0u; s < 4u; ++s) {
            const ulong off = (ulong(tok) * 4ul + s) * h + col;
            const float v = fma(tg_inj[s], acc, output[off]);
            output[off] = v;
            sq[s] = v * v;
        }
    }
    if (!accum_sq) return;

    const float4 s_sum = float4(simd_sum(sq.x), simd_sum(sq.y), simd_sum(sq.z), simd_sum(sq.w));
    if (lane == 0 && sg < 8u) {
        sq_tg[sg][0] = s_sum.x;
        sq_tg[sg][1] = s_sum.y;
        sq_tg[sg][2] = s_sum.z;
        sq_tg[sg][3] = s_sum.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < 4u) {
        float tot = 0.0f;
        const uint n_sg = min(simd_count, 8u);
        for (uint g = 0u; g < n_sg; ++g) tot += sq_tg[g][lane];
        if (tot != 0.0f) {
            atomic_fetch_add_explicit(&stream_sq_out[ulong(tok) * 4ul + lane], tot, memory_order_relaxed);
        }
    }
}

// A routed input's affine correction uses the same FP32 sum in every
// output channel. Preserve q3_dot_block64_preloaded's addition order.
// One group per row covers eight routed slots, skipping the shared slot.
kernel void moe_q3_down_sums_kernel(constant MoEParams& p [[buffer(0)]],
                                   device const half4* inter [[buffer(1)]],
                                   device float* sums [[buffer(2)]],
                                   uint row [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint blocks = 8u, slots = 8u;
    if (row >= p.rows || tid >= slots * blocks || p.top_k != slots ||
        p.intermediate_size != 512u || p.shared_intermediate_size != 512u) return;
    const uint vec = (row * (slots + 1u) * blocks + tid) * 16u;
    float4 sum = 0.0f;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 16u; j += 2u)
        sum += float4(inter[vec + j]) + float4(inter[vec + j + 1u]);
    sums[row * slots * blocks + tid] = (sum.x + sum.y) + (sum.z + sum.w);
}

// A compact pair-local union of the planner's sorted expert IDs.
// Slot codes keep the original slot in bits 0–2 and the stable expert-order
// parity in bit 3. A negative slot denotes absence in that row.
struct DownPairRoutes {
    ushort experts[16];
    char slots_a[16];
    char slots_b[16];
    float weight_a[16];
    float weight_b[16];
    uint count;
    uint count_a, count_b;
};

inline uint pair_route_code(uint bit, uint slot, uint rank) {
    return bit ? (slot | ((rank & 1u) << 3u)) : 255u;
}

inline void build_down_pair_routes(constant MoEParams& p,
                                  device const uint* unique_count,
                                  device const uint* expert_ids, device const uint* masks,
                                  device const int* slots, device const float* weights,
                                  threadgroup DownPairRoutes& routes,
                                  uint row, uint lane) {
    const uint count = min(unique_count[0], p.rows * p.top_k);
    const uint u0 = lane, u1 = lane + 32u;
    const uint mask0 = u0 < count ? masks[u0] >> row : 0u;
    const uint mask1 = u1 < count ? masks[u1] >> row : 0u;
    const uint second = uint(row + 1u < p.rows);
    const uint a0 = mask0 & 1u, b0 = (mask0 >> 1u) & second;
    const uint a1 = mask1 & 1u, b1 = (mask1 >> 1u) & second;
    const uint pair0 = a0 | b0, pair1 = a1 | b1;
    const uint total0 = simd_sum(pair0);
    const uint rank0 = simd_prefix_exclusive_sum(pair0);
    const uint rank1 = total0 + simd_prefix_exclusive_sum(pair1);
    const uint ar0 = simd_prefix_exclusive_sum(a0), br0 = simd_prefix_exclusive_sum(b0);
    const uint ar1 = simd_sum(a0) + simd_prefix_exclusive_sum(a1);
    const uint br1 = simd_sum(b0) + simd_prefix_exclusive_sum(b1);
    const auto store = [&](uint u, uint r, uint a, uint b, uint ra, uint rb) {
        if (r >= 16u) return;
        const auto base = u * p.rows + row;
        const auto sa = a ? uint(slots[base]) : 0u;
        const auto sb = b ? uint(slots[base + 1u]) : 0u;
        const uint expert = expert_ids[u];
        const bool valid = expert < p.num_experts;
        a &= uint(valid && sa < p.top_k);
        b &= uint(valid && sb < p.top_k);
        routes.experts[r] = valid ? ushort(expert) : 0;
        routes.slots_a[r] = char(pair_route_code(a, sa, ra));
        routes.slots_b[r] = char(pair_route_code(b, sb, rb));
        routes.weight_a[r] = a ? weights[row * 8u + sa] : 0.0f;
        routes.weight_b[r] = b ? weights[(row + 1u) * 8u + sb] : 0.0f;
    };
    if (pair0) store(u0, rank0, a0, b0, ar0, br0);
    if (pair1) store(u1, rank1, a1, b1, ar1, br1);
    const auto total = total0 + simd_sum(pair1);
    const auto count_a = simd_sum(a0 + a1);
    const auto count_b = simd_sum(b0 + b1);
    if (lane == 0u) {
        routes.count = min(total, 16u);
        routes.count_a = count_a;
        routes.count_b = count_b;
    }
}

inline void accumulate_down_pair_row(thread float2& acc, bool full_row, uint slot, float weight, float xs,
                                     device const half* input, uint vec_base, uint4 f, uint3 g) {
    if (full_row) {
        const auto x = AlignedHalfIn{reinterpret_cast<device const half4*>(input)};
        const float y = q3_dot_block64_preloaded<true>(x, vec_base, f, g, xs);
        if (slot & 8u) acc.y = fma(weight, y, acc.y);
        else acc.x = fma(weight, y, acc.x);
    } else {
        // The original down projection uses half-block dots when a row has
        // missing routes. Reproduce the independent accumulators for each half.
        const auto sb = float2(as_type<half2>(f.x));
        acc.x = fma(weight, q3_dot_uint3_preloaded(input, vec_base, f.yzw, sb), acc.x);
        acc.y = fma(weight, q3_dot_uint3_preloaded(input, vec_base + 8u, g, sb), acc.y);
    }
}

// Q2's 64 codes occupy four words, with one half2 scale/bias stored
// separately. q2_word_accum1 expands codes as q-1. Apply (bias+scale)
// once per block using the same input sums as the paired Q3 path.
inline void accumulate_q2_down_pair(thread float2& acc, uint slot, float weight, float xs,
                                    device const half* input, uint vec_base, uint4 codes, float2 sb) {
    const auto x = reinterpret_cast<device const half4*>(input) + vec_base;
    float4 q = 0.0f;
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 4u; ++j) {
        const auto v = x + 4u * j;
        q2_word_accum1(codes[j], float4(v[0]), float4(v[1]), float4(v[2]), float4(v[3]), q);
    }
    const float qs = (q.x + q.y) + (q.z + q.w);
    const float y = fma(qs, sb.x, xs * (sb.x + sb.y));
    if (slot & 8u) acc.y = fma(weight, y, acc.y);
    else acc.x = fma(weight, y, acc.x);
}

template <bool Q2>
kernel void moe_down_paired(constant MoEParams& p [[buffer(0)]],
    device const half* inter [[buffer(1)]], device const uint* count [[buffer(2)]],
    device const uint* unique_ids [[buffer(3)]], device const uint* masks [[buffer(4)]],
    device const int* slots [[buffer(5)]], device const float* weights [[buffer(6)]],
    device const float* shared_weight [[buffer(7)]], device const uint* routed_down [[buffer(8)]],
    device const uchar* shared_down [[buffer(9)]], device float* output [[buffer(10)]],
    device const float* inject [[buffer(11)]], device const float* sums [[buffer(12)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint simds [[simdgroups_per_threadgroup]]) {
    constexpr uint h = 2048u, mid = 512u, top = 8u, words = Q2 ? 40u : 56u, shared_bytes = 288u;
    // All threads must reach the route barrier, even on a partial column tile.
    if (!p.num_experts || group.y >= (p.rows + 1u) / 2u || p.rows > 8u || p.hidden_size != h ||
        p.top_k != top || p.intermediate_size != mid || p.shared_intermediate_size != mid) return;
    const uint row = group.y * 2u;
    const bool two = row + 1u < p.rows;
    threadgroup DownPairRoutes routes;
    if (sg == 0u) build_down_pair_routes(p, count, unique_ids, masks, slots, weights, routes, row, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint block = lane & 7u;
    const uint col = (group.x * simds + sg) * 4u + lane / 8u;
    if (col >= h || row >= p.rows) return;
    const uint vec_base = block * 16u;
    const bool full_a = Q2 || routes.count_a == top, full_b = Q2 || routes.count_b == top;
    const auto x_slot = [&](uint r, uint slot) { return inter + ulong(r * (top + 1u) + slot) * mid; };

    const auto block_sum = [&](uint r, uint slot) {
        return sums[(r * top + (slot & 7u)) * 8u + block];
    };
    const auto down = routed_down + ulong(col) * words + (Q2 ? 0u : block * 7u);
    float2 a(0.0f), b(0.0f);
    for (uint i = 0; i < routes.count; ++i) {
        const uint sa = uchar(routes.slots_a[i]), sb = uchar(routes.slots_b[i]);
        const auto w = down + ulong(routes.experts[i]) * (h * words);
        if constexpr (Q2) {
            const auto codes = reinterpret_cast<device const uint4*>(w)[block];
            const auto meta = float2(as_type<half2>(w[32u + block]));
            if (sa < 16u)
                accumulate_q2_down_pair(a, sa, routes.weight_a[i], block_sum(row, sa),
                                        x_slot(row, sa & 7u), vec_base, codes, meta);
            if (two && sb < 16u)
                accumulate_q2_down_pair(b, sb, routes.weight_b[i], block_sum(row + 1u, sb),
                                        x_slot(row + 1u, sb & 7u), vec_base, codes, meta);
        } else {
            const uint4 f = uint4(*reinterpret_cast<device const packed_uint4*>(w));
            const uint3 g = uint3(*reinterpret_cast<device const packed_uint3*>(w + 4u));
            if (sa < 16u)
                accumulate_down_pair_row(a, full_a, sa, routes.weight_a[i], block_sum(row, sa),
                                         x_slot(row, sa & 7u), vec_base, f, g);
            if (two && sb < 16u)
                accumulate_down_pair_row(b, full_b, sb, routes.weight_b[i], block_sum(row + 1u, sb),
                                         x_slot(row + 1u, sb & 7u), vec_base, f, g);
        }
    }

    const auto w = shared_down + ulong(col) * shared_bytes;
    const auto finish = [&](float2 acc, uint r, bool full_row) {
        const auto x = AlignedHalfIn{reinterpret_cast<device const half4*>(x_slot(r, top))};
        const uint i0 = full_row ? block : block * 2u;
        const uint i1 = full_row ? block + 8u : i0 + 1u;
        const auto shared_dot = [&](uint i) {
            const uint4 q = reinterpret_cast<device const uint4*>(w)[i];
            const float2 sb = float2(reinterpret_cast<device const half2*>(w + 256u)[i >> 1u]);
            return q4_dot_uint4_preloaded(x, i * 8u, q, sb);
        };
        acc.x = fma(shared_weight[r], shared_dot(i0), acc.x);
        acc.y = fma(shared_weight[r], shared_dot(i1), acc.y);
        // For four experts per parity, XOR 8 combines the parity streams first.
        // The half-block fallback combines halves at the last XOR instead.
        return full_row ? q4_sum<8>(acc.x + acc.y) : q4_sum<8>(acc.x) + q4_sum<8>(acc.y);
    };
    const float a_out = finish(a, row, full_a);
    const float b_out = two ? finish(b, row + 1u, full_b) : 0.0f;
    const uint stream = row * 4u + block;
    if (block < 4u) {
        output[stream * h + col] = fma(inject[stream], a_out, output[stream * h + col]);
        if (two) output[(stream + 4u) * h + col] = fma(inject[stream + 4u], b_out, output[(stream + 4u) * h + col]);
    }
}

template [[host_name("moe_q3_down_paired_kernel")]]
kernel void moe_down_paired<false>(constant MoEParams&, device const half*,
    device const uint*, device const uint*, device const uint*, device const int*,
    device const float*, device const float*, device const uint*, device const uchar*,
    device float*, device const float*, device const float*, uint2, uint, uint, uint);

template [[host_name("moe_q2_down_paired_kernel")]]
kernel void moe_down_paired<true>(constant MoEParams&, device const half*,
    device const uint*, device const uint*, device const uint*, device const int*,
    device const float*, device const float*, device const uint*, device const uchar*,
    device float*, device const float*, device const float*, uint2, uint, uint, uint);
