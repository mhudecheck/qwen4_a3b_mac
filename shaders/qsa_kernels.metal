#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "qwen4/shader_types.h"
#include "math_utils.h"

using namespace metal;
using namespace mpp::tensor_ops;
using namespace qwen4::shader;

namespace {
enum : uint {
    max_head_dim = 256, group_threads = 256, simd_width = 32,
    simds = group_threads / simd_width, max_topk_groups = 512,
};

inline uint weight_stride(uint width, bool q4) {
    return q4 ? ((width + 31) / 32) * 18 : width * 2;
}

inline float weight_at(device const uchar* w, uint i, bool q4) {
    if (!q4) return float(reinterpret_cast<device const half*>(w)[i]);
    const uint block = (i / 32) * 18, j = i % 32;
    const uint nibble = (uint(w[block + 2 + j / 2]) >> ((j & 1u) * 4)) & 15u;
    return float(reinterpret_cast<device const half*>(w + block)[0]) * float(int(nibble ^ 8u) - 8);
}

// A complete SIMD group computes one output row of a bias-free projection.
inline float project(device const half* x, device const uchar* w, uint width, uint lane, bool q4) {
    float sum = 0.0f;
    for (uint i = lane; i < width; i += simd_width) sum += float(x[i]) * weight_at(w, i, q4);
    return simd_sum(sum);
}

inline bool valid_head_width(uint width, uint rotary_dim) {
    return width > 0 && width <= max_head_dim && rotary_dim <= width && (rotary_dim & 1u) == 0;
}

// The caller has filled values[0..width) cooperatively. Every lane participates.
inline void norm_rope(threadgroup const float* values, threadgroup float* partial,
                      threadgroup float& inv, device const half* norm, device const half* cos_pos,
                      device const half* sin_pos, device half* dst, uint width, uint rotary_dim,
                      float eps, uint tid, uint sg, uint lane, bool has_rotary_pos = true) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float x = tid < width ? values[tid] : 0.0f;
    const float ss = simd_sum(x * x);
    if (lane == 0) partial[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float sum = 0.0f;
        for (uint i = 0; i < simds; ++i) sum += partial[i];
        inv = rsqrt(sum / float(width) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < width) {
        float y = (x * inv) * (1.0f + float(norm[tid]));
        if (tid < rotary_dim) {
            if (has_rotary_pos) {
                const uint half_dim = rotary_dim / 2;
                const bool lo = tid < half_dim;
                const uint mate = lo ? tid + half_dim : tid - half_dim;
                const float rotated = (values[mate] * inv) * (1.0f + float(norm[mate]));
                y = y * float(cos_pos[tid]) + (lo ? -rotated : rotated) * float(sin_pos[tid]);
            } else {
                y = 0.0f; // The group-start RoPE slot was zero-filled.
            }
        }
        dst[tid] = half(y);
    }
}

// With projected inputs already in device memory, only the RMS reduction
// needs shared memory. Read the rotary mate directly instead of staging a head.
template<uint Simds>
inline void projected_norm_rope(device const float* values, threadgroup float* partial,
                                device const half* norm, device const half* cos_pos,
                                device const half* sin_pos, device half* dst, uint width,
                                uint rotary_dim, float eps, uint tid, uint sg, uint lane) {
    const float x = tid < width ? values[tid] : 0.0f;
    const float ss = simd_sum(x * x);
    if (lane == 0) partial[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < width) {
        float sum = 0.0f;
        for (uint i = 0; i < Simds; ++i) sum += partial[i];
        const float inv = rsqrt(sum / float(width) + eps);
        float y = (x * inv) * (1.0f + float(norm[tid]));
        if (tid < rotary_dim) {
            const uint half_dim = rotary_dim / 2;
            const bool lo = tid < half_dim;
            const uint mate = lo ? tid + half_dim : tid - half_dim;
            const float rotated = (values[mate] * inv) * (1.0f + float(norm[mate]));
            y = y * float(cos_pos[tid]) + (lo ? -rotated : rotated) * float(sin_pos[tid]);
        }
        dst[tid] = half(y);
    }
}

// HF searchsorted(counts, rank, right=True). For a static mask, counts[0]
// encodes the negative prefix preceding physical KV slot zero.
inline uint rank_upper_bound(device const int* counts, uint length, int rank) {
    uint lo = 0, hi = length;
    while (lo < hi) {
        const uint m = lo + (hi - lo) / 2;
        if (counts[m] <= rank) lo = m + 1;
        else hi = m;
    }
    return lo;
}

inline int physical_index(device const int* counts, uint length, uint rank, uint kv_len) {
    const uint boundary = rank_upper_bound(counts, length, int(rank));
    const int pos = int(boundary) - 1 + counts[0];
    return pos >= 0 && uint(pos) < kv_len ? pos : -1;
}

// Larger keys rank first. Collapse signed zero and all NaN payloads to their numeric tie classes.
inline uint float_to_ordered_u32(float x) {
    uint bits = as_type<uint>(x);
    const uint magnitude = bits & 0x7fffffffu;
    if (magnitude > 0x7f800000u) return 0u;
    if (magnitude == 0u) return 0x80000000u;
    return bits ^ ((bits & 0x80000000u) ? 0xffffffffu : 0x80000000u);
}

struct ScoredGroup { uint key; uint group; };

inline bool worse(ScoredGroup a, ScoredGroup b, bool stable) {
    if (a.key != b.key) return a.key < b.key;
    return stable ? a.group > b.group : a.group < b.group;
}

inline bool better_group(ScoredGroup a, ScoredGroup b) {
    return a.key != b.key ? a.key > b.key : a.group < b.group;
}

// Replace the root of a worst-first heap and restore its invariant.
inline void sift_down(threadgroup ScoredGroup* heap, uint count, ScoredGroup item, bool stable) {
    uint root = 0;
    while (2 * root + 1 < count) {
        uint child = 2 * root + 1;
        if (child + 1 < count && worse(heap[child + 1], heap[child], stable)) ++child;
        if (!worse(heap[child], item, stable)) break;
        heap[root] = heap[child];
        root = child;
    }
    heap[root] = item;
}

inline uint qsa_q4_g64_row_bytes(uint k) { return k / 2 + 4 * (k / 64); }

template <uint Words>
inline uint4 qsa_q4_load(device const uchar* w, uint i) {
    if constexpr (Words == 4) return reinterpret_cast<device const uint4*>(w)[i];
    if constexpr (Words == 2) return uint4(reinterpret_cast<device const uint2*>(w)[i], 0u, 0u);
    return uint4(reinterpret_cast<device const uint*>(w)[i], 0u, 0u, 0u);
}

inline half4 qsa_q4_even_nibbles(uint u) {
    const half2 lo = as_type<half2>((u & 0x000f000fu) | 0x64006400u);
    const half2 hi = as_type<half2>(((u >> 8) & 0x000f000fu) | 0x64006400u);
    return half4(lo, hi) - half4(1024.0h);
}

inline half4 qsa_q4_odd_nibbles(uint u) {
    const half2 lo = as_type<half2>(((u >> 4) & 0x000f000fu) | 0x64006400u);
    const half2 hi = as_type<half2>(((u >> 12) & 0x000f000fu) | 0x64006400u);
    return half4(lo, hi) - half4(1024.0h);
}

template <uint Words, uint Unroll = 1>
inline float2 qsa_q4_g64_dot2_words(device const float* x, device const uchar* w0,
                                    device const uchar* w1, uint k, uint lane) {
    constexpr uint values = Words * 8;
    constexpr uint lanes_per_group = 64 / values;
    auto xv = reinterpret_cast<device const packed_float4*>(x);
    auto meta0 = reinterpret_cast<device const half2*>(w0 + k / 2);
    auto meta1 = reinterpret_cast<device const half2*>(w1 + k / 2);
    const uint leader = lane & ~(lanes_per_group - 1u);
    float acc0 = 0.0f, acc1 = 0.0f;
    #pragma clang loop unroll_count(Unroll)
    for (uint i = lane; i < k / values; i += simd_width) {
        const uint4 p0 = qsa_q4_load<Words>(w0, i);
        const uint4 p1 = qsa_q4_load<Words>(w1, i);
        const uint g = i / lanes_per_group;
        const uint bits0 = lane == leader ? as_type<uint>(meta0[g]) : 0u;
        const uint bits1 = lane == leader ? as_type<uint>(meta1[g]) : 0u;
        const float2 sb0 = float2(as_type<half2>(simd_shuffle(bits0, leader)));
        const float2 sb1 = float2(as_type<half2>(simd_shuffle(bits1, leader)));
        float4 ae0 = 0.0f, ao0 = 0.0f, ae1 = 0.0f, ao1 = 0.0f, xsum4 = 0.0f;
        #pragma clang loop unroll(full)
        for (uint word = 0; word < Words; ++word) {
            const uint j = i * (2 * Words) + 2 * word;
            const float4 x0 = float4(xv[j]), x1 = float4(xv[j + 1]);
            const float4 xe = float4(x0.x, x1.x, x0.z, x1.z);
            const float4 xo = float4(x0.y, x1.y, x0.w, x1.w);
            xsum4 += xe + xo;
            ae0 = fma(xe, float4(qsa_q4_even_nibbles(p0[word])), ae0);
            ao0 = fma(xo, float4(qsa_q4_odd_nibbles(p0[word])), ao0);
            ae1 = fma(xe, float4(qsa_q4_even_nibbles(p1[word])), ae1);
            ao1 = fma(xo, float4(qsa_q4_odd_nibbles(p1[word])), ao1);
        }
        const float xs = dot(xsum4, float4(1.0f));
        acc0 = fma(dot(ae0 + ao0, float4(1.0f)), sb0.x, fma(xs, sb0.y, acc0));
        acc1 = fma(dot(ae1 + ao1, float4(1.0f)), sb1.x, fma(xs, sb1.y, acc1));
    }
    return float2(simd_sum(acc0), simd_sum(acc1));
}

inline float2 qsa_q4_g64_dot2(device const float* x, device const uchar* w0,
                              device const uchar* w1, uint k, uint lane) {
    const ulong addr = qsa_q4_g64_row_bytes(k) | reinterpret_cast<ulong>(w0) | reinterpret_cast<ulong>(w1);
    if ((addr & 15ul) == 0) {
        if (k == 2048) return qsa_q4_g64_dot2_words<4, 2>(x, w0, w1, 2048, lane);
        return qsa_q4_g64_dot2_words<4, 1>(x, w0, w1, k, lane);
    }
    if ((addr & 7ul) == 0) return qsa_q4_g64_dot2_words<2, 1>(x, w0, w1, k, lane);
    return qsa_q4_g64_dot2_words<1, 1>(x, w0, w1, k, lane);
}

inline device const uchar* qsa_proj_weight_row(uint row, uint q_gate_dim, uint kv_dim, uint stride,
                                               device const uchar* w_q, device const uchar* w_k,
                                               device const uchar* w_v, device const uchar* w_idx) {
    if (row < q_gate_dim) return w_q + ulong(row) * stride;
    row -= q_gate_dim;
    if (row < kv_dim) return w_k + ulong(row) * stride;
    row -= kv_dim;
    if (row < kv_dim) return w_v + ulong(row) * stride;
    return w_idx + ulong(row - kv_dim) * stride;
}

inline void qsa_proj_store_row(uint row, uint token_row, float val, uint q_gate_dim, uint kv_dim,
                               uint idx_qk_dim, device float* q_gate_out, device float* k_out,
                               device float* v_out, device float* idx_qk_out) {
    if (row < q_gate_dim) {
        q_gate_out[ulong(token_row) * q_gate_dim + row] = val;
        return;
    }
    row -= q_gate_dim;
    if (row < kv_dim) {
        k_out[ulong(token_row) * kv_dim + row] = val;
        return;
    }
    row -= kv_dim;
    if (row < kv_dim) {
        v_out[ulong(token_row) * kv_dim + row] = val;
        return;
    }
    idx_qk_out[ulong(token_row) * idx_qk_dim + (row - kv_dim)] = val;
}

// Parallel inclusive prefix sum across 256 threads (8 SIMD32 groups).
inline uint tg_prefix_inclusive_sum(uint val, threadgroup uint* sg_totals, uint sg, uint lane) {
    const uint s = simd_prefix_inclusive_sum(val);
    if (lane == 31) sg_totals[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        uint t = lane < simds ? sg_totals[lane] : 0u;
        t = simd_prefix_exclusive_sum(t);
        if (lane < simds) sg_totals[lane] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return s + sg_totals[sg];
}
} // namespace

// Dispatch (query_heads+kv_heads, Q, B) threadgroups of 256 threads, SIMD width 32.
// 0 params; 1 hidden[B,Q,H] FP16; 2 Wq[query_heads*2*D,H] ([head,Q then gate,D,H]);
// 3 Wk, 4 Wv (each [kv_heads*D,H]); 5 q_norm, 6 k_norm (FP16 [D]);
// 7 cos, 8 sin (FP16 [B,Q,R], both halves present, shared with the indexer);
// 9 Q, 10 gate (FP16 [B,Q,query_heads,D]); 11 K, 12 V (FP16 [B,kv_capacity,kv_heads,D]);
// 13 uint flags (bits 0/1/2: Wq/Wk/Wv use Q4_BLOCK32 instead of FP16).
// Appends to cache slots [kv_len-Q,kv_len). Each group owns one Q or KV head.
kernel void qsa_qkv_proj_norm_rope_kernel(
    constant QSAParams& p [[buffer(0)]], device const half* hidden [[buffer(1)]],
    device const uchar* wq [[buffer(2)]], device const uchar* wk [[buffer(3)]],
    device const uchar* wv [[buffer(4)]], device const half* q_norm [[buffer(5)]],
    device const half* k_norm [[buffer(6)]], device const half* cos_pos [[buffer(7)]],
    device const half* sin_pos [[buffer(8)]], device half* query [[buffer(9)]],
    device half* gate [[buffer(10)]], device half* key [[buffer(11)]], device half* value [[buffer(12)]],
    constant uint& flags [[buffer(13)]], uint3 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint d = p.head_dim;
    if (group.x >= p.query_heads + p.kv_heads || group.y >= p.query_len || group.z >= p.batch_size ||
        !valid_head_width(d, p.rotary_dim) || p.query_len > p.kv_len || p.kv_len > p.kv_capacity) return;
    const bool is_query = group.x < p.query_heads;
    const uint head = is_query ? group.x : group.x - p.query_heads;
    const ulong row = ulong(group.z) * p.query_len + group.y;
    const ulong q_offset = (row * p.query_heads + head) * d;
    const uint slot = p.kv_len - p.query_len + group.y;
    const ulong kv_offset = ((ulong(group.z) * p.kv_capacity + slot) * p.kv_heads + head) * d;
    const bool q4a = (flags & (is_query ? 1u : 2u)) != 0;
    const bool q4b = (flags & (is_query ? 1u : 4u)) != 0;
    const uint stride_a = weight_stride(p.hidden_size, q4a), stride_b = weight_stride(p.hidden_size, q4b);
    const uint matrix_row = head * d * (is_query ? 2u : 1u);
    device const uchar* wa = (is_query ? wq : wk) + ulong(matrix_row) * stride_a;
    device const uchar* wb = (is_query ? wq + ulong(matrix_row + d) * stride_b
                                      : wv + ulong(matrix_row) * stride_b);
    device const half* x = hidden + row * p.hidden_size;
    device half* second = is_query ? gate + q_offset : value + kv_offset;
    threadgroup float projected[max_head_dim], partial[simds], inv;
    for (uint i = sg; i < d; i += simds) {
        const float a = project(x, wa + ulong(i) * stride_a, p.hidden_size, lane, q4a);
        const float b = project(x, wb + ulong(i) * stride_b, p.hidden_size, lane, q4b);
        if (lane == 0) {
            projected[i] = a;
            second[i] = half(b);
        }
    }
    norm_rope(projected, partial, inv, is_query ? q_norm : k_norm,
              cos_pos + row * p.rotary_dim, sin_pos + row * p.rotary_dim,
              is_query ? query + q_offset : key + kv_offset, d, p.rotary_dim, p.rms_eps, tid, sg, lane);
}

// Dispatch (query_heads+kv_heads, Q, B) threadgroups of 256 threads.
// 0 params; 1 projected_q_gate[B,Q,query_heads,2,D] (Q then gate per head);
// 2 projected_k, 3 projected_v (each [B,Q,kv_heads,D]); all projections FP32.
// 4 q_norm, 5 k_norm, 6 cos, 7 sin; 8 Q, 9 gate, 10 K cache, 11 V cache
// are FP16, with the same layouts as qsa_qkv_proj_norm_rope_kernel.
// Appends to slots [kv_len-Q,kv_len); gate logits are stored without activation.
kernel void qsa_norm_rope_cache_kernel(
    constant QSAParams& p [[buffer(0)]], device const float* projected_q_gate [[buffer(1)]],
    device const float* projected_k [[buffer(2)]], device const float* projected_v [[buffer(3)]],
    device const half* q_norm [[buffer(4)]], device const half* k_norm [[buffer(5)]],
    device const half* cos_pos [[buffer(6)]], device const half* sin_pos [[buffer(7)]],
    device half* query [[buffer(8)]], device half* gate [[buffer(9)]],
    device half* key [[buffer(10)]], device half* value [[buffer(11)]],
    uint3 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint d = p.head_dim, r = p.rotary_dim;
    if (group.x >= p.query_heads + p.kv_heads || group.y >= p.query_len || group.z >= p.batch_size ||
        !valid_head_width(d, r) || p.query_len > p.kv_len || p.kv_len > p.kv_capacity) return;
    const ulong row = ulong(group.z) * p.query_len + group.y;
    device const half* ct = cos_pos + row * r;
    device const half* st = sin_pos + row * r;
    threadgroup float partial[simds];
    if (group.x < p.query_heads) {
        const ulong offset = (row * p.query_heads + group.x) * d;
        device const float* qg = projected_q_gate + 2 * offset;
        if (tid < d) gate[offset + tid] = half(qg[d + tid]);
        projected_norm_rope<simds>(qg, partial, q_norm, ct, st, query + offset, d, r, p.rms_eps, tid, sg, lane);
    } else {
        const uint head = group.x - p.query_heads;
        const uint slot = p.kv_len - p.query_len + group.y;
        const ulong src = (row * p.kv_heads + head) * d;
        const ulong dst = ((ulong(group.z) * p.kv_capacity + slot) * p.kv_heads + head) * d;
        if (tid < d) value[dst + tid] = half(projected_v[src + tid]);
        projected_norm_rope<simds>(projected_k + src, partial, k_norm, ct, st, key + dst,
                                 d, r, p.rms_eps, tid, sg, lane);
    }
}

// Indexer passes, in order: qk_proj (or norm_rope_cache) -> compress -> query_bounds -> score -> topk.
// Synchronize producer/consumer passes in Metal (including across dispatches
// when using untracked resources). Keep raw/compressed caches across appends.
//
// Dispatch (query_heads+1, Q, B) threadgroups of 256 threads. Indexer kv_heads=1.
// 0 params; 1 hidden[B,Q,H] FP16; 2 Wqk[(query_heads+1)*D,H] (Q then K);
// 3 q_norm[D], 4 cos[B,Q,R], 5 sin[B,Q,R], 6 Qidx[B,Q,query_heads,D],
// 7 raw[B,kv_capacity,D+2*R] (Kidx then cos then sin) are FP16;
// 8 uint kv_capacity; 9 uint encoding (0=FP16, 1=Q4_BLOCK32 for Wqk).
// KV cache slot numbers match those used by qsa_qkv_proj_norm_rope_kernel.
kernel void qsa_indexer_qk_proj_kernel(
    constant QSAIndexerParams& p [[buffer(0)]], device const half* hidden [[buffer(1)]],
    device const uchar* wqk [[buffer(2)]], device const half* q_norm [[buffer(3)]],
    device const half* cos_pos [[buffer(4)]], device const half* sin_pos [[buffer(5)]],
    device half* query [[buffer(6)]], device half* raw [[buffer(7)]],
    constant uint& kv_capacity [[buffer(8)]], constant uint& encoding [[buffer(9)]],
    uint3 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint d = p.head_dim, r = p.rotary_dim;
    if (group.x > p.query_heads || group.y >= p.query_len || group.z >= p.batch_size || p.kv_heads != 1 ||
        !valid_head_width(d, r) || p.query_len > p.kv_len || p.kv_len > kv_capacity) return;
    const ulong row = ulong(group.z) * p.query_len + group.y;
    device const half* x = hidden + row * p.hidden_size;
    const bool q4 = encoding == 1;
    const uint stride = weight_stride(p.hidden_size, q4);
    device const uchar* w = wqk + ulong(group.x) * d * stride;
    device const half* ct = cos_pos + row * r;
    device const half* st = sin_pos + row * r;
    threadgroup float projected[max_head_dim], partial[simds], inv;
    if (group.x == p.query_heads) {
        const ulong slot = ulong(group.z) * kv_capacity + (p.kv_len - p.query_len + group.y);
        device half* dst = raw + slot * (d + 2 * r);
        for (uint i = sg; i < d; i += simds) {
            const float k = project(x, w + ulong(i) * stride, p.hidden_size, lane, q4);
            if (lane == 0) dst[i] = half(k);
        }
        if (tid < r) {
            dst[d + tid] = ct[tid];
            dst[d + r + tid] = st[tid];
        }
    } else {
        for (uint i = sg; i < d; i += simds) {
            const float q = project(x, w + ulong(i) * stride, p.hidden_size, lane, q4);
            if (lane == 0) projected[i] = q;
        }
        norm_rope(projected, partial, inv, q_norm, ct, st, query + (row * p.query_heads + group.x) * d,
                  d, r, p.rms_eps, tid, sg, lane);
    }
}

// Dispatch (query_heads+1, Q, B) threadgroups of 128 threads. Indexer kv_heads=1.
// 0 params; 1 projected_qk[B,Q,query_heads+1,D] FP32 (Q heads then K);
// 2 q_norm[D], 3 cos[B,Q,R], 4 sin[B,Q,R], 5 Qidx[B,Q,query_heads,D],
// 6 raw[B,kv_capacity,D+2*R] (Kidx then cos then sin) are FP16; 7 uint kv_capacity.
// Preserve raw keys: qsa_indexer_compress_kernel pools them before applying
// k_layernorm and RoPE at the group's first position, matching the reference.
kernel void qsa_indexer_norm_rope_cache_kernel(
    constant QSAIndexerParams& p [[buffer(0)]], device const float* projected_qk [[buffer(1)]],
    device const half* q_norm [[buffer(2)]], device const half* cos_pos [[buffer(3)]],
    device const half* sin_pos [[buffer(4)]], device half* query [[buffer(5)]],
    device half* raw [[buffer(6)]], constant uint& kv_capacity [[buffer(7)]],
    uint3 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint threads = 128, indexer_simds = threads / simd_width;
    const uint d = p.head_dim, r = p.rotary_dim;
    if (group.x > p.query_heads || group.y >= p.query_len || group.z >= p.batch_size || p.kv_heads != 1 ||
        d > threads || !valid_head_width(d, r) || p.query_len > p.kv_len || p.kv_len > kv_capacity) return;
    const ulong row = ulong(group.z) * p.query_len + group.y;
    device const float* src = projected_qk + (row * (p.query_heads + 1) + group.x) * d;
    device const half* ct = cos_pos + row * r;
    device const half* st = sin_pos + row * r;
    threadgroup float partial[indexer_simds];
    if (group.x == p.query_heads) {
        const ulong slot = ulong(group.z) * kv_capacity + (p.kv_len - p.query_len + group.y);
        device half* dst = raw + slot * (d + 2 * r);
        if (tid < d) dst[tid] = half(src[tid]);
        if (tid < r) {
            dst[d + tid] = ct[tid];
            dst[d + r + tid] = st[tid];
        }
    } else {
        projected_norm_rope<indexer_simds>(src, partial, q_norm, ct, st, query + (row * p.query_heads + group.x) * d,
                                         d, r, p.rms_eps, tid, sg, lane);
    }
}

// Dispatch (group_count-first_group, B) threadgroups of 256 threads. Only
// newly completed groups are written; cache older groups. Set first_group
// to the minimum previous complete-group count across batches (0 on prefill).
// 0 params; 1 raw[B,kv_capacity,D+2*R] FP16; 2 k_norm[D] FP16;
// 3 counts[B,count_length] int32 cumulative mask (last Q+1 entries are the
// incoming query boundaries; repeat the row if using a broadcast mask);
// 4 uint count_length; 5 uint kv_capacity; 6 uint first_group;
// 7 compressed[B,group_capacity,D] FP16, persistent. group_count <= group_capacity.
kernel void qsa_indexer_compress_kernel(
    constant QSAIndexerParams& p [[buffer(0)]], device const half* raw [[buffer(1)]],
    device const half* k_norm [[buffer(2)]], device const int* counts [[buffer(3)]],
    constant uint& count_length [[buffer(4)]], constant uint& kv_capacity [[buffer(5)]],
    constant uint& first_group [[buffer(6)]], device half* compressed [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint d = p.head_dim, r = p.rotary_dim, gs = p.group_size;
    const uint g = first_group + group.x;
    if (g >= min(p.group_count, p.group_capacity) || group.y >= p.batch_size ||
        count_length <= p.query_len || p.kv_len > kv_capacity ||
        !valid_head_width(d, r) || gs == 0 || gs > group_threads) return;
    device const int* mask = counts + ulong(group.y) * count_length;
    const uint old_count = uint(max(mask[count_length - p.query_len - 1], 0));
    const uint new_count = uint(max(mask[count_length - 1], 0));
    if (g < old_count / gs || g >= new_count / gs) return;

    // Rank gaps from packed-sequence boundaries zero-fill the pool, as in
    // prepare_compression_groups. The same mapping handles ordinary padding.
    const uint raw_width = d + 2 * r;
    device const half* past = raw + ulong(group.y) * kv_capacity * raw_width;
    threadgroup int slots[group_threads];
    threadgroup float projected[max_head_dim], partial[simds], inv;
    if (tid < gs) {
        const int rank = int(g * gs + tid);
        const uint boundary = rank_upper_bound(mask, count_length, rank);
        const int phys = int(boundary) - 1 + mask[0];
        const bool populated = boundary < count_length && mask[boundary] == rank + 1 &&
                               phys >= 0 && uint(phys) < p.kv_len;
        slots[tid] = populated ? phys : -1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < d) {
        float sum = 0.0f;
        for (uint j = 0; j < gs; ++j) {
            const int slot = slots[j];
            if (slot >= 0) sum += float(past[ulong(slot) * raw_width + tid]);
        }
        projected[tid] = sum / float(gs);
    }
    device half* dst = compressed + (ulong(group.y) * p.group_capacity + g) * d;
    const int first_slot = slots[0];
    device const half* rope = past + ulong(max(first_slot, 0)) * raw_width + d;
    norm_rope(projected, partial, inv, k_norm, rope, rope + r, dst,
              d, r, p.rms_eps, tid, sg, lane, first_slot >= 0);
}

// Dispatch one thread per batch. 0 params; 1 counts[B,count_length] int32;
// 2 uint count_length; 3 bounds[B,Q] uint4 = (first_group, complete_groups,
// causal_count, 0). Padding queries have causal_count=0.
kernel void qsa_indexer_query_bounds_kernel(
    constant QSAIndexerParams& p [[buffer(0)]], device const int* counts [[buffer(1)]],
    constant uint& count_length [[buffer(2)]], device uint4* bounds [[buffer(3)]],
    uint batch [[thread_position_in_grid]]) {
    if (batch >= p.batch_size || count_length <= p.query_len || p.group_size == 0) return;
    device const int* mask = counts + ulong(batch) * count_length + (count_length - p.query_len - 1);
    uint seq_start = 0;
    for (uint t = 0; t < p.query_len; ++t) {
        const int increment = mask[t + 1] - mask[t];
        const uint count = increment > 0 ? uint(max(mask[t + 1], 0)) : 0;
        if (increment > 1 && count > 0) seq_start = max(seq_start, count - 1);
        bounds[ulong(batch) * p.query_len + t] = uint4(seq_start / p.group_size, count / p.group_size, count, 0);
    }
}

// Dispatch (ceil(group_count/8), window.y, B) threadgroups of 256 threads.
// 0 params; 1 Qidx[B,Q,query_heads,D], 2 compressed[B,group_capacity,D] FP16;
// 3 bounds[B,Q] uint4; 4 scores[B,window.y,group_count] FP32, scratch (inactive
// entries are not read by topk); 5 uint2 window=(first incoming query,count).
// Running score/topk in query windows bounds scratch usage during long prefills.
kernel void qsa_indexer_score_kernel(
    constant QSAIndexerParams& p [[buffer(0)]], device const half* query [[buffer(1)]],
    device const half* compressed [[buffer(2)]], device const uint4* bounds [[buffer(3)]],
    device float* scores [[buffer(4)]], constant uint2& window [[buffer(5)]],
    uint3 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint g = group.x * simds + sg, t = window.x + group.y;
    if (g >= min(p.group_count, p.group_capacity) || t >= p.query_len ||
        group.y >= window.y || group.z >= p.batch_size || p.group_size == 0) return;
    const ulong row = ulong(group.z) * p.query_len + t;
    const uint4 b = bounds[row];
    const uint end = min(b.y, min(p.group_count, p.group_capacity));
    const uint budget = p.token_budget / p.group_size;
    if (budget == 0 || g < b.x || g >= end || end - b.x <= budget) return;
    device const half* q = query + row * p.query_heads * p.head_dim;
    device const half* k = compressed + (ulong(group.z) * p.group_capacity + g) * p.head_dim;
    float score = 0.0f;
    for (uint h = 0; h < p.query_heads; ++h) {
        float dot = 0.0f;
        for (uint i = lane; i < p.head_dim; i += simd_width) dot += float(q[h * p.head_dim + i]) * float(k[i]);
        score += max(simd_sum(dot), 0.0f);
    }
    if (lane == 0) scores[(ulong(group.z) * window.y + group.y) * p.group_count + g] = score * p.score_scale;
}

// Dispatch (window.y, B) threadgroups of 256 threads. 0 params; 1 scores
// [B,window.y,group_count] FP32; 2 bounds[B,Q] uint4; 3 counts[B,count_length]
// int32; 4 uint count_length; 5 selected[B,Q,token_budget+(include_tail ?
// group_size-1 : 0)] int32 physical KV indices padded with -1; 6 uint2 window.
// The complete-group budget is at most 512. stable_topk resolves score ties
// by smaller group id; otherwise either tie order is valid. If all causal
// complete groups fit the budget, emit them in causal order without scoring.
// Bind a dummy at 1 if scoring is not needed for any query in the window.
kernel void qsa_indexer_topk_kernel(
    constant QSAIndexerParams& p [[buffer(0)]], device const float* scores [[buffer(1)]],
    device const uint4* bounds [[buffer(2)]], device const int* counts [[buffer(3)]],
    constant uint& count_length [[buffer(4)]], device int* selected [[buffer(5)]],
    constant uint2& window [[buffer(6)]], uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint t = window.x + group.x, gs = p.group_size;
    if (group.x >= window.y || t >= p.query_len || group.y >= p.batch_size || gs == 0 ||
        p.token_budget / gs > max_topk_groups || count_length <= p.query_len) return;
    const ulong row = ulong(group.y) * p.query_len + t;
    const uint4 b = bounds[row];
    const uint end = min(b.y, min(p.group_count, p.group_capacity));
    const uint candidates = end > b.x ? end - b.x : 0;
    const uint take = min(candidates, p.token_budget / gs);
    const bool rank_groups = take > 0 && take < candidates;
    threadgroup ScoredGroup heap[max_topk_groups];
    if (rank_groups) {
        if (tid == 0) {
            device const float* s = scores + (ulong(group.y) * window.y + group.x) * p.group_count;
            const bool stable = p.stable_topk != 0;
            uint used = 0;
            for (uint g = b.x; g < end; ++g) {
                const ScoredGroup item = {float_to_ordered_u32(s[g]), g};
                if (used < take) {
                    uint i = used++;
                    while (i != 0) {
                        const uint parent = (i - 1) / 2;
                        if (!worse(item, heap[parent], stable)) break;
                        heap[i] = heap[parent];
                        i = parent;
                    }
                    heap[i] = item;
                } else if (worse(heap[0], item, stable)) {
                    sift_down(heap, used, item, stable);
                }
            }
            // In-place heap sort: the worst eligible group moves to the end.
            for (uint n = take; n > 1; --n) {
                const ScoredGroup root = heap[0];
                sift_down(heap, n - 1, heap[n - 1], stable);
                heap[n - 1] = root;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint width = p.token_budget + (p.include_tail ? gs - 1 : 0);
    device const int* mask = counts + ulong(group.y) * count_length;
    for (uint i = tid; i < width; i += group_threads) {
        int pos = -1;
        if (i < take * gs) {
            const uint g = rank_groups ? heap[i / gs].group : b.x + i / gs;
            pos = physical_index(mask, count_length, g * gs + i % gs, p.kv_len);
        } else if (i >= p.token_budget) {
            const uint rank = b.y * gs + (i - p.token_budget);
            if (rank < b.z) pos = physical_index(mask, count_length, rank, p.kv_len);
        }
        selected[row * width + i] = pos;
    }
}

// Dispatch (query_heads, Q, B) threadgroups of 256 threads. 0 params;
// 1 Q, 2 gate, 6 gated_attn (FP16 [B,Q,query_heads,D]); 3 K, 4 V (FP16
// [B,kv_capacity,kv_heads,D]); 5 selected[B,Q,selected_per_query] int32.
// Indexer has already made the selection causal. Packed mask rank gaps can
// alias the first visible KV slot; these repeats are adjacent within a block.
kernel void qsa_sparse_attn_kernel(
    constant QSAParams& p [[buffer(0)]], device const half* query [[buffer(1)]],
    device const half* gate [[buffer(2)]], device const half* key [[buffer(3)]],
    device const half* value [[buffer(4)]], device const int* selected [[buffer(5)]],
    device half* out [[buffer(6)]], uint3 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint d = p.head_dim;
    if (group.x >= p.query_heads || group.y >= p.query_len || group.z >= p.batch_size ||
        d == 0 || d > max_head_dim || p.kv_heads == 0 || p.query_heads % p.kv_heads != 0 ||
        p.kv_len > p.kv_capacity) return;
    const ulong row = ulong(group.z) * p.query_len + group.y;
    const ulong offset = (row * p.query_heads + group.x) * d;
    const uint kv_head = group.x / (p.query_heads / p.kv_heads);
    device const half* k_base = key + (ulong(group.z) * p.kv_capacity * p.kv_heads + kv_head) * d;
    device const half* v_base = value + (ulong(group.z) * p.kv_capacity * p.kv_heads + kv_head) * d;
    device const int* indices = selected + row * p.selected_per_query;
    threadgroup float q[max_head_dim], logits[simds], weights[simds];
    threadgroup int slots[simds];
    threadgroup float running_max, denominator, rescale;
    if (tid < d) q[tid] = float(query[offset + tid]);
    if (tid == 0) { running_max = -INFINITY; denominator = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float acc = 0.0f;
    for (uint base = 0; base < p.selected_per_query; base += simds) {
        const uint i = base + sg;
        const int pos = i < p.selected_per_query ? indices[i] : -1;
        const bool live = pos >= 0 && uint(pos) < p.kv_len && (i == 0 || pos != indices[i - 1]);
        float dot = 0.0f;
        if (live) {
            device const half* k = k_base + ulong(pos) * p.kv_heads * d;
            for (uint j = lane; j < d; j += simd_width) dot += q[j] * float(k[j]);
        }
        dot = simd_sum(dot);
        if (lane == 0) {
            slots[sg] = live ? pos : -1;
            logits[sg] = live ? dot * p.softmax_scale : -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float new_max = running_max;
            for (uint j = 0; j < simds; ++j) new_max = max(new_max, logits[j]);
            rescale = denominator == 0.0f ? 1.0f : exp(running_max - new_max);
            float sum = denominator * rescale;
            for (uint j = 0; j < simds; ++j) {
                const float w = slots[j] >= 0 ? exp(logits[j] - new_max) : 0.0f;
                weights[j] = w;
                sum += w;
            }
            running_max = new_max;
            denominator = sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < d) {
            acc *= rescale;
            for (uint j = 0; j < simds; ++j) {
                const int slot = slots[j];
                if (slot >= 0) acc += weights[j] * float(v_base[ulong(slot) * p.kv_heads * d + tid]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < d) {
        const float attended = denominator > 0.0f ? acc / denominator : 0.0f;
        out[offset + tid] = half(attended * qwen_sigmoid(float(gate[offset + tid])));
    }
}

// Dispatch (ceil(H/8), Q, B) threadgroups of 256 threads. Gate is already
// applied in sparse_attn. 0 params; 1 gated_attn[B,Q,query_heads*D] FP16;
// 2 Wo[H,query_heads*D]; 3 output[B,Q,H] FP16; 4 uint encoding (0=FP16, 1=Q4_BLOCK32).
kernel void qsa_gate_o_proj_kernel(
    constant QSAParams& p [[buffer(0)]], device const half* input [[buffer(1)]],
    device const uchar* weight [[buffer(2)]], device half* output [[buffer(3)]],
    constant uint& encoding [[buffer(4)]], uint3 group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint c = group.x * simds + sg;
    if (c >= p.hidden_size || group.y >= p.query_len || group.z >= p.batch_size) return;
    const uint width = p.query_heads * p.head_dim;
    const ulong row = ulong(group.z) * p.query_len + group.y;
    const bool q4 = encoding == 1;
    const float sum = project(input + row * width, weight + ulong(c) * weight_stride(width, q4), width, lane, q4);
    if (lane == 0) output[row * p.hidden_size + c] = half(sum);
}

// ============================================================================
// P2.4, C2, C3 Fused Decode & Long-Context Kernels
// ============================================================================

// Unified Q4_G64 QKV + Indexer QK projection (2 output rows / SIMD, factored affine uint4).
// Covers Q_gate (2*query_heads*D) + K (kv_heads*D) + V (kv_heads*D) + Idx_QK (5*(D/2)).
// For Qwen4: 8192 + 512 + 512 + 640 = 9856 total output rows.
//
// Grid:        {ceil_div(q_gate_dim + 2 * kv_dim + idx_qk_dim, 2 * simds), batch_size * query_len}
//              For Qwen4 (total = 9856):
//              with TG=128 (4 SIMDs, 8 rows/TG):  grid = {1232, B*Q}, tg = {128}
//              with TG=256 (8 SIMDs, 16 rows/TG): grid = {616,  B*Q}, tg = {256}
// Threadgroup: 128 or 256 threads (full SIMD32 groups; recommended 128).
//
// Buffer ABI:
//   0: constant QSAParams& p            (uses batch_size, query_len, hidden_size, query_heads, kv_heads, head_dim)
//   1: device const float* mixed_in     [B*Q, H] FP32 (H=2048, H%64==0)
//   2: device const uchar* w_q          [2*query_heads*D, q4_g64_row_bytes(H)]  ([8192, 1152])
//   3: device const uchar* w_k          [kv_heads*D,      q4_g64_row_bytes(H)]  ([512,  1152])
//   4: device const uchar* w_v          [kv_heads*D,      q4_g64_row_bytes(H)]  ([512,  1152])
//   5: device const uchar* w_idx_qk     [5*(D/2),         q4_g64_row_bytes(H)]  ([640,  1152])
//   6: device float* q_gate_out         [B*Q, 2*query_heads*D] FP32 out ([B*Q, 8192])
//   7: device float* k_out              [B*Q, kv_heads*D]      FP32 out ([B*Q, 512])
//   8: device float* v_out              [B*Q, kv_heads*D]      FP32 out ([B*Q, 512])
//   9: device float* idx_qk_out         [B*Q, 5*(D/2)]         FP32 out ([B*Q, 640])
kernel void qsa_qkv_idx_proj_q4_g64_kernel(
    constant QSAParams& p [[buffer(0)]],
    device const float* mixed_in [[buffer(1)]],
    device const uchar* w_q [[buffer(2)]],
    device const uchar* w_k [[buffer(3)]],
    device const uchar* w_v [[buffer(4)]],
    device const uchar* w_idx_qk [[buffer(5)]],
    device float* q_gate_out [[buffer(6)]],
    device float* k_out [[buffer(7)]],
    device float* v_out [[buffer(8)]],
    device float* idx_qk_out [[buffer(9)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_count [[simdgroups_per_threadgroup]]) {
    const uint token_row = group.y;
    const uint total_tokens = p.batch_size * p.query_len;
    const uint h = p.hidden_size;
    if (token_row >= total_tokens || h == 0 || h % 64 != 0 || p.head_dim == 0 || (p.head_dim & 1u) != 0)
        return;

    const uint q_gate_dim = 2 * p.query_heads * p.head_dim;
    const uint kv_dim = p.kv_heads * p.head_dim;
    const uint idx_qk_dim = 5 * (p.head_dim / 2);
    const uint total_rows = q_gate_dim + 2 * kv_dim + idx_qk_dim;

    const uint row0 = (group.x * simd_count + sg) * 2;
    if (row0 >= total_rows) return;
    const uint row1 = row0 + 1;

    const uint stride = qsa_q4_g64_row_bytes(h);
    device const uchar* w0 = qsa_proj_weight_row(row0, q_gate_dim, kv_dim, stride, w_q, w_k, w_v, w_idx_qk);
    device const uchar* w1 = row1 < total_rows
        ? qsa_proj_weight_row(row1, q_gate_dim, kv_dim, stride, w_q, w_k, w_v, w_idx_qk)
        : w0;

    device const float* x = mixed_in + ulong(token_row) * h;
    const float2 y = qsa_q4_g64_dot2(x, w0, w1, h, lane);

    if (lane < 2) {
        const uint row = lane == 0 ? row0 : row1;
        if (row < total_rows) {
            const float val = lane == 0 ? y.x : y.y;
            qsa_proj_store_row(row, token_row, val, q_gate_dim, kv_dim, idx_qk_dim,
                               q_gate_out, k_out, v_out, idx_qk_out);
        }
    }
}

// Fused decode norm + on-GPU partial RoPE + KV cache + 4-slot Indexer ring + inline compress.
// Reads DecodeStepState (buffer 0) for Metal 4 reusable pre-encoded command buffers (P1.2/P2.4/C3).
// Computes cos/sin on-GPU from step.pos & step.rope_theta; writes K/V at step.pos;
// writes raw Indexer K + cos/sin into a 4-slot ring buffer raw_keys_ring[B, group_size, idx_d + 2*r]
// (2048 B/layer = 20 KiB across 10 layers for Qwen4!), and when (step.pos + 1) % group_size == 0,
// immediately averages the ring slots, applies idx_k_layernorm + group-start partial RoPE
// (matching reference cos_groups[:,:,0]), and writes compressed_keys[step.pos / group_size].
//
// Grid:        {19, B}   (0..15 = Q heads, 16..17 = K+V heads, 18 = Indexer Q[4] + K ring + compress)
// Threadgroup: {256}     (8 SIMD32 groups)
//
// Buffer ABI:
//   0: constant DecodeStepState& step     (pos, group_size=4, rope_theta, rms_eps, rotary_dim=64, head_dim=256, kv_capacity, group_capacity)
//   1: device const float* projected_qg   [B, 16, 2, 256] FP32 ([B, 8192]: Q then gate per head)
//   2: device const float* projected_k    [B, 2, 256]     FP32 ([B, 512])
//   3: device const float* projected_v    [B, 2, 256]     FP32 ([B, 512])
//   4: device const float* projected_iqk  [B, 5, 128]     FP32 ([B, 640]: 4 idx Q heads then 1 idx K head)
//   5: device const half* q_norm          [256] FP16
//   6: device const half* k_norm          [256] FP16
//   7: device const half* idx_q_norm      [128] FP16
//   8: device const half* idx_k_norm      [128] FP16
//   9: device half* query_out             [B, 16, 256] FP16 out
//  10: device half* gate_out              [B, 16, 256] FP16 out (unactivated gate logits)
//  11: device half* key_cache             [B, kv_capacity, 2, 256] FP16 in/out (writes slot step.pos)
//  12: device half* value_cache           [B, kv_capacity, 2, 256] FP16 in/out (writes slot step.pos)
//  13: device half* idx_query_out         [B, 4, 128] FP16 out
//  14: device half* raw_keys_ring         [B, group_size, 128 + 2*rotary_dim] FP16 in/out ([B, 4, 256] = 2 KiB/layer)
//  15: device half* compressed_keys       [B, group_capacity, 128] FP16 in/out (writes slot step.pos / group_size when group completes)
kernel void qsa_norm_rope_cache_fused_kernel(
    constant DecodeStepState& step [[buffer(0)]],
    device const float* projected_qg [[buffer(1)]],
    device const float* projected_k [[buffer(2)]],
    device const float* projected_v [[buffer(3)]],
    device const float* projected_iqk [[buffer(4)]],
    device const half* q_norm [[buffer(5)]],
    device const half* k_norm [[buffer(6)]],
    device const half* idx_q_norm [[buffer(7)]],
    device const half* idx_k_norm [[buffer(8)]],
    device half* query_out [[buffer(9)]],
    device half* gate_out [[buffer(10)]],
    device half* key_cache [[buffer(11)]],
    device half* value_cache [[buffer(12)]],
    device half* idx_query_out [[buffer(13)]],
    device half* raw_keys_ring [[buffer(14)]],
    device half* compressed_keys [[buffer(15)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint q_heads = 16, kv_heads = 2, idx_q_heads = 4;
    const uint d = step.head_dim, r = step.rotary_dim, gs = step.group_size;
    const uint idx_d = d / 2, pairs = r / 2;
    const uint pos = step.pos, batch = group.y;
    if (group.x >= q_heads + kv_heads + 1 || !valid_head_width(d, r) ||
        idx_d == 0 || idx_d > 128 || gs == 0 || pos >= step.kv_capacity)
        return;

    threadgroup float cos_tg[max_head_dim / 2];
    threadgroup float sin_tg[max_head_dim / 2];
    threadgroup float partial0[simds];
    threadgroup float partial1[simds];

    // Compute current step's partial-RoPE cos/sin on-GPU once per TG (32 lanes).
    if (tid < pairs) {
        const float angle = float(pos) / pow(step.rope_theta, float(tid) / float(pairs));
        float c;
        const float s = sincos(angle, c);
        cos_tg[tid] = c;
        sin_tg[tid] = s;
    }

    if (group.x < q_heads) {
        // Heads 0..15: Q norm + RoPE + gate store.
        const ulong off = (ulong(batch) * q_heads + group.x) * d;
        device const float* qg = projected_qg + 2 * off;
        if (tid < d) gate_out[off + tid] = half(qg[d + tid]);
        const float x = tid < d ? qg[tid] : 0.0f;
        const float ss = simd_sum(x * x);
        if (lane == 0) partial0[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < d) {
            const float sum = ((partial0[0] + partial0[1]) + (partial0[2] + partial0[3])) +
                              ((partial0[4] + partial0[5]) + (partial0[6] + partial0[7]));
            const float inv = rsqrt(sum / float(d) + step.rms_eps);
            float y = (x * inv) * (1.0f + float(q_norm[tid]));
            if (tid < r) {
                const bool lo = tid < pairs;
                const uint p_idx = lo ? tid : tid - pairs;
                const uint mate = lo ? tid + pairs : tid - pairs;
                const float rotated = (qg[mate] * inv) * (1.0f + float(q_norm[mate]));
                y = y * cos_tg[p_idx] + (lo ? -rotated : rotated) * sin_tg[p_idx];
            }
            query_out[off + tid] = half(y);
        }
        return;
    }

    if (group.x < q_heads + kv_heads) {
        // Heads 16..17: K norm + RoPE + K/V cache write at step.pos.
        const uint kh = group.x - q_heads;
        const ulong src_off = (ulong(batch) * kv_heads + kh) * d;
        const ulong dst_off = ((ulong(batch) * step.kv_capacity + pos) * kv_heads + kh) * d;
        if (tid < d) value_cache[dst_off + tid] = half(projected_v[src_off + tid]);
        device const float* ks = projected_k + src_off;
        const float x = tid < d ? ks[tid] : 0.0f;
        const float ss = simd_sum(x * x);
        if (lane == 0) partial0[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < d) {
            const float sum = ((partial0[0] + partial0[1]) + (partial0[2] + partial0[3])) +
                              ((partial0[4] + partial0[5]) + (partial0[6] + partial0[7]));
            const float inv = rsqrt(sum / float(d) + step.rms_eps);
            float y = (x * inv) * (1.0f + float(k_norm[tid]));
            if (tid < r) {
                const bool lo = tid < pairs;
                const uint p_idx = lo ? tid : tid - pairs;
                const uint mate = lo ? tid + pairs : tid - pairs;
                const float rotated = (ks[mate] * inv) * (1.0f + float(k_norm[mate]));
                y = y * cos_tg[p_idx] + (lo ? -rotated : rotated) * sin_tg[p_idx];
            }
            key_cache[dst_off + tid] = half(y);
        }
        return;
    }

    // Head 18: Indexer Q[4, 128] norm + RoPE, Indexer K[128] -> 4-slot ring, + inline compress.
    device const float* idx_src = projected_iqk + ulong(batch) * (idx_q_heads + 1) * idx_d;
    const uint half_id = tid / 128;      // 0 or 1
    const uint sub_tid = tid % 128;      // 0..127
    const uint sub_sg_base = half_id * 4;

    // Pass 0: Indexer Q heads 0 and 1 in parallel (also publishes cos_tg/sin_tg).
    {
        const uint h = half_id;
        device const float* qh = idx_src + ulong(h) * idx_d;
        const float x = sub_tid < idx_d ? qh[sub_tid] : 0.0f;
        const float ss = simd_sum(x * x);
        if (lane == 0) partial0[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sub_tid < idx_d) {
            const float sum = (partial0[sub_sg_base + 0] + partial0[sub_sg_base + 1]) +
                              (partial0[sub_sg_base + 2] + partial0[sub_sg_base + 3]);
            const float inv = rsqrt(sum / float(idx_d) + step.rms_eps);
            float y = (x * inv) * (1.0f + float(idx_q_norm[sub_tid]));
            if (sub_tid < r) {
                const bool lo = sub_tid < pairs;
                const uint p_idx = lo ? sub_tid : sub_tid - pairs;
                const uint mate = lo ? sub_tid + pairs : sub_tid - pairs;
                const float rotated = (qh[mate] * inv) * (1.0f + float(idx_q_norm[mate]));
                y = y * cos_tg[p_idx] + (lo ? -rotated : rotated) * sin_tg[p_idx];
            }
            idx_query_out[(ulong(batch) * idx_q_heads + h) * idx_d + sub_tid] = half(y);
        }
    }

    // Pass 1: Indexer Q heads 2 and 3 in parallel (uses partial1 -> no extra barrier before start).
    {
        const uint h = 2 + half_id;
        device const float* qh = idx_src + ulong(h) * idx_d;
        const float x = sub_tid < idx_d ? qh[sub_tid] : 0.0f;
        const float ss = simd_sum(x * x);
        if (lane == 0) partial1[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sub_tid < idx_d) {
            const float sum = (partial1[sub_sg_base + 0] + partial1[sub_sg_base + 1]) +
                              (partial1[sub_sg_base + 2] + partial1[sub_sg_base + 3]);
            const float inv = rsqrt(sum / float(idx_d) + step.rms_eps);
            float y = (x * inv) * (1.0f + float(idx_q_norm[sub_tid]));
            if (sub_tid < r) {
                const bool lo = sub_tid < pairs;
                const uint p_idx = lo ? sub_tid : sub_tid - pairs;
                const uint mate = lo ? sub_tid + pairs : sub_tid - pairs;
                const float rotated = (qh[mate] * inv) * (1.0f + float(idx_q_norm[mate]));
                y = y * cos_tg[p_idx] + (lo ? -rotated : rotated) * sin_tg[p_idx];
            }
            idx_query_out[(ulong(batch) * idx_q_heads + h) * idx_d + sub_tid] = half(y);
        }
    }

    // Write raw Indexer K + cos/sin into 4-slot ring buffer slot = step.pos % group_size.
    const uint slot = pos % gs;
    const uint raw_stride = idx_d + 2 * r;
    device half* ring_base = raw_keys_ring + ulong(batch) * gs * raw_stride;
    device half* ring_slot = ring_base + ulong(slot) * raw_stride;
    device const float* k_src = idx_src + idx_q_heads * idx_d;

    const half k_cur_half = tid < idx_d ? half(k_src[tid]) : half(0.0h);
    if (tid < idx_d) ring_slot[tid] = k_cur_half;
    if (tid < r) {
        const uint p_idx = tid < pairs ? tid : tid - pairs;
        ring_slot[idx_d + tid] = half(cos_tg[p_idx]);
        ring_slot[idx_d + r + tid] = half(sin_tg[p_idx]);
    }

    // Inline group compression whenever (step.pos + 1) % group_size == 0.
    // Uniform across the entire threadgroup.
    if ((pos + 1) % gs == 0) {
        const uint g = pos / gs;
        if (g < step.group_capacity) {
            threadgroup float k_mean[128];
            threadgroup float k_partial[4];
            float mean_val = 0.0f;
            if (tid < idx_d) {
                float sum = float(k_cur_half);
                for (uint j = 0; j + 1 < gs; ++j) {
                    sum += float(ring_base[ulong(j) * raw_stride + tid]);
                }
                mean_val = sum / float(gs);
                k_mean[tid] = mean_val;
            }
            const float k_ss = simd_sum(mean_val * mean_val);
            if (tid < 128 && lane == 0) k_partial[sg] = k_ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < idx_d) {
                const float sum = (k_partial[0] + k_partial[1]) + (k_partial[2] + k_partial[3]);
                const float inv = rsqrt(sum / float(idx_d) + step.rms_eps);
                float y = (k_mean[tid] * inv) * (1.0f + float(idx_k_norm[tid]));
                if (tid < r) {
                    const bool lo = tid < pairs;
                    const uint mate = lo ? tid + pairs : tid - pairs;
                    const float rotated = (k_mean[mate] * inv) * (1.0f + float(idx_k_norm[mate]));
                    float c, s;
                    if (gs == 1) {
                        const uint p_idx = lo ? tid : tid - pairs;
                        c = float(half(cos_tg[p_idx]));
                        s = float(half(sin_tg[p_idx]));
                    } else {
                        // Slot 0 holds the group's first-position RoPE cos/sin from earlier step.
                        c = float(ring_base[idx_d + tid]);
                        s = float(ring_base[idx_d + r + tid]);
                    }
                    y = y * c + (lo ? -rotated : rotated) * s;
                }
                compressed_keys[(ulong(batch) * step.group_capacity + g) * idx_d + tid] = half(y);
            }
        }
    }
}

// Fast decode indexer scorer reading DecodeStepState (fixed grid-stride, half4 vectorized).
// Exits immediately when identity mask applies (kv_len <= 2051).
//
// Grid:        {num_tgs, B}  (fixed e.g. {64, B} for reusable Metal 4 CB, or {ceil_div(complete_groups, 8), B})
// Threadgroup: {256}         (8 SIMD32 groups; 1 compressed group per SIMD per iteration)
//
// Buffer ABI:
//   0: constant DecodeStepState& step     (complete_groups, use_identity_mask, group_size, token_budget, score_scale, head_dim, group_capacity)
//   1: device const half* idx_query       [B, 4, 128] FP16
//   2: device const half* compressed_keys [B, group_capacity, 128] FP16
//   3: device float* scores_out           [B, group_capacity] FP32 out (writes [0..complete_groups))
kernel void qsa_indexer_score_decode_kernel(
    constant DecodeStepState& step [[buffer(0)]],
    device const half* idx_query [[buffer(1)]],
    device const half* compressed_keys [[buffer(2)]],
    device float* scores_out [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint2 num_groups [[threadgroups_per_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint gs = step.group_size;
    const uint group_budget = gs != 0 ? step.token_budget / gs : 0u;
    const uint cap = step.group_capacity > 0 ? step.group_capacity : step.complete_groups;
    const uint g_count = min(step.complete_groups, cap);
    if (step.use_identity_mask != 0 || gs == 0 || group_budget == 0 || g_count <= group_budget)
        return;

    const uint batch = group.y;
    const uint idx_d = step.head_dim / 2;
    const uint stride_g = num_groups.x * simds;
    device float* dst = scores_out + ulong(batch) * cap;

    if (idx_d == 128) {
        auto q4 = reinterpret_cast<device const half4*>(idx_query + ulong(batch) * 4 * 128);
        auto k4_base = reinterpret_cast<device const half4*>(compressed_keys + ulong(batch) * cap * 128);
        const float4 q0 = float4(q4[0 * 32 + lane]);
        const float4 q1 = float4(q4[1 * 32 + lane]);
        const float4 q2 = float4(q4[2 * 32 + lane]);
        const float4 q3 = float4(q4[3 * 32 + lane]);
        for (uint g = group.x * simds + sg; g < g_count; g += stride_g) {
            const float4 kv = float4(k4_base[ulong(g) * 32 + lane]);
            const float s0 = max(simd_sum(dot(q0, kv)), 0.0f);
            const float s1 = max(simd_sum(dot(q1, kv)), 0.0f);
            const float s2 = max(simd_sum(dot(q2, kv)), 0.0f);
            const float s3 = max(simd_sum(dot(q3, kv)), 0.0f);
            if (lane == 0) dst[g] = ((s0 + s1) + (s2 + s3)) * step.score_scale;
        }
        return;
    }

    device const half* q = idx_query + ulong(batch) * 4 * idx_d;
    device const half* k_base = compressed_keys + ulong(batch) * cap * idx_d;
    for (uint g = group.x * simds + sg; g < g_count; g += stride_g) {
        device const half* k = k_base + ulong(g) * idx_d;
        float score = 0.0f;
        for (uint h = 0; h < 4; ++h) {
            float dsum = 0.0f;
            for (uint i = lane; i < idx_d; i += simd_width)
                dsum = fma(float(q[h * idx_d + i]), float(k[i]), dsum);
            score += max(simd_sum(dsum), 0.0f);
        }
        if (lane == 0) dst[g] = score * step.score_scale;
    }
}

// Parallel 256-thread exact Top-512 group selection + direct O(1) physical index expansion (C2 fix).
// Uses 4-pass 8-bit IEEE-754 radix select (256 buckets, exact threshold + stable smallest-group tie-break)
// followed by a 256-thread parallel Bitonic Sort of the 512 winners.
// Exits immediately when identity mask applies (kv_len <= 2051 / complete_groups <= token_budget / group_size).
//
// Grid:        {B}    ({1} for decode)
// Threadgroup: {256}  (8 SIMD32 groups)
//
// Buffer ABI:
//   0: constant DecodeStepState& step  (kv_len, complete_groups, tail_len, use_identity_mask, group_size, token_budget, group_capacity)
//   1: device const float* scores      [B, max(group_capacity, complete_groups)] FP32 (reads [0..complete_groups))
//   2: device int* selected_out        [B, token_budget + group_size - 1] int32 physical KV indices (-1 padded)
kernel void qsa_indexer_topk_fast_kernel(
    constant DecodeStepState& step [[buffer(0)]],
    device const float* scores [[buffer(1)]],
    device int* selected_out [[buffer(2)]],
    uint batch [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint gs = step.group_size;
    const uint group_budget = gs != 0 ? step.token_budget / gs : 0u;
    const uint cap = step.group_capacity > 0 ? step.group_capacity : step.complete_groups;
    const uint g_count = min(step.complete_groups, cap);
    if (step.use_identity_mask != 0 || gs == 0 || group_budget == 0 ||
        group_budget > max_topk_groups || g_count <= group_budget)
        return;

    const uint take = group_budget;
    device const float* s = scores + ulong(batch) * cap;

    threadgroup atomic_uint hist[256];
    threadgroup uint sg_totals[simds];
    threadgroup uint tg_next_bucket;
    threadgroup uint tg_next_remaining;
    threadgroup uint tg_bucket_count;

    // Passes 0..3: 4-pass 8-bit MSB radix select to find exact 32-bit float threshold key.
    uint prefix = 0u;
    uint prefix_mask = 0u;
    uint remaining = take;
    uint bucket_count = g_count;

    for (uint pass = 0; pass < 4; ++pass) {
        const uint shift = 24u - pass * 8u;
        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint g = tid; g < g_count; g += group_threads) {
            const uint key = float_to_ordered_u32(s[g]);
            if ((key & prefix_mask) == prefix) {
                const uint bucket = (key >> shift) & 0xffu;
                atomic_fetch_add_explicit(&hist[bucket], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Descending suffix sum over buckets 255..0: tid 0 owns bucket 255, tid 255 owns bucket 0.
        const uint bucket_id = 255u - tid;
        const uint c = atomic_load_explicit(&hist[bucket_id], memory_order_relaxed);
        const uint incl = tg_prefix_inclusive_sum(c, sg_totals, sg, lane);
        const uint excl = incl - c;
        if (excl < remaining && incl >= remaining) {
            tg_next_bucket = bucket_id;
            tg_next_remaining = remaining - excl;
            tg_bucket_count = c;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        prefix |= (tg_next_bucket << shift);
        prefix_mask |= (0xffu << shift);
        remaining = tg_next_remaining;
        bucket_count = tg_bucket_count;
        // Every member of this prefix qualifies. Lower radix digits cannot change membership.
        if (bucket_count == remaining) break;
    }

    const uint threshold = prefix;
    const uint need_eq = remaining;
    const uint gt_slots = take - need_eq;

    threadgroup ScoredGroup top[max_topk_groups];
    threadgroup atomic_uint gt_count;
    threadgroup uint tg_chunk_eq;
    if (tid == 0) atomic_store_explicit(&gt_count, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 4: Collect Top-take elements in parallel.
    if (bucket_count == need_eq) {
        // Common case (no excess ties at threshold): single barrier-free collection pass.
        for (uint g = tid; g < g_count; g += group_threads) {
            const float sc = s[g];
            const uint key = float_to_ordered_u32(sc);
            if (key >= threshold) {
                const uint idx = atomic_fetch_add_explicit(&gt_count, 1u, memory_order_relaxed);
                if (idx < take) top[idx] = {key, g};
            }
        }
    } else {
        // Excess ties at threshold: chunk-ordered prefix sum guarantees smallest group IDs win.
        uint eq_taken = 0u;
        for (uint base = 0; base < g_count; base += group_threads) {
            const uint g = base + tid;
            const float sc = g < g_count ? s[g] : -INFINITY;
            const uint key = g < g_count ? float_to_ordered_u32(sc) : 0u;
            if (g < g_count && key > threshold) {
                const uint idx = atomic_fetch_add_explicit(&gt_count, 1u, memory_order_relaxed);
                if (idx < gt_slots) top[idx] = {key, g};
            }
            if (eq_taken < need_eq) {
                const uint is_eq = (g < g_count && key == threshold) ? 1u : 0u;
                const uint incl = tg_prefix_inclusive_sum(is_eq, sg_totals, sg, lane);
                if (is_eq != 0u) {
                    const uint rank = eq_taken + incl - 1u;
                    if (rank < need_eq) top[gt_slots + rank] = {key, g};
                }
                if (tid == group_threads - 1) tg_chunk_eq = incl;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                eq_taken += tg_chunk_eq;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    // Pad unused slots [take..511] before 512-element parallel Bitonic Sort.
    for (uint i = take + tid; i < max_topk_groups; i += group_threads) {
        top[i] = {0u, ~0u};
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel 256-thread Bitonic Sort over 512 elements (1 compare-swap / thread / stage).
    for (uint k = 2; k <= max_topk_groups; k <<= 1) {
        for (uint j = k >> 1; j > 0; j >>= 1) {
            const uint low_mask = j - 1u;
            const uint ix0 = ((tid & ~low_mask) << 1) | (tid & low_mask);
            const uint ix1 = ix0 + j;
            const bool want_best_first = (ix0 & k) == 0u;
            const ScoredGroup a = top[ix0];
            const ScoredGroup b = top[ix1];
            const bool do_swap = want_best_first ? better_group(b, a) : better_group(a, b);
            if (do_swap) {
                top[ix0] = b;
                top[ix1] = a;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Direct O(1) physical KV index expansion (identity mapping: rank == physical slot).
    const uint width = step.token_budget + (gs - 1u);
    device int* dst = selected_out + ulong(batch) * width;
    for (uint i = tid; i < width; i += group_threads) {
        int pos = -1;
        if (i < take * gs) {
            pos = int(top[i / gs].group * gs + (i % gs));
        } else if (i >= step.token_budget) {
            const uint tail_off = i - step.token_budget;
            if (tail_off < step.tail_len) {
                const uint p = g_count * gs + tail_off;
                if (p < step.kv_len) pos = int(p);
            }
        }
        dst[i] = pos;
    }
}

// Split-KV GQA-Grouped FlashDecoding sparse attention (P2.4): 4 Q-heads per TG sharing each
// vectorized half4 K & V load (4x less KV traffic), double-buffered 32-token tile with
// 1 threadgroup_barrier per 32 KV tokens, 32-lane parallel SIMD exp/online-softmax, and
// identity-mask fast path (kv_len <= 2051). Pair with qsa_sparse_attn_combine_kernel.
//
// Grid:        {4, P, B}   (4 GQA groups of 4 Q-heads x P KV partitions x B;
//                           recommended P = 16 -> 64 TGs, or P = 8 -> 32 TGs)
// Threadgroup: {256}       (8 SIMD32 groups; each SIMD processes 4 tokens per 32-token tile)
//
// Buffer ABI:
//   0: constant DecodeStepState& step   (kv_len, complete_groups, use_identity_mask, group_size, token_budget, softmax_scale, head_dim=256, kv_capacity)
//   1: device const half* query         [B, 16, 256] FP16
//   2: device const half* key_cache     [B, kv_capacity, 2, 256] FP16
//   3: device const half* value_cache   [B, kv_capacity, 2, 256] FP16
//   4: device const int* selected       [B, token_budget + group_size - 1] int32 (unused when identity mask applies; bind dummy)
//   5: device float* partial_o          [B, 16, P, 256] FP32 out (unnormalized partition output accumulators)
//   6: device float2* partial_ml        [B, 16, P] float2 out ({max_logit, sum_exp} per partition)
kernel void qsa_sparse_attn_flash_kernel(
    constant DecodeStepState& step [[buffer(0)]],
    device const half* query [[buffer(1)]],
    device const half* key_cache [[buffer(2)]],
    device const half* value_cache [[buffer(3)]],
    device const int* selected [[buffer(4)]],
    device float* partial_o [[buffer(5)]],
    device float2* partial_ml [[buffer(6)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint3 num_groups [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint q_heads = 16, kv_heads = 2, q_per_tg = 4;
    const uint d = step.head_dim;
    const uint gqa_grp = group.x, part = group.y, batch = group.z;
    const uint num_parts = num_groups.y;
    const uint q_base = gqa_grp * q_per_tg;
    if (gqa_grp >= q_heads / q_per_tg || part >= num_parts || d == 0 || d > max_head_dim ||
        (d & 3u) != 0 || step.kv_len > step.kv_capacity)
        return;

    const uint d4 = d / 4; // 64 for D=256
    const uint gs = step.group_size;
    const uint group_budget = gs != 0 ? step.token_budget / gs : 0u;
    const bool use_identity = (step.use_identity_mask != 0) || (gs == 0) ||
                              (step.complete_groups <= group_budget);
    const uint sel_width = step.token_budget + (gs > 0 ? gs - 1u : 0u);
    const uint total_items = use_identity ? step.kv_len : sel_width;

    const uint chunk = (total_items + num_parts - 1u) / num_parts;
    const uint start_idx = min(part * chunk, total_items);
    const uint end_idx = min(start_idx + chunk, total_items);

    if (start_idx >= end_idx) {
        for (uint qh = 0; qh < q_per_tg; ++qh) {
            const ulong part_idx = (ulong(batch) * q_heads + q_base + qh) * num_parts + part;
            if (tid < d) partial_o[part_idx * d + tid] = 0.0f;
            if (tid == 0) partial_ml[part_idx] = float2(-INFINITY, 0.0f);
        }
        return;
    }

    const uint kv_head = gqa_grp / (q_heads / (kv_heads * q_per_tg));
    const uint kv_stride4 = kv_heads * d4;
    auto k4_base = reinterpret_cast<device const half4*>(
        key_cache + (ulong(batch) * step.kv_capacity * kv_heads + kv_head) * d);
    auto v4_base = reinterpret_cast<device const half4*>(
        value_cache + (ulong(batch) * step.kv_capacity * kv_heads + kv_head) * d);
    device const int* indices = selected + ulong(batch) * sel_width;

    // Cache the 4 pre-scaled Q heads in read-only TG SRAM (4 KiB; never aliased so the compiler keeps loads hoisted).
    alignas(16) threadgroup float4 q_tg[q_per_tg][64];
    for (uint i = tid; i < q_per_tg * d4; i += group_threads) {
        const uint qh = i / d4, v = i % d4;
        auto qp = reinterpret_cast<device const half4*>(query + (ulong(batch) * q_heads + q_base + qh) * d);
        q_tg[qh][v] = float4(qp[v]) * step.softmax_scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 acc0[q_per_tg], acc1[q_per_tg];
    float running_max[q_per_tg], running_l[q_per_tg];
    #pragma clang loop unroll(full)
    for (uint qh = 0; qh < q_per_tg; ++qh) {
        acc0[qh] = float4(0.0f);
        acc1[qh] = float4(0.0f);
        running_max[qh] = -INFINITY;
        running_l[qh] = 0.0f;
    }

    // Double-buffered score tile for 4 Q-heads x 32 tokens = 1 KiB (1 barrier / 32 KV tokens!).
    threadgroup float scores_tg[2][q_per_tg][32];
    const bool full_d256 = (d == 256);
    uint iter = 0;

    for (uint base = start_idx; base < end_idx; base += 32, ++iter) {
        const uint buf = iter & 1u;
        int pos_reg[4];

        // Phase A: Load each K token ONCE with half4, score all 4 Q-heads.
        #pragma clang loop unroll(full)
        for (uint u = 0; u < 4; ++u) {
            const uint idx = base + sg * 4 + u;
            int pos = -1;
            if (idx < end_idx) {
                if (use_identity) {
                    pos = int(idx);
                } else {
                    const int p = indices[idx];
                    if (p >= 0 && uint(p) < step.kv_len && (idx == 0 || p != indices[idx - 1]))
                        pos = p;
                }
            }
            pos_reg[u] = pos;
            if (pos >= 0) {
                device const half4* k4 = k4_base + ulong(pos) * kv_stride4;
                if (full_d256) {
                    const float4 k0 = float4(k4[lane]);
                    const float4 k1 = float4(k4[lane + 32]);
                    #pragma clang loop unroll(full)
                    for (uint qh = 0; qh < q_per_tg; ++qh) {
                        const float sc = simd_sum(dot(q_tg[qh][lane], k0) + dot(q_tg[qh][lane + 32], k1));
                        if (lane == 0) scores_tg[buf][qh][sg * 4 + u] = sc;
                    }
                } else {
                    const float4 k0 = lane < d4 ? float4(k4[lane]) : float4(0.0f);
                    const float4 k1 = lane + 32 < d4 ? float4(k4[lane + 32]) : float4(0.0f);
                    #pragma clang loop unroll(full)
                    for (uint qh = 0; qh < q_per_tg; ++qh) {
                        float dp = lane < d4 ? dot(q_tg[qh][lane], k0) : 0.0f;
                        if (lane + 32 < d4) dp += dot(q_tg[qh][lane + 32], k1);
                        const float sc = simd_sum(dp);
                        if (lane == 0) scores_tg[buf][qh][sg * 4 + u] = sc;
                    }
                }
            } else if (lane == 0) {
                #pragma clang loop unroll(full)
                for (uint qh = 0; qh < q_per_tg; ++qh)
                    scores_tg[buf][qh][sg * 4 + u] = -INFINITY;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase B: 32-lane parallel SIMD online-softmax for all 4 Q-heads.
        float w_reg[q_per_tg];
        bool any_valid = false;
        #pragma clang loop unroll(full)
        for (uint qh = 0; qh < q_per_tg; ++qh) {
            const float s = scores_tg[buf][qh][lane];
            const float tile_max = simd_max(s);
            if (tile_max > -INFINITY) {
                any_valid = true;
                const float new_max = max(running_max[qh], tile_max);
                const float rescale = running_l[qh] == 0.0f ? 1.0f : exp(running_max[qh] - new_max);
                const float w = s > -INFINITY ? exp(s - new_max) : 0.0f;
                running_l[qh] = fma(running_l[qh], rescale, simd_sum(w));
                running_max[qh] = new_max;
                acc0[qh] *= rescale;
                acc1[qh] *= rescale;
                w_reg[qh] = w;
            } else {
                w_reg[qh] = 0.0f;
            }
        }

        // Phase C: Load each V token ONCE with half4, update all 4 Q-heads.
        if (any_valid) {
            #pragma clang loop unroll(full)
            for (uint u = 0; u < 4; ++u) {
                const int pos = pos_reg[u];
                const float wt0 = simd_shuffle(w_reg[0], sg * 4 + u);
                const float wt1 = simd_shuffle(w_reg[1], sg * 4 + u);
                const float wt2 = simd_shuffle(w_reg[2], sg * 4 + u);
                const float wt3 = simd_shuffle(w_reg[3], sg * 4 + u);
                if (pos >= 0) {
                    device const half4* v4 = v4_base + ulong(pos) * kv_stride4;
                    if (full_d256) {
                        const float4 v0 = float4(v4[lane]);
                        const float4 v1 = float4(v4[lane + 32]);
                        acc0[0] = fma(wt0, v0, acc0[0]); acc1[0] = fma(wt0, v1, acc1[0]);
                        acc0[1] = fma(wt1, v0, acc0[1]); acc1[1] = fma(wt1, v1, acc1[1]);
                        acc0[2] = fma(wt2, v0, acc0[2]); acc1[2] = fma(wt2, v1, acc1[2]);
                        acc0[3] = fma(wt3, v0, acc0[3]); acc1[3] = fma(wt3, v1, acc1[3]);
                    } else {
                        if (lane < d4) {
                            const float4 v0 = float4(v4[lane]);
                            acc0[0] = fma(wt0, v0, acc0[0]);
                            acc0[1] = fma(wt1, v0, acc0[1]);
                            acc0[2] = fma(wt2, v0, acc0[2]);
                            acc0[3] = fma(wt3, v0, acc0[3]);
                        }
                        if (lane + 32 < d4) {
                            const float4 v1 = float4(v4[lane + 32]);
                            acc1[0] = fma(wt0, v1, acc1[0]);
                            acc1[1] = fma(wt1, v1, acc1[1]);
                            acc1[2] = fma(wt2, v1, acc1[2]);
                            acc1[3] = fma(wt3, v1, acc1[3]);
                        }
                    }
                }
            }
        }
    }

    // Phase D: Reduce per-SIMD output accumulators across 8 SIMDs for each of the 4 Q-heads.
    alignas(16) threadgroup float4 red[simds][32];
    for (uint qh = 0; qh < q_per_tg; ++qh) {
        const ulong pid = (ulong(batch) * q_heads + q_base + qh) * num_parts + part;
        auto out4 = reinterpret_cast<device float4*>(partial_o + pid * d);

        red[sg][lane] = acc0[qh];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0 && lane < d4) {
            out4[lane] = ((red[0][lane] + red[1][lane]) + (red[2][lane] + red[3][lane])) +
                         ((red[4][lane] + red[5][lane]) + (red[6][lane] + red[7][lane]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        red[sg][lane] = acc1[qh];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0 && lane + 32 < d4) {
            out4[lane + 32] = ((red[0][lane] + red[1][lane]) + (red[2][lane] + red[3][lane])) +
                              ((red[4][lane] + red[5][lane]) + (red[6][lane] + red[7][lane]));
        }
        if (tid == 0) partial_ml[pid] = float2(running_max[qh], running_l[qh]);
        if (qh + 1 < q_per_tg) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Eight splits, D=256: each SIMD loads the partition metadata once and each
// lane merges four adjacent output elements. Keep the original FMA order for
// both the normalizer and the output, including the empty-partition case.
inline void qsa_merge_partitions(device const float* partial_o, device const float2* partial_ml,
                                 device const half* gate, device half* out_half, ulong head_idx,
                                 uint d, uint num_partitions, uint tid, uint lane) {
    const ulong part_base = head_idx * num_partitions;
    if (num_partitions == 8 && d == 256) {
        if (tid >= 64) return;
        const float2 ml = lane < 8 ? partial_ml[part_base + lane] : float2(-INFINITY, 0.0f);
        const float global_m = simd_max(ml.y > 0.0f ? ml.x : -INFINITY);
        const float scale = ml.y > 0.0f && global_m > -INFINITY ? exp(ml.x - global_m) : 0.0f;
        device const float4* partial = reinterpret_cast<device const float4*>(partial_o) + part_base * 64;
        float global_l = 0.0f;
        float4 acc = 0.0f;
        #pragma clang loop unroll(full)
        for (uint p = 0; p < 8; ++p) {
            const float mass = simd_shuffle(ml.y, p);
            const float weight = simd_shuffle(scale, p);
            if (mass > 0.0f) {
                global_l = fma(mass, weight, global_l);
                acc = fma(partial[p * 64 + tid], weight, acc);
            }
        }
        const ulong off = head_idx * 64 + tid;
        const float4 g = float4(reinterpret_cast<device const half4*>(gate)[off]);
        const float4 attended = global_l > 0.0f ? acc / global_l : float4(0.0f);
        reinterpret_cast<device half4*>(out_half)[off] =
            half4(attended * float4(qwen_sigmoid(g.x), qwen_sigmoid(g.y), qwen_sigmoid(g.z), qwen_sigmoid(g.w)));
        return;
    }

    float global_m = -INFINITY;
    for (uint p = 0; p < num_partitions; ++p) {
        const float2 ml = partial_ml[part_base + p];
        if (ml.y > 0.0f) global_m = max(global_m, ml.x);
    }

    float global_l = 0.0f;
    float acc = 0.0f;
    if (global_m > -INFINITY) {
        for (uint p = 0; p < num_partitions; ++p) {
            const float2 ml = partial_ml[part_base + p];
            if (ml.y > 0.0f) {
                const float scale = exp(ml.x - global_m);
                global_l = fma(ml.y, scale, global_l);
                acc = fma(partial_o[(part_base + p) * d + tid], scale, acc);
            }
        }
    }

    const ulong out_off = head_idx * d + tid;
    const float attended = global_l > 0.0f ? acc / global_l : 0.0f;
    out_half[out_off] = half(attended * qwen_sigmoid(float(gate[out_off])));
}

// Split-KV FlashDecoding combine + output sigmoid gate (P2.4).
// Merges P partitions from qsa_sparse_attn_flash_kernel, applies * qwen_sigmoid(gate),
// and writes FP16 [B, 16, 256] (= [B, 4096]) directly for half-input o_proj + HC inject.
//
// Grid:        {16, B}   (16 Q heads x B)
// Threadgroup: {64} for P=8 and D=256, otherwise one thread per head_dim element
//
// Buffer ABI:
//   0: constant DecodeStepState& step  (uses head_dim=256)
//   1: device const float* partial_o   [B, 16, P, 256] FP32
//   2: device const float2* partial_ml [B, 16, P] float2
//   3: device const half* gate         [B, 16, 256] FP16 (unactivated gate logits)
//   4: device half* out_half           [B, 16, 256] FP16 out ([B, 4096])
//   5: constant uint& num_partitions   P (must match grid.y of qsa_sparse_attn_flash_kernel)
kernel void qsa_sparse_attn_combine_kernel(
    constant DecodeStepState& step [[buffer(0)]],
    device const float* partial_o [[buffer(1)]],
    device const float2* partial_ml [[buffer(2)]],
    device const half* gate [[buffer(3)]],
    device half* out_half [[buffer(4)]],
    constant uint& num_partitions [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint q_heads = 16;
    const uint d = step.head_dim;
    const uint q_head = group.x, batch = group.y;
    if (q_head >= q_heads || tid >= d || num_partitions == 0) return;

    const ulong head_idx = ulong(batch) * q_heads + q_head;
    qsa_merge_partitions(partial_o, partial_ml, gate, out_half, head_idx, d, num_partitions, tid, lane);
}

// ============================================================================
// Part C: Speculative Batch-M (M = 1..8) QSA Verification & Ring Rollback
// ============================================================================
namespace {
// Decode low (elements 0..3) or high (elements 4..7) 4 centered Q4 nibbles [-8, +7]
// from a 32-bit packed word into FP32 weights ONCE, shared across all M tokens.
inline float4 qsa_decode_lo4(uint u, float scale, float bias8) {
    const half2 r02 = as_type<half2>(((u & 0x000fu) | ((u << 8) & 0x000f0000u)) | 0x64006400u) - half2(1032.0h);
    const half2 r13 = as_type<half2>(((u & 0x00f0u) | ((u << 8) & 0x00f00000u)) | 0x54005400u) - half2(72.0h);
    return fma(float4(float(r02.x), float(r13.x), float(r02.y), float(r13.y)), scale, bias8);
}

inline float4 qsa_decode_hi4(uint u, float scale, float bias8) {
    const uint hi = u >> 16;
    return qsa_decode_lo4(hi, scale, bias8);
}

// Low-register 4-row x M-token Q4_G64 dot (M = 6..8): decodes exact FP32 weights ONCE per
// half-word (matching M=1..5 precision with zero Q4_0 boundary drift) and streams float4
// activations across M tokens without xv[M] register bloat -> zero spill at M=8!
template <uint M>
inline void qsa_q4_g64_dot4_batch_aligned_h(device const float* x_base, uint h_stride,
                                            device const uchar* w0, device const uchar* w1,
                                            device const uchar* w2, device const uchar* w3,
                                            uint k, uint lane,
                                            uint r0, uint total_rows, uint tok_base,
                                            uint q_gate_dim, uint kv_dim, uint idx_qk_dim,
                                            device float* q_gate_out, device float* k_out,
                                            device float* v_out, device float* idx_qk_out) {
    auto m0 = reinterpret_cast<device const half2*>(w0 + (k >> 1));
    auto m1 = reinterpret_cast<device const half2*>(w1 + (k >> 1));
    auto m2 = reinterpret_cast<device const half2*>(w2 + (k >> 1));
    auto m3 = reinterpret_cast<device const half2*>(w3 + (k >> 1));
    auto p0_b = reinterpret_cast<device const uint4*>(w0);
    auto p1_b = reinterpret_cast<device const uint4*>(w1);
    auto p2_b = reinterpret_cast<device const uint4*>(w2);
    auto p3_b = reinterpret_cast<device const uint4*>(w3);
    const uint leader = lane & ~1u;
    const ulong h4 = ulong(h_stride >> 2);
    auto x4 = reinterpret_cast<device const float4*>(x_base);

    float a0[M], a1[M], a2[M], a3[M];
    #pragma clang loop unroll(full)
    for (uint m = 0; m < M; ++m) { a0[m] = 0.0f; a1[m] = 0.0f; a2[m] = 0.0f; a3[m] = 0.0f; }

    #pragma clang loop unroll(disable)
    for (uint i = lane; i < k / 32u; i += simd_width) {
        const uint4 p0 = p0_b[i];
        const uint4 p1 = p1_b[i];
        const uint4 p2 = p2_b[i];
        const uint4 p3 = p3_b[i];
        const uint g = i >> 1;
        const uint b0_u = lane == leader ? as_type<uint>(m0[g]) : 0u;
        const uint b1_u = lane == leader ? as_type<uint>(m1[g]) : 0u;
        const uint b2_u = lane == leader ? as_type<uint>(m2[g]) : 0u;
        const uint b3_u = lane == leader ? as_type<uint>(m3[g]) : 0u;
        const float2 sb0 = float2(as_type<half2>(simd_shuffle(b0_u, leader)));
        const float2 sb1 = float2(as_type<half2>(simd_shuffle(b1_u, leader)));
        const float2 sb2 = float2(as_type<half2>(simd_shuffle(b2_u, leader)));
        const float2 sb3 = float2(as_type<half2>(simd_shuffle(b3_u, leader)));
        const float bias0 = fma(8.0f, sb0.x, sb0.y);
        const float bias1 = fma(8.0f, sb1.x, sb1.y);
        const float bias2 = fma(8.0f, sb2.x, sb2.y);
        const float bias3 = fma(8.0f, sb3.x, sb3.y);

        #pragma clang loop unroll(disable)
        for (uint word = 0u; word < 4u; ++word) {
            const uint u0 = (word == 0u) ? p0.x : ((word == 1u) ? p0.y : ((word == 2u) ? p0.z : p0.w));
            const uint u1 = (word == 0u) ? p1.x : ((word == 1u) ? p1.y : ((word == 2u) ? p1.z : p1.w));
            const uint u2 = (word == 0u) ? p2.x : ((word == 1u) ? p2.y : ((word == 2u) ? p2.z : p2.w));
            const uint u3 = (word == 0u) ? p3.x : ((word == 1u) ? p3.y : ((word == 2u) ? p3.z : p3.w));
            const ulong j = ulong(i * 8u + 2u * word);

            // Low 4 weights decoded ONCE in exact FP32, shared across all M tokens.
            {
                const float4 w0l = qsa_decode_lo4(u0, sb0.x, bias0);
                const float4 w1l = qsa_decode_lo4(u1, sb1.x, bias1);
                const float4 w2l = qsa_decode_lo4(u2, sb2.x, bias2);
                const float4 w3l = qsa_decode_lo4(u3, sb3.x, bias3);
                #pragma clang loop unroll(full)
                for (uint m = 0u; m < M; ++m) {
                    const float4 x0 = x4[ulong(m) * h4 + j];
                    a0[m] += dot(x0, w0l);
                    a1[m] += dot(x0, w1l);
                    a2[m] += dot(x0, w2l);
                    a3[m] += dot(x0, w3l);
                }
            }
            // High 4 weights decoded ONCE in exact FP32, shared across all M tokens.
            {
                const float4 w0h = qsa_decode_hi4(u0, sb0.x, bias0);
                const float4 w1h = qsa_decode_hi4(u1, sb1.x, bias1);
                const float4 w2h = qsa_decode_hi4(u2, sb2.x, bias2);
                const float4 w3h = qsa_decode_hi4(u3, sb3.x, bias3);
                #pragma clang loop unroll(full)
                for (uint m = 0u; m < M; ++m) {
                    const float4 x1 = x4[ulong(m) * h4 + j + 1ul];
                    a0[m] += dot(x1, w0h);
                    a1[m] += dot(x1, w1h);
                    a2[m] += dot(x1, w2h);
                    a3[m] += dot(x1, w3h);
                }
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint m = 0u; m < M; ++m) {
        const float y0 = simd_sum(a0[m]);
        const float y1 = simd_sum(a1[m]);
        const float y2 = simd_sum(a2[m]);
        const float y3 = simd_sum(a3[m]);
        if (lane < 4u) {
            const uint row = r0 + lane;
            if (row < total_rows) {
                const float v = lane == 0u ? y0 : (lane == 1u ? y1 : (lane == 2u ? y2 : y3));
                qsa_proj_store_row(row, tok_base + m, v, q_gate_dim, kv_dim, idx_qk_dim,
                                   q_gate_out, k_out, v_out, idx_qk_out);
            }
        }
    }
}

inline void qsa_store_batch8(uint row, uint tok_base, uint chunk,
                             thread const float vals[8],
                             uint q_gate_dim, uint kv_dim, uint idx_qk_dim,
                             device float* q_gate_out, device float* k_out,
                             device float* v_out, device float* idx_qk_out) {
    for (uint m = 0u; m < chunk; ++m) {
        qsa_proj_store_row(row, tok_base + m, vals[m], q_gate_dim, kv_dim, idx_qk_dim,
                           q_gate_out, k_out, v_out, idx_qk_out);
    }
}

// 4-row x M-token register-blocked Q4_G64 dot: reads each weight row EXACTLY ONCE across
// all M = 1..5 tokens and shares each float4 activation load across 4 output rows (4x less
// L1 activation traffic + 4-way weight MLP!).
template <uint M>
inline void qsa_q4_g64_dot4_batch_aligned(device const float* x_base, uint h_stride,
                                          device const uchar* w0, device const uchar* w1,
                                          device const uchar* w2, device const uchar* w3,
                                          uint k, uint lane,
                                          uint r0, uint total_rows, uint tok_base,
                                          uint q_gate_dim, uint kv_dim, uint idx_qk_dim,
                                          device float* q_gate_out, device float* k_out,
                                          device float* v_out, device float* idx_qk_out) {
    auto m0 = reinterpret_cast<device const half2*>(w0 + k / 2u);
    auto m1 = reinterpret_cast<device const half2*>(w1 + k / 2u);
    auto m2 = reinterpret_cast<device const half2*>(w2 + k / 2u);
    auto m3 = reinterpret_cast<device const half2*>(w3 + k / 2u);
    auto p0_b = reinterpret_cast<device const uint4*>(w0);
    auto p1_b = reinterpret_cast<device const uint4*>(w1);
    auto p2_b = reinterpret_cast<device const uint4*>(w2);
    auto p3_b = reinterpret_cast<device const uint4*>(w3);
    const uint leader = lane & ~1u;
    const ulong h4 = ulong(h_stride >> 2);
    auto x4 = reinterpret_cast<device const float4*>(x_base);

    float a0[M], a1[M], a2[M], a3[M];
    #pragma clang loop unroll(full)
    for (uint m = 0; m < M; ++m) { a0[m] = 0.0f; a1[m] = 0.0f; a2[m] = 0.0f; a3[m] = 0.0f; }

    for (uint i = lane; i < k / 32u; i += simd_width) {
        const uint4 p0 = p0_b[i];
        const uint4 p1 = p1_b[i];
        const uint4 p2 = p2_b[i];
        const uint4 p3 = p3_b[i];
        const uint g = i >> 1;
        const uint b0_u = lane == leader ? as_type<uint>(m0[g]) : 0u;
        const uint b1_u = lane == leader ? as_type<uint>(m1[g]) : 0u;
        const uint b2_u = lane == leader ? as_type<uint>(m2[g]) : 0u;
        const uint b3_u = lane == leader ? as_type<uint>(m3[g]) : 0u;
        const float2 sb0 = float2(as_type<half2>(simd_shuffle(b0_u, leader)));
        const float2 sb1 = float2(as_type<half2>(simd_shuffle(b1_u, leader)));
        const float2 sb2 = float2(as_type<half2>(simd_shuffle(b2_u, leader)));
        const float2 sb3 = float2(as_type<half2>(simd_shuffle(b3_u, leader)));
        const float bias0 = fma(8.0f, sb0.x, sb0.y);
        const float bias1 = fma(8.0f, sb1.x, sb1.y);
        const float bias2 = fma(8.0f, sb2.x, sb2.y);
        const float bias3 = fma(8.0f, sb3.x, sb3.y);

        #pragma clang loop unroll(full)
        for (uint word = 0; word < 4u; ++word) {
            const ulong j = ulong(i * 8u + 2u * word);

            // Low 4 elements of word: load x[0..M-1] ONCE, reuse across all 4 weight rows!
            {
                float4 xv[M];
                #pragma clang loop unroll(full)
                for (uint m = 0; m < M; ++m) xv[m] = x4[ulong(m) * h4 + j];
                const float4 w = qsa_decode_lo4(p0[word], sb0.x, bias0);
                #pragma clang loop unroll(full)
                for (uint m = 0; m < M; ++m) a0[m] += dot(xv[m], w);
                const float4 w_1 = qsa_decode_lo4(p1[word], sb1.x, bias1);
                #pragma clang loop unroll(full)
                for (uint m = 0; m < M; ++m) a1[m] += dot(xv[m], w_1);
                const float4 w_2 = qsa_decode_lo4(p2[word], sb2.x, bias2);
                #pragma clang loop unroll(full)
                for (uint m = 0; m < M; ++m) a2[m] += dot(xv[m], w_2);
                const float4 w_3 = qsa_decode_lo4(p3[word], sb3.x, bias3);
                #pragma clang loop unroll(full)
                for (uint m = 0; m < M; ++m) a3[m] += dot(xv[m], w_3);
            }

            // High 4 elements of word: load x[0..M-1] ONCE, reuse across all 4 weight rows!
            {
                float4 xv[M];
                #pragma clang loop unroll(full)
                for (uint m = 0; m < M; ++m) xv[m] = x4[ulong(m) * h4 + j + 1ul];
                const float4 w = qsa_decode_hi4(p0[word], sb0.x, bias0);
                #pragma clang loop unroll(full)
                for (uint m = 0; m < M; ++m) a0[m] += dot(xv[m], w);
                const float4 w_1 = qsa_decode_hi4(p1[word], sb1.x, bias1);
                #pragma clang loop unroll(full)
                for (uint m = 0; m < M; ++m) a1[m] += dot(xv[m], w_1);
                const float4 w_2 = qsa_decode_hi4(p2[word], sb2.x, bias2);
                #pragma clang loop unroll(full)
                for (uint m = 0; m < M; ++m) a2[m] += dot(xv[m], w_2);
                const float4 w_3 = qsa_decode_hi4(p3[word], sb3.x, bias3);
                #pragma clang loop unroll(full)
                for (uint m = 0; m < M; ++m) a3[m] += dot(xv[m], w_3);
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint m = 0; m < M; ++m) {
        const float y0 = simd_sum(a0[m]);
        const float y1 = simd_sum(a1[m]);
        const float y2 = simd_sum(a2[m]);
        const float y3 = simd_sum(a3[m]);
        if (lane < 4u) {
            const uint row = r0 + lane;
            if (row < total_rows) {
                const float v = lane == 0u ? y0 : (lane == 1u ? y1 : (lane == 2u ? y2 : y3));
                qsa_proj_store_row(row, tok_base + m, v, q_gate_dim, kv_dim, idx_qk_dim,
                                   q_gate_out, k_out, v_out, idx_qk_out);
            }
        }
    }
}

// A pair of output channels shares the same transposed activation loads.
// Keep the low/high dot products and SIMD reductions in the same order as
// the four-channel row-major projection for every verifier width.
struct PackedQsaPair {
    device const float4* input;
    device const uchar* w0;
    device const uchar* w1;
    uint lane, first, q_gate_dim, kv_dim, idx_qk_dim;
    device float* q_gate;
    device float* key;
    device float* value;
    device float* index;
};

template <uint M>
inline void qsa_project_packed_pair(PackedQsaPair pair) {
    constexpr uint hidden = 2048u;
    auto meta0 = reinterpret_cast<device const half2*>(pair.w0 + hidden / 2u);
    auto meta1 = reinterpret_cast<device const half2*>(pair.w1 + hidden / 2u);
    const uint leader = pair.lane & ~1u;
    float a0[M] = {}, a1[M] = {};
    for (uint i = pair.lane; i < hidden / 32u; i += simd_width) {
        const uint4 p0 = reinterpret_cast<device const uint4*>(pair.w0)[i];
        const uint4 p1 = reinterpret_cast<device const uint4*>(pair.w1)[i];
        const uint bits0 = pair.lane == leader ? as_type<uint>(meta0[i / 2u]) : 0u;
        const uint bits1 = pair.lane == leader ? as_type<uint>(meta1[i / 2u]) : 0u;
        const float2 sb0 = float2(as_type<half2>(simd_shuffle(bits0, leader)));
        const float2 sb1 = float2(as_type<half2>(simd_shuffle(bits1, leader)));
        const float bias0 = fma(8.0f, sb0.x, sb0.y);
        const float bias1 = fma(8.0f, sb1.x, sb1.y);
        #pragma clang loop unroll(full)
        for (uint word = 0; word < 4u; ++word) {
            const uint j = i * 8u + word * 2u;
            float4 x[M];
            #pragma clang loop unroll(full)
            for (uint m = 0; m < M; ++m) x[m] = pair.input[packed_projection_index(m, M, j)];
            const float4 lo0 = qsa_decode_lo4(p0[word], sb0.x, bias0);
            #pragma clang loop unroll(full)
            for (uint m = 0; m < M; ++m) a0[m] += dot(x[m], lo0);
            const float4 lo1 = qsa_decode_lo4(p1[word], sb1.x, bias1);
            #pragma clang loop unroll(full)
            for (uint m = 0; m < M; ++m) a1[m] += dot(x[m], lo1);

            #pragma clang loop unroll(full)
            for (uint m = 0; m < M; ++m) x[m] = pair.input[packed_projection_index(m, M, j + 1u)];
            const float4 hi0 = qsa_decode_hi4(p0[word], sb0.x, bias0);
            #pragma clang loop unroll(full)
            for (uint m = 0; m < M; ++m) a0[m] += dot(x[m], hi0);
            const float4 hi1 = qsa_decode_hi4(p1[word], sb1.x, bias1);
            #pragma clang loop unroll(full)
            for (uint m = 0; m < M; ++m) a1[m] += dot(x[m], hi1);
        }
    }
    #pragma clang loop unroll(full)
    for (uint m = 0; m < M; ++m) {
        const float y0 = simd_sum(a0[m]);
        const float y1 = simd_sum(a1[m]);
        if (pair.lane < 2u)
            qsa_proj_store_row(pair.first + pair.lane, m, pair.lane == 0u ? y0 : y1, pair.q_gate_dim,
                               pair.kv_dim, pair.idx_qk_dim, pair.q_gate, pair.key, pair.value, pair.index);
    }
}
} // namespace

// Single-sequence verifier. Each 128-thread group projects eight channels.
kernel void qsa_qkv_idx_proj_q4_g64_packed_kernel(
    constant QSAParams& p [[buffer(0)]],
    device const float4* packed [[buffer(1)]],
    device const uchar* w_q [[buffer(2)]],
    device const uchar* w_k [[buffer(3)]],
    device const uchar* w_v [[buffer(4)]],
    device const uchar* w_idx_qk [[buffer(5)]],
    device float* q_gate_out [[buffer(6)]],
    device float* k_out [[buffer(7)]],
    device float* v_out [[buffer(8)]],
    device float* idx_qk_out [[buffer(9)]],
    uint group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_count [[simdgroups_per_threadgroup]]) {
    if (p.batch_size != 1u || p.hidden_size != 2048u || p.head_dim != 256u) return;
    const uint q_gate = 2u * p.query_heads * p.head_dim;
    const uint kv = p.kv_heads * p.head_dim;
    const uint index = 5u * (p.head_dim / 2u);
    const uint first = (group * simd_count + sg) * 2u;
    if (first >= q_gate + 2u * kv + index) return;
    const uint stride = qsa_q4_g64_row_bytes(p.hidden_size);
    const PackedQsaPair pair{
        packed,
        qsa_proj_weight_row(first, q_gate, kv, stride, w_q, w_k, w_v, w_idx_qk),
        qsa_proj_weight_row(first + 1u, q_gate, kv, stride, w_q, w_k, w_v, w_idx_qk),
        lane, first, q_gate, kv, index, q_gate_out, k_out, v_out, idx_qk_out};
    switch (p.query_len) {
        case 2: qsa_project_packed_pair<2>(pair); break;
        case 3: qsa_project_packed_pair<3>(pair); break;
        case 4: qsa_project_packed_pair<4>(pair); break;
        case 5: qsa_project_packed_pair<5>(pair); break;
        case 6: qsa_project_packed_pair<6>(pair); break;
        case 7: qsa_project_packed_pair<7>(pair); break;
        case 8: qsa_project_packed_pair<8>(pair); break;
    }
}

// Batched Q4_G64 QKV + Indexer QK projection reading Q(8192)+K(512)+V(512)+Idx_QK(640)
// weights EXACTLY ONCE across all M = 1..8 tokens in registers using a 4-row x M-token
// register-blocked micro-kernel (4x less L1 activation traffic + 4-way weight MLP!).
// Tiles automatically in chunks of up to 8 if query_len > 8.
//
// Grid:        {ceil_div(q_gate_dim + 2*kv_dim + idx_qk_dim, 4 * simds), batch_size}
//              For Qwen4 (9856 total rows, B = 1):
//                TG {128} (4 SIMDs, 16 rows/TG, recommended): Grid {616, 1}
//                TG {256} (8 SIMDs, 32 rows/TG):              Grid {308, 1}
// Threadgroup: {128} (recommended) or {256} (full SIMD32 groups)
//
// Buffer ABI:
//   0: constant QSAParams& p        (batch_size, query_len=M, hidden_size=2048, query_heads=16, kv_heads=2, head_dim=256)
//   1: device const float* mixed_in [B, M, H]       FP32 in  ([M, 2048] for B=1)
//   2: device const uchar* w_q      [8192, 1152]    Q4_G64
//   3: device const uchar* w_k      [512,  1152]    Q4_G64
//   4: device const uchar* w_v      [512,  1152]    Q4_G64
//   5: device const uchar* w_idx_qk [640,  1152]    Q4_G64
//   6: device float* q_gate_out     [B, M, 8192]    FP32 out ([M, 8192] for B=1)
//   7: device float* k_out          [B, M, 512]     FP32 out ([M, 512]  for B=1)
//   8: device float* v_out          [B, M, 512]     FP32 out ([M, 512]  for B=1)
//   9: device float* idx_qk_out     [B, M, 640]     FP32 out ([M, 640]  for B=1)
kernel void qsa_qkv_idx_proj_q4_g64_batch_kernel(
    constant QSAParams& p [[buffer(0)]],
    device const float* mixed_in [[buffer(1)]],
    device const uchar* w_q [[buffer(2)]],
    device const uchar* w_k [[buffer(3)]],
    device const uchar* w_v [[buffer(4)]],
    device const uchar* w_idx_qk [[buffer(5)]],
    device float* q_gate_out [[buffer(6)]],
    device float* k_out [[buffer(7)]],
    device float* v_out [[buffer(8)]],
    device float* idx_qk_out [[buffer(9)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_count [[simdgroups_per_threadgroup]]) {
    const uint batch = group.y;
    const uint total_m = p.query_len;
    const uint h = p.hidden_size;
    if (batch >= p.batch_size || total_m == 0 || h == 0 || h % 64u != 0 ||
        p.head_dim == 0 || (p.head_dim & 1u) != 0)
        return;

    const uint q_gate_dim = 2u * p.query_heads * p.head_dim;
    const uint kv_dim = p.kv_heads * p.head_dim;
    const uint idx_qk_dim = 5u * (p.head_dim / 2u);
    const uint total_rows = q_gate_dim + 2u * kv_dim + idx_qk_dim;

    const uint r0 = (group.x * simd_count + sg) * 4u;
    if (r0 >= total_rows) return;

    const uint stride = qsa_q4_g64_row_bytes(h);
    device const uchar* w0 = qsa_proj_weight_row(r0, q_gate_dim, kv_dim, stride, w_q, w_k, w_v, w_idx_qk);
    device const uchar* w1 = (r0 + 1u < total_rows) ? qsa_proj_weight_row(r0 + 1u, q_gate_dim, kv_dim, stride, w_q, w_k, w_v, w_idx_qk) : w0;
    device const uchar* w2 = (r0 + 2u < total_rows) ? qsa_proj_weight_row(r0 + 2u, q_gate_dim, kv_dim, stride, w_q, w_k, w_v, w_idx_qk) : w0;
    device const uchar* w3 = (r0 + 3u < total_rows) ? qsa_proj_weight_row(r0 + 3u, q_gate_dim, kv_dim, stride, w_q, w_k, w_v, w_idx_qk) : w0;

    const uint batch_token_base = batch * total_m;
    const bool w_aligned16 = ((stride | reinterpret_cast<ulong>(w0) | reinterpret_cast<ulong>(w1) |
                               reinterpret_cast<ulong>(w2) | reinterpret_cast<ulong>(w3)) & 15ul) == 0ul;

    for (uint m_off = 0; m_off < total_m; ) {
        const uint chunk = min(total_m - m_off, 8u);
        const uint tok_base = batch_token_base + m_off;
        device const float* x_base = mixed_in + ulong(tok_base) * h;
        const bool aligned16 = w_aligned16 && ((reinterpret_cast<ulong>(x_base) & 15ul) == 0ul);

        if (aligned16) {
            switch (chunk) {
                case 1:
                    qsa_q4_g64_dot4_batch_aligned<1>(x_base, h, w0, w1, w2, w3, h, lane, r0, total_rows, tok_base,
                                                     q_gate_dim, kv_dim, idx_qk_dim, q_gate_out, k_out, v_out, idx_qk_out);
                    break;
                case 2:
                    qsa_q4_g64_dot4_batch_aligned<2>(x_base, h, w0, w1, w2, w3, h, lane, r0, total_rows, tok_base,
                                                     q_gate_dim, kv_dim, idx_qk_dim, q_gate_out, k_out, v_out, idx_qk_out);
                    break;
                case 3:
                    qsa_q4_g64_dot4_batch_aligned<3>(x_base, h, w0, w1, w2, w3, h, lane, r0, total_rows, tok_base,
                                                     q_gate_dim, kv_dim, idx_qk_dim, q_gate_out, k_out, v_out, idx_qk_out);
                    break;
                case 4:
                    qsa_q4_g64_dot4_batch_aligned<4>(x_base, h, w0, w1, w2, w3, h, lane, r0, total_rows, tok_base,
                                                     q_gate_dim, kv_dim, idx_qk_dim, q_gate_out, k_out, v_out, idx_qk_out);
                    break;
                case 5:
                    qsa_q4_g64_dot4_batch_aligned<5>(x_base, h, w0, w1, w2, w3, h, lane, r0, total_rows, tok_base,
                                                     q_gate_dim, kv_dim, idx_qk_dim, q_gate_out, k_out, v_out, idx_qk_out);
                    break;
                case 6:
                    qsa_q4_g64_dot4_batch_aligned_h<6>(x_base, h, w0, w1, w2, w3, h, lane, r0, total_rows, tok_base,
                                                       q_gate_dim, kv_dim, idx_qk_dim, q_gate_out, k_out, v_out, idx_qk_out);
                    break;
                case 7:
                    qsa_q4_g64_dot4_batch_aligned_h<7>(x_base, h, w0, w1, w2, w3, h, lane, r0, total_rows, tok_base,
                                                       q_gate_dim, kv_dim, idx_qk_dim, q_gate_out, k_out, v_out, idx_qk_out);
                    break;
                default:
                    qsa_q4_g64_dot4_batch_aligned_h<8>(x_base, h, w0, w1, w2, w3, h, lane, r0, total_rows, tok_base,
                                                       q_gate_dim, kv_dim, idx_qk_dim, q_gate_out, k_out, v_out, idx_qk_out);
                    break;
            }
        } else {
            for (uint d = 0; d < 4u && r0 + d < total_rows; ++d) {
                device const uchar* wd = d == 0u ? w0 : (d == 1u ? w1 : (d == 2u ? w2 : w3));
                auto meta = reinterpret_cast<device const half2*>(wd + h / 2u);
                auto pw = reinterpret_cast<device const uint*>(wd);
                float a[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                for (uint i = lane; i < h / 8u; i += simd_width) {
                    const float2 sb = float2(meta[i >> 3]);
                    const float b8 = fma(8.0f, sb.x, sb.y);
                    const float4 w_lo = qsa_decode_lo4(pw[i], sb.x, b8);
                    const float4 w_hi = qsa_decode_hi4(pw[i], sb.x, b8);
                    const uint j = i * 2u;
                    for (uint m = 0u; m < chunk; ++m) {
                        auto xv = reinterpret_cast<device const packed_float4*>(x_base + ulong(m) * h);
                        a[m] += dot(float4(xv[j]), w_lo) + dot(float4(xv[j + 1u]), w_hi);
                    }
                }
                float y[8];
                for (uint m = 0u; m < chunk; ++m) y[m] = simd_sum(a[m]);
                if (lane == 0) {
                    qsa_store_batch8(r0 + d, tok_base, chunk, y,
                                     q_gate_dim, kv_dim, idx_qk_dim, q_gate_out, k_out, v_out, idx_qk_out);
                }
            }
        }
        m_off += chunk;
    }
}

// Batched decode norm + on-GPU partial RoPE + KV cache + 4-slot Indexer ring snapshot/update
// + inline group compression across M = 1..8 consecutive tokens at step.pos .. step.pos + M - 1.
// Head 18 snapshots pre-step raw_keys_ring[0..group_size-1] into raw_keys_backup[0..group_size-1]
// BEFORE updating AND records each token's raw K + cos/sin into raw_keys_backup[group_size + m]
// so qsa_ring_rollback_kernel can restore any partial acceptance (0 <= accepted < M) in < 1 us
// without keeping per-layer projected_iqk scratch alive.
//
// Grid:        {19, B}   ({19, 1} for decode: 0..15 = Q heads, 16..17 = K+V heads, 18 = Indexer)
// Threadgroup: {256}     (8 SIMD32 groups)
//
// Buffer ABI:
//   0: constant DecodeStepState& step     (pos, query_tokens=M, group_size=4, rope_theta, rms_eps, rotary_dim=64, head_dim=256, kv_capacity, group_capacity)
//   1: device const float* projected_qg   [B, M, 16, 2, 256] FP32 ([B*M, 8192]: Q then gate per head)
//   2: device const float* projected_k    [B, M, 2, 256]     FP32 ([B*M, 512])
//   3: device const float* projected_v    [B, M, 2, 256]     FP32 ([B*M, 512])
//   4: device const float* projected_iqk  [B, M, 5, 128]     FP32 ([B*M, 640]: 4 idx Q heads then 1 idx K head)
//   5: device const half* q_norm          [256] FP16
//   6: device const half* k_norm          [256] FP16
//   7: device const half* idx_q_norm      [128] FP16
//   8: device const half* idx_k_norm      [128] FP16
//   9: device half* query_out             [B, M, 16, 256] FP16 out
//  10: device half* gate_out              [B, M, 16, 256] FP16 out (unactivated gate logits)
//  11: device half* key_cache             [B, kv_capacity, 2, 256] FP16 in/out (writes slots pos .. pos+M-1)
//  12: device half* value_cache           [B, kv_capacity, 2, 256] FP16 in/out (writes slots pos .. pos+M-1)
//  13: device half* idx_query_out         [B, M, 4, 128] FP16 out
//  14: device half* raw_keys_ring         [B, group_size, 128 + 2*rotary_dim] FP16 in/out ([B, 4, 256] = 2 KiB/layer)
//  15: device half* compressed_keys       [B, group_capacity, 128] FP16 in/out
//  16: device half* raw_keys_backup       [B, group_size + M, 128 + 2*rotary_dim] FP16 out (slots 0..gs-1: pre-step ring snapshot; slots gs..gs+M-1: staged raw keys for rollback)
kernel void qsa_norm_rope_cache_batch_kernel(
    constant DecodeStepState& step [[buffer(0)]],
    device const float* projected_qg [[buffer(1)]],
    device const float* projected_k [[buffer(2)]],
    device const float* projected_v [[buffer(3)]],
    device const float* projected_iqk [[buffer(4)]],
    device const half* q_norm [[buffer(5)]],
    device const half* k_norm [[buffer(6)]],
    device const half* idx_q_norm [[buffer(7)]],
    device const half* idx_k_norm [[buffer(8)]],
    device half* query_out [[buffer(9)]],
    device half* gate_out [[buffer(10)]],
    device half* key_cache [[buffer(11)]],
    device half* value_cache [[buffer(12)]],
    device half* idx_query_out [[buffer(13)]],
    device half* raw_keys_ring [[buffer(14)]],
    device half* compressed_keys [[buffer(15)]],
    device half* raw_keys_backup [[buffer(16)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint q_heads = 16, kv_heads = 2, idx_q_heads = 4;
    const uint d = step.head_dim, r = step.rotary_dim, gs = step.group_size;
    const uint idx_d = d / 2u, pairs = r / 2u;
    const uint M = step.query_tokens;
    const uint pos0 = step.pos, batch = group.y;
    if (group.x >= q_heads + kv_heads + 1u || M == 0 || !valid_head_width(d, r) ||
        idx_d == 0 || idx_d > 128u || gs == 0 || pos0 + M > step.kv_capacity)
        return;

    threadgroup float cos_tg[max_head_dim / 2];
    threadgroup float sin_tg[max_head_dim / 2];
    threadgroup float partial0[simds];
    threadgroup float partial1[simds];

    // Precompute RoPE frequency denominator once per TG (matches float(pos) / pow(...) bit-for-bit).
    const float freq_denom = tid < pairs ? pow(step.rope_theta, float(tid) / float(pairs)) : 1.0f;

    if (group.x < q_heads) {
        // Heads 0..15: Q norm + RoPE(pos + m) + gate store for all M tokens.
        for (uint m = 0; m < M; ++m) {
            const uint pos_m = pos0 + m;
            if (tid < pairs) {
                float c;
                const float s = sincos(float(pos_m) / freq_denom, c);
                cos_tg[tid] = c;
                sin_tg[tid] = s;
            }
            const ulong row = ulong(batch) * M + m;
            const ulong off = (row * q_heads + group.x) * d;
            device const float* qg = projected_qg + 2ul * off;
            if (tid < d) gate_out[off + tid] = half(qg[d + tid]);
            const float x = tid < d ? qg[tid] : 0.0f;
            const float ss = simd_sum(x * x);
            if (lane == 0) partial0[sg] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < d) {
                const float sum = ((partial0[0] + partial0[1]) + (partial0[2] + partial0[3])) +
                                  ((partial0[4] + partial0[5]) + (partial0[6] + partial0[7]));
                const float inv = rsqrt(sum / float(d) + step.rms_eps);
                float y = (x * inv) * (1.0f + float(q_norm[tid]));
                if (tid < r) {
                    const bool lo = tid < pairs;
                    const uint p_idx = lo ? tid : tid - pairs;
                    const uint mate = lo ? tid + pairs : tid - pairs;
                    const float rotated = (qg[mate] * inv) * (1.0f + float(q_norm[mate]));
                    y = y * cos_tg[p_idx] + (lo ? -rotated : rotated) * sin_tg[p_idx];
                }
                query_out[off + tid] = half(y);
            }
            if (m + 1u < M) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    if (group.x < q_heads + kv_heads) {
        // Heads 16..17: K norm + RoPE(pos + m) + K/V cache writes at pos + m for all M tokens.
        const uint kh = group.x - q_heads;
        for (uint m = 0; m < M; ++m) {
            const uint pos_m = pos0 + m;
            if (tid < pairs) {
                float c;
                const float s = sincos(float(pos_m) / freq_denom, c);
                cos_tg[tid] = c;
                sin_tg[tid] = s;
            }
            const ulong row = ulong(batch) * M + m;
            const ulong src_off = (row * kv_heads + kh) * d;
            const ulong dst_off = ((ulong(batch) * step.kv_capacity + pos_m) * kv_heads + kh) * d;
            if (tid < d) value_cache[dst_off + tid] = half(projected_v[src_off + tid]);
            device const float* ks = projected_k + src_off;
            const float x = tid < d ? ks[tid] : 0.0f;
            const float ss = simd_sum(x * x);
            if (lane == 0) partial0[sg] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < d) {
                const float sum = ((partial0[0] + partial0[1]) + (partial0[2] + partial0[3])) +
                                  ((partial0[4] + partial0[5]) + (partial0[6] + partial0[7]));
                const float inv = rsqrt(sum / float(d) + step.rms_eps);
                float y = (x * inv) * (1.0f + float(k_norm[tid]));
                if (tid < r) {
                    const bool lo = tid < pairs;
                    const uint p_idx = lo ? tid : tid - pairs;
                    const uint mate = lo ? tid + pairs : tid - pairs;
                    const float rotated = (ks[mate] * inv) * (1.0f + float(k_norm[mate]));
                    y = y * cos_tg[p_idx] + (lo ? -rotated : rotated) * sin_tg[p_idx];
                }
                key_cache[dst_off + tid] = half(y);
            }
            if (m + 1u < M) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    // Head 18: Snapshot raw_keys_ring -> raw_keys_backup, then process M tokens sequentially.
    const uint raw_stride = idx_d + 2u * r;
    device half* ring_base = raw_keys_ring + ulong(batch) * gs * raw_stride;
    device half* backup_base = raw_keys_backup + ulong(batch) * (gs + M) * raw_stride;
    const bool use_ring_tg = (gs <= 4u) && (raw_stride <= 256u);
    threadgroup half ring_tg[4][256];
    threadgroup float k_mean[128];
    threadgroup float k_partial[4];

    // Snapshot pre-step ring slots [0..gs-1] BEFORE any writes.
    for (uint s = 0; s < gs; ++s) {
        for (uint i = tid; i < raw_stride; i += group_threads) {
            const half v = ring_base[ulong(s) * raw_stride + i];
            backup_base[ulong(s) * raw_stride + i] = v;
            if (use_ring_tg) ring_tg[s][i] = v;
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    const uint half_id = tid / 128u;      // 0 or 1
    const uint sub_tid = tid % 128u;      // 0..127
    const uint sub_sg_base = half_id * 4u;

    for (uint m = 0; m < M; ++m) {
        const uint pos_m = pos0 + m;
        if (tid < pairs) {
            float c;
            const float s = sincos(float(pos_m) / freq_denom, c);
            cos_tg[tid] = c;
            sin_tg[tid] = s;
        }

        const ulong row = ulong(batch) * M + m;
        device const float* idx_src = projected_iqk + row * (idx_q_heads + 1u) * idx_d;

        // Pass 0: Indexer Q heads 0 and 1 in parallel (also publishes cos_tg/sin_tg).
        {
            const uint h = half_id;
            device const float* qh = idx_src + ulong(h) * idx_d;
            const float x = sub_tid < idx_d ? qh[sub_tid] : 0.0f;
            const float ss = simd_sum(x * x);
            if (lane == 0) partial0[sg] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sub_tid < idx_d) {
                const float sum = (partial0[sub_sg_base + 0] + partial0[sub_sg_base + 1]) +
                                  (partial0[sub_sg_base + 2] + partial0[sub_sg_base + 3]);
                const float inv = rsqrt(sum / float(idx_d) + step.rms_eps);
                float y = (x * inv) * (1.0f + float(idx_q_norm[sub_tid]));
                if (sub_tid < r) {
                    const bool lo = sub_tid < pairs;
                    const uint p_idx = lo ? sub_tid : sub_tid - pairs;
                    const uint mate = lo ? sub_tid + pairs : sub_tid - pairs;
                    const float rotated = (qh[mate] * inv) * (1.0f + float(idx_q_norm[mate]));
                    y = y * cos_tg[p_idx] + (lo ? -rotated : rotated) * sin_tg[p_idx];
                }
                idx_query_out[(row * idx_q_heads + h) * idx_d + sub_tid] = half(y);
            }
        }

        // Pass 1: Indexer Q heads 2 and 3 in parallel.
        {
            const uint h = 2u + half_id;
            device const float* qh = idx_src + ulong(h) * idx_d;
            const float x = sub_tid < idx_d ? qh[sub_tid] : 0.0f;
            const float ss = simd_sum(x * x);
            if (lane == 0) partial1[sg] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sub_tid < idx_d) {
                const float sum = (partial1[sub_sg_base + 0] + partial1[sub_sg_base + 1]) +
                                  (partial1[sub_sg_base + 2] + partial1[sub_sg_base + 3]);
                const float inv = rsqrt(sum / float(idx_d) + step.rms_eps);
                float y = (x * inv) * (1.0f + float(idx_q_norm[sub_tid]));
                if (sub_tid < r) {
                    const bool lo = sub_tid < pairs;
                    const uint p_idx = lo ? sub_tid : sub_tid - pairs;
                    const uint mate = lo ? sub_tid + pairs : sub_tid - pairs;
                    const float rotated = (qh[mate] * inv) * (1.0f + float(idx_q_norm[mate]));
                    y = y * cos_tg[p_idx] + (lo ? -rotated : rotated) * sin_tg[p_idx];
                }
                idx_query_out[(row * idx_q_heads + h) * idx_d + sub_tid] = half(y);
            }
        }

        // Write raw Indexer K[m] + cos/sin to ring slot (pos_m % gs) AND backup slot (gs + m).
        const uint slot = pos_m % gs;
        device half* ring_slot = ring_base + ulong(slot) * raw_stride;
        device half* backup_m = backup_base + ulong(gs + m) * raw_stride;
        device const float* k_src = idx_src + idx_q_heads * idx_d;

        const half k_cur_half = tid < idx_d ? half(k_src[tid]) : half(0.0h);
        if (tid < idx_d) {
            ring_slot[tid] = k_cur_half;
            backup_m[tid] = k_cur_half;
            if (use_ring_tg) ring_tg[slot][tid] = k_cur_half;
        }
        if (tid < r) {
            const uint p_idx = tid < pairs ? tid : tid - pairs;
            const half ch = half(cos_tg[p_idx]);
            const half sh = half(sin_tg[p_idx]);
            ring_slot[idx_d + tid] = ch;
            ring_slot[idx_d + r + tid] = sh;
            backup_m[idx_d + tid] = ch;
            backup_m[idx_d + r + tid] = sh;
            if (use_ring_tg) {
                ring_tg[slot][idx_d + tid] = ch;
                ring_tg[slot][idx_d + r + tid] = sh;
            }
        }

        // Inline group compression whenever (pos_m + 1) % gs == 0 (uniform across TG).
        if ((pos_m + 1u) % gs == 0u) {
            const uint g = pos_m / gs;
            if (g < step.group_capacity) {
                if (!use_ring_tg) threadgroup_barrier(mem_flags::mem_device);
                float mean_val = 0.0f;
                if (tid < idx_d) {
                    float sum = float(k_cur_half);
                    for (uint j = 0; j + 1u < gs; ++j) {
                        sum += float(use_ring_tg ? ring_tg[j][tid] : ring_base[ulong(j) * raw_stride + tid]);
                    }
                    mean_val = sum / float(gs);
                    k_mean[tid] = mean_val;
                }
                const float k_ss = simd_sum(mean_val * mean_val);
                if (tid < 128u && lane == 0) k_partial[sg] = k_ss;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < idx_d) {
                    const float sum = (k_partial[0] + k_partial[1]) + (k_partial[2] + k_partial[3]);
                    const float inv = rsqrt(sum / float(idx_d) + step.rms_eps);
                    float y = (k_mean[tid] * inv) * (1.0f + float(idx_k_norm[tid]));
                    if (tid < r) {
                        const bool lo = tid < pairs;
                        const uint mate = lo ? tid + pairs : tid - pairs;
                        const float rotated = (k_mean[mate] * inv) * (1.0f + float(idx_k_norm[mate]));
                        float c, s;
                        if (use_ring_tg) {
                            c = float(ring_tg[0][idx_d + tid]);
                            s = float(ring_tg[0][idx_d + r + tid]);
                        } else if (gs == 1u) {
                            const uint p_idx = lo ? tid : tid - pairs;
                            c = float(half(cos_tg[p_idx]));
                            s = float(half(sin_tg[p_idx]));
                        } else {
                            c = float(ring_base[idx_d + tid]);
                            s = float(ring_base[idx_d + r + tid]);
                        }
                        y = y * c + (lo ? -rotated : rotated) * s;
                    }
                    compressed_keys[(ulong(batch) * step.group_capacity + g) * idx_d + tid] = half(y);
                }
            }
        }
        if (m + 1u < M) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Restores raw_keys_ring on partial acceptance (0 <= accepted < M) by restoring pre-step
// raw_keys_backup[0..gs-1] and replaying the accepted tokens' staged raw keys from
// raw_keys_backup[gs .. gs + accepted - 1]. Compressed keys and KV cache slots past
// step.pos + accepted are simply overwritten on subsequent steps after rewinding pos.
//
// Grid:        {B}    ({1} per QSA layer for decode)
// Threadgroup: {256}  (1 thread per element of raw_stride = 128 + 2*64 = 256)
//
// Buffer ABI:
//   0: constant DecodeStepState& step     (pre-step pos, query_tokens=M, group_size=4, rotary_dim=64, head_dim=256)
//   1: device const half* raw_keys_backup [B, group_size + M, 128 + 2*rotary_dim] FP16 in
//   2: device half* raw_keys_ring         [B, group_size,     128 + 2*rotary_dim] FP16 out
//   3: constant uint& accepted            number of accepted tokens (0 <= accepted <= M)
kernel void qsa_ring_rollback_kernel(
    constant DecodeStepState& step [[buffer(0)]],
    device const half* raw_keys_backup [[buffer(1)]],
    device half* raw_keys_ring [[buffer(2)]],
    constant uint& accepted [[buffer(3)]],
    uint batch [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint gs = step.group_size;
    const uint M = step.query_tokens;
    const uint idx_d = step.head_dim / 2u;
    const uint raw_stride = idx_d + 2u * step.rotary_dim;
    if (gs == 0 || M == 0 || raw_stride == 0) return;

    const uint acc = min(accepted, M);
    device const half* backup_base = raw_keys_backup + ulong(batch) * (gs + M) * raw_stride;
    device half* ring_base = raw_keys_ring + ulong(batch) * gs * raw_stride;

    for (uint s = 0; s < gs; ++s) {
        uint src_slot = s;
        for (uint m = 0; m < acc; ++m) {
            if (((step.pos + m) % gs) == s) src_slot = gs + m;
        }
        for (uint i = tid; i < raw_stride; i += group_threads) {
            ring_base[ulong(s) * raw_stride + i] = backup_base[ulong(src_slot) * raw_stride + i];
        }
    }
}

// Batched M = 1..8 decode indexer scorer (group.y = m, strictly causal kv_len_m = step.pos + m + 1).
// Fast-exits per token whenever complete_m <= token_budget / group_size (kv_len_m <= 2051).
//
// Grid:        {num_tgs, M, B}  (e.g. {64, M, 1} for decode; group.y = m in 0..M-1)
// Threadgroup: {256}            (8 SIMD32 groups; 1 compressed group per SIMD per iteration)
//
// Buffer ABI:
//   0: constant DecodeStepState& step     (pos, query_tokens=M, group_size, token_budget, score_scale, head_dim, group_capacity)
//   1: device const half* idx_query       [B, M, 4, 128] FP16
//   2: device const half* compressed_keys [B, group_capacity, 128] FP16
//   3: device float* scores_out           [B, M, group_capacity] FP32 out (writes [0..complete_m) per token m)
kernel void qsa_indexer_score_batch_kernel(
    constant DecodeStepState& step [[buffer(0)]],
    device const half* idx_query [[buffer(1)]],
    device const half* compressed_keys [[buffer(2)]],
    device float* scores_out [[buffer(3)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint3 num_groups [[threadgroups_per_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint m = group.y, batch = group.z;
    const uint M = step.query_tokens;
    const uint gs = step.group_size;
    if (m >= M || gs == 0) return;

    const uint kv_len_m = step.pos + m + 1u;
    const uint group_budget = step.token_budget / gs;
    const uint cap = step.group_capacity > 0 ? step.group_capacity : (kv_len_m / gs);
    const uint g_count = min(kv_len_m / gs, cap);
    if (group_budget == 0 || g_count <= group_budget) return;

    const ulong row = ulong(batch) * M + m;
    const uint idx_d = step.head_dim / 2u;
    const uint stride_g = num_groups.x * simds;
    device float* dst = scores_out + row * cap;

    if (idx_d == 128u) {
        auto q4 = reinterpret_cast<device const half4*>(idx_query + row * 4ul * 128ul);
        auto k4_base = reinterpret_cast<device const half4*>(compressed_keys + ulong(batch) * cap * 128ul);
        const float4 q0 = float4(q4[0 * 32 + lane]);
        const float4 q1 = float4(q4[1 * 32 + lane]);
        const float4 q2 = float4(q4[2 * 32 + lane]);
        const float4 q3 = float4(q4[3 * 32 + lane]);
        for (uint g = group.x * simds + sg; g < g_count; g += stride_g) {
            const float4 kv = float4(k4_base[ulong(g) * 32ul + lane]);
            const float s0 = max(simd_sum(dot(q0, kv)), 0.0f);
            const float s1 = max(simd_sum(dot(q1, kv)), 0.0f);
            const float s2 = max(simd_sum(dot(q2, kv)), 0.0f);
            const float s3 = max(simd_sum(dot(q3, kv)), 0.0f);
            if (lane == 0) dst[g] = ((s0 + s1) + (s2 + s3)) * step.score_scale;
        }
        return;
    }

    device const half* q = idx_query + row * 4ul * idx_d;
    device const half* k_base = compressed_keys + ulong(batch) * cap * idx_d;
    for (uint g = group.x * simds + sg; g < g_count; g += stride_g) {
        device const half* k = k_base + ulong(g) * idx_d;
        float score = 0.0f;
        for (uint h = 0; h < 4u; ++h) {
            float dsum = 0.0f;
            for (uint i = lane; i < idx_d; i += simd_width)
                dsum = fma(float(q[h * idx_d + i]), float(k[i]), dsum);
            score += max(simd_sum(dsum), 0.0f);
        }
        if (lane == 0) dst[g] = score * step.score_scale;
    }
}

// Batched M = 1..8 parallel 256-thread exact Top-512 group selection + O(1) physical index expansion.
// Uses group.y = m with strictly causal kv_len_m = step.pos + m + 1; fast-exits per token when
// kv_len_m <= 2051 (complete_m <= token_budget / group_size).
//
// Grid:        {B, M}  ({1, M} for decode; group.x = batch, group.y = m in 0..M-1)
// Threadgroup: {256}   (8 SIMD32 groups)
//
// Buffer ABI:
//   0: constant DecodeStepState& step  (pos, query_tokens=M, group_size, token_budget, group_capacity)
//   1: device const float* scores      [B, M, group_capacity] FP32 (reads [0..complete_m) per token m)
//   2: device int* selected_out        [B, M, token_budget + group_size - 1] int32 physical KV indices (-1 padded)
kernel void qsa_indexer_topk_batch_kernel(
    constant DecodeStepState& step [[buffer(0)]],
    device const float* scores [[buffer(1)]],
    device int* selected_out [[buffer(2)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint batch = group.x, m = group.y;
    const uint M = step.query_tokens;
    const uint gs = step.group_size;
    if (m >= M || gs == 0) return;

    const uint kv_len_m = step.pos + m + 1u;
    const uint group_budget = step.token_budget / gs;
    const uint cap = step.group_capacity > 0 ? step.group_capacity : (kv_len_m / gs);
    const uint g_count = min(kv_len_m / gs, cap);
    if (group_budget == 0 || group_budget > max_topk_groups || g_count <= group_budget) return;

    const uint take = group_budget;
    const ulong row = ulong(batch) * M + m;
    device const float* s = scores + row * cap;

    threadgroup atomic_uint hist[256];
    threadgroup uint sg_totals[simds];
    threadgroup uint tg_next_bucket;
    threadgroup uint tg_next_remaining;
    threadgroup uint tg_bucket_count;

    uint prefix = 0u;
    uint prefix_mask = 0u;
    uint remaining = take;
    uint bucket_count = g_count;

    for (uint pass = 0; pass < 4u; ++pass) {
        const uint shift = 24u - pass * 8u;
        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint g = tid; g < g_count; g += group_threads) {
            const uint key = float_to_ordered_u32(s[g]);
            if ((key & prefix_mask) == prefix) {
                const uint bucket = (key >> shift) & 0xffu;
                atomic_fetch_add_explicit(&hist[bucket], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint bucket_id = 255u - tid;
        const uint c = atomic_load_explicit(&hist[bucket_id], memory_order_relaxed);
        const uint incl = tg_prefix_inclusive_sum(c, sg_totals, sg, lane);
        const uint excl = incl - c;
        if (excl < remaining && incl >= remaining) {
            tg_next_bucket = bucket_id;
            tg_next_remaining = remaining - excl;
            tg_bucket_count = c;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        prefix |= (tg_next_bucket << shift);
        prefix_mask |= (0xffu << shift);
        remaining = tg_next_remaining;
        bucket_count = tg_bucket_count;
        // Every member of this prefix qualifies. Lower radix digits cannot change membership.
        if (bucket_count == remaining) break;
    }

    const uint threshold = prefix;
    const uint need_eq = remaining;
    const uint gt_slots = take - need_eq;

    threadgroup ScoredGroup top[max_topk_groups];
    threadgroup atomic_uint gt_count;
    threadgroup uint tg_chunk_eq;
    if (tid == 0) atomic_store_explicit(&gt_count, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (bucket_count == need_eq) {
        for (uint g = tid; g < g_count; g += group_threads) {
            const float sc = s[g];
            const uint key = float_to_ordered_u32(sc);
            if (key >= threshold) {
                const uint idx = atomic_fetch_add_explicit(&gt_count, 1u, memory_order_relaxed);
                if (idx < take) top[idx] = {key, g};
            }
        }
    } else {
        uint eq_taken = 0u;
        for (uint base = 0; base < g_count; base += group_threads) {
            const uint g = base + tid;
            const float sc = g < g_count ? s[g] : -INFINITY;
            const uint key = g < g_count ? float_to_ordered_u32(sc) : 0u;
            if (g < g_count && key > threshold) {
                const uint idx = atomic_fetch_add_explicit(&gt_count, 1u, memory_order_relaxed);
                if (idx < gt_slots) top[idx] = {key, g};
            }
            if (eq_taken < need_eq) {
                const uint is_eq = (g < g_count && key == threshold) ? 1u : 0u;
                const uint incl = tg_prefix_inclusive_sum(is_eq, sg_totals, sg, lane);
                if (is_eq != 0u) {
                    const uint rank = eq_taken + incl - 1u;
                    if (rank < need_eq) top[gt_slots + rank] = {key, g};
                }
                if (tid == group_threads - 1u) tg_chunk_eq = incl;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                eq_taken += tg_chunk_eq;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    for (uint i = take + tid; i < max_topk_groups; i += group_threads) {
        top[i] = {0u, ~0u};
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 2u; k <= max_topk_groups; k <<= 1) {
        for (uint j = k >> 1; j > 0; j >>= 1) {
            const uint low_mask = j - 1u;
            const uint ix0 = ((tid & ~low_mask) << 1) | (tid & low_mask);
            const uint ix1 = ix0 + j;
            const bool want_best_first = (ix0 & k) == 0u;
            const ScoredGroup a = top[ix0];
            const ScoredGroup b = top[ix1];
            const bool do_swap = want_best_first ? better_group(b, a) : better_group(a, b);
            if (do_swap) {
                top[ix0] = b;
                top[ix1] = a;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint width = step.token_budget + (gs - 1u);
    const uint tail_len_m = kv_len_m - g_count * gs;
    device int* dst = selected_out + row * width;
    for (uint i = tid; i < width; i += group_threads) {
        int pos = -1;
        if (i < take * gs) {
            pos = int(top[i / gs].group * gs + (i % gs));
        } else if (i >= step.token_budget) {
            const uint tail_off = i - step.token_budget;
            if (tail_off < tail_len_m) {
                const uint p = g_count * gs + tail_off;
                if (p < kv_len_m) pos = int(p);
            }
        }
        dst[i] = pos;
    }
}

// Batched M = 1..8 Split-KV 4-way GQA-Grouped FlashDecoding sparse attention.
// Strictly causal per token: group.z = batch * M + m (equals m for B=1), attending ONLY to
// [0 .. step.pos + m] (kv_len_m = step.pos + m + 1), automatically selecting the identity fast
// path per token when complete_m <= token_budget / group_size (kv_len_m <= 2051).
// Pair with qsa_sparse_attn_combine_batch_kernel.
//
// Grid:        {4, P, B * M}  ({4, P, M} for B=1; recommended P = 8 or 16; group.z = m in 0..M-1)
// Threadgroup: {256}          (8 SIMD32 groups; each SIMD processes 4 KV tokens per 32-token tile)
//
// Buffer ABI:
//   0: constant DecodeStepState& step  (pos, query_tokens=M, group_size, token_budget, softmax_scale, head_dim=256, kv_capacity)
//   1: device const half* query        [B, M, 16, 256] FP16
//   2: device const half* key_cache    [B, kv_capacity, 2, 256] FP16
//   3: device const half* value_cache  [B, kv_capacity, 2, 256] FP16
//   4: device const int* selected      [B, M, token_budget + group_size - 1] int32 (unused when kv_len_m <= 2051; bind dummy)
//   5: device float* partial_o         [B, M, 16, P, 256] FP32 out
//   6: device float2* partial_ml       [B, M, 16, P] float2 out ({max_logit, sum_exp})
kernel void qsa_sparse_attn_flash_batch_kernel(
    constant DecodeStepState& step [[buffer(0)]],
    device const half* query [[buffer(1)]],
    device const half* key_cache [[buffer(2)]],
    device const half* value_cache [[buffer(3)]],
    device const int* selected [[buffer(4)]],
    device float* partial_o [[buffer(5)]],
    device float2* partial_ml [[buffer(6)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint3 num_groups [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint q_heads = 16, kv_heads = 2, q_per_tg = 4;
    const uint d = step.head_dim;
    const uint M = step.query_tokens;
    const uint gqa_grp = group.x, part = group.y, row = group.z;
    const uint num_parts = num_groups.y;
    const uint q_base = gqa_grp * q_per_tg;
    if (M == 0 || gqa_grp >= q_heads / q_per_tg || part >= num_parts || d == 0 || d > max_head_dim ||
        (d & 3u) != 0)
        return;

    const uint batch = row / M;
    const uint m = row % M;
    const uint kv_len_m = step.pos + m + 1u;
    if (kv_len_m > step.kv_capacity) return;

    const uint d4 = d / 4u;
    const uint gs = step.group_size;
    const uint group_budget = gs != 0 ? step.token_budget / gs : 0u;
    const uint complete_m = gs != 0 ? (kv_len_m / gs) : 0u;
    const bool use_identity = (gs == 0) || (group_budget == 0) || (complete_m <= group_budget);
    const uint sel_width = step.token_budget + (gs > 0 ? gs - 1u : 0u);
    const uint total_items = use_identity ? kv_len_m : sel_width;

    const uint chunk = (total_items + num_parts - 1u) / num_parts;
    const uint start_idx = min(part * chunk, total_items);
    const uint end_idx = min(start_idx + chunk, total_items);

    if (start_idx >= end_idx) {
        for (uint qh = 0; qh < q_per_tg; ++qh) {
            const ulong part_idx = (ulong(row) * q_heads + q_base + qh) * num_parts + part;
            if (tid < d) partial_o[part_idx * d + tid] = 0.0f;
            if (tid == 0) partial_ml[part_idx] = float2(-INFINITY, 0.0f);
        }
        return;
    }

    const uint kv_head = gqa_grp / (q_heads / (kv_heads * q_per_tg));
    const uint kv_stride4 = kv_heads * d4;
    auto k4_base = reinterpret_cast<device const half4*>(
        key_cache + (ulong(batch) * step.kv_capacity * kv_heads + kv_head) * d);
    auto v4_base = reinterpret_cast<device const half4*>(
        value_cache + (ulong(batch) * step.kv_capacity * kv_heads + kv_head) * d);
    device const int* indices = selected + ulong(row) * sel_width;

    alignas(16) threadgroup float4 q_tg[q_per_tg][64];
    for (uint i = tid; i < q_per_tg * d4; i += group_threads) {
        const uint qh = i / d4, v = i % d4;
        auto qp = reinterpret_cast<device const half4*>(query + (ulong(row) * q_heads + q_base + qh) * d);
        q_tg[qh][v] = float4(qp[v]) * step.softmax_scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 acc0[q_per_tg], acc1[q_per_tg];
    float running_max[q_per_tg], running_l[q_per_tg];
    #pragma clang loop unroll(full)
    for (uint qh = 0; qh < q_per_tg; ++qh) {
        acc0[qh] = float4(0.0f);
        acc1[qh] = float4(0.0f);
        running_max[qh] = -INFINITY;
        running_l[qh] = 0.0f;
    }

    threadgroup float scores_tg[2][q_per_tg][32];
    const bool full_d256 = (d == 256u);
    uint iter = 0;

    for (uint base = start_idx; base < end_idx; base += 32u, ++iter) {
        const uint buf = iter & 1u;
        int pos_reg[4];

        #pragma clang loop unroll(full)
        for (uint u = 0; u < 4u; ++u) {
            const uint idx = base + sg * 4u + u;
            int pos = -1;
            if (idx < end_idx) {
                if (use_identity) {
                    pos = int(idx);
                } else {
                    const int p = indices[idx];
                    if (p >= 0 && uint(p) < kv_len_m && (idx == 0 || p != indices[idx - 1u]))
                        pos = p;
                }
            }
            pos_reg[u] = pos;
            if (pos >= 0) {
                device const half4* k4 = k4_base + ulong(pos) * kv_stride4;
                if (full_d256) {
                    const float4 k0 = float4(k4[lane]);
                    const float4 k1 = float4(k4[lane + 32u]);
                    #pragma clang loop unroll(full)
                    for (uint qh = 0; qh < q_per_tg; ++qh) {
                        const float sc = simd_sum(dot(q_tg[qh][lane], k0) + dot(q_tg[qh][lane + 32u], k1));
                        if (lane == 0) scores_tg[buf][qh][sg * 4u + u] = sc;
                    }
                } else {
                    const float4 k0 = lane < d4 ? float4(k4[lane]) : float4(0.0f);
                    const float4 k1 = lane + 32u < d4 ? float4(k4[lane + 32u]) : float4(0.0f);
                    #pragma clang loop unroll(full)
                    for (uint qh = 0; qh < q_per_tg; ++qh) {
                        float dp = lane < d4 ? dot(q_tg[qh][lane], k0) : 0.0f;
                        if (lane + 32u < d4) dp += dot(q_tg[qh][lane + 32u], k1);
                        const float sc = simd_sum(dp);
                        if (lane == 0) scores_tg[buf][qh][sg * 4u + u] = sc;
                    }
                }
            } else if (lane == 0) {
                #pragma clang loop unroll(full)
                for (uint qh = 0; qh < q_per_tg; ++qh)
                    scores_tg[buf][qh][sg * 4u + u] = -INFINITY;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float w_reg[q_per_tg];
        bool any_valid = false;
        #pragma clang loop unroll(full)
        for (uint qh = 0; qh < q_per_tg; ++qh) {
            const float s = scores_tg[buf][qh][lane];
            const float tile_max = simd_max(s);
            if (tile_max > -INFINITY) {
                any_valid = true;
                const float new_max = max(running_max[qh], tile_max);
                const float rescale = running_l[qh] == 0.0f ? 1.0f : exp(running_max[qh] - new_max);
                const float w = s > -INFINITY ? exp(s - new_max) : 0.0f;
                running_l[qh] = fma(running_l[qh], rescale, simd_sum(w));
                running_max[qh] = new_max;
                acc0[qh] *= rescale;
                acc1[qh] *= rescale;
                w_reg[qh] = w;
            } else {
                w_reg[qh] = 0.0f;
            }
        }

        if (any_valid) {
            #pragma clang loop unroll(full)
            for (uint u = 0; u < 4u; ++u) {
                const int pos = pos_reg[u];
                const float wt0 = simd_shuffle(w_reg[0], sg * 4u + u);
                const float wt1 = simd_shuffle(w_reg[1], sg * 4u + u);
                const float wt2 = simd_shuffle(w_reg[2], sg * 4u + u);
                const float wt3 = simd_shuffle(w_reg[3], sg * 4u + u);
                if (pos >= 0) {
                    device const half4* v4 = v4_base + ulong(pos) * kv_stride4;
                    if (full_d256) {
                        const float4 v0 = float4(v4[lane]);
                        const float4 v1 = float4(v4[lane + 32u]);
                        acc0[0] = fma(wt0, v0, acc0[0]); acc1[0] = fma(wt0, v1, acc1[0]);
                        acc0[1] = fma(wt1, v0, acc0[1]); acc1[1] = fma(wt1, v1, acc1[1]);
                        acc0[2] = fma(wt2, v0, acc0[2]); acc1[2] = fma(wt2, v1, acc1[2]);
                        acc0[3] = fma(wt3, v0, acc0[3]); acc1[3] = fma(wt3, v1, acc1[3]);
                    } else {
                        if (lane < d4) {
                            const float4 v0 = float4(v4[lane]);
                            acc0[0] = fma(wt0, v0, acc0[0]);
                            acc0[1] = fma(wt1, v0, acc0[1]);
                            acc0[2] = fma(wt2, v0, acc0[2]);
                            acc0[3] = fma(wt3, v0, acc0[3]);
                        }
                        if (lane + 32u < d4) {
                            const float4 v1 = float4(v4[lane + 32u]);
                            acc1[0] = fma(wt0, v1, acc1[0]);
                            acc1[1] = fma(wt1, v1, acc1[1]);
                            acc1[2] = fma(wt2, v1, acc1[2]);
                            acc1[3] = fma(wt3, v1, acc1[3]);
                        }
                    }
                }
            }
        }
    }

    alignas(16) threadgroup float4 red[simds][32];
    for (uint qh = 0; qh < q_per_tg; ++qh) {
        const ulong pid = (ulong(row) * q_heads + q_base + qh) * num_parts + part;
        auto out4 = reinterpret_cast<device float4*>(partial_o + pid * d);

        red[sg][lane] = acc0[qh];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0 && lane < d4) {
            out4[lane] = ((red[0][lane] + red[1][lane]) + (red[2][lane] + red[3][lane])) +
                         ((red[4][lane] + red[5][lane]) + (red[6][lane] + red[7][lane]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        red[sg][lane] = acc1[qh];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0 && lane + 32u < d4) {
            out4[lane + 32u] = ((red[0][lane] + red[1][lane]) + (red[2][lane] + red[3][lane])) +
                               ((red[4][lane] + red[5][lane]) + (red[6][lane] + red[7][lane]));
        }
        if (tid == 0) partial_ml[pid] = float2(running_max[qh], running_l[qh]);
        if (qh + 1u < q_per_tg) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Batched M = 1..8 Split-KV FlashDecoding combine + output sigmoid gate.
// Merges P partitions from qsa_sparse_attn_flash_batch_kernel, applies * qwen_sigmoid(gate),
// and writes FP16 out_half [B, M, 16, 256] (= [M, 4096] for B=1) directly for
// linear_q4_g64_half_hc_inject_sq_batch_kernel.
//
// Grid:        {16, M, B}  ({16, M, 1} or {16, M} for B=1; group.x = q_head, group.y = m, group.z = batch)
// Threadgroup: {64} for P=8 and D=256, otherwise one thread per head_dim element
//
// Buffer ABI:
//   0: constant DecodeStepState& step  (query_tokens=M, head_dim=256)
//   1: device const float* partial_o   [B, M, 16, P, 256] FP32
//   2: device const float2* partial_ml [B, M, 16, P] float2
//   3: device const half* gate         [B, M, 16, 256] FP16 (unactivated gate logits)
//   4: device half* out_half           [B, M, 16, 256] FP16 out ([B*M, 4096])
//   5: constant uint& num_partitions   P (must match grid.y of qsa_sparse_attn_flash_batch_kernel)
kernel void qsa_sparse_attn_combine_batch_kernel(
    constant DecodeStepState& step [[buffer(0)]],
    device const float* partial_o [[buffer(1)]],
    device const float2* partial_ml [[buffer(2)]],
    device const half* gate [[buffer(3)]],
    device half* out_half [[buffer(4)]],
    constant uint& num_partitions [[buffer(5)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint q_heads = 16;
    const uint d = step.head_dim;
    const uint M = step.query_tokens;
    const uint q_head = group.x, m = group.y, batch = group.z;
    if (q_head >= q_heads || m >= M || tid >= d || num_partitions == 0) return;

    const ulong row = ulong(batch) * M + m;
    const ulong head_idx = row * q_heads + q_head;
    qsa_merge_partitions(partial_o, partial_ml, gate, out_half, head_idx, d, num_partitions, tid, lane);
}

// ============================================================================
// Wave 1B: Q4_0 Symmetric Quantized QSA KV Cache Kernels (group_size = 32)
// Each output entry packs a one-based key-group index above its query-row mask.
kernel void qsa_verify_union_kernel(constant DecodeStepState& step [[buffer(0)]],
                                    device const int* selected [[buffer(1)]],
                                    device uint* union_keys [[buffer(2)]],
                                    device uint* union_counts [[buffer(3)]],
                                    uint tile [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint rows = qsa_union_rows;
    constexpr uint groups_per_row = qsa_union_groups_per_row;
    constexpr uint span = rows * groups_per_row;
    constexpr uint passes = (span + group_threads - 1u) / group_threads;
    constexpr uint capacity = 4096u;
    static_assert(capacity > span);
    constexpr ushort empty_slot = 0xffffu;

    threadgroup atomic_uint hash[capacity];
    threadgroup uint prefix[simds], shared_count;
    ushort slots[passes];
    const uint first_row = tile * rows;
    const uint tile_rows = min(rows, step.query_tokens - first_row);
    const uint width = step.token_budget + step.group_size - 1u;

    for (uint slot = tid; slot < capacity; slot += group_threads)
        atomic_store_explicit(&hash[slot], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint inserted = 0u;
    for (uint pass = 0u; pass < passes; ++pass) {
        const uint item = pass * group_threads + tid;
        const uint row = item / groups_per_row;
        const uint selected_group = item % groups_per_row;
        slots[pass] = empty_slot;
        if (row >= tile_rows) continue;

        const uint end = step.pos + first_row + row + 1u;
        const uint complete = end / 4u;
        uint key = 0u;
        if (complete <= max_topk_groups) {
            if (selected_group < (end + 3u) / 4u) key = selected_group + 1u;
        } else if (selected_group < max_topk_groups) {
            const int first = selected[(first_row + row) * width + selected_group * 4u];
            if (first >= 0 && uint(first) < end) key = uint(first) / 4u + 1u;
        } else if (end % 4u != 0u) {
            key = complete + 1u;
        }
        if (key == 0u) continue;

        const uint row_bit = 1u << row;
        const uint packed = (key << rows) | row_bit;
        uint slot = (key * 0x9e3779b9u) >> 20u;
        while (true) {
            uint entry = atomic_load_explicit(&hash[slot], memory_order_relaxed);
            if (entry == 0u) {
                if (atomic_compare_exchange_weak_explicit(&hash[slot], &entry, packed,
                                                          memory_order_relaxed, memory_order_relaxed)) {
                    ++inserted;
                    break;
                }
                if (entry == 0u) continue;
            }
            if ((entry >> rows) == key) {
                atomic_fetch_or_explicit(&hash[slot], row_bit, memory_order_relaxed);
                break;
            }
            slot = (slot + 1u) & (capacity - 1u);
        }
        slots[pass] = ushort(slot);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint unique = tg_prefix_inclusive_sum(inserted, prefix, sg, lane);
    if (tid == group_threads - 1u) shared_count = unique;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // A larger union increases masked matrix work. A zero count selects the
    // existing per-row kernel and lets the builder skip writing the key list.
    const uint limit = tile_rows == rows ? 1152u : 960u;
    if (shared_count > limit) {
        if (tid == 0u) union_counts[tile] = 0u;
        return;
    }

    // Order by the first row selecting the group, then by its position in that
    // row's list. Parallel hash insertion can change slots without changing order.
    uint written = 0u;
    for (uint pass = 0u; pass < passes; ++pass) {
        const uint row = (pass * group_threads + tid) / groups_per_row;
        uint entry = 0u;
        if (slots[pass] != empty_slot)
            entry = atomic_load_explicit(&hash[slots[pass]], memory_order_relaxed);
        const bool first = entry != 0u && (entry & ((1u << row) - 1u)) == 0u;
        const uint place = tg_prefix_inclusive_sum(uint(first), prefix, sg, lane);
        if (first) union_keys[tile * span + written + place - 1u] = entry;
        if (tid == group_threads - 1u) shared_count = place;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        written += shared_count;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) union_counts[tile] = written;
}

// ============================================================================
// Wire format per (batch, pos, kv_head) entry (head_dim % 32 == 0, D=256 -> 144 B, 16-byte aligned):
//   - Bytes [0 .. head_dim/2 - 1] (0..127 for D=256): head_dim/8 uint32_t words (8 uint4, 1 per 32-elem group).
//     Within group g, element e in 0..31 is a 4-bit unsigned nibble q in 0..15, LSB-first:
//       word w = e >> 3, nibble = (word >> (4 * (e & 7))) & 0xFu.
//   - Bytes [head_dim/2 .. head_dim/2 + (head_dim/32)*2 - 1] (128..143 for D=256):
//     head_dim/32 half symmetric scales s[g].
// Quantize:  amax = max |x|, scale_h = half(amax / 7.0f), inv_scale = sf > 0 ? 1/sf : 0,
//            q = clamp(int(rint(x * inv_scale)) + 8, 0, 15).
// Dequant:   x_hat = (float(q) - 8.0f) * float(scale_h).
// Physical byte offset: ((ulong(batch) * kv_capacity + pos) * kv_heads + kv_head) * head_bytes,
// where head_bytes = (head_dim / 32u) * 18u (144 B for D=256).
namespace {
inline uint qsa_q4_head_bytes(uint head_dim) {
    return (head_dim >> 5) * 18u;
}

inline uint qsa_q4_load_word(device const uchar* head_ptr, uint word_idx, bool aligned4) {
    if (aligned4) return reinterpret_cast<device const uint*>(head_ptr)[word_idx];
    auto p16 = reinterpret_cast<device const ushort*>(head_ptr);
    return uint(p16[2u * word_idx]) | (uint(p16[2u * word_idx + 1u]) << 16);
}

// Decode 4 even nibbles (q0, q4, q2, q6) centered to [-8, +7] using 1 shared shift (u8 = u >> 8).
inline half4 qsa_q4_even_centered_u8(uint u, uint u8) {
    const half2 lo = as_type<half2>((u & 0x000f000fu) | 0x64006400u);
    const half2 hi = as_type<half2>((u8 & 0x000f000fu) | 0x64006400u);
    return half4(lo, hi) - half4(1032.0h);
}

// Decode 4 odd nibbles (q1, q5, q3, q7) centered to [-8, +7] using 0 extra shifts (0x5400 = 64.0h).
inline half4 qsa_q4_odd_centered_u8(uint u, uint u8) {
    const half2 lo = as_type<half2>((u & 0x00f000f0u) | 0x54005400u);
    const half2 hi = as_type<half2>((u8 & 0x00f000f0u) | 0x54005400u);
    return half4(lo, hi) - half4(72.0h);
}

// Quantize one 32-element group (1 element per SIMD32 lane) in registers with zero TG SRAM
// and store packed nibbles + half scale into head_dst[sg].
// Caller must ensure all 32 lanes of SIMD `sg` are active and `sg < (head_dim >> 5)`.
inline void qsa_q4_quant_store_group(float val, device uchar* head_dst, uint head_dim, uint sg, uint lane) {
    const float amax = simd_max(abs(val));
    const half scale_h = amax > 0.0f ? half(min(amax / 7.0f, 65504.0f)) : half(0.0h);
    const float sf = float(scale_h);
    const float inv_scale = sf > 0.0f ? (1.0f / sf) : 0.0f;
    const uint q = uint(int(clamp(rint(val * inv_scale), -8.0f, 7.0f)) + 8);

    uint word = q << ((lane & 7u) * 4u);
    word |= simd_shuffle_xor(word, 1u);
    word |= simd_shuffle_xor(word, 2u);
    word |= simd_shuffle_xor(word, 4u);

    const uint w4 = simd_shuffle(word, (lane & 3u) * 8u);
    if ((reinterpret_cast<ulong>(head_dst) & 3ul) == 0ul) {
        if (lane < 4u) {
            reinterpret_cast<device uint*>(head_dst)[sg * 4u + lane] = w4;
        }
    } else {
        const uint w16 = simd_shuffle(word, ((lane >> 1) & 3u) * 8u);
        if (lane < 8u) {
            reinterpret_cast<device ushort*>(head_dst)[sg * 8u + lane] =
                ushort((w16 >> ((lane & 1u) * 16u)) & 0xffffu);
        }
    }
    if (lane == 0u) {
        reinterpret_cast<device half*>(head_dst + (head_dim >> 1))[sg] = scale_h;
    }
}

template<uint Simds>
inline void projected_norm_rope_q4(device const float* values, threadgroup float* partial,
                                   device const half* norm, device const half* cos_pos,
                                   device const half* sin_pos, device uchar* dst, uint width,
                                   uint rotary_dim, float eps, uint tid, uint sg, uint lane) {
    const float x = tid < width ? values[tid] : 0.0f;
    const float ss = simd_sum(x * x);
    if (lane == 0) partial[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < (width >> 5)) {
        float sum = 0.0f;
        for (uint i = 0; i < Simds; ++i) sum += partial[i];
        const float inv = rsqrt(sum / float(width) + eps);
        float y = (x * inv) * (1.0f + float(norm[tid]));
        if (tid < rotary_dim) {
            const uint half_dim = rotary_dim / 2u;
            const bool lo = tid < half_dim;
            const uint mate = lo ? tid + half_dim : tid - half_dim;
            const float rotated = (values[mate] * inv) * (1.0f + float(norm[mate]));
            y = y * float(cos_pos[tid]) + (lo ? -rotated : rotated) * float(sin_pos[tid]);
        }
        qsa_q4_quant_store_group(y, dst, width, sg, lane);
    }
}
} // namespace

// Prefill QK-norm + partial RoPE + Q4_0 KV cache write.
// Identical ABI/Grid/TG to qsa_norm_rope_cache_kernel, except key/value caches store
// Q4_0 packed [B, kv_capacity, kv_heads, head_bytes] where head_bytes = (head_dim / 32) * 18.
//
// Grid:        {query_heads + kv_heads, Q, B}
// Threadgroup: {256} (8 SIMD32 groups)
//
// Buffer ABI:
//   0: constant QSAParams& p                (batch_size, query_len, kv_len, kv_capacity, query_heads, kv_heads, head_dim%32==0, rotary_dim, rms_eps)
//   1: device const float* projected_q_gate [B, Q, query_heads, 2, D] FP32 (Q then gate per head)
//   2: device const float* projected_k      [B, Q, kv_heads, D] FP32
//   3: device const float* projected_v      [B, Q, kv_heads, D] FP32
//   4: device const half* q_norm            [D] FP16
//   5: device const half* k_norm            [D] FP16
//   6: device const half* cos_pos           [B, Q, R] FP16
//   7: device const half* sin_pos           [B, Q, R] FP16
//   8: device half* query                   [B, Q, query_heads, D] FP16 out
//   9: device half* gate                    [B, Q, query_heads, D] FP16 out (unactivated)
//  10: device uchar* key                    [B, kv_capacity, kv_heads, head_bytes] Q4_0 out (appends [kv_len-Q, kv_len))
//  11: device uchar* value                  [B, kv_capacity, kv_heads, head_bytes] Q4_0 out (appends [kv_len-Q, kv_len))
kernel void qsa_norm_rope_cache_q4kv_prefill_kernel(
    constant QSAParams& p [[buffer(0)]],
    device const float* projected_q_gate [[buffer(1)]],
    device const float* projected_k [[buffer(2)]],
    device const float* projected_v [[buffer(3)]],
    device const half* q_norm [[buffer(4)]],
    device const half* k_norm [[buffer(5)]],
    device const half* cos_pos [[buffer(6)]],
    device const half* sin_pos [[buffer(7)]],
    device half* query [[buffer(8)]],
    device half* gate [[buffer(9)]],
    device uchar* key [[buffer(10)]],
    device uchar* value [[buffer(11)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint d = p.head_dim, r = p.rotary_dim;
    if (group.x >= p.query_heads + p.kv_heads || group.y >= p.query_len || group.z >= p.batch_size ||
        !valid_head_width(d, r) || (d & 31u) != 0u || p.query_len > p.kv_len || p.kv_len > p.kv_capacity)
        return;
    const ulong row = ulong(group.z) * p.query_len + group.y;
    device const half* ct = cos_pos + row * r;
    device const half* st = sin_pos + row * r;
    threadgroup float partial[simds];
    if (group.x < p.query_heads) {
        const ulong offset = (row * p.query_heads + group.x) * d;
        device const float* qg = projected_q_gate + 2ul * offset;
        if (tid < d) gate[offset + tid] = half(qg[d + tid]);
        projected_norm_rope<simds>(qg, partial, q_norm, ct, st, query + offset, d, r, p.rms_eps, tid, sg, lane);
    } else {
        const uint head = group.x - p.query_heads;
        const uint slot = p.kv_len - p.query_len + group.y;
        const ulong src = (row * p.kv_heads + head) * d;
        const uint head_bytes = qsa_q4_head_bytes(d);
        const ulong dst_byte = ((ulong(group.z) * p.kv_capacity + slot) * p.kv_heads + head) * head_bytes;
        if (sg < (d >> 5)) {
            qsa_q4_quant_store_group(projected_v[src + tid], value + dst_byte, d, sg, lane);
        }
        projected_norm_rope_q4<simds>(projected_k + src, partial, k_norm, ct, st, key + dst_byte,
                                      d, r, p.rms_eps, tid, sg, lane);
    }
}

// Fused M=1 decode norm + on-GPU partial RoPE + Q4_0 KV cache + 4-slot Indexer ring + inline compress.
// Identical ABI/Grid/TG to qsa_norm_rope_cache_fused_kernel, except key_cache/value_cache (buffers 11, 12)
// store Q4_0 packed [B, kv_capacity, 2, head_bytes] (144 B/head for D=256). Indexer keys stay FP16.
//
// Grid:        {19, B}   (0..15 = Q heads, 16..17 = K+V Q4_0 heads, 18 = Indexer Q[4] + K ring + compress)
// Threadgroup: {256}     (8 SIMD32 groups)
//
// Buffer ABI:
//   0: constant DecodeStepState& step     (pos, group_size=4, rope_theta, rms_eps, rotary_dim=64, head_dim=256, kv_capacity, group_capacity)
//   1: device const float* projected_qg   [B, 16, 2, 256] FP32
//   2: device const float* projected_k    [B, 2, 256]     FP32
//   3: device const float* projected_v    [B, 2, 256]     FP32
//   4: device const float* projected_iqk  [B, 5, 128]     FP32
//   5: device const half* q_norm          [256] FP16
//   6: device const half* k_norm          [256] FP16
//   7: device const half* idx_q_norm      [128] FP16
//   8: device const half* idx_k_norm      [128] FP16
//   9: device half* query_out             [B, 16, 256] FP16 out
//  10: device half* gate_out              [B, 16, 256] FP16 out (unactivated)
//  11: device uchar* key_cache            [B, kv_capacity, 2, head_bytes] Q4_0 in/out (writes slot step.pos)
//  12: device uchar* value_cache          [B, kv_capacity, 2, head_bytes] Q4_0 in/out (writes slot step.pos)
//  13: device half* idx_query_out         [B, 4, 128] FP16 out
//  14: device half* raw_keys_ring         [B, group_size, 128 + 2*rotary_dim] FP16 in/out
//  15: device half* compressed_keys       [B, group_capacity, 128] FP16 in/out
kernel void qsa_norm_rope_cache_fused_q4kv_kernel(
    constant DecodeStepState& step [[buffer(0)]],
    device const float* projected_qg [[buffer(1)]],
    device const float* projected_k [[buffer(2)]],
    device const float* projected_v [[buffer(3)]],
    device const float* projected_iqk [[buffer(4)]],
    device const half* q_norm [[buffer(5)]],
    device const half* k_norm [[buffer(6)]],
    device const half* idx_q_norm [[buffer(7)]],
    device const half* idx_k_norm [[buffer(8)]],
    device half* query_out [[buffer(9)]],
    device half* gate_out [[buffer(10)]],
    device uchar* key_cache [[buffer(11)]],
    device uchar* value_cache [[buffer(12)]],
    device half* idx_query_out [[buffer(13)]],
    device half* raw_keys_ring [[buffer(14)]],
    device half* compressed_keys [[buffer(15)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint q_heads = 16, kv_heads = 2, idx_q_heads = 4;
    const uint d = step.head_dim, r = step.rotary_dim, gs = step.group_size;
    const uint idx_d = d / 2u, pairs = r / 2u;
    const uint pos = step.pos, batch = group.y;
    if (group.x >= q_heads + kv_heads + 1u || !valid_head_width(d, r) || (d & 31u) != 0u ||
        idx_d == 0 || idx_d > 128u || gs == 0 || pos >= step.kv_capacity)
        return;

    threadgroup float cos_tg[max_head_dim / 2];
    threadgroup float sin_tg[max_head_dim / 2];
    threadgroup float partial0[simds];
    threadgroup float partial1[simds];

    if (tid < pairs) {
        const float angle = float(pos) / pow(step.rope_theta, float(tid) / float(pairs));
        float c;
        const float s = sincos(angle, c);
        cos_tg[tid] = c;
        sin_tg[tid] = s;
    }

    if (group.x < q_heads) {
        const ulong off = (ulong(batch) * q_heads + group.x) * d;
        device const float* qg = projected_qg + 2ul * off;
        if (tid < d) gate_out[off + tid] = half(qg[d + tid]);
        const float x = tid < d ? qg[tid] : 0.0f;
        const float ss = simd_sum(x * x);
        if (lane == 0) partial0[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < d) {
            const float sum = ((partial0[0] + partial0[1]) + (partial0[2] + partial0[3])) +
                              ((partial0[4] + partial0[5]) + (partial0[6] + partial0[7]));
            const float inv = rsqrt(sum / float(d) + step.rms_eps);
            float y = (x * inv) * (1.0f + float(q_norm[tid]));
            if (tid < r) {
                const bool lo = tid < pairs;
                const uint p_idx = lo ? tid : tid - pairs;
                const uint mate = lo ? tid + pairs : tid - pairs;
                const float rotated = (qg[mate] * inv) * (1.0f + float(q_norm[mate]));
                y = y * cos_tg[p_idx] + (lo ? -rotated : rotated) * sin_tg[p_idx];
            }
            query_out[off + tid] = half(y);
        }
        return;
    }

    if (group.x < q_heads + kv_heads) {
        const uint kh = group.x - q_heads;
        const ulong src_off = (ulong(batch) * kv_heads + kh) * d;
        const uint head_bytes = qsa_q4_head_bytes(d);
        const ulong dst_byte = ((ulong(batch) * step.kv_capacity + pos) * kv_heads + kh) * head_bytes;
        if (sg < (d >> 5)) {
            qsa_q4_quant_store_group(projected_v[src_off + tid], value_cache + dst_byte, d, sg, lane);
        }
        device const float* ks = projected_k + src_off;
        const float x = tid < d ? ks[tid] : 0.0f;
        const float ss = simd_sum(x * x);
        if (lane == 0) partial0[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < (d >> 5)) {
            const float sum = ((partial0[0] + partial0[1]) + (partial0[2] + partial0[3])) +
                              ((partial0[4] + partial0[5]) + (partial0[6] + partial0[7]));
            const float inv = rsqrt(sum / float(d) + step.rms_eps);
            float y = (x * inv) * (1.0f + float(k_norm[tid]));
            if (tid < r) {
                const bool lo = tid < pairs;
                const uint p_idx = lo ? tid : tid - pairs;
                const uint mate = lo ? tid + pairs : tid - pairs;
                const float rotated = (ks[mate] * inv) * (1.0f + float(k_norm[mate]));
                y = y * cos_tg[p_idx] + (lo ? -rotated : rotated) * sin_tg[p_idx];
            }
            qsa_q4_quant_store_group(y, key_cache + dst_byte, d, sg, lane);
        }
        return;
    }

    // Head 18: Indexer Q[4, 128] norm + RoPE, Indexer K[128] -> 4-slot ring, + inline compress (FP16).
    device const float* idx_src = projected_iqk + ulong(batch) * (idx_q_heads + 1u) * idx_d;
    const uint half_id = tid / 128u;
    const uint sub_tid = tid % 128u;
    const uint sub_sg_base = half_id * 4u;

    {
        const uint h = half_id;
        device const float* qh = idx_src + ulong(h) * idx_d;
        const float x = sub_tid < idx_d ? qh[sub_tid] : 0.0f;
        const float ss = simd_sum(x * x);
        if (lane == 0) partial0[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sub_tid < idx_d) {
            const float sum = (partial0[sub_sg_base + 0] + partial0[sub_sg_base + 1]) +
                              (partial0[sub_sg_base + 2] + partial0[sub_sg_base + 3]);
            const float inv = rsqrt(sum / float(idx_d) + step.rms_eps);
            float y = (x * inv) * (1.0f + float(idx_q_norm[sub_tid]));
            if (sub_tid < r) {
                const bool lo = sub_tid < pairs;
                const uint p_idx = lo ? sub_tid : sub_tid - pairs;
                const uint mate = lo ? sub_tid + pairs : sub_tid - pairs;
                const float rotated = (qh[mate] * inv) * (1.0f + float(idx_q_norm[mate]));
                y = y * cos_tg[p_idx] + (lo ? -rotated : rotated) * sin_tg[p_idx];
            }
            idx_query_out[(ulong(batch) * idx_q_heads + h) * idx_d + sub_tid] = half(y);
        }
    }

    {
        const uint h = 2u + half_id;
        device const float* qh = idx_src + ulong(h) * idx_d;
        const float x = sub_tid < idx_d ? qh[sub_tid] : 0.0f;
        const float ss = simd_sum(x * x);
        if (lane == 0) partial1[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sub_tid < idx_d) {
            const float sum = (partial1[sub_sg_base + 0] + partial1[sub_sg_base + 1]) +
                              (partial1[sub_sg_base + 2] + partial1[sub_sg_base + 3]);
            const float inv = rsqrt(sum / float(idx_d) + step.rms_eps);
            float y = (x * inv) * (1.0f + float(idx_q_norm[sub_tid]));
            if (sub_tid < r) {
                const bool lo = sub_tid < pairs;
                const uint p_idx = lo ? sub_tid : sub_tid - pairs;
                const uint mate = lo ? sub_tid + pairs : sub_tid - pairs;
                const float rotated = (qh[mate] * inv) * (1.0f + float(idx_q_norm[mate]));
                y = y * cos_tg[p_idx] + (lo ? -rotated : rotated) * sin_tg[p_idx];
            }
            idx_query_out[(ulong(batch) * idx_q_heads + h) * idx_d + sub_tid] = half(y);
        }
    }

    const uint slot = pos % gs;
    const uint raw_stride = idx_d + 2u * r;
    device half* ring_base = raw_keys_ring + ulong(batch) * gs * raw_stride;
    device half* ring_slot = ring_base + ulong(slot) * raw_stride;
    device const float* k_src = idx_src + idx_q_heads * idx_d;

    const half k_cur_half = tid < idx_d ? half(k_src[tid]) : half(0.0h);
    if (tid < idx_d) ring_slot[tid] = k_cur_half;
    if (tid < r) {
        const uint p_idx = tid < pairs ? tid : tid - pairs;
        ring_slot[idx_d + tid] = half(cos_tg[p_idx]);
        ring_slot[idx_d + r + tid] = half(sin_tg[p_idx]);
    }

    if ((pos + 1u) % gs == 0u) {
        const uint g = pos / gs;
        if (g < step.group_capacity) {
            threadgroup float k_mean[128];
            threadgroup float k_partial[4];
            float mean_val = 0.0f;
            if (tid < idx_d) {
                float sum = float(k_cur_half);
                for (uint j = 0; j + 1u < gs; ++j) {
                    sum += float(ring_base[ulong(j) * raw_stride + tid]);
                }
                mean_val = sum / float(gs);
                k_mean[tid] = mean_val;
            }
            const float k_ss = simd_sum(mean_val * mean_val);
            if (tid < 128u && lane == 0) k_partial[sg] = k_ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < idx_d) {
                const float sum = (k_partial[0] + k_partial[1]) + (k_partial[2] + k_partial[3]);
                const float inv = rsqrt(sum / float(idx_d) + step.rms_eps);
                float y = (k_mean[tid] * inv) * (1.0f + float(idx_k_norm[tid]));
                if (tid < r) {
                    const bool lo = tid < pairs;
                    const uint mate = lo ? tid + pairs : tid - pairs;
                    const float rotated = (k_mean[mate] * inv) * (1.0f + float(idx_k_norm[mate]));
                    float c, s;
                    if (gs == 1u) {
                        const uint p_idx = lo ? tid : tid - pairs;
                        c = float(half(cos_tg[p_idx]));
                        s = float(half(sin_tg[p_idx]));
                    } else {
                        c = float(ring_base[idx_d + tid]);
                        s = float(ring_base[idx_d + r + tid]);
                    }
                    y = y * c + (lo ? -rotated : rotated) * s;
                }
                compressed_keys[(ulong(batch) * step.group_capacity + g) * idx_d + tid] = half(y);
            }
        }
    }
}

// Batched M=1..8 speculative verify norm + on-GPU partial RoPE + Q4_0 KV cache + 4-slot Indexer
// ring snapshot/update + inline group compression.
// Identical ABI/Grid/TG to qsa_norm_rope_cache_batch_kernel, except key_cache/value_cache (buffers 11, 12)
// store Q4_0 packed [B, kv_capacity, 2, head_bytes] (144 B/head for D=256). Indexer keys stay FP16.
//
// Grid:        {19, B}   (0..15 = Q heads, 16..17 = K+V Q4_0 heads, 18 = Indexer)
// Threadgroup: {256}     (8 SIMD32 groups)
//
// Buffer ABI:
//   0: constant DecodeStepState& step     (pos, query_tokens=M, group_size=4, rope_theta, rms_eps, rotary_dim=64, head_dim=256, kv_capacity, group_capacity)
//   1: device const float* projected_qg   [B, M, 16, 2, 256] FP32
//   2: device const float* projected_k    [B, M, 2, 256]     FP32
//   3: device const float* projected_v    [B, M, 2, 256]     FP32
//   4: device const float* projected_iqk  [B, M, 5, 128]     FP32
//   5: device const half* q_norm          [256] FP16
//   6: device const half* k_norm          [256] FP16
//   7: device const half* idx_q_norm      [128] FP16
//   8: device const half* idx_k_norm      [128] FP16
//   9: device half* query_out             [B, M, 16, 256] FP16 out
//  10: device half* gate_out              [B, M, 16, 256] FP16 out (unactivated)
//  11: device uchar* key_cache            [B, kv_capacity, 2, head_bytes] Q4_0 in/out (writes slots pos .. pos+M-1)
//  12: device uchar* value_cache          [B, kv_capacity, 2, head_bytes] Q4_0 in/out (writes slots pos .. pos+M-1)
//  13: device half* idx_query_out         [B, M, 4, 128] FP16 out
//  14: device half* raw_keys_ring         [B, group_size, 128 + 2*rotary_dim] FP16 in/out
//  15: device half* compressed_keys       [B, group_capacity, 128] FP16 in/out
//  16: device half* raw_keys_backup       [B, group_size + M, 128 + 2*rotary_dim] FP16 out
kernel void qsa_norm_rope_cache_batch_q4kv_kernel(
    constant DecodeStepState& step [[buffer(0)]],
    device const float* projected_qg [[buffer(1)]],
    device const float* projected_k [[buffer(2)]],
    device const float* projected_v [[buffer(3)]],
    device const float* projected_iqk [[buffer(4)]],
    device const half* q_norm [[buffer(5)]],
    device const half* k_norm [[buffer(6)]],
    device const half* idx_q_norm [[buffer(7)]],
    device const half* idx_k_norm [[buffer(8)]],
    device half* query_out [[buffer(9)]],
    device half* gate_out [[buffer(10)]],
    device uchar* key_cache [[buffer(11)]],
    device uchar* value_cache [[buffer(12)]],
    device half* idx_query_out [[buffer(13)]],
    device half* raw_keys_ring [[buffer(14)]],
    device half* compressed_keys [[buffer(15)]],
    device half* raw_keys_backup [[buffer(16)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint q_heads = 16, kv_heads = 2, idx_q_heads = 4;
    const uint d = step.head_dim, r = step.rotary_dim, gs = step.group_size;
    const uint idx_d = d / 2u, pairs = r / 2u;
    const uint M = step.query_tokens;
    const uint pos0 = step.pos, batch = group.y;
    if (group.x >= q_heads + kv_heads + 1u || M == 0 || !valid_head_width(d, r) || (d & 31u) != 0u ||
        idx_d == 0 || idx_d > 128u || gs == 0 || pos0 + M > step.kv_capacity)
        return;

    threadgroup float cos_tg[max_head_dim / 2];
    threadgroup float sin_tg[max_head_dim / 2];
    threadgroup float partial0[simds];
    threadgroup float partial1[simds];

    const float freq_denom = tid < pairs ? pow(step.rope_theta, float(tid) / float(pairs)) : 1.0f;

    if (group.x < q_heads) {
        for (uint m = 0; m < M; ++m) {
            const uint pos_m = pos0 + m;
            if (tid < pairs) {
                float c;
                const float s = sincos(float(pos_m) / freq_denom, c);
                cos_tg[tid] = c;
                sin_tg[tid] = s;
            }
            const ulong row = ulong(batch) * M + m;
            const ulong off = (row * q_heads + group.x) * d;
            device const float* qg = projected_qg + 2ul * off;
            if (tid < d) gate_out[off + tid] = half(qg[d + tid]);
            const float x = tid < d ? qg[tid] : 0.0f;
            const float ss = simd_sum(x * x);
            if (lane == 0) partial0[sg] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < d) {
                const float sum = ((partial0[0] + partial0[1]) + (partial0[2] + partial0[3])) +
                                  ((partial0[4] + partial0[5]) + (partial0[6] + partial0[7]));
                const float inv = rsqrt(sum / float(d) + step.rms_eps);
                float y = (x * inv) * (1.0f + float(q_norm[tid]));
                if (tid < r) {
                    const bool lo = tid < pairs;
                    const uint p_idx = lo ? tid : tid - pairs;
                    const uint mate = lo ? tid + pairs : tid - pairs;
                    const float rotated = (qg[mate] * inv) * (1.0f + float(q_norm[mate]));
                    y = y * cos_tg[p_idx] + (lo ? -rotated : rotated) * sin_tg[p_idx];
                }
                query_out[off + tid] = half(y);
            }
            if (m + 1u < M) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    if (group.x < q_heads + kv_heads) {
        const uint kh = group.x - q_heads;
        const uint head_bytes = qsa_q4_head_bytes(d);
        for (uint m = 0; m < M; ++m) {
            const uint pos_m = pos0 + m;
            if (tid < pairs) {
                float c;
                const float s = sincos(float(pos_m) / freq_denom, c);
                cos_tg[tid] = c;
                sin_tg[tid] = s;
            }
            const ulong row = ulong(batch) * M + m;
            const ulong src_off = (row * kv_heads + kh) * d;
            const ulong dst_byte = ((ulong(batch) * step.kv_capacity + pos_m) * kv_heads + kh) * head_bytes;
            if (sg < (d >> 5)) {
                qsa_q4_quant_store_group(projected_v[src_off + tid], value_cache + dst_byte, d, sg, lane);
            }
            device const float* ks = projected_k + src_off;
            const float x = tid < d ? ks[tid] : 0.0f;
            const float ss = simd_sum(x * x);
            if (lane == 0) partial0[sg] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg < (d >> 5)) {
                const float sum = ((partial0[0] + partial0[1]) + (partial0[2] + partial0[3])) +
                                  ((partial0[4] + partial0[5]) + (partial0[6] + partial0[7]));
                const float inv = rsqrt(sum / float(d) + step.rms_eps);
                float y = (x * inv) * (1.0f + float(k_norm[tid]));
                if (tid < r) {
                    const bool lo = tid < pairs;
                    const uint p_idx = lo ? tid : tid - pairs;
                    const uint mate = lo ? tid + pairs : tid - pairs;
                    const float rotated = (ks[mate] * inv) * (1.0f + float(k_norm[mate]));
                    y = y * cos_tg[p_idx] + (lo ? -rotated : rotated) * sin_tg[p_idx];
                }
                qsa_q4_quant_store_group(y, key_cache + dst_byte, d, sg, lane);
            }
            if (m + 1u < M) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    // Head 18: Snapshot raw_keys_ring -> raw_keys_backup, then process M tokens sequentially (FP16).
    const uint raw_stride = idx_d + 2u * r;
    device half* ring_base = raw_keys_ring + ulong(batch) * gs * raw_stride;
    device half* backup_base = raw_keys_backup + ulong(batch) * (gs + M) * raw_stride;
    const bool use_ring_tg = (gs <= 4u) && (raw_stride <= 256u);
    threadgroup half ring_tg[4][256];
    threadgroup float k_mean[128];
    threadgroup float k_partial[4];

    for (uint s = 0; s < gs; ++s) {
        for (uint i = tid; i < raw_stride; i += group_threads) {
            const half v = ring_base[ulong(s) * raw_stride + i];
            backup_base[ulong(s) * raw_stride + i] = v;
            if (use_ring_tg) ring_tg[s][i] = v;
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    const uint half_id = tid / 128u;
    const uint sub_tid = tid % 128u;
    const uint sub_sg_base = half_id * 4u;

    for (uint m = 0; m < M; ++m) {
        const uint pos_m = pos0 + m;
        if (tid < pairs) {
            float c;
            const float s = sincos(float(pos_m) / freq_denom, c);
            cos_tg[tid] = c;
            sin_tg[tid] = s;
        }

        const ulong row = ulong(batch) * M + m;
        device const float* idx_src = projected_iqk + row * (idx_q_heads + 1u) * idx_d;

        {
            const uint h = half_id;
            device const float* qh = idx_src + ulong(h) * idx_d;
            const float x = sub_tid < idx_d ? qh[sub_tid] : 0.0f;
            const float ss = simd_sum(x * x);
            if (lane == 0) partial0[sg] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sub_tid < idx_d) {
                const float sum = (partial0[sub_sg_base + 0] + partial0[sub_sg_base + 1]) +
                                  (partial0[sub_sg_base + 2] + partial0[sub_sg_base + 3]);
                const float inv = rsqrt(sum / float(idx_d) + step.rms_eps);
                float y = (x * inv) * (1.0f + float(idx_q_norm[sub_tid]));
                if (sub_tid < r) {
                    const bool lo = sub_tid < pairs;
                    const uint p_idx = lo ? sub_tid : sub_tid - pairs;
                    const uint mate = lo ? sub_tid + pairs : sub_tid - pairs;
                    const float rotated = (qh[mate] * inv) * (1.0f + float(idx_q_norm[mate]));
                    y = y * cos_tg[p_idx] + (lo ? -rotated : rotated) * sin_tg[p_idx];
                }
                idx_query_out[(row * idx_q_heads + h) * idx_d + sub_tid] = half(y);
            }
        }

        {
            const uint h = 2u + half_id;
            device const float* qh = idx_src + ulong(h) * idx_d;
            const float x = sub_tid < idx_d ? qh[sub_tid] : 0.0f;
            const float ss = simd_sum(x * x);
            if (lane == 0) partial1[sg] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sub_tid < idx_d) {
                const float sum = (partial1[sub_sg_base + 0] + partial1[sub_sg_base + 1]) +
                                  (partial1[sub_sg_base + 2] + partial1[sub_sg_base + 3]);
                const float inv = rsqrt(sum / float(idx_d) + step.rms_eps);
                float y = (x * inv) * (1.0f + float(idx_q_norm[sub_tid]));
                if (sub_tid < r) {
                    const bool lo = sub_tid < pairs;
                    const uint p_idx = lo ? sub_tid : sub_tid - pairs;
                    const uint mate = lo ? sub_tid + pairs : sub_tid - pairs;
                    const float rotated = (qh[mate] * inv) * (1.0f + float(idx_q_norm[mate]));
                    y = y * cos_tg[p_idx] + (lo ? -rotated : rotated) * sin_tg[p_idx];
                }
                idx_query_out[(row * idx_q_heads + h) * idx_d + sub_tid] = half(y);
            }
        }

        const uint slot = pos_m % gs;
        device half* ring_slot = ring_base + ulong(slot) * raw_stride;
        device half* backup_m = backup_base + ulong(gs + m) * raw_stride;
        device const float* k_src = idx_src + idx_q_heads * idx_d;

        const half k_cur_half = tid < idx_d ? half(k_src[tid]) : half(0.0h);
        if (tid < idx_d) {
            ring_slot[tid] = k_cur_half;
            backup_m[tid] = k_cur_half;
            if (use_ring_tg) ring_tg[slot][tid] = k_cur_half;
        }
        if (tid < r) {
            const uint p_idx = tid < pairs ? tid : tid - pairs;
            const half ch = half(cos_tg[p_idx]);
            const half sh = half(sin_tg[p_idx]);
            ring_slot[idx_d + tid] = ch;
            ring_slot[idx_d + r + tid] = sh;
            backup_m[idx_d + tid] = ch;
            backup_m[idx_d + r + tid] = sh;
            if (use_ring_tg) {
                ring_tg[slot][idx_d + tid] = ch;
                ring_tg[slot][idx_d + r + tid] = sh;
            }
        }

        if ((pos_m + 1u) % gs == 0u) {
            const uint g = pos_m / gs;
            if (g < step.group_capacity) {
                if (!use_ring_tg) threadgroup_barrier(mem_flags::mem_device);
                float mean_val = 0.0f;
                if (tid < idx_d) {
                    float sum = float(k_cur_half);
                    for (uint j = 0; j + 1u < gs; ++j) {
                        sum += float(use_ring_tg ? ring_tg[j][tid] : ring_base[ulong(j) * raw_stride + tid]);
                    }
                    mean_val = sum / float(gs);
                    k_mean[tid] = mean_val;
                }
                const float k_ss = simd_sum(mean_val * mean_val);
                if (tid < 128u && lane == 0) k_partial[sg] = k_ss;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < idx_d) {
                    const float sum = (k_partial[0] + k_partial[1]) + (k_partial[2] + k_partial[3]);
                    const float inv = rsqrt(sum / float(idx_d) + step.rms_eps);
                    float y = (k_mean[tid] * inv) * (1.0f + float(idx_k_norm[tid]));
                    if (tid < r) {
                        const bool lo = tid < pairs;
                        const uint mate = lo ? tid + pairs : tid - pairs;
                        const float rotated = (k_mean[mate] * inv) * (1.0f + float(idx_k_norm[mate]));
                        float c, s;
                        if (use_ring_tg) {
                            c = float(ring_tg[0][idx_d + tid]);
                            s = float(ring_tg[0][idx_d + r + tid]);
                        } else if (gs == 1u) {
                            const uint p_idx = lo ? tid : tid - pairs;
                            c = float(half(cos_tg[p_idx]));
                            s = float(half(sin_tg[p_idx]));
                        } else {
                            c = float(ring_base[idx_d + tid]);
                            s = float(ring_base[idx_d + r + tid]);
                        }
                        y = y * c + (lo ? -rotated : rotated) * s;
                    }
                    compressed_keys[(ulong(batch) * step.group_capacity + g) * idx_d + tid] = half(y);
                }
            }
        }
        if (m + 1u < M) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Verifier-only Q4 KV path. The buffers match the batch kernel above.
// Grid {1 + 20 * query_tokens, 1}, 256 threads per group.
kernel void qsa_norm_rope_cache_parallel_q4kv_kernel(
    constant DecodeStepState& step [[buffer(0)]],
    device const float* projected_qg [[buffer(1)]],
    device const float* projected_k [[buffer(2)]],
    device const float* projected_v [[buffer(3)]],
    device const float* projected_iqk [[buffer(4)]],
    device const half* q_norm [[buffer(5)]],
    device const half* k_norm [[buffer(6)]],
    device const half* idx_q_norm [[buffer(7)]],
    device const half* idx_k_norm [[buffer(8)]],
    device half* query_out [[buffer(9)]],
    device half* gate_out [[buffer(10)]],
    device uchar* key_cache [[buffer(11)]],
    device uchar* value_cache [[buffer(12)]],
    device half* idx_query_out [[buffer(13)]],
    device half* raw_keys_ring [[buffer(14)]],
    device half* compressed_keys [[buffer(15)]],
    device half* raw_keys_backup [[buffer(16)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint d = 256, idx_d = 128, pairs = 32, gs = 4;
    const uint rows = step.query_tokens, start = step.pos;
    if (step.head_dim != d || step.rotary_dim != 64u || step.group_size != gs ||
        rows < 1u || rows > 8u || rows > step.kv_capacity || start > step.kv_capacity - rows ||
        group.y != 0u || group.x > 20u * rows) return;

    threadgroup float partial[8];
    threadgroup float c[32], s[32];
    const float denom = pow(step.rope_theta, float(lane) / float(pairs));
    if (group.x == 0u) {
        // Snapshot before replacing any ring slots. Keep pending rows in
        // chronological order, just like the rollback buffer.
        threadgroup half staged[12][256];
        threadgroup float mean[256];
        for (uint j = 0; j < gs; ++j) {
            const half old = raw_keys_ring[j * d + tid];
            staged[j][tid] = old;
            raw_keys_backup[j * d + tid] = old;
        }
        if (sg < rows) {
            for (uint j = lane; j < idx_d; j += 32u)
                staged[gs + sg][j] = half(projected_iqk[sg * 640u + 512u + j]);
            float cos_value;
            const float sin_value = sincos(float(start + sg) / denom, cos_value);
            staged[gs + sg][128u + lane] = staged[gs + sg][160u + lane] = half(cos_value);
            staged[gs + sg][192u + lane] = staged[gs + sg][224u + lane] = half(sin_value);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
        for (uint m = 0; m < rows; ++m) {
            const half v = staged[gs + m][tid];
            raw_keys_backup[(gs + m) * d + tid] = v;
            if (m + gs >= rows) raw_keys_ring[((start + m) % gs) * d + tid] = v;
        }

        // At most two groups can complete in eight rows. Each half of the
        // threadgroup reduces one group, preserving the last,0,1,2 sum order.
        const uint g = start / gs + tid / idx_d;
        const uint j = tid % idx_d;
        const bool active = g < (start + rows) / gs && g < step.group_capacity;
        uint first = 0;
        float value = 0.0f;
        if (active) {
            const uint base = g * gs;
            first = base < start ? 0u : gs + base - start;
            value = float(staged[gs + base + 3u - start][j]);
            for (uint k = 0; k < 3u; ++k) {
                const uint src = base + k < start ? k : gs + base + k - start;
                value += float(staged[src][j]);
            }
            value /= float(gs);
            mean[tid] = value;
        }
        const float ss = simd_sum(value * value);
        if (lane == 0u) partial[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            const uint b = sg & ~3u;
            const float sum = (partial[b] + partial[b + 1u]) + (partial[b + 2u] + partial[b + 3u]);
            const float inv = rsqrt(sum / float(idx_d) + step.rms_eps);
            float y = (value * inv) * (1.0f + float(idx_k_norm[j]));
            if (j < 64u) {
                const float rotated = (mean[tid ^ pairs] * inv) * (1.0f + float(idx_k_norm[j ^ pairs]));
                y = y * float(staged[first][idx_d + j]) +
                    (j < pairs ? -rotated : rotated) * float(staged[first][idx_d + 64u + j]);
            }
            compressed_keys[ulong(g) * idx_d + j] = half(y);
        }
        return;
    }

    // One group per token and Q/KV head. The final two groups for a
    // token each handle two 128-channel index queries.
    const uint m = (group.x - 1u) / 20u;
    const uint head = (group.x - 1u) % 20u;
    const bool query = head < 16u;
    const bool index = head >= 18u;
    const uint j = index ? tid % idx_d : tid;
    const uint off = index ? m * 512u + (head - 18u) * d + tid - j :
                     query ? (m * 16u + head) * d : (m * 2u + head - 16u) * d;
    const uint src = index ? off + m * idx_d : query ? 2u * off : off;
    device const float* data = (index ? projected_iqk : query ? projected_qg : projected_k) + src;
    device const half* norm = index ? idx_q_norm : query ? q_norm : k_norm;
    if (tid < pairs) {
        float cos_value;
        s[tid] = sincos(float(start + m) / denom, cos_value);
        c[tid] = cos_value;
    }
    const float x = data[j];
    const float ss = simd_sum(x * x);
    if (lane == 0u) partial[sg] = ss;
    if (query) gate_out[off + tid] = half(data[d + tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint b = index ? sg & ~3u : 0u;
    float sum = (partial[b] + partial[b + 1u]) + (partial[b + 2u] + partial[b + 3u]);
    if (!index) sum += (partial[4] + partial[5]) + (partial[6] + partial[7]);
    const float inv = rsqrt(sum / float(index ? idx_d : d) + step.rms_eps);
    float y = (x * inv) * (1.0f + float(norm[j]));
    if (j < 64u) {
        const float rotated = (data[j ^ pairs] * inv) * (1.0f + float(norm[j ^ pairs]));
        y = y * c[lane] + (j < pairs ? -rotated : rotated) * s[lane];
    }
    if (index) idx_query_out[off + j] = half(y);
    else if (query) query_out[off + j] = half(y);
    else {
        const ulong dst = (ulong(start + m) * 2u + head - 16u) * qsa_q4_head_bytes(d);
        qsa_q4_quant_store_group(projected_v[off + tid], value_cache + dst, d, sg, lane);
        qsa_q4_quant_store_group(y, key_cache + dst, d, sg, lane);
    }
}

// Prefill sparse attention reading Q4_0 K/V cache.
// Identical ABI/Grid/TG to qsa_sparse_attn_kernel, except key/value caches store
// Q4_0 packed [B, kv_capacity, kv_heads, head_bytes] (144 B/head for D=256).
//
// Grid:        {query_heads, Q, B}
// Threadgroup: {256} (8 SIMD32 groups)
//
// Buffer ABI:
//   0: constant QSAParams& p        (batch_size, query_len, kv_len, kv_capacity, query_heads, kv_heads, head_dim%32==0, selected_per_query, softmax_scale)
//   1: device const half* query     [B, Q, query_heads, D] FP16
//   2: device const half* gate      [B, Q, query_heads, D] FP16 (unactivated)
//   3: device const uchar* key      [B, kv_capacity, kv_heads, head_bytes] Q4_0
//   4: device const uchar* value    [B, kv_capacity, kv_heads, head_bytes] Q4_0
//   5: device const int* selected   [B, Q, selected_per_query] int32 (-1 sentinel)
//   6: device half* out             [B, Q, query_heads, D] FP16 gated attention out
kernel void qsa_sparse_attn_q4kv_prefill_kernel(
    constant QSAParams& p [[buffer(0)]],
    device const half* query [[buffer(1)]],
    device const half* gate [[buffer(2)]],
    device const uchar* key [[buffer(3)]],
    device const uchar* value [[buffer(4)]],
    device const int* selected [[buffer(5)]],
    device half* out [[buffer(6)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint d = p.head_dim;
    if (group.x >= p.query_heads || group.y >= p.query_len || group.z >= p.batch_size ||
        d == 0 || d > max_head_dim || (d & 31u) != 0u || p.kv_heads == 0 ||
        p.query_heads % p.kv_heads != 0 || p.kv_len > p.kv_capacity)
        return;

    const ulong row = ulong(group.z) * p.query_len + group.y;
    const ulong offset = (row * p.query_heads + group.x) * d;
    const uint kv_head = group.x / (p.query_heads / p.kv_heads);
    const uint head_bytes = qsa_q4_head_bytes(d);
    const uint packed_bytes = d >> 1;
    const uint d8 = d >> 3;
    const ulong kv_stride_bytes = ulong(p.kv_heads) * head_bytes;
    device const uchar* k_base = key + (ulong(group.z) * p.kv_capacity * p.kv_heads + kv_head) * head_bytes;
    device const uchar* v_base = value + (ulong(group.z) * p.kv_capacity * p.kv_heads + kv_head) * head_bytes;
    device const int* indices = selected + row * p.selected_per_query;
    const bool k_aligned4 = ((head_bytes & 3u) == 0u) && ((reinterpret_cast<ulong>(k_base) & 3ul) == 0ul);

    alignas(16) threadgroup float4 q_even[32];
    alignas(16) threadgroup float4 q_odd[32];
    threadgroup float logits[simds], weights[simds];
    threadgroup int slots[simds];
    threadgroup float running_max, denominator, rescale;

    if (tid < d8) {
        auto qp = reinterpret_cast<device const half4*>(query + offset);
        const float4 q0 = float4(qp[2u * tid]);
        const float4 q1 = float4(qp[2u * tid + 1u]);
        q_even[tid] = float4(q0.x, q1.x, q0.z, q1.z);
        q_odd[tid]  = float4(q0.y, q1.y, q0.w, q1.w);
    }
    if (tid == 0) { running_max = -INFINITY; denominator = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float acc = 0.0f;
    for (uint base = 0; base < p.selected_per_query; base += simds) {
        const uint i = base + sg;
        const int pos = i < p.selected_per_query ? indices[i] : -1;
        const bool live = pos >= 0 && uint(pos) < p.kv_len && (i == 0 || pos != indices[i - 1u]);
        float dp = 0.0f;
        if (live && lane < d8) {
            device const uchar* kh = k_base + ulong(pos) * kv_stride_bytes;
            const uint kw = qsa_q4_load_word(kh, lane, k_aligned4);
            const uint kw8 = kw >> 8;
            const float ks = float(reinterpret_cast<device const half*>(kh + packed_bytes)[lane >> 2]);
            const float4 ke = float4(qsa_q4_even_centered_u8(kw, kw8));
            const float4 ko = float4(qsa_q4_odd_centered_u8(kw, kw8));
            dp = (dot(q_even[lane], ke) + dot(q_odd[lane], ko)) * ks;
        }
        const float score = simd_sum(dp);
        if (lane == 0) {
            slots[sg] = live ? pos : -1;
            logits[sg] = live ? score * p.softmax_scale : -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float new_max = running_max;
            for (uint j = 0; j < simds; ++j) new_max = max(new_max, logits[j]);
            rescale = denominator == 0.0f ? 1.0f : exp(running_max - new_max);
            float sum = denominator * rescale;
            for (uint j = 0; j < simds; ++j) {
                const float w = slots[j] >= 0 ? exp(logits[j] - new_max) : 0.0f;
                weights[j] = w;
                sum += w;
            }
            running_max = new_max;
            denominator = sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < d) {
            acc *= rescale;
            for (uint j = 0; j < simds; ++j) {
                const int slot = slots[j];
                if (slot >= 0) {
                    device const uchar* vh = v_base + ulong(slot) * kv_stride_bytes;
                    const uint bv = uint(vh[tid >> 1]);
                    const uint qv = (bv >> ((tid & 1u) * 4u)) & 0xfu;
                    const float vs = float(reinterpret_cast<device const half*>(vh + packed_bytes)[sg]);
                    acc = fma(weights[j] * vs, float(int(qv) - 8), acc);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < d) {
        const float attended = denominator > 0.0f ? acc / denominator : 0.0f;
        out[offset + tid] = half(attended * qwen_sigmoid(float(gate[offset + tid])));
    }
}

// Split-KV GQA-Grouped FlashDecoding sparse attention reading Q4_0 K/V cache (3.55x less KV DRAM).
// Identical ABI/Grid/TG to qsa_sparse_attn_flash_kernel, except key_cache/value_cache store
// Q4_0 packed [B, kv_capacity, 2, head_bytes] (144 B/head for D=256).
// Outputs identical FP32 partial_o / partial_ml -> pair directly with qsa_sparse_attn_combine_kernel.
//
// Grid:        {4, P, B}   (4 GQA groups of 4 Q-heads x P KV partitions x B; recommended P = 16 or 8)
// Threadgroup: {256}       (8 SIMD32 groups; each SIMD processes 4 KV tokens per 32-token tile)
//
// Buffer ABI:
//   0: constant DecodeStepState& step   (kv_len, complete_groups, use_identity_mask, group_size, token_budget, softmax_scale, head_dim=256, kv_capacity)
//   1: device const half* query         [B, 16, 256] FP16
//   2: device const uchar* key_cache    [B, kv_capacity, 2, head_bytes] Q4_0
//   3: device const uchar* value_cache  [B, kv_capacity, 2, head_bytes] Q4_0
//   4: device const int* selected       [B, token_budget + group_size - 1] int32 (unused when identity mask applies; bind dummy)
//   5: device float* partial_o          [B, 16, P, 256] FP32 out
//   6: device float2* partial_ml        [B, 16, P] float2 out ({max_logit, sum_exp})
kernel void qsa_sparse_attn_flash_q4kv_kernel(
    constant DecodeStepState& step [[buffer(0)]],
    device const half* query [[buffer(1)]],
    device const uchar* key_cache [[buffer(2)]],
    device const uchar* value_cache [[buffer(3)]],
    device const int* selected [[buffer(4)]],
    device float* partial_o [[buffer(5)]],
    device float2* partial_ml [[buffer(6)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint3 num_groups [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint q_heads = 16, kv_heads = 2, q_per_tg = 4;
    const uint d = step.head_dim;
    const uint gqa_grp = group.x, part = group.y, batch = group.z;
    const uint num_parts = num_groups.y;
    const uint q_base = gqa_grp * q_per_tg;
    if (gqa_grp >= q_heads / q_per_tg || part >= num_parts || d == 0 || d > max_head_dim ||
        (d & 31u) != 0u || step.kv_len > step.kv_capacity)
        return;

    const uint d8 = d >> 3; // 32 for D=256 (1 packed uint32 word = 8 elems per SIMD lane)
    const uint gs = step.group_size;
    const uint group_budget = gs != 0 ? step.token_budget / gs : 0u;
    const bool use_identity = (step.use_identity_mask != 0) || (gs == 0) ||
                              (step.complete_groups <= group_budget);
    const uint sel_width = step.token_budget + (gs > 0 ? gs - 1u : 0u);
    const uint total_items = use_identity ? step.kv_len : sel_width;

    const uint chunk = (total_items + num_parts - 1u) / num_parts;
    const uint start_idx = min(part * chunk, total_items);
    const uint end_idx = min(start_idx + chunk, total_items);

    if (start_idx >= end_idx) {
        for (uint qh = 0; qh < q_per_tg; ++qh) {
            const ulong part_idx = (ulong(batch) * q_heads + q_base + qh) * num_parts + part;
            if (tid < d) partial_o[part_idx * d + tid] = 0.0f;
            if (tid == 0) partial_ml[part_idx] = float2(-INFINITY, 0.0f);
        }
        return;
    }

    const uint head_bytes = qsa_q4_head_bytes(d);
    const uint packed_bytes = d >> 1;
    const uint kv_head = gqa_grp / (q_heads / (kv_heads * q_per_tg));
    const ulong kv_stride_bytes = ulong(kv_heads) * head_bytes;
    device const uchar* k_base = key_cache + (ulong(batch) * step.kv_capacity * kv_heads + kv_head) * head_bytes;
    device const uchar* v_base = value_cache + (ulong(batch) * step.kv_capacity * kv_heads + kv_head) * head_bytes;
    device const int* indices = selected + ulong(batch) * sel_width;
    const bool k_aligned4 = ((head_bytes & 3u) == 0u) && ((reinterpret_cast<ulong>(k_base) & 3ul) == 0ul);
    const bool v_aligned4 = ((head_bytes & 3u) == 0u) && ((reinterpret_cast<ulong>(v_base) & 3ul) == 0ul);
    const bool full_d256 = (d == 256u) && k_aligned4 && v_aligned4;

    // Cache 4 pre-scaled Q heads in even/odd nibble order (4 KiB TG SRAM).
    alignas(16) threadgroup float4 q_even[q_per_tg][32];
    alignas(16) threadgroup float4 q_odd[q_per_tg][32];
    for (uint i = tid; i < q_per_tg * d8; i += group_threads) {
        const uint qh = i / d8, w = i % d8;
        auto qp = reinterpret_cast<device const half4*>(query + (ulong(batch) * q_heads + q_base + qh) * d);
        const float4 q0 = float4(qp[2u * w]) * step.softmax_scale;
        const float4 q1 = float4(qp[2u * w + 1u]) * step.softmax_scale;
        q_even[qh][w] = float4(q0.x, q1.x, q0.z, q1.z);
        q_odd[qh][w]  = float4(q0.y, q1.y, q0.w, q1.w);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 acc_e[q_per_tg], acc_o[q_per_tg];
    float running_max[q_per_tg], running_l[q_per_tg];
    #pragma clang loop unroll(full)
    for (uint qh = 0; qh < q_per_tg; ++qh) {
        acc_e[qh] = float4(0.0f);
        acc_o[qh] = float4(0.0f);
        running_max[qh] = -INFINITY;
        running_l[qh] = 0.0f;
    }

    threadgroup float scores_tg[2][q_per_tg][32];
    const uint g_idx = lane >> 2;
    uint iter = 0;

    for (uint base = start_idx; base < end_idx; base += 32u, ++iter) {
        const uint buf = iter & 1u;
        int pos_reg[4];
        uint kw_reg[4];
        half ks_reg[4];

        // Phase A1: Issue all 4 Q4_0 K loads concurrently (144 B/tok) for 4-way DRAM MLP.
        #pragma clang loop unroll(full)
        for (uint u = 0; u < 4u; ++u) {
            const uint idx = base + sg * 4u + u;
            int pos = -1;
            if (idx < end_idx) {
                if (use_identity) {
                    pos = int(idx);
                } else {
                    const int p = indices[idx];
                    if (p >= 0 && uint(p) < step.kv_len && (idx == 0 || p != indices[idx - 1u]))
                        pos = p;
                }
            }
            pos_reg[u] = pos;
            if (pos >= 0) {
                device const uchar* kh = k_base + ulong(pos) * kv_stride_bytes;
                if (full_d256) {
                    kw_reg[u] = reinterpret_cast<device const uint*>(kh)[lane];
                    ks_reg[u] = reinterpret_cast<device const half*>(kh + 128u)[g_idx];
                } else if (lane < d8) {
                    kw_reg[u] = qsa_q4_load_word(kh, lane, k_aligned4);
                    ks_reg[u] = reinterpret_cast<device const half*>(kh + packed_bytes)[g_idx];
                } else {
                    kw_reg[u] = 0u;
                    ks_reg[u] = half(0.0h);
                }
            } else {
                kw_reg[u] = 0u;
                ks_reg[u] = half(0.0h);
            }
        }

        // Phase A2: Dequantize each K token ONCE in registers, score all 4 Q-heads.
        #pragma clang loop unroll(full)
        for (uint u = 0; u < 4u; ++u) {
            if (pos_reg[u] >= 0) {
                const uint kw = kw_reg[u];
                const uint kw8 = kw >> 8;
                const float ks = float(ks_reg[u]);
                const float4 ke = float4(qsa_q4_even_centered_u8(kw, kw8));
                const float4 ko = float4(qsa_q4_odd_centered_u8(kw, kw8));
                #pragma clang loop unroll(full)
                for (uint qh = 0; qh < q_per_tg; ++qh) {
                    const float dp = (full_d256 || lane < d8)
                        ? (dot(q_even[qh][lane], ke) + dot(q_odd[qh][lane], ko)) * ks
                        : 0.0f;
                    const float sc = simd_sum(dp);
                    if (lane == 0) scores_tg[buf][qh][sg * 4u + u] = sc;
                }
            } else if (lane == 0) {
                #pragma clang loop unroll(full)
                for (uint qh = 0; qh < q_per_tg; ++qh)
                    scores_tg[buf][qh][sg * 4u + u] = -INFINITY;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase B: 32-lane parallel SIMD online-softmax for all 4 Q-heads.
        float w_reg[q_per_tg];
        bool any_valid = false;
        #pragma clang loop unroll(full)
        for (uint qh = 0; qh < q_per_tg; ++qh) {
            const float s = scores_tg[buf][qh][lane];
            const float tile_max = simd_max(s);
            if (tile_max > -INFINITY) {
                any_valid = true;
                const float new_max = max(running_max[qh], tile_max);
                const float rescale = running_l[qh] == 0.0f ? 1.0f : exp(running_max[qh] - new_max);
                const float w = s > -INFINITY ? exp(s - new_max) : 0.0f;
                running_l[qh] = fma(running_l[qh], rescale, simd_sum(w));
                running_max[qh] = new_max;
                acc_e[qh] *= rescale;
                acc_o[qh] *= rescale;
                w_reg[qh] = w;
            } else {
                w_reg[qh] = 0.0f;
            }
        }

        // Phase C: Issue all 4 Q4_0 V loads concurrently, dequantize ONCE, update all 4 Q-heads.
        if (any_valid) {
            uint vw_reg[4];
            half vs_reg[4];
            #pragma clang loop unroll(full)
            for (uint u = 0; u < 4u; ++u) {
                const int pos = pos_reg[u];
                if (pos >= 0) {
                    device const uchar* vh = v_base + ulong(pos) * kv_stride_bytes;
                    if (full_d256) {
                        vw_reg[u] = reinterpret_cast<device const uint*>(vh)[lane];
                        vs_reg[u] = reinterpret_cast<device const half*>(vh + 128u)[g_idx];
                    } else if (lane < d8) {
                        vw_reg[u] = qsa_q4_load_word(vh, lane, v_aligned4);
                        vs_reg[u] = reinterpret_cast<device const half*>(vh + packed_bytes)[g_idx];
                    } else {
                        vw_reg[u] = 0u;
                        vs_reg[u] = half(0.0h);
                    }
                } else {
                    vw_reg[u] = 0u;
                    vs_reg[u] = half(0.0h);
                }
            }

            #pragma clang loop unroll(full)
            for (uint u = 0; u < 4u; ++u) {
                const float wt0 = simd_shuffle(w_reg[0], sg * 4u + u);
                const float wt1 = simd_shuffle(w_reg[1], sg * 4u + u);
                const float wt2 = simd_shuffle(w_reg[2], sg * 4u + u);
                const float wt3 = simd_shuffle(w_reg[3], sg * 4u + u);
                if (pos_reg[u] >= 0 && (full_d256 || lane < d8)) {
                    const uint vw = vw_reg[u];
                    const uint vw8 = vw >> 8;
                    const float vs = float(vs_reg[u]);
                    const float4 ve = float4(qsa_q4_even_centered_u8(vw, vw8));
                    const float4 vo = float4(qsa_q4_odd_centered_u8(vw, vw8));
                    const float ws0 = wt0 * vs, ws1 = wt1 * vs, ws2 = wt2 * vs, ws3 = wt3 * vs;
                    acc_e[0] = fma(ws0, ve, acc_e[0]); acc_o[0] = fma(ws0, vo, acc_o[0]);
                    acc_e[1] = fma(ws1, ve, acc_e[1]); acc_o[1] = fma(ws1, vo, acc_o[1]);
                    acc_e[2] = fma(ws2, ve, acc_e[2]); acc_o[2] = fma(ws2, vo, acc_o[2]);
                    acc_e[3] = fma(ws3, ve, acc_e[3]); acc_o[3] = fma(ws3, vo, acc_o[3]);
                }
            }
        }
    }

    // Phase D: Reduce per-SIMD accumulators across 8 SIMDs and un-permute even/odd to linear [0..D).
    alignas(16) threadgroup float4 red[simds][32];
    for (uint qh = 0; qh < q_per_tg; ++qh) {
        const ulong pid = (ulong(batch) * q_heads + q_base + qh) * num_parts + part;
        auto out4 = reinterpret_cast<device float4*>(partial_o + pid * d);

        red[sg][lane] = acc_e[qh];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float4 sum_e = float4(0.0f);
        if (sg == 0 && lane < d8) {
            sum_e = ((red[0][lane] + red[1][lane]) + (red[2][lane] + red[3][lane])) +
                    ((red[4][lane] + red[5][lane]) + (red[6][lane] + red[7][lane]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        red[sg][lane] = acc_o[qh];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0 && lane < d8) {
            const float4 sum_o = ((red[0][lane] + red[1][lane]) + (red[2][lane] + red[3][lane])) +
                                 ((red[4][lane] + red[5][lane]) + (red[6][lane] + red[7][lane]));
            out4[2u * lane]      = float4(sum_e.x, sum_o.x, sum_e.z, sum_o.z);
            out4[2u * lane + 1u] = float4(sum_e.y, sum_o.y, sum_e.w, sum_o.w);
        }
        if (tid == 0) partial_ml[pid] = float2(running_max[qh], running_l[qh]);
        if (qh + 1u < q_per_tg) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Batched M=1..8 Split-KV 4-way GQA-Grouped FlashDecoding sparse attention reading Q4_0 K/V cache.
// Identical ABI/Grid/TG to qsa_sparse_attn_flash_batch_kernel, except key_cache/value_cache store
// Q4_0 packed [B, kv_capacity, 2, head_bytes] (144 B/head for D=256).
// Outputs identical FP32 partial_o / partial_ml -> pair directly with qsa_sparse_attn_combine_batch_kernel.
//
// Grid:        {4, P, B * M}  ({4, P, M} for B=1; recommended P = 8 or 16; group.z = batch*M + m)
// Threadgroup: {256}          (8 SIMD32 groups; each SIMD processes 4 KV tokens per 32-token tile)
//
// Buffer ABI:
//   0: constant DecodeStepState& step  (pos, query_tokens=M, group_size, token_budget, softmax_scale, head_dim=256, kv_capacity)
//   1: device const half* query        [B, M, 16, 256] FP16
//   2: device const uchar* key_cache   [B, kv_capacity, 2, head_bytes] Q4_0
//   3: device const uchar* value_cache [B, kv_capacity, 2, head_bytes] Q4_0
//   4: device const int* selected      [B, M, token_budget + group_size - 1] int32 (unused when kv_len_m <= 2051; bind dummy)
//   5: device float* partial_o         [B, M, 16, P, 256] FP32 out
//   6: device float2* partial_ml       [B, M, 16, P] float2 out ({max_logit, sum_exp})
struct QsaFlashScratch {
    alignas(16) float4 query[simds][32];
    alignas(16) float4 odd_partial[simds][32];
    float scores[2][4][32];
};

template <bool FixedDense = false>
inline void qsa_sparse_attn_flash_batch_q4kv(
    threadgroup QsaFlashScratch& scratch,
    constant DecodeStepState& step, device const half* query, device const uchar* key_cache,
    device const uchar* value_cache, device const int* selected, device float* partial_o,
    device float2* partial_ml, uint3 group, uint3 num_groups, uint tid, uint sg, uint lane) {
    constexpr uint q_heads = 16, kv_heads = 2, q_per_tg = 4;
    const uint d = FixedDense ? 256u : step.head_dim;
    const uint M = step.query_tokens;
    const uint gqa_grp = group.x, part = group.y, row = group.z;
    const uint num_parts = num_groups.y;
    const uint q_base = gqa_grp * q_per_tg;
    if (M == 0 || gqa_grp >= q_heads / q_per_tg || part >= num_parts || d == 0 || d > max_head_dim ||
        (d & 31u) != 0u)
        return;

    const uint batch = FixedDense ? 0u : row / M;
    const uint m = FixedDense ? row : row % M;
    const uint kv_len_m = step.pos + m + 1u;
    if (kv_len_m > step.kv_capacity) return;

    const uint d8 = d >> 3;
    const uint gs = step.group_size;
    const uint group_budget = gs != 0 ? step.token_budget / gs : 0u;
    const uint complete_m = gs != 0 ? (kv_len_m / gs) : 0u;
    const bool use_identity = FixedDense || (gs == 0) || (group_budget == 0) || (complete_m <= group_budget);
    const uint sel_width = step.token_budget + (gs > 0 ? gs - 1u : 0u);
    const uint total_items = use_identity ? kv_len_m : sel_width;

    const uint chunk = (total_items + num_parts - 1u) / num_parts;
    const uint start_idx = min(part * chunk, total_items);
    const uint end_idx = min(start_idx + chunk, total_items);

    if (start_idx >= end_idx) {
        for (uint qh = 0; qh < q_per_tg; ++qh) {
            const ulong part_idx = (ulong(row) * q_heads + q_base + qh) * num_parts + part;
            if (tid < d) partial_o[part_idx * d + tid] = 0.0f;
            if (tid == 0) partial_ml[part_idx] = float2(-INFINITY, 0.0f);
        }
        return;
    }

    const uint head_bytes = qsa_q4_head_bytes(d);
    const uint packed_bytes = d >> 1;
    const uint kv_head = gqa_grp / (q_heads / (kv_heads * q_per_tg));
    const ulong kv_stride_bytes = ulong(kv_heads) * head_bytes;
    device const uchar* k_base = key_cache + (ulong(batch) * step.kv_capacity * kv_heads + kv_head) * head_bytes;
    device const uchar* v_base = value_cache + (ulong(batch) * step.kv_capacity * kv_heads + kv_head) * head_bytes;
    device const int* indices = selected + ulong(row) * sel_width;
    const bool k_aligned4 = FixedDense || ((head_bytes & 3u) == 0u) && ((reinterpret_cast<ulong>(k_base) & 3ul) == 0ul);
    const bool v_aligned4 = FixedDense || ((head_bytes & 3u) == 0u) && ((reinterpret_cast<ulong>(v_base) & 3ul) == 0ul);
    const bool full_d256 = FixedDense || ((d == 256u) && k_aligned4 && v_aligned4);

    // Reuse the query cache for even-nibble partials after the last score barrier.
    auto q_even = scratch.query;
    auto q_odd = scratch.query + q_per_tg;
    for (uint i = tid; i < q_per_tg * d8; i += group_threads) {
        const uint qh = i / d8, w = i % d8;
        auto qp = reinterpret_cast<device const half4*>(query + (ulong(row) * q_heads + q_base + qh) * d);
        const float4 q0 = float4(qp[2u * w]) * step.softmax_scale;
        const float4 q1 = float4(qp[2u * w + 1u]) * step.softmax_scale;
        q_even[qh][w] = float4(q0.x, q1.x, q0.z, q1.z);
        q_odd[qh][w]  = float4(q0.y, q1.y, q0.w, q1.w);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 acc_e[q_per_tg], acc_o[q_per_tg];
    float running_max[q_per_tg], running_l[q_per_tg];
    #pragma clang loop unroll(full)
    for (uint qh = 0; qh < q_per_tg; ++qh) {
        acc_e[qh] = float4(0.0f);
        acc_o[qh] = float4(0.0f);
        running_max[qh] = -INFINITY;
        running_l[qh] = 0.0f;
    }

    const uint g_idx = lane >> 2;
    uint iter = 0;

    for (uint base = start_idx; base < end_idx; base += 32u, ++iter) {
        const uint buf = iter & 1u;
        int pos_reg[4];
        uint kw_reg[4];
        half ks_reg[4];

        #pragma clang loop unroll(full)
        for (uint u = 0; u < 4u; ++u) {
            const uint idx = base + sg * 4u + u;
            int pos = -1;
            if (idx < end_idx) {
                if (use_identity) {
                    pos = int(idx);
                } else {
                    const int p = indices[idx];
                    if (p >= 0 && uint(p) < kv_len_m && (idx == 0 || p != indices[idx - 1u]))
                        pos = p;
                }
            }
            pos_reg[u] = pos;
            if (pos >= 0) {
                device const uchar* kh = k_base + ulong(pos) * kv_stride_bytes;
                if (full_d256) {
                    kw_reg[u] = reinterpret_cast<device const uint*>(kh)[lane];
                    ks_reg[u] = reinterpret_cast<device const half*>(kh + 128u)[g_idx];
                } else if (lane < d8) {
                    kw_reg[u] = qsa_q4_load_word(kh, lane, k_aligned4);
                    ks_reg[u] = reinterpret_cast<device const half*>(kh + packed_bytes)[g_idx];
                } else {
                    kw_reg[u] = 0u;
                    ks_reg[u] = half(0.0h);
                }
            } else {
                kw_reg[u] = 0u;
                ks_reg[u] = half(0.0h);
            }
        }

        #pragma clang loop unroll(full)
        for (uint u = 0; u < 4u; ++u) {
            if (pos_reg[u] >= 0) {
                const uint kw = kw_reg[u];
                const uint kw8 = kw >> 8;
                const float ks = float(ks_reg[u]);
                const float4 ke = float4(qsa_q4_even_centered_u8(kw, kw8));
                const float4 ko = float4(qsa_q4_odd_centered_u8(kw, kw8));
                #pragma clang loop unroll(full)
                for (uint qh = 0; qh < q_per_tg; ++qh) {
                    const float dp = (full_d256 || lane < d8)
                        ? (dot(q_even[qh][lane], ke) + dot(q_odd[qh][lane], ko)) * ks
                        : 0.0f;
                    const float sc = simd_sum(dp);
                    if (lane == 0) scratch.scores[buf][qh][sg * 4u + u] = sc;
                }
            } else if (lane == 0) {
                #pragma clang loop unroll(full)
                for (uint qh = 0; qh < q_per_tg; ++qh)
                    scratch.scores[buf][qh][sg * 4u + u] = -INFINITY;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float w_reg[q_per_tg];
        bool any_valid = false;
        #pragma clang loop unroll(full)
        for (uint qh = 0; qh < q_per_tg; ++qh) {
            const float s = scratch.scores[buf][qh][lane];
            const float tile_max = simd_max(s);
            if (tile_max > -INFINITY) {
                any_valid = true;
                const float new_max = max(running_max[qh], tile_max);
                const float rescale = running_l[qh] == 0.0f ? 1.0f : exp(running_max[qh] - new_max);
                const float w = s > -INFINITY ? exp(s - new_max) : 0.0f;
                running_l[qh] = fma(running_l[qh], rescale, simd_sum(w));
                running_max[qh] = new_max;
                acc_e[qh] *= rescale;
                acc_o[qh] *= rescale;
                w_reg[qh] = w;
            } else {
                w_reg[qh] = 0.0f;
            }
        }

        if (any_valid) {
            uint vw_reg[4];
            half vs_reg[4];
            #pragma clang loop unroll(full)
            for (uint u = 0; u < 4u; ++u) {
                const int pos = pos_reg[u];
                if (pos >= 0) {
                    device const uchar* vh = v_base + ulong(pos) * kv_stride_bytes;
                    if (full_d256) {
                        vw_reg[u] = reinterpret_cast<device const uint*>(vh)[lane];
                        vs_reg[u] = reinterpret_cast<device const half*>(vh + 128u)[g_idx];
                    } else if (lane < d8) {
                        vw_reg[u] = qsa_q4_load_word(vh, lane, v_aligned4);
                        vs_reg[u] = reinterpret_cast<device const half*>(vh + packed_bytes)[g_idx];
                    } else {
                        vw_reg[u] = 0u;
                        vs_reg[u] = half(0.0h);
                    }
                } else {
                    vw_reg[u] = 0u;
                    vs_reg[u] = half(0.0h);
                }
            }

            #pragma clang loop unroll(full)
            for (uint u = 0; u < 4u; ++u) {
                const float wt0 = simd_shuffle(w_reg[0], sg * 4u + u);
                const float wt1 = simd_shuffle(w_reg[1], sg * 4u + u);
                const float wt2 = simd_shuffle(w_reg[2], sg * 4u + u);
                const float wt3 = simd_shuffle(w_reg[3], sg * 4u + u);
                if (pos_reg[u] >= 0 && (full_d256 || lane < d8)) {
                    const uint vw = vw_reg[u];
                    const uint vw8 = vw >> 8;
                    const float vs = float(vs_reg[u]);
                    const float4 ve = float4(qsa_q4_even_centered_u8(vw, vw8));
                    const float4 vo = float4(qsa_q4_odd_centered_u8(vw, vw8));
                    const float ws0 = wt0 * vs, ws1 = wt1 * vs, ws2 = wt2 * vs, ws3 = wt3 * vs;
                    acc_e[0] = fma(ws0, ve, acc_e[0]); acc_o[0] = fma(ws0, vo, acc_o[0]);
                    acc_e[1] = fma(ws1, ve, acc_e[1]); acc_o[1] = fma(ws1, vo, acc_o[1]);
                    acc_e[2] = fma(ws2, ve, acc_e[2]); acc_o[2] = fma(ws2, vo, acc_o[2]);
                    acc_e[3] = fma(ws3, ve, acc_e[3]); acc_o[3] = fma(ws3, vo, acc_o[3]);
                }
            }
        }
    }

    const auto sum_simds = [&](threadgroup const float4 (*v)[32]) {
        return ((v[0][lane] + v[1][lane]) + (v[2][lane] + v[3][lane])) +
               ((v[4][lane] + v[5][lane]) + (v[6][lane] + v[7][lane]));
    };
    for (uint qh = 0; qh < q_per_tg; ++qh) {
        const ulong pid = (ulong(row) * q_heads + q_base + qh) * num_parts + part;
        auto out4 = reinterpret_cast<device float4*>(partial_o + pid * d);

        scratch.query[sg][lane] = acc_e[qh];
        scratch.odd_partial[sg][lane] = acc_o[qh];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0 && lane < d8) {
            const float4 sum_e = sum_simds(scratch.query);
            const float4 sum_o = sum_simds(scratch.odd_partial);
            out4[2u * lane]      = float4(sum_e.x, sum_o.x, sum_e.z, sum_o.z);
            out4[2u * lane + 1u] = float4(sum_e.y, sum_o.y, sum_e.w, sum_o.w);
        }
        if (tid == 0) partial_ml[pid] = float2(running_max[qh], running_l[qh]);
        if (qh + 1u < q_per_tg) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

struct QsaShortScratch {
    alignas(16) float4 query[simds][32];
    alignas(16) float4 odd_partial[simds][32];
    float scores[2][4][16];
};

// Each half-threadgroup computes one of the existing eight logical partitions.
// At most sixteen positions are present per partition. The absent four SIMDs
// contribute zeros in the same FP32 reduction tree as the full kernel.
inline void qsa_sparse_attn_short_q4kv(
    threadgroup QsaShortScratch& scratch,
    constant DecodeStepState& step, device const half* query, device const uchar* key_cache,
    device const uchar* value_cache, device float* partial_o, device float2* partial_ml,
    uint3 group, uint tid, uint sg, uint lane) {
    constexpr uint heads = 16, q_per_group = 4, d = 256, parts = 8;
    constexpr uint head_bytes = 144, kv_heads = 2, packed_bytes = 128;
    const uint m = group.z;
    const uint kv_len = step.pos + m + 1u;
    const uint part_pair = sg >> 2, local_simd = sg & 3u;
    const uint part = 2u * group.y + part_pair;
    const uint chunk = (kv_len + parts - 1u) / parts;
    const uint begin = part * chunk;
    const uint end = min(begin + chunk, kv_len);
    const uint q_base = group.x * q_per_group;
    const uint kv_head = group.x / 2u;
    device const uchar* k_base = key_cache + kv_head * head_bytes;
    device const uchar* v_base = value_cache + kv_head * head_bytes;

    auto q_even = scratch.query;
    auto q_odd = scratch.query + q_per_group;
    if (tid < q_per_group * 32u) {
        const uint qh = tid >> 5, w = tid & 31u;
        auto qp = reinterpret_cast<device const half4*>(query + (ulong(m) * heads + q_base + qh) * d);
        const float4 q0 = float4(qp[2u * w]) * step.softmax_scale;
        const float4 q1 = float4(qp[2u * w + 1u]) * step.softmax_scale;
        q_even[qh][w] = float4(q0.x, q1.x, q0.z, q1.z);
        q_odd[qh][w] = float4(q0.y, q1.y, q0.w, q1.w);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint g_idx = lane >> 2;
    bool live[q_per_group];
    uint kw[q_per_group];
    half kscale[q_per_group];
    #pragma clang loop unroll(full)
    for (uint u = 0; u < q_per_group; ++u) {
        const uint pos = begin + local_simd * 4u + u;
        live[u] = pos < end;
        if (live[u]) {
            const auto k = k_base + ulong(pos) * (kv_heads * head_bytes);
            kw[u] = reinterpret_cast<device const uint*>(k)[lane];
            kscale[u] = reinterpret_cast<device const half*>(k + packed_bytes)[g_idx];
        }
    }
    #pragma clang loop unroll(full)
    for (uint u = 0; u < q_per_group; ++u) {
        if (live[u]) {
            const uint word = kw[u];
            const uint lower = word >> 8;
            const float4 ke = float4(qsa_q4_even_centered_u8(word, lower));
            const float4 ko = float4(qsa_q4_odd_centered_u8(word, lower));
            const float scale = float(kscale[u]);
            #pragma clang loop unroll(full)
            for (uint qh = 0; qh < q_per_group; ++qh) {
                const float dp = (dot(q_even[qh][lane], ke) + dot(q_odd[qh][lane], ko)) * scale;
                const float value = simd_sum(dp);
                if (lane == 0) scratch.scores[part_pair][qh][local_simd * 4u + u] = value;
            }
        } else if (lane == 0) {
            #pragma clang loop unroll(full)
            for (uint qh = 0; qh < q_per_group; ++qh)
                scratch.scores[part_pair][qh][local_simd * 4u + u] = -INFINITY;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 acc_e[q_per_group], acc_o[q_per_group];
    float weight[q_per_group], maxima[q_per_group], sums[q_per_group];
    #pragma clang loop unroll(full)
    for (uint qh = 0; qh < q_per_group; ++qh) {
        const float s = lane < 16u ? scratch.scores[part_pair][qh][lane] : -INFINITY;
        const float tile_max = simd_max(s);
        const bool active = tile_max > -INFINITY;
        maxima[qh] = active ? tile_max : -INFINITY;
        weight[qh] = active && s > -INFINITY ? exp(s - tile_max) : 0.0f;
        sums[qh] = simd_sum(weight[qh]);
        acc_e[qh] = float4(0.0f);
        acc_o[qh] = float4(0.0f);
    }

    uint vw[q_per_group];
    half vscale[q_per_group];
    #pragma clang loop unroll(full)
    for (uint u = 0; u < q_per_group; ++u) {
        const uint pos = begin + local_simd * 4u + u;
        if (live[u]) {
            const auto v = v_base + ulong(pos) * (kv_heads * head_bytes);
            vw[u] = reinterpret_cast<device const uint*>(v)[lane];
            vscale[u] = reinterpret_cast<device const half*>(v + packed_bytes)[g_idx];
        }
    }
    #pragma clang loop unroll(full)
    for (uint u = 0; u < q_per_group; ++u) {
        if (live[u]) {
            const uint word = vw[u];
            const uint lower = word >> 8;
            const float4 ve = float4(qsa_q4_even_centered_u8(word, lower));
            const float4 vo = float4(qsa_q4_odd_centered_u8(word, lower));
            #pragma clang loop unroll(full)
            for (uint qh = 0; qh < q_per_group; ++qh) {
                const float ws = simd_shuffle(weight[qh], local_simd * 4u + u) * float(vscale[u]);
                acc_e[qh] = fma(ws, ve, acc_e[qh]);
                acc_o[qh] = fma(ws, vo, acc_o[qh]);
            }
        }
    }

    const uint first = part_pair * 4u;
    const auto reduce = [&](threadgroup const float4 (*v)[32]) {
        return ((v[first][lane] + v[first + 1u][lane]) +
                (v[first + 2u][lane] + v[first + 3u][lane])) + float4(0.0f);
    };
    for (uint qh = 0; qh < q_per_group; ++qh) {
        const ulong pid = (ulong(m) * heads + q_base + qh) * parts + part;
        scratch.query[sg][lane] = acc_e[qh];
        scratch.odd_partial[sg][lane] = acc_o[qh];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (local_simd == 0u) {
            auto out4 = reinterpret_cast<device float4*>(partial_o + pid * d);
            const float4 e = reduce(scratch.query), o = reduce(scratch.odd_partial);
            out4[2u * lane] = float4(e.x, o.x, e.z, o.z);
            out4[2u * lane + 1u] = float4(e.y, o.y, e.w, o.w);
            if (lane == 0u) partial_ml[pid] = float2(maxima[qh], sums[qh]);
        }
        if (qh + 1u < q_per_group) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Dispatch one four-SIMD group per logical split and pair of consecutive query rows.
template <uint KeysPerSimd>
struct QsaQueryPairScratch {
    float4 q_even[2][4][32], q_odd[2][4][32];
    float partial_qk[2][4][KeysPerSimd * 4];
    float4 partial_e_tg[4][32], partial_o_tg[4][32];
    float4 upper_e[KeysPerSimd == 8 ? 4 : 1][KeysPerSimd == 8 ? 32 : 1];
    float4 upper_o[KeysPerSimd == 8 ? 4 : 1][KeysPerSimd == 8 ? 32 : 1];
};

template <uint KeysPerSimd>
inline void qsa_query_pair_q4kv(
    threadgroup QsaQueryPairScratch<KeysPerSimd>& scratch, constant DecodeStepState& step,
    device const half* query, device const uchar* key_cache, device const uchar* value_cache,
    device float* partial_o, device float2* partial_ml, uint3 group, uint sg, uint lane) {
    constexpr uint heads = 16, head_width = 256, partitions = qsa_verify_partitions, head_bytes = 144;
    constexpr uint cache_limit = KeysPerSimd == 4 ? qsa_short_cache_tokens : qsa_query_pair_cache_tokens;
    if (step.head_dim != head_width || group.x >= 4u || group.y >= partitions ||
        step.pos > cache_limit || step.query_tokens > cache_limit - step.pos ||
        step.pos + step.query_tokens > min(step.kv_capacity, step.token_budget))
        return;
    // At a boundary, leave row zero alone so each subsequent pair starts at an odd key count.
    const bool shifted = qsa_query_pair_starts_with_single(step.pos, step.query_tokens);
    const bool first_single = shifted && group.z == 0;
    const uint row0 = group.z * 2u - uint(shifted && !first_single);
    if (row0 >= step.query_tokens) return;
    const uint count = first_single ? 1u : min(step.query_tokens - row0, 2u);
    const uint part = group.y;
    const uint kv_head = group.x / 2u, q_base = group.x * 4u;
    const uint first_kv_len = step.pos + row0 + 1u;
    if (count == 2u && first_kv_len % partitions == 0u) return;
    const uint chunk = (first_kv_len + partitions - 1u) / partitions;
    const uint split_begin = part * chunk;
    const uint split_end = split_begin + chunk;
    const uint visible_end = min(split_end, first_kv_len + count - 1u);
    for (uint r = 0; r < count; ++r) {
        const auto q = reinterpret_cast<device const half4*>(
            query + ((ulong(row0 + r) * heads + q_base + sg) * head_width));
        const float4 q0 = float4(q[2u * lane]) * step.softmax_scale;
        const float4 q1 = float4(q[2u * lane + 1u]) * step.softmax_scale;
        scratch.q_even[r][sg][lane] = float4(q0.x, q1.x, q0.z, q1.z);
        scratch.q_odd[r][sg][lane] = float4(q0.y, q1.y, q0.w, q1.w);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint keys[KeysPerSimd], values[KeysPerSimd];
    half key_scales[KeysPerSimd], value_scales[KeysPerSimd];
    uint positions[KeysPerSimd];
    // The second group stays in its original reduction lanes.
    const auto slot = [&](uint i) { return sg * 4u + (i & 3u) + (i >= 4u ? 16u : 0u); };
    #pragma clang loop unroll(full)
    for (uint i = 0; i < KeysPerSimd; ++i) {
        const uint pos = split_begin + slot(i);
        positions[i] = pos;
        if (pos < visible_end) {
            const ulong offset = (ulong(pos) * 2u + kv_head) * head_bytes;
            const auto k = key_cache + offset;
            const auto v = value_cache + offset;
            keys[i] = reinterpret_cast<device const uint*>(k)[lane];
            key_scales[i] = reinterpret_cast<device const half*>(k + 128u)[lane >> 2u];
            values[i] = reinterpret_cast<device const uint*>(v)[lane];
            value_scales[i] = reinterpret_cast<device const half*>(v + 128u)[lane >> 2u];
        }
    }
    for (uint row = 0; row < count; ++row) {
        const uint end = min(split_end, first_kv_len + row);
        #pragma clang loop unroll(full)
        for (uint i = 0; i < KeysPerSimd; ++i) {
            if (positions[i] < end) {
                const uint word = keys[i];
                const float scale = float(key_scales[i]);
                const float4 ke = float4(qsa_q4_even_centered_u8(word, word >> 8u));
                const float4 ko = float4(qsa_q4_odd_centered_u8(word, word >> 8u));
                #pragma clang loop unroll(full)
                for (uint q = 0; q < 4u; ++q) {
                    const float score = simd_sum((dot(scratch.q_even[row][q][lane], ke) + dot(scratch.q_odd[row][q][lane], ko)) * scale);
                    if (lane == 0) scratch.partial_qk[row][q][slot(i)] = score;
                }
            } else if (lane == 0) {
                #pragma clang loop unroll(full)
                for (uint q = 0; q < 4u; ++q)
                    scratch.partial_qk[row][q][slot(i)] = -INFINITY;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint row = 0; row < count; ++row) {
        const uint end = min(split_end, first_kv_len + row);
        for (uint q = 0; q < 4u; ++q) {
            const float score = lane < KeysPerSimd * 4u ? scratch.partial_qk[row][q][lane] : -INFINITY;
            const float max_score = simd_max(score);
            const float w = score > -INFINITY ? exp(score - max_score):0.0f;
            const float sum = simd_sum(w);
            float4 even = 0.0f, odd = 0.0f, high_e = 0.0f, high_o = 0.0f;
            #pragma clang loop unroll(full)
            for (uint i = 0; i < KeysPerSimd; ++i) {
                if (positions[i] < end) {
                    const uint word = values[i];
                    const float scale = float(value_scales[i]);
                    const float ws = simd_shuffle(w, slot(i)) * scale;
                    const float4 ev = float4(qsa_q4_even_centered_u8(word, word >> 8u));
                    const float4 od = float4(qsa_q4_odd_centered_u8(word, word >> 8u));
                    if (i < 4u) {
                        even = fma(ws, ev, even);
                        odd = fma(ws, od, odd);
                    } else {
                        high_e = fma(ws, ev, high_e);
                        high_o = fma(ws, od, high_o);
                    }
                }
            }
            scratch.partial_e_tg[sg][lane] = even;
            scratch.partial_o_tg[sg][lane] = odd;
            if constexpr (KeysPerSimd == 8) {
                scratch.upper_e[sg][lane] = high_e;
                scratch.upper_o[sg][lane] = high_o;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0) {
                const ulong output = ((ulong(row0 + row) * heads + q_base + q) * partitions + part);
                auto dst = reinterpret_cast<device float4*>(partial_o + output * head_width);
                float4 even_sum = ((scratch.partial_e_tg[0][lane] + scratch.partial_e_tg[1][lane]) +
                                         (scratch.partial_e_tg[2][lane] + scratch.partial_e_tg[3][lane]));
                if constexpr (KeysPerSimd == 8) {
                    even_sum += (scratch.upper_e[0][lane] + scratch.upper_e[1][lane]) +
                                  (scratch.upper_e[2][lane] + scratch.upper_e[3][lane]);
                } else {
                    even_sum += 0.0f;
                }
                float4 odd_sum = ((scratch.partial_o_tg[0][lane] + scratch.partial_o_tg[1][lane]) +
                                         (scratch.partial_o_tg[2][lane] + scratch.partial_o_tg[3][lane]));
                if constexpr (KeysPerSimd == 8) {
                    odd_sum += (scratch.upper_o[0][lane] + scratch.upper_o[1][lane]) +
                                  (scratch.upper_o[2][lane] + scratch.upper_o[3][lane]);
                } else {
                    odd_sum += 0.0f;
                }
                dst[2u * lane] = float4(even_sum.x, odd_sum.x, even_sum.z, odd_sum.z);
                dst[2u * lane + 1u] = float4(even_sum.y, odd_sum.y, even_sum.w, odd_sum.w);
                if (lane == 0) partial_ml[output] = float2(max_score, sum);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void qsa_query_pair_q4kv_kernel(
    constant DecodeStepState& step [[buffer(0)]], device const half* query [[buffer(1)]],
    device const uchar* key_cache [[buffer(2)]], device const uchar* value_cache [[buffer(3)]],
    device float* partial_o [[buffer(4)]], device float2* partial_ml [[buffer(5)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup QsaQueryPairScratch<4> scratch;
    qsa_query_pair_q4kv(scratch, step, query, key_cache, value_cache, partial_o, partial_ml, group, sg, lane);
}

kernel void qsa_query_pair_wide_q4kv_kernel(
    constant DecodeStepState& step [[buffer(0)]], device const half* query [[buffer(1)]],
    device const uchar* key_cache [[buffer(2)]], device const uchar* value_cache [[buffer(3)]],
    device float* partial_o [[buffer(4)]], device float2* partial_ml [[buffer(5)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup QsaQueryPairScratch<8> scratch;
    qsa_query_pair_q4kv(scratch, step, query, key_cache, value_cache, partial_o, partial_ml, group, sg, lane);
}

kernel void qsa_sparse_attn_flash_batch_q4kv_kernel(
    constant DecodeStepState& step [[buffer(0)]],
    device const half* query [[buffer(1)]],
    device const uchar* key_cache [[buffer(2)]],
    device const uchar* value_cache [[buffer(3)]],
    device const int* selected [[buffer(4)]],
    device float* partial_o [[buffer(5)]],
    device float2* partial_ml [[buffer(6)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint3 num_groups [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    union Scratch {
        QsaFlashScratch full;
        QsaShortScratch short_tile;
    };
    threadgroup Scratch scratch;
    const uint kv_len = step.pos + step.query_tokens;
    const bool fixed_dense = step.head_dim == 256u && num_groups.y == qsa_verify_partitions &&
        num_groups.z == step.query_tokens && kv_len <= min(step.kv_capacity, step.token_budget) &&
        ((reinterpret_cast<ulong>(key_cache) | reinterpret_cast<ulong>(value_cache)) & 3ul) == 0ul;
    if (fixed_dense && kv_len <= qsa_short_cache_tokens) {
        // Four groups write eight unchanged logical partitions. The remaining
        // groups are empty, so short and long contexts can share a verifier ICB.
        if (group.y < 4u)
            qsa_sparse_attn_short_q4kv(scratch.short_tile, step, query, key_cache, value_cache,
                                        partial_o, partial_ml, group, tid, sg, lane);
    } else if (fixed_dense) {
        qsa_sparse_attn_flash_batch_q4kv<true>(scratch.full, step, query, key_cache, value_cache, selected,
                                              partial_o, partial_ml, group, num_groups, tid, sg, lane);
    } else {
        qsa_sparse_attn_flash_batch_q4kv(scratch.full, step, query, key_cache, value_cache, selected,
                                         partial_o, partial_ml, group, num_groups, tid, sg, lane);
    }
}

kernel void qsa_verify_sparse_fallback_kernel(
    constant DecodeStepState& step [[buffer(0)]],
    device const half* query [[buffer(1)]],
    device const uchar* key_cache [[buffer(2)]],
    device const uchar* value_cache [[buffer(3)]],
    device const int* selected [[buffer(4)]],
    device float* partial_o [[buffer(5)]],
    device float2* partial_ml [[buffer(6)]],
    device const uint* union_counts [[buffer(7)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint3 num_groups [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    if (union_counts[group.z / qsa_union_rows] != 0u) return;
    threadgroup QsaFlashScratch scratch;
    qsa_sparse_attn_flash_batch_q4kv(scratch, step, query, key_cache, value_cache, selected,
                                     partial_o, partial_ml, group, num_groups, tid, sg, lane);
}

// ============================================================================
// Wave 1A: Ultra-Fast QSA Prefill (8:1 GQA Q4KV FlashPrefill + Dense MPP + Fast Indexer)
// ============================================================================
namespace {
using QsaMppExt2 = dextents<int, 2>;
using QsaMppTgHalfInline = tensor<threadgroup half, QsaMppExt2, tensor_inline>;

inline array<int, 2> qsa_row_major(uint stride) { return {1, int(stride)}; }
} // namespace

// Wave 1A: 8:1 GQA-Shared Q4_0 KV FlashPrefill with simdgroup_matrix Tensor Acceleration!
// Supports BOTH sparse `selected` (kv_len > 2051) AND dense causal (selected_per_query == 0).
// Each threadgroup serves ALL `gqa = query_heads / kv_heads` (8 for Qwen4) query heads sharing one
// KV head: all 128 threads (4 SIMDs) cooperatively load & dequantize Bc = 32 Q4_0 K/V tokens ONCE
// (8x less KV DRAM/L2 traffic & 8x less Q4_0 dequant work!), then compute Q@K^T [8,32] and P@V [8,256]
// via Apple GPU hardware simdgroup_matrix<half,8,8> -> simdgroup_matrix<float,8,8> ops with 32-lane
// full-width parallel online softmax!
//
// Identical 7-buffer ABI to qsa_sparse_attn_q4kv_prefill_kernel!
//   - When p.selected_per_query > 0: sparse mode reading selected[B, Q, selected_per_query] (-1 sentinel).
//   - When p.selected_per_query == 0: dense causal mode attending [0 .. kv_len - query_len + q_tok] (selected unused).
//
// Grid:        {kv_heads, query_len, batch_size}   ({2, T, B} for Qwen4)
// Threadgroup: {128} (4 SIMD32 groups; hardware simdgroup_matrix fast path for D==256, gqa<=8; general fallback otherwise)
//
// Buffer ABI:
//   0: constant QSAParams& p        (batch_size, query_len, kv_len, kv_capacity, query_heads, kv_heads, head_dim%32==0, selected_per_query, softmax_scale)
//   1: device const half* query     [B, Q, query_heads, D] FP16
//   2: device const half* gate      [B, Q, query_heads, D] FP16 (unactivated)
//   3: device const uchar* key      [B, kv_capacity, kv_heads, head_bytes] Q4_0
//   4: device const uchar* value    [B, kv_capacity, kv_heads, head_bytes] Q4_0
//   5: device const int* selected   [B, Q, selected_per_query] int32 (unused when selected_per_query==0; bind dummy)
//   6: device half* out             [B, Q, query_heads, D] FP16 gated attention out
kernel void qsa_sparse_attn_q4kv_prefill_gqa_kernel(
    constant QSAParams& p [[buffer(0)]],
    device const half* query [[buffer(1)]],
    device const half* gate [[buffer(2)]],
    device const uchar* key [[buffer(3)]],
    device const uchar* value [[buffer(4)]],
    device const int* selected [[buffer(5)]],
    device half* out [[buffer(6)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_count [[simdgroups_per_threadgroup]]) {
    const uint d = p.head_dim;
    const uint kv_head = group.x, q_tok = group.y, batch = group.z;
    if (kv_head >= p.kv_heads || q_tok >= p.query_len || batch >= p.batch_size ||
        d == 0u || d > max_head_dim || (d & 31u) != 0u ||
        p.kv_heads == 0u || p.query_heads % p.kv_heads != 0u || p.kv_len > p.kv_capacity)
        return;

    const uint gqa = p.query_heads / p.kv_heads;
    const uint head_bytes = qsa_q4_head_bytes(d);
    const ulong kv_stride_bytes = ulong(p.kv_heads) * head_bytes;
    const ulong row = ulong(batch) * p.query_len + q_tok;

    device const uchar* k_base = key + (ulong(batch) * p.kv_capacity * p.kv_heads + kv_head) * head_bytes;
    device const uchar* v_base = value + (ulong(batch) * p.kv_capacity * p.kv_heads + kv_head) * head_bytes;
    device const int* indices = selected + row * p.selected_per_query;

    const bool k_aligned4 = ((head_bytes & 3u) == 0u) && ((reinterpret_cast<ulong>(k_base) & 3ul) == 0ul);
    const bool v_aligned4 = ((head_bytes & 3u) == 0u) && ((reinterpret_cast<ulong>(v_base) & 3ul) == 0ul);

    const bool use_dense = (p.selected_per_query == 0u);
    const uint causal_len = (p.kv_len >= p.query_len) ? (p.kv_len - p.query_len + q_tok + 1u) : p.kv_len;
    const uint total_items = use_dense ? min(causal_len, p.kv_len) : p.selected_per_query;

    // Single shared 21.75 KiB TG SRAM allocation (< 32 KiB limit; reused by both fast path and fallback!).
    alignas(16) threadgroup half  Q_tg[8 * 256];   // 4 KiB
    alignas(16) threadgroup half  KV_tg[32 * 128]; // 8 KiB
    alignas(16) threadgroup float O_tg[8 * 256];   // 8 KiB
    alignas(16) threadgroup float S_tg[8 * 32];    // 1 KiB
    alignas(16) threadgroup half  P_tg[8 * 32];    // 512 B
    alignas(16) threadgroup int   pos_tg[32];      // 128 B
    alignas(16) threadgroup float m_tg[8];
    alignas(16) threadgroup float l_tg[8];

    // Fast path for Qwen4 (D == 256, gqa <= 8, TG = {128} = 4 SIMDs):
    if (d == 256u && gqa <= 8u && simd_count == 4u) {

        // Load 8 pre-scaled Q heads [8, 256] ONCE and zero O_tg [8, 256].
        {
            auto q_tg4 = reinterpret_cast<threadgroup half4*>(Q_tg);
            auto o_tg4 = reinterpret_cast<threadgroup float4*>(O_tg);
            const uint col4 = tid & 63u; // 0..63 -> 256 elems
            const uint r0 = tid >> 6;    // 0..1
            #pragma clang loop unroll(full)
            for (uint r = r0; r < 8u; r += 2u) {
                half4 qv = half4(0.0h);
                if (r < gqa) {
                    const ulong q_off = (row * p.query_heads + kv_head * gqa + r) * 256ul;
                    qv = half4(float4(reinterpret_cast<device const half4*>(query + q_off)[col4]) * p.softmax_scale);
                }
                q_tg4[r * 64u + col4] = qv;
                o_tg4[r * 64u + col4] = float4(0.0f);
            }
            if (tid < 8u) { m_tg[tid] = -INFINITY; l_tg[tid] = 0.0f; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint kv_row = tid >> 2; // 0..31 KV tokens per tile
        const uint grp = tid & 3u;    // 0..3 -> four 32-elem Q4_0 groups = 128 dims
        auto kv_dst4 = reinterpret_cast<threadgroup half4*>(KV_tg) + kv_row * 32u + grp * 8u;

        auto dequant_half_tile = [&](device const uchar* base_ptr, bool aligned4, int pos, uint half_idx) {
            if (pos >= 0) {
                device const uchar* hp = base_ptr + ulong(pos) * kv_stride_bytes;
                const uint g_abs = half_idx * 4u + grp;
                const half sc = reinterpret_cast<device const half*>(hp + 128u)[g_abs];
                const uint w0_idx = g_abs * 4u;
                uint4 pk;
                if (aligned4) {
                    pk = uint4(reinterpret_cast<device const uint*>(hp)[w0_idx + 0u],
                               reinterpret_cast<device const uint*>(hp)[w0_idx + 1u],
                               reinterpret_cast<device const uint*>(hp)[w0_idx + 2u],
                               reinterpret_cast<device const uint*>(hp)[w0_idx + 3u]);
                } else {
                    pk = uint4(qsa_q4_load_word(hp, w0_idx + 0u, false),
                               qsa_q4_load_word(hp, w0_idx + 1u, false),
                               qsa_q4_load_word(hp, w0_idx + 2u, false),
                               qsa_q4_load_word(hp, w0_idx + 3u, false));
                }
                #pragma clang loop unroll(full)
                for (uint w = 0u; w < 4u; ++w) {
                    const uint u = pk[w], u8 = u >> 8;
                    const half4 ev = qsa_q4_even_centered_u8(u, u8) * sc;
                    const half4 od = qsa_q4_odd_centered_u8(u, u8) * sc;
                    kv_dst4[2u * w]      = half4(ev.x, od.x, ev.z, od.z);
                    kv_dst4[2u * w + 1u] = half4(ev.y, od.y, ev.w, od.w);
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 8u; ++j) kv_dst4[j] = half4(0.0h);
            }
        };

        auto o_tg4 = reinterpret_cast<threadgroup float4*>(O_tg);

        for (uint base = 0u; base < total_items; base += 32u) {
            // Resolve physical KV slot for this thread's kv_row (0..31) and publish pos_tg[32].
            const uint idx = base + kv_row;
            int my_pos = -1;
            if (idx < total_items) {
                if (use_dense) {
                    my_pos = int(idx);
                } else {
                    const int p_idx = indices[idx];
                    if (p_idx >= 0 && uint(p_idx) < p.kv_len && (idx == 0u || p_idx != indices[idx - 1u]))
                        my_pos = p_idx;
                }
            }
            if (grp == 0u) pos_tg[kv_row] = my_pos;

            // Phase A1: Dequantize K_lo[32, 128] -> KV_tg.
            dequant_half_tile(k_base, k_aligned4, my_pos, 0u);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Fast skip if all 32 entries in this sparse tile are invalid (-1 sentinel).
            const int lane_pos = pos_tg[lane];
            if (!simd_any(lane_pos >= 0)) {
                if (base + 32u < total_items) threadgroup_barrier(mem_flags::mem_threadgroup);
                continue;
            }

            // Phase A2: S[8, 32] = Q[8, 256] @ K[32, 256]^T via hardware simdgroup_matrix<half,8,8>.
            // Each of the 4 SIMDs owns one 8x8 column tile of S (cols sg*8 .. sg*8+7).
            simdgroup_matrix<float, 8, 8> s_mat = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma clang loop unroll(full)
            for (uint k8 = 0u; k8 < 16u; ++k8) {
                simdgroup_matrix<half, 8, 8> mq, mk;
                simdgroup_load(mq, &Q_tg[k8 * 8u], 256);
                simdgroup_load(mk, &KV_tg[(sg * 8u) * 128u + k8 * 8u], 128, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s_mat, mq, mk, s_mat);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            dequant_half_tile(k_base, k_aligned4, my_pos, 1u);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint k8 = 0u; k8 < 16u; ++k8) {
                simdgroup_matrix<half, 8, 8> mq, mk;
                simdgroup_load(mq, &Q_tg[128u + k8 * 8u], 256);
                simdgroup_load(mk, &KV_tg[(sg * 8u) * 128u + k8 * 8u], 128, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s_mat, mq, mk, s_mat);
            }
            simdgroup_store(s_mat, &S_tg[sg * 8u], 32);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Phase B: 32-lane full-width parallel online softmax + inline O_tg rescale!
            // Each SIMD owns 2 rows (sg*2, sg*2+1); rescales its own 2 rows of O_tg in registers (0 extra barriers!).
            #pragma clang loop unroll(full)
            for (uint u = 0u; u < 2u; ++u) {
                const uint r = sg * 2u + u;
                const float s = (lane_pos >= 0) ? S_tg[r * 32u + lane] : -INFINITY;
                const float tile_max = simd_max(s);
                const float m_old = m_tg[r];
                const float l_old = l_tg[r];
                const float new_max = max(m_old, tile_max);
                const float rescale = (l_old == 0.0f) ? 1.0f : exp(m_old - new_max);
                const float pv = (s > -INFINITY) ? exp(s - new_max) : 0.0f;
                const float row_sum = simd_sum(pv);
                P_tg[r * 32u + lane] = half(pv);
                if (lane == 0u) {
                    m_tg[r] = new_max;
                    l_tg[r] = fma(l_old, rescale, row_sum);
                }
                if (base > 0u) {
                    o_tg4[r * 64u + lane]        *= rescale;
                    o_tg4[r * 64u + lane + 32u]  *= rescale;
                }
            }

            // Phase C1: Dequantize V_lo[32, 128] -> KV_tg (disjoint from P_tg & O_tg -> 1 shared barrier!).
            dequant_half_tile(v_base, v_aligned4, my_pos, 0u);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // O_tg[8, 0..127] += P[8, 32] @ V_lo[32, 128]: each SIMD owns 4 tiles (32 cols = sg*32..sg*32+31).
            #pragma clang loop unroll(full)
            for (uint c8 = 0u; c8 < 4u; ++c8) {
                const uint col = sg * 32u + c8 * 8u;
                simdgroup_matrix<float, 8, 8> om;
                simdgroup_load(om, &O_tg[col], 256);
                #pragma clang loop unroll(full)
                for (uint k8 = 0u; k8 < 4u; ++k8) {
                    simdgroup_matrix<half, 8, 8> mp, mv;
                    simdgroup_load(mp, &P_tg[k8 * 8u], 32);
                    simdgroup_load(mv, &KV_tg[(k8 * 8u) * 128u + col], 128);
                    simdgroup_multiply_accumulate(om, mp, mv, om);
                }
                simdgroup_store(om, &O_tg[col], 256);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Phase C2: Dequantize V_hi[32, 128] -> KV_tg, accumulate into O_tg[8, 128..255].
            dequant_half_tile(v_base, v_aligned4, my_pos, 1u);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint c8 = 0u; c8 < 4u; ++c8) {
                const uint col = sg * 32u + c8 * 8u;
                simdgroup_matrix<float, 8, 8> om;
                simdgroup_load(om, &O_tg[128u + col], 256);
                #pragma clang loop unroll(full)
                for (uint k8 = 0u; k8 < 4u; ++k8) {
                    simdgroup_matrix<half, 8, 8> mp, mv;
                    simdgroup_load(mp, &P_tg[k8 * 8u], 32);
                    simdgroup_load(mv, &KV_tg[(k8 * 8u) * 128u + col], 128);
                    simdgroup_multiply_accumulate(om, mp, mv, om);
                }
                simdgroup_store(om, &O_tg[128u + col], 256);
            }
            if (base + 32u < total_items) threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Phase D: Normalize by 1/l_tg[r], apply * qwen_sigmoid(gate), write coalesced half4 out!
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint col4 = tid & 63u;
        const uint r0 = tid >> 6;
        #pragma clang loop unroll(full)
        for (uint r = r0; r < 8u; r += 2u) {
            if (r < gqa) {
                const float inv_l = (l_tg[r] > 0.0f) ? (1.0f / l_tg[r]) : 0.0f;
                const ulong out_off = (row * p.query_heads + kv_head * gqa + r) * 256ul + col4 * 4u;
                const float4 ov = o_tg4[r * 64u + col4] * inv_l;
                const float4 gv = float4(*reinterpret_cast<device const half4*>(gate + out_off));
                const float4 sgv = float4(qwen_sigmoid(gv.x), qwen_sigmoid(gv.y), qwen_sigmoid(gv.z), qwen_sigmoid(gv.w));
                *reinterpret_cast<device half4*>(out + out_off) = half4(ov * sgv);
            }
        }
        return;
    }

    // General fallback for arbitrary d <= 256 (d % 32 == 0) or gqa > 8 or TG != 128.
    // Aliases KV_tg (8 KiB) + O_tg (8 KiB) = 16 KiB + pos_tg for live flags (zero extra TG SRAM!).
    const uint d8 = d >> 3;
    const uint packed_bytes = d >> 1;
    const uint g_idx = lane >> 2;

    auto k_e_tg = reinterpret_cast<threadgroup half4*>(KV_tg);            // [16 * 32] = 4 KiB
    auto k_o_tg = reinterpret_cast<threadgroup half4*>(KV_tg) + 16u * 32u;// [16 * 32] = 4 KiB
    auto v_e_tg = reinterpret_cast<threadgroup half4*>(O_tg);             // [16 * 32] = 4 KiB
    auto v_o_tg = reinterpret_cast<threadgroup half4*>(O_tg) + 16u * 32u; // [16 * 32] = 4 KiB

    for (uint h_base = 0u; h_base < gqa; h_base += simd_count) {
        const uint local_h = h_base + sg;
        const bool active_q = (local_h < gqa);
        const uint qh = kv_head * gqa + local_h;
        const ulong q_off = (row * p.query_heads + qh) * d;

        float4 q_e = float4(0.0f), q_o = float4(0.0f);
        if (active_q && lane < d8) {
            auto qp = reinterpret_cast<device const half4*>(query + q_off);
            const float4 q0 = float4(qp[2u * lane]) * p.softmax_scale;
            const float4 q1 = float4(qp[2u * lane + 1u]) * p.softmax_scale;
            q_e = float4(q0.x, q1.x, q0.z, q1.z);
            q_o = float4(q0.y, q1.y, q0.w, q1.w);
        }

        float4 acc_e = float4(0.0f), acc_o = float4(0.0f);
        float m_i = -INFINITY, l_i = 0.0f;

        for (uint base = 0u; base < total_items; base += 16u) {
            for (uint slot = sg; slot < 16u; slot += simd_count) {
                const uint idx = base + slot;
                int pos = -1;
                if (idx < total_items) {
                    if (use_dense) pos = int(idx);
                    else {
                        const int p_idx = indices[idx];
                        if (p_idx >= 0 && uint(p_idx) < p.kv_len && (idx == 0u || p_idx != indices[idx - 1u]))
                            pos = p_idx;
                    }
                }
                if (lane == 0u) pos_tg[slot] = pos;
                if (pos >= 0 && lane < d8) {
                    device const uchar* kh = k_base + ulong(pos) * kv_stride_bytes;
                    device const uchar* vh = v_base + ulong(pos) * kv_stride_bytes;
                    const uint kw = qsa_q4_load_word(kh, lane, k_aligned4), kw8 = kw >> 8;
                    const half ks = reinterpret_cast<device const half*>(kh + packed_bytes)[g_idx];
                    k_e_tg[slot * 32u + lane] = qsa_q4_even_centered_u8(kw, kw8) * ks;
                    k_o_tg[slot * 32u + lane] = qsa_q4_odd_centered_u8(kw, kw8) * ks;
                    const uint vw = qsa_q4_load_word(vh, lane, v_aligned4), vw8 = vw >> 8;
                    const half vs = reinterpret_cast<device const half*>(vh + packed_bytes)[g_idx];
                    v_e_tg[slot * 32u + lane] = qsa_q4_even_centered_u8(vw, vw8) * vs;
                    v_o_tg[slot * 32u + lane] = qsa_q4_odd_centered_u8(vw, vw8) * vs;
                } else {
                    k_e_tg[slot * 32u + lane] = half4(0.0h);
                    k_o_tg[slot * 32u + lane] = half4(0.0h);
                    v_e_tg[slot * 32u + lane] = half4(0.0h);
                    v_o_tg[slot * 32u + lane] = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (active_q) {
                float s_lane = -INFINITY;
                #pragma clang loop unroll(full)
                for (uint u = 0u; u < 16u; ++u) {
                    const float dp = lane < d8
                        ? (dot(q_e, float4(k_e_tg[u * 32u + lane])) + dot(q_o, float4(k_o_tg[u * 32u + lane]))) : 0.0f;
                    const float sc = simd_sum(dp);
                    if (lane == u && pos_tg[u] >= 0) s_lane = sc;
                }
                const float tile_max = simd_max(s_lane);
                if (tile_max > -INFINITY) {
                    const float new_max = max(m_i, tile_max);
                    const float rescale = (l_i == 0.0f) ? 1.0f : exp(m_i - new_max);
                    const float w_lane = (s_lane > -INFINITY) ? exp(s_lane - new_max) : 0.0f;
                    l_i = fma(l_i, rescale, simd_sum(w_lane));
                    m_i = new_max;
                    acc_e *= rescale;
                    acc_o *= rescale;
                    #pragma clang loop unroll(full)
                    for (uint u = 0u; u < 16u; ++u) {
                        const float wt = simd_shuffle(w_lane, u);
                        if (lane < d8) {
                            acc_e = fma(wt, float4(v_e_tg[u * 32u + lane]), acc_e);
                            acc_o = fma(wt, float4(v_o_tg[u * 32u + lane]), acc_o);
                        }
                    }
                }
            }
            if (base + 16u < total_items) threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (active_q && lane < d8) {
            const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
            const float4 oe = acc_e * inv_l;
            const float4 oo = acc_o * inv_l;
            const float4 out0 = float4(oe.x, oo.x, oe.z, oo.z);
            const float4 out1 = float4(oe.y, oo.y, oe.w, oo.w);
            auto gp = reinterpret_cast<device const half4*>(gate + q_off);
            auto op = reinterpret_cast<device half4*>(out + q_off);
            const float4 g0 = float4(gp[2u * lane]);
            const float4 g1 = float4(gp[2u * lane + 1u]);
            const float4 s0 = float4(qwen_sigmoid(g0.x), qwen_sigmoid(g0.y), qwen_sigmoid(g0.z), qwen_sigmoid(g0.w));
            const float4 s1 = float4(qwen_sigmoid(g1.x), qwen_sigmoid(g1.y), qwen_sigmoid(g1.z), qwen_sigmoid(g1.w));
            op[2u * lane]      = half4(out0 * s0);
            op[2u * lane + 1u] = half4(out1 * s1);
        }
        if (h_base + simd_count < gqa) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Wave 1A: 32-Query (8:1 GQA x Bq=4) Apple M5 GPU Neural Accelerator Dense Causal Q4_0 KV FlashPrefill!
// Optimal when kv_len <= 2051 (all causal tokens fit in budget; zero indexer ranking needed!).
// Packs 4 consecutive query tokens x 8 query heads = 32 queries [32, 256] into 16 KiB TG SRAM ONCE,
// streams Q4_0 K/V in Bc = 32 tiles (32x LESS KV DRAM reads & Q4_0 dequant work!), skips the entire
// upper causal triangle, and runs all Q@K^T and P@V matmuls on M5 MPP Neural Accelerators!
//
// A single Z group per batch writes gated FP16 output. Parallel verification also splits
// the KV sequence into whole 32-position tiles across Z groups, returning unnormalized
// FP32 output and online softmax statistics for qsa_sparse_attn_combine_batch_kernel.
// Grid: {kv_heads, ceil_div(query_len, 4), batch_size * partitions}, TG: 128.
// Requires head_dim == 256 and at most eight query heads per KV head.
//
// Buffer ABI:
//   0: constant QSAParams& p        (batch_size, query_len, kv_len>=query_len, kv_capacity, query_heads, kv_heads, head_dim=256, softmax_scale)
//   1: device const half* query     [B, Q, query_heads, 256] FP16
//   2: device const half* gate      [B, Q, query_heads, 256] FP16 (unactivated)
//   3: device const uchar* key      [B, kv_capacity, kv_heads, 144] Q4_0
//   4: device const uchar* value    [B, kv_capacity, kv_heads, 144] Q4_0
//   5: device float2* partial_ml    [B, Q, heads, P] max and sum, unused for P=1
//   6: device half* out             gated [B, Q, heads, D] for P=1, or FP32 [B, Q, heads, P, D]
// Reuse the key/value storage for output tiles after attention completes.
struct QsaMppScratch {
    alignas(16) half query[32 * 256];
    alignas(16) half key_value[32 * 128];
    alignas(16) float scores[32 * 32];
    alignas(16) half weights[32 * 32];
    alignas(16) float maximum[32];
    alignas(16) float mass[32];
    alignas(16) float rescale[32];
};

template <bool UseUnion>
inline void qsa_attn_q4kv_mpp(threadgroup QsaMppScratch& scratch, constant QSAParams& p, device const half* query, device const half* gate,
                              device const uchar* key, device const uchar* value, device float2* partial_ml,
                              device half* out, device const uint* union_keys, device const uint* union_counts,
                              uint3 group, uint3 grid, uint tid, uint sg, uint lane, uint simd_count) {
    if (!p.batch_size || grid.z % p.batch_size) return;
    const uint parts = grid.z / p.batch_size;
    const uint part = group.z % parts, batch = group.z / parts;
    const uint kv_head = group.x, q_tok0 = group.y * qsa_union_rows;
    if (kv_head >= p.kv_heads || q_tok0 >= p.query_len || batch >= p.batch_size ||
        p.head_dim != 256u || p.kv_heads == 0u || p.query_heads % p.kv_heads != 0u ||
        p.query_heads / p.kv_heads > 8u || p.query_len > p.kv_len || p.kv_len > p.kv_capacity ||
        simd_count != 4u)
        return;

    const uint gqa = p.query_heads / p.kv_heads;
    const uint head_bytes = 144u; // (256 / 32) * 18
    const ulong kv_stride_bytes = ulong(p.kv_heads) * head_bytes;
    const uint kv_prefix = p.kv_len - p.query_len;
    const uint last_q_tok = min(q_tok0 + 3u, p.query_len - 1u);
    uint kv_items = min(p.kv_len, kv_prefix + last_q_tok + 1u);
    if constexpr (UseUnion) {
        kv_items = 4u * union_counts[group.y];
        if (kv_items == 0u) return;
    }
    const auto key_group = [&](uint index) -> uint {
        constexpr uint stride = qsa_union_rows * qsa_union_groups_per_row;
        return index < kv_items ? union_keys[group.y * stride + index / 4u] : 0u;
    };
    const auto physical_at = [&](uint index) -> uint {
        if constexpr (UseUnion) {
            const uint g = key_group(index) >> qsa_union_rows;
            return g != 0u ? (g - 1u) * 4u + index % 4u : ~0u;
        } else {
            return index;
        }
    };
    const uint tiles = (kv_items + 31u) / 32u;
    const uint first = ((part * tiles) / parts) * 32u;
    const uint tg_kv_end = min(kv_items, (((part + 1u) * tiles) / parts) * 32u);

    device const uchar* k_base = key + (ulong(batch) * p.kv_capacity * p.kv_heads + kv_head) * head_bytes;
    device const uchar* v_base = value + (ulong(batch) * p.kv_capacity * p.kv_heads + kv_head) * head_bytes;
    const bool k_aligned4 = ((reinterpret_cast<ulong>(k_base) & 3ul) == 0ul);
    const bool v_aligned4 = ((reinterpret_cast<ulong>(v_base) & 3ul) == 0ul);

    // Load 4 tokens x 8 heads = 32 pre-scaled Q vectors into Q_tg[32, 256] ONCE.
    {
        auto q_tg4 = reinterpret_cast<threadgroup half4*>(scratch.query);
        const uint col4 = tid & 63u; // 0..63 -> 256 halfs
        const uint r0 = tid >> 6;    // 0..1
        #pragma clang loop unroll(full)
        for (uint r = r0; r < 32u; r += 2u) {
            const uint lt = r >> 3, lh = r & 7u;
            const uint qt = q_tok0 + lt;
            half4 qv = half4(0.0h);
            if (qt < p.query_len && lh < gqa) {
                const ulong q_row = ulong(batch) * p.query_len + qt;
                const ulong q_off = (q_row * p.query_heads + kv_head * gqa + lh) * 256ul;
                qv = half4(float4(reinterpret_cast<device const half4*>(query + q_off)[col4]) * p.softmax_scale);
            }
            q_tg4[r * 64u + col4] = qv;
        }
        if (tid < 32u) {
            scratch.maximum[tid] = -INFINITY;
            scratch.mass[tid] = 0.0f;
            scratch.rescale[tid] = 1.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc_qk = matmul2d_descriptor(
        32, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_pv = matmul2d_descriptor(
        32, 64, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    auto tQ_lo = QsaMppTgHalfInline(scratch.query,        QsaMppExt2(128, 32), qsa_row_major(256));
    auto tQ_hi = QsaMppTgHalfInline(scratch.query + 128,  QsaMppExt2(128, 32), qsa_row_major(256));
    auto tKV   = QsaMppTgHalfInline(scratch.key_value,       QsaMppExt2(128, 32), qsa_row_major(128));
    auto tP    = QsaMppTgHalfInline(scratch.weights,        QsaMppExt2(32, 32),  qsa_row_major(32));
    auto tV0   = QsaMppTgHalfInline(scratch.key_value,       QsaMppExt2(64, 32),  qsa_row_major(128));
    auto tV1   = QsaMppTgHalfInline(scratch.key_value + 64,  QsaMppExt2(64, 32),  qsa_row_major(128));

    // Four FP32 [32, 64] output cooperative tensors covering all 256 head dims (64 floats/thread).
    auto O0 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV0), float>();
    auto O1 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV1), float>();
    auto O2 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV0), float>();
    auto O3 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV1), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < O0.get_capacity(); ++i) {
        if (O0.is_valid_element(i)) O0[i] = 0.0f;
        if (O1.is_valid_element(i)) O1[i] = 0.0f;
        if (O2.is_valid_element(i)) O2[i] = 0.0f;
        if (O3.is_valid_element(i)) O3[i] = 0.0f;
    }

    const uint kv_row = tid >> 2;  // 0..31 KV tokens per tile
    const uint grp = tid & 3u;     // 0..3 -> four 32-elem Q4_0 groups = 128 dims
    auto kv_dst4 = reinterpret_cast<threadgroup half4*>(scratch.key_value) + kv_row * 32u + grp * 8u;

    auto dequant_half_tile = [&](device const uchar* base_ptr, bool aligned4, uint kv0, uint half_idx) {
        const uint pos = physical_at(kv0 + kv_row);
        if (kv0 + kv_row < tg_kv_end && pos < p.kv_len) {
            device const uchar* hp = base_ptr + ulong(pos) * kv_stride_bytes;
            const uint g_abs = half_idx * 4u + grp;
            const half sc = reinterpret_cast<device const half*>(hp + 128u)[g_abs];
            const uint w0_idx = g_abs * 4u;
            uint4 pk;
            if (aligned4) {
                pk = uint4(reinterpret_cast<device const uint*>(hp)[w0_idx + 0u],
                           reinterpret_cast<device const uint*>(hp)[w0_idx + 1u],
                           reinterpret_cast<device const uint*>(hp)[w0_idx + 2u],
                           reinterpret_cast<device const uint*>(hp)[w0_idx + 3u]);
            } else {
                pk = uint4(qsa_q4_load_word(hp, w0_idx + 0u, false),
                           qsa_q4_load_word(hp, w0_idx + 1u, false),
                           qsa_q4_load_word(hp, w0_idx + 2u, false),
                           qsa_q4_load_word(hp, w0_idx + 3u, false));
            }
            #pragma clang loop unroll(full)
            for (uint w = 0u; w < 4u; ++w) {
                const uint u = pk[w], u8 = u >> 8;
                const half4 ev = qsa_q4_even_centered_u8(u, u8) * sc;
                const half4 od = qsa_q4_odd_centered_u8(u, u8) * sc;
                kv_dst4[2u * w]      = half4(ev.x, od.x, ev.z, od.z);
                kv_dst4[2u * w + 1u] = half4(ev.y, od.y, ev.w, od.w);
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) kv_dst4[j] = half4(0.0h);
        }
    };

    for (uint kv0 = first; kv0 < tg_kv_end; kv0 += 32u) {
        // 1. S[32, 32] = Q[32, 256] @ K[32, 256]^T in two 128-dim MPP steps.
        auto s_acc = op_qk.get_destination_cooperative_tensor<decltype(tQ_lo), decltype(tKV), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < s_acc.get_capacity(); ++i) {
            if (s_acc.is_valid_element(i)) s_acc[i] = 0.0f;
        }

        dequant_half_tile(k_base, k_aligned4, kv0, 0u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op_qk.run(tQ_lo, tKV, s_acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        dequant_half_tile(k_base, k_aligned4, kv0, 1u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op_qk.run(tQ_hi, tKV, s_acc);

        // Apply strict causal mask & store to S_tg[32, 32].
        for (auto it = s_acc.begin(); it != s_acc.end(); ++it) {
            const auto coord = it.get_multidimensional_index();
            const uint c = uint(coord[0]), r = uint(coord[1]);
            const uint qt = q_tok0 + (r >> 3);
            const uint max_kv = kv_prefix + qt;
            const uint kv_pos = physical_at(kv0 + c);
            bool valid = qt < p.query_len && kv_pos <= max_kv && kv_pos < p.kv_len;
            if constexpr (UseUnion)
                valid = valid && ((key_group(kv0 + c) >> (r >> 3u)) & 1u) != 0u;
            scratch.scores[r * 32u + c] = valid ? (*it) : -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Parallel SIMD32 online softmax across 32 rows (4 SIMDs x 8 rows/SIMD, 1 lane/col).
        #pragma clang loop unroll(full)
        for (uint u = 0u; u < 8u; ++u) {
            const uint r = sg * 8u + u;
            const float s = scratch.scores[r * 32u + lane];
            const float tile_max = simd_max(s);
            if (tile_max > -INFINITY) {
                const float m_old = scratch.maximum[r];
                const float l_old = scratch.mass[r];
                const float new_max = max(m_old, tile_max);
                const float rescale = (l_old == 0.0f) ? 1.0f : exp(m_old - new_max);
                const float pv = (s > -INFINITY) ? exp(s - new_max) : 0.0f;
                const float row_sum = simd_sum(pv);
                scratch.weights[r * 32u + lane] = half(pv);
                if (lane == 0u) {
                    scratch.maximum[r] = new_max;
                    scratch.mass[r] = fma(l_old, rescale, row_sum);
                    scratch.rescale[r] = rescale;
                }
            } else {
                scratch.weights[r * 32u + lane] = half(0.0h);
                if (lane == 0u) scratch.rescale[r] = 1.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Rescale O0..O3 in registers.
        if (kv0 > first) {
            for (auto it = O0.begin(); it != O0.end(); ++it) {
                *it *= scratch.rescale[uint(it.get_multidimensional_index()[1])];
            }
            for (auto it = O1.begin(); it != O1.end(); ++it) {
                *it *= scratch.rescale[uint(it.get_multidimensional_index()[1])];
            }
            for (auto it = O2.begin(); it != O2.end(); ++it) {
                *it *= scratch.rescale[uint(it.get_multidimensional_index()[1])];
            }
            for (auto it = O3.begin(); it != O3.end(); ++it) {
                *it *= scratch.rescale[uint(it.get_multidimensional_index()[1])];
            }
        }

        // 4. O[32, 256] += P[32, 32] @ V[32, 256] in two 128-dim MPP steps.
        dequant_half_tile(v_base, v_aligned4, kv0, 0u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op_pv.run(tP, tV0, O0);
        op_pv.run(tP, tV1, O1);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        dequant_half_tile(v_base, v_aligned4, kv0, 1u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op_pv.run(tP, tV0, O2);
        op_pv.run(tP, tV1, O3);
        if (kv0 + 32u < tg_kv_end) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 5. Epilogue: normalize by 1/l_tg[r], apply * qwen_sigmoid(gate), write FP16 out coalesced via KV_tg!
    // Reuse KV_tg (8 KiB = 32 * 64 floats) to stage each 64-dim block with coalesced half4 stores.
    if (tid < 32u) {
        const float lv = scratch.mass[tid];
        if (parts > 1u) {
            const uint qt = q_tok0 + tid / 8u, head = tid % 8u;
            if (qt < p.query_len && head < gqa) {
                const ulong row = (ulong(batch) * p.query_len + qt) * p.query_heads + kv_head * gqa + head;
                partial_ml[row * parts + part] = float2(scratch.maximum[tid], lv);
            }
        } else {
            scratch.mass[tid] = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float* o_stage = reinterpret_cast<threadgroup float*>(scratch.key_value); // 32 * 64 floats = 8 KiB
    const uint oc4 = tid & 15u; // 0..15 -> 64 elements
    const uint or0 = tid >> 4;  // 0..7

    auto flush_64 = [&](uint d_off) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto st4 = reinterpret_cast<threadgroup const float4*>(o_stage);
        #pragma clang loop unroll(full)
        for (uint r = or0; r < 32u; r += 8u) {
            const uint lt = r >> 3, lh = r & 7u;
            const uint qt = q_tok0 + lt;
            if (qt < p.query_len && lh < gqa) {
                const ulong q_row = ulong(batch) * p.query_len + qt;
                const ulong head = q_row * p.query_heads + kv_head * gqa + lh;
                const uint col = d_off + oc4 * 4u;
                if (parts > 1u) {
                    auto partial = reinterpret_cast<device float*>(out) + (head * parts + part) * 256ul + col;
                    *reinterpret_cast<device float4*>(partial) = st4[r * 16u + oc4];
                } else {
                    const ulong out_off = head * 256ul + col;
                    const float4 ov = st4[r * 16u + oc4] * scratch.mass[r];
                    const float4 gv = float4(*reinterpret_cast<device const half4*>(gate + out_off));
                    const float4 sgv = float4(qwen_sigmoid(gv.x), qwen_sigmoid(gv.y), qwen_sigmoid(gv.z), qwen_sigmoid(gv.w));
                    *reinterpret_cast<device half4*>(out + out_off) = half4(ov * sgv);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    };

    for (auto it = O0.begin(); it != O0.end(); ++it) {
        const auto coord = it.get_multidimensional_index();
        o_stage[uint(coord[1]) * 64u + uint(coord[0])] = *it;
    }
    flush_64(0u);

    for (auto it = O1.begin(); it != O1.end(); ++it) {
        const auto coord = it.get_multidimensional_index();
        o_stage[uint(coord[1]) * 64u + uint(coord[0])] = *it;
    }
    flush_64(64u);

    for (auto it = O2.begin(); it != O2.end(); ++it) {
        const auto coord = it.get_multidimensional_index();
        o_stage[uint(coord[1]) * 64u + uint(coord[0])] = *it;
    }
    flush_64(128u);

    for (auto it = O3.begin(); it != O3.end(); ++it) {
        const auto coord = it.get_multidimensional_index();
        o_stage[uint(coord[1]) * 64u + uint(coord[0])] = *it;
    }
    flush_64(192u);
}

kernel void qsa_dense_attn_q4kv_prefill_mpp_kernel(
    constant QSAParams& p [[buffer(0)]],
    device const half* query [[buffer(1)]],
    device const half* gate [[buffer(2)]],
    device const uchar* key [[buffer(3)]],
    device const uchar* value [[buffer(4)]],
    device float2* partial_ml [[buffer(5)]],
    device half* out [[buffer(6)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint3 grid [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_count [[simdgroups_per_threadgroup]]) {
    threadgroup QsaMppScratch scratch;
    qsa_attn_q4kv_mpp<false>(scratch, p, query, gate, key, value, partial_ml, out, nullptr, nullptr,
                             group, grid, tid, sg, lane, simd_count);
}

kernel void qsa_verify_union_mpp_kernel(
    constant QSAParams& p [[buffer(0)]],
    device const half* query [[buffer(1)]],
    device const half* gate [[buffer(2)]],
    device const uchar* key [[buffer(3)]],
    device const uchar* value [[buffer(4)]],
    device float2* partial_ml [[buffer(5)]],
    device half* out [[buffer(6)]],
    device const uint* union_keys [[buffer(7)]],
    device const uint* union_counts [[buffer(8)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint3 grid [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_count [[simdgroups_per_threadgroup]]) {
    threadgroup QsaMppScratch scratch;
    qsa_attn_q4kv_mpp<true>(scratch, p, query, gate, key, value, partial_ml, out, union_keys, union_counts,
                            group, grid, tid, sg, lane, simd_count);
}

// Wave 1A: Fast 32x64 MPP-Tiled Indexer Scorer (32x less compressed_keys DRAM reads!).
// Shares each [64, 128] tile of compressed group_keys across 32 query tokens x 4 indexer heads
// (= 128x reuse in TG SRAM!) and runs Q_h @ K_g^T on Apple M5 GPU Neural Accelerators, summing
// ReLU(dot) across all query_heads and scaling by p.score_scale.
//
// Identical 6-buffer ABI to qsa_indexer_score_kernel!
//
// Grid:        {ceil_div(min(group_count, group_capacity), 64), ceil_div(window.y, 32), batch_size}
// Threadgroup: {128} (EXACTLY 4 SIMDs/TG = execution_simdgroups<4>)
//
// Buffer ABI:
//   0: constant QSAIndexerParams& p   (batch_size, query_len, query_heads, head_dim, group_size, token_budget, group_count, group_capacity, score_scale)
//   1: device const half* query       [B, Q, query_heads, D] FP16
//   2: device const half* compressed  [B, group_capacity, D] FP16
//   3: device const uint4* bounds     [B, Q] uint4
//   4: device float* scores           [B, window.y, group_count] FP32 out
//   5: constant uint2& window         (first incoming query, count)
kernel void qsa_indexer_score_fast_kernel(
    constant QSAIndexerParams& p [[buffer(0)]],
    device const half* query [[buffer(1)]],
    device const half* compressed [[buffer(2)]],
    device const uint4* bounds [[buffer(3)]],
    device float* scores [[buffer(4)]],
    constant uint2& window [[buffer(5)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_count [[simdgroups_per_threadgroup]]) {
    const uint g_limit = min(p.group_count, p.group_capacity);
    const uint g0 = group.x * 64u, q0 = group.y * 32u, batch = group.z;
    if (g0 >= g_limit || q0 >= window.y || batch >= p.batch_size ||
        p.group_size == 0u || p.head_dim == 0u || simd_count != 4u)
        return;

    const uint budget = p.token_budget / p.group_size;
    if (budget == 0u) return;

    // 24.25 KiB TG SRAM (< 32 KiB limit):
    //   K_tg (16 KiB): compressed[64, 128] (loaded ONCE for head_dim <= 128, reused across all 4 heads!)
    //   Q_tg ( 8 KiB): query_h[32, 128] -> reused as FP32 S_out[32, 64] (8 KiB) for coalesced stores!
    alignas(16) threadgroup half  K_tg[64 * 128];
    alignas(16) threadgroup half  Q_tg[32 * 128];
    alignas(16) threadgroup uint2 bnd_tg[32];
    threadgroup uint tg_any_active;

    // Early-skip entire tile if no query row in [q0..q0+31] overlaps active groups [g0..g0+63].
    if (tid < 32u) {
        const uint ql = q0 + tid;
        const uint t = window.x + ql;
        bool act = false;
        uint2 bnd = uint2(1u, 0u);
        if (ql < window.y && t < p.query_len) {
            const uint4 b = bounds[ulong(batch) * p.query_len + t];
            const uint end = min(b.y, g_limit);
            if (end > b.x && (end - b.x) > budget && g0 < end && g0 + 64u > b.x) {
                act = true;
                bnd = uint2(b.x, end);
            }
        }
        bnd_tg[tid] = bnd;
        const bool any_act = simd_any(act);
        if (tid == 0u) tg_any_active = any_act ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg_any_active == 0u) return;

    const uint d = p.head_dim;
    const bool fast_d128 = (d == 128u);
    auto k_tg4 = reinterpret_cast<threadgroup half4*>(K_tg);
    auto q_tg4 = reinterpret_cast<threadgroup half4*>(Q_tg);
    const uint c32 = tid & 31u; // 0..31 -> 128 halfs
    const uint r4 = tid >> 5;   // 0..3

    constexpr auto desc = matmul2d_descriptor(
        32, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tQ = QsaMppTgHalfInline(Q_tg, QsaMppExt2(128, 32), qsa_row_major(128));
    auto tK = QsaMppTgHalfInline(K_tg, QsaMppExt2(128, 64), qsa_row_major(128));

    auto total_acc = op.get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < total_acc.get_capacity(); ++i) {
        if (total_acc.is_valid_element(i)) total_acc[i] = 0.0f;
    }

    device const half* k_batch = compressed + ulong(batch) * p.group_capacity * d;
    device const half* q_batch = query + ulong(batch) * p.query_len * p.query_heads * d;

    auto load_k_tile = [&](uint k0) {
        #pragma clang loop unroll(full)
        for (uint r = r4; r < 64u; r += 4u) {
            const uint g = g0 + r;
            half4 kv = half4(0.0h);
            if (g < g_limit) {
                if (fast_d128) {
                    kv = *reinterpret_cast<device const half4*>(k_batch + ulong(g) * 128ul + c32 * 4u);
                } else {
                    const uint col = k0 + c32 * 4u;
                    if (col + 4u <= d) {
                        kv = half4(*reinterpret_cast<device const packed_half4*>(k_batch + ulong(g) * d + col));
                    } else {
                        for (uint j = 0u; j < 4u; ++j)
                            kv[j] = (col + j < d) ? k_batch[ulong(g) * d + col + j] : half(0.0h);
                    }
                }
            }
            k_tg4[r * 32u + c32] = kv;
        }
    };

    auto load_q_tile = [&](uint h, uint k0) {
        #pragma clang loop unroll(full)
        for (uint r = r4; r < 32u; r += 4u) {
            const uint ql = q0 + r;
            const uint t = window.x + ql;
            half4 qv = half4(0.0h);
            if (ql < window.y && t < p.query_len && bnd_tg[r].x < bnd_tg[r].y) {
                device const half* qh = q_batch + (ulong(t) * p.query_heads + h) * d;
                if (fast_d128) {
                    qv = *reinterpret_cast<device const half4*>(qh + c32 * 4u);
                } else {
                    const uint col = k0 + c32 * 4u;
                    if (col + 4u <= d) {
                        qv = half4(*reinterpret_cast<device const packed_half4*>(qh + col));
                    } else {
                        for (uint j = 0u; j < 4u; ++j)
                            qv[j] = (col + j < d) ? qh[col + j] : half(0.0h);
                    }
                }
            }
            q_tg4[r * 32u + c32] = qv;
        }
    };

    if (d <= 128u) {
        // Common Qwen4 path (d == 128): load K_tg ONCE and reuse across all 4 query heads!
        load_k_tile(0u);
        for (uint h = 0u; h < p.query_heads; ++h) {
            load_q_tile(h, 0u);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            auto dot_acc = op.get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < dot_acc.get_capacity(); ++i) {
                if (dot_acc.is_valid_element(i)) dot_acc[i] = 0.0f;
            }
            op.run(tQ, tK, dot_acc);

            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < total_acc.get_capacity(); ++i) {
                if (total_acc.is_valid_element(i)) total_acc[i] += max(dot_acc[i], 0.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        for (uint h = 0u; h < p.query_heads; ++h) {
            auto dot_acc = op.get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < dot_acc.get_capacity(); ++i) {
                if (dot_acc.is_valid_element(i)) dot_acc[i] = 0.0f;
            }
            for (uint k0 = 0u; k0 < d; k0 += 128u) {
                load_k_tile(k0);
                load_q_tile(h, k0);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                op.run(tQ, tK, dot_acc);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < total_acc.get_capacity(); ++i) {
                if (total_acc.is_valid_element(i)) total_acc[i] += max(dot_acc[i], 0.0f);
            }
        }
    }

    // Reuse Q_tg (8 KiB) as FP32 S_out[32, 64] for coalesced stores to scores.
    threadgroup float* s_out = reinterpret_cast<threadgroup float*>(Q_tg);
    const float scale = p.score_scale;
    for (auto it = total_acc.begin(); it != total_acc.end(); ++it) {
        const auto coord = it.get_multidimensional_index();
        s_out[uint(coord[1]) * 64u + uint(coord[0])] = (*it) * scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 128 threads stream 32 * 64 = 2048 floats (16 floats/thread = 16 rows x 1 col, coalesced across cols!).
    const uint c64 = tid & 63u; // 0..63
    const uint sr0 = tid >> 6;  // 0..1
    const uint g = g0 + c64;
    if (g < g_limit) {
        device float* dst_batch = scores + ulong(batch) * window.y * p.group_count;
        #pragma clang loop unroll(full)
        for (uint r = sr0; r < 32u; r += 2u) {
            const uint2 bnd = bnd_tg[r];
            if (g >= bnd.x && g < bnd.y) {
                dst_batch[ulong(q0 + r) * p.group_count + g] = s_out[r * 64u + c64];
            }
        }
    }
}
