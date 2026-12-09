#include <metal_stdlib>
#include "qwen4/shader_types.h"

using namespace metal;
using namespace qwen4::shader;

namespace {
enum : uint { max_width = 2048, group_threads = 256, simd_width = 32, simds = group_threads / simd_width };

inline uint row_bytes(uint width, bool q4) {
    return q4 ? ((width + 31) / 32) * 18 : width * 2;
}

inline float read_scalar(device const uchar* row, uint col, bool q4) {
    if (!q4) return float(reinterpret_cast<device const half*>(row)[col]);
    const uint block = (col / 32) * 18, i = col % 32;
    const uint nibble = (uint(row[block + 2 + i / 2]) >> ((i & 1u) * 4)) & 15u;
    return float(reinterpret_cast<device const half*>(row + block)[0]) * float(int(nibble ^ 8u) - 8);
}

// Q3Block64: two binary16 affine parameters, then six little-endian words.
inline float read_q3_scalar(device const uchar* row, uint col) {
    device const uchar* block = row + (col / 64) * 28;
    device const half* affine = reinterpret_cast<device const half*>(block);
    device const uint* words = reinterpret_cast<device const uint*>(block + 4) + 3 * ((col % 64) / 32);
    const uint bit = 3 * (col % 32), shift = bit % 32, word = bit / 32;
    uint q = words[word] >> shift;
    if (shift > 29) q |= words[word + 1] << (32 - shift);
    return float(q & 7u) * float(affine[0]) + float(affine[1]);
}

// Q4_G64 Split-SoA: nibbles first, then one FP16 scale/bias pair per 64 values.
inline float read_q4_g64_scalar(device const uchar* row, uint col, uint dim) {
    const uint q = (uint(row[col / 2]) >> ((col & 1u) * 4)) & 15u;
    const half2 sb = reinterpret_cast<device const half2*>(row + dim / 2)[col / 64];
    return float(q) * float(sb.x) + float(sb.y);
}

inline float sigmoid(float x) {
    const float t = exp(-abs(x));
    return (x < 0.0f ? t : 1.0f) / (1.0f + t);
}

inline float sum_simds(threadgroup const float* values) {
    float sum = 0.0f;
    for (uint i = 0; i < simds; ++i) sum += values[i];
    return sum;
}
} // namespace

// Dispatch (hc_count, B) threadgroups of 256 threads, SIMD width 32. One group
// owns an HC stream across all T tokens; each lane owns its channels' histories.
// 0 params; 1 staged engram[B,T,ngram_heads,head_stride] (byte layout);
// 2 streams[B,T,hc_count,H] FP16 in/out; 3 key_proj[hc_count*H,embed_dim];
// 4 value_proj[H,embed_dim]; 5 norm_key, 6 norm_query, 7 norm_conv (FP16 [hc_count,H]);
// 8 conv_w[hc_count,H,k] FP16; 9 conv_history[B,hc_count,H,history_len] FP32 in/out,
// chronological and initially zero; 10 uint flags (bits 0/1/2: legacy engram/key/value
// use Q4_BLOCK32 instead of FP16; bit 3: apply mask); 11 uchar mask[B,T] (0=padding).
// If mask is disabled, bind a dummy at 11. engram_row_bytes may be a packed
// token stride (896 Q3, 1152 Q4, 4096 FP16 for 16 heads of width 128), a per-head
// stride (4096 with bit 0 set for legacy Q4 pages), or zero for packed heads
// using the layout selected by bit 0. Set reserved[0] to 7 (Q4_G64)
// for affine split rows, which have the same byte count as Q4_BLOCK32.
kernel void ple_engram_inject_kernel(
    constant PLEParams& p [[buffer(0)]], device const uchar* engram [[buffer(1)]],
    device half* streams [[buffer(2)]], device const uchar* key_proj [[buffer(3)]],
    device const uchar* value_proj [[buffer(4)]], device const half* norm_key [[buffer(5)]],
    device const half* norm_query [[buffer(6)]], device const half* norm_conv [[buffer(7)]],
    device const half* conv_w [[buffer(8)]], device float* conv_history [[buffer(9)]],
    constant uint& flags [[buffer(10)]], device const uchar* valid [[buffer(11)]],
    uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    if (group.x >= p.hc_count || group.y >= p.batch_size ||
        p.hidden_size == 0 || p.hidden_size > max_width ||
        p.embed_dim == 0 || p.embed_dim > max_width || p.ngram_head_dim == 0 ||
        p.embed_dim != p.ngram_heads * p.ngram_head_dim || p.conv_kernel_size == 0 ||
        p.conv_dilation == 0 || p.conv_history_len < (p.conv_kernel_size - 1) * p.conv_dilation)
        return;

    threadgroup float embed[max_width], key[max_width], value[max_width];
    threadgroup float partial[simds], partial_query[simds];
    threadgroup float inv_key, inv_query, gate, inv_conv;
    const uint h = p.hidden_size, e = p.embed_dim, hc = group.x * h;
    const uint channels = p.hc_count * h, history_len = p.conv_history_len;
    const uint kernel_history = (p.conv_kernel_size - 1) * p.conv_dilation;
    const bool q4_key = (flags & 2u) != 0, q4_value = (flags & 4u) != 0;
    const uint dim = p.ngram_head_dim;
    const uint q3_head_bytes = (dim / 64) * 28, q4_head_bytes = row_bytes(dim, true);
    uint embed_stride = p.engram_row_bytes;
    const bool q4_g64_engram = p.reserved[0] == 7u;
    const bool q3_engram = dim % 64 == 0 &&
        (embed_stride == q3_head_bytes || embed_stride == p.ngram_heads * q3_head_bytes);
    bool q4_engram = (flags & 1u) != 0;
    if (q4_g64_engram) {
        const uint head_bytes = (dim / 64) * 36;
        if (dim % 64 != 0 || (embed_stride != 0 && embed_stride != head_bytes &&
                               embed_stride != p.ngram_heads * head_bytes)) return;
        embed_stride = head_bytes;
    } else if (q3_engram) {
        embed_stride = q3_head_bytes;
    } else if (dim % 32 == 0 && (embed_stride == q4_head_bytes || embed_stride == p.ngram_heads * q4_head_bytes)) {
        q4_engram = true;
        embed_stride = q4_head_bytes;
    } else if (!q4_engram && embed_stride == row_bytes(e, false)) {
        embed_stride = row_bytes(dim, false);
    } else if (embed_stride == 0) {
        embed_stride = row_bytes(dim, q4_engram);
    }
    const uint key_stride = row_bytes(e, q4_key), value_stride = row_bytes(e, q4_value);
    device float* history = conv_history + (ulong(group.y) * channels + hc) * history_len;
    for (uint t = 0; t < p.seq_len; ++t) {
        const ulong row = ulong(group.y) * p.seq_len + t;
        const bool active = (flags & 8u) == 0 || valid[row] != 0;
        device half* residual = streams + row * channels + hc;
        if (active) {
            for (uint i = tid; i < e; i += group_threads) {
                const ulong head = row * p.ngram_heads + i / dim;
                device const uchar* head_row = engram + head * embed_stride;
                const uint col = i % dim;
                if (q4_g64_engram) embed[i] = read_q4_g64_scalar(head_row, col, dim);
                else if (q3_engram) embed[i] = read_q3_scalar(head_row, col);
                else embed[i] = read_scalar(head_row, col, q4_engram);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint d = sg; d < h; d += simds) {
                device const uchar* kw = key_proj + ulong(hc + d) * key_stride;
                device const uchar* vw = value_proj + ulong(d) * value_stride;
                float k = 0.0f, v = 0.0f;
                for (uint i = lane; i < e; i += simd_width) {
                    const float x = embed[i];
                    k += x * read_scalar(kw, i, q4_key);
                    v += x * read_scalar(vw, i, q4_value);
                }
                k = simd_sum(k);
                v = simd_sum(v);
                if (lane == 0) {
                    key[d] = k;
                    value[d] = v;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float k_ss = 0.0f, q_ss = 0.0f;
            for (uint d = tid; d < h; d += group_threads) {
                const float k = key[d], q = float(residual[d]);
                k_ss += k * k;
                q_ss += q * q;
            }
            k_ss = simd_sum(k_ss);
            q_ss = simd_sum(q_ss);
            if (lane == 0) {
                partial[sg] = k_ss;
                partial_query[sg] = q_ss;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) {
                inv_key = rsqrt(sum_simds(partial) / float(h) + p.rms_eps);
                inv_query = rsqrt(sum_simds(partial_query) / float(h) + p.rms_eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float dot = 0.0f;
            for (uint d = tid; d < h; d += group_threads) {
                const float k = (key[d] * inv_key) * (1.0f + float(norm_key[hc + d]));
                const float q = (float(residual[d]) * inv_query) * (1.0f + float(norm_query[hc + d]));
                dot += k * q;
            }
            dot = simd_sum(dot);
            if (lane == 0) partial[sg] = dot;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) {
                const float score = sum_simds(partial) * rsqrt(float(h));
                const float signed_root = score == 0.0f ? 0.0f : copysign(sqrt(max(abs(score), p.gate_floor)), score);
                gate = sigmoid(signed_root);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float v_ss = 0.0f;
            for (uint d = tid; d < h; d += group_threads) {
                const float v = value[d] * gate;
                v_ss += v * v;
            }
            v_ss = simd_sum(v_ss);
            if (lane == 0) partial[sg] = v_ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) inv_conv = rsqrt(sum_simds(partial) / float(h) + p.rms_eps);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint d = tid; d < h; d += group_threads) {
            const float direct = active ? value[d] * gate : 0.0f;
            const float conv_in = active ? (direct * inv_conv) * (1.0f + float(norm_conv[hc + d])) : 0.0f;
            device float* hist = history + ulong(d) * history_len;
            device const half* w = conv_w + ulong(hc + d) * p.conv_kernel_size;
            float conv = 0.0f;
            for (uint i = 0; i + 1 < p.conv_kernel_size; ++i)
                conv += hist[history_len - kernel_history + i * p.conv_dilation] * float(w[i]);
            conv += conv_in * float(w[p.conv_kernel_size - 1]);
            for (uint i = 1; i < history_len; ++i) hist[i - 1] = hist[i];
            if (history_len != 0) hist[history_len - 1] = conv_in;
            // As in the reference, masking gates the inputs, not the convolution output.
            residual[d] = half(float(residual[d]) + (direct + conv * sigmoid(conv)));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// C6(a) FP32 PLE Engram Injection + Stream Sum-of-Squares Fusion
// ============================================================================

// FP32-native PLE Engram injection consuming already-projected FP32 key & value
// (eliminating FP32->FP16->PLE->FP16->FP32 round-trip casts and barriers) and
// emitting per-stream sum-of-squares stream_sq_out for Layer 1's attn_hyper_connection.
// Supports arbitrary batch_size >= 1 and seq_len >= 1 (fixes C7(b) batch_size==1 hardcode).
//
// Grid:        {hc_count, batch_size}   ({4, 1} for Qwen4 decode)
// Threadgroup: {256}                    (8 SIMD32 groups; 8 elements/thread at H=2048)
//
// Buffer ABI:
//   0: constant PLEParams& p           (batch_size, seq_len, hidden_size<=2048, hc_count, conv_kernel_size, conv_dilation, conv_history_len, rms_eps, gate_floor)
//   1: device float* streams_inout     [B, T, hc_count, H] FP32 in/out ([B, T, 4*H])
//   2: device const float* key         [B, T, hc_count, H] FP32 in     ([B, T, 4*H])
//   3: device const float* value       [B, T, H]           FP32 in     ([B, T, H])
//   4: device const half* norm_key     [hc_count, H]       FP16 in
//   5: device const half* norm_query   [hc_count, H]       FP16 in
//   6: device const half* norm_conv    [hc_count, H]       FP16 in
//   7: device const half* conv_w       [hc_count, H, conv_kernel_size] FP16 in
//   8: device float* conv_history      [B, hc_count, H, conv_history_len] FP32 in/out (chronological)
//   9: device float* stream_sq_out     [B, T, hc_count]    FP32 out (sum_j streams_out[b,t,s,j]^2; [4] for B=1,T=1)
kernel void ple_engram_inject_fp32_kernel(
    constant PLEParams& p [[buffer(0)]],
    device float* streams_inout [[buffer(1)]],
    device const float* key [[buffer(2)]],
    device const float* value [[buffer(3)]],
    device const half* norm_key [[buffer(4)]],
    device const half* norm_query [[buffer(5)]],
    device const half* norm_conv [[buffer(6)]],
    device const half* conv_w [[buffer(7)]],
    device float* conv_history [[buffer(8)]],
    device float* stream_sq_out [[buffer(9)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint stream = group.x, batch = group.y;
    const uint h = p.hidden_size;
    if (stream >= p.hc_count || batch >= p.batch_size ||
        h == 0 || h > max_width || p.conv_kernel_size == 0 || p.conv_dilation == 0 ||
        p.conv_history_len < (p.conv_kernel_size - 1) * p.conv_dilation)
        return;

    const uint hc = stream * h;
    const uint channels = p.hc_count * h;
    const uint history_len = p.conv_history_len;
    const uint taps = p.conv_kernel_size;
    const uint dilation = p.conv_dilation;
    const uint kernel_history = (taps - 1) * dilation;

    device float* history = conv_history + (ulong(batch) * channels + hc) * history_len;

    threadgroup float pk[simds], pq[simds], pv[simds], pd[simds], po[simds];

    for (uint t = 0; t < p.seq_len; ++t) {
        const ulong row = ulong(batch) * p.seq_len + t;
        device float* residual = streams_inout + row * channels + hc;
        device const float* k_ptr = key + row * channels + hc;
        device const float* v_ptr = value + row * h;

        // Pass 1: Load key, query (FP32 stream), value ONCE into registers; compute RMS sums.
        constexpr uint elems_per_thread = max_width / group_threads; // 8
        float k_reg[elems_per_thread], q_reg[elems_per_thread], v_reg[elems_per_thread];
        float kss = 0.0f, qss = 0.0f, vss = 0.0f;
        #pragma clang loop unroll(full)
        for (uint u = 0; u < elems_per_thread; ++u) {
            const uint i = u * group_threads + tid;
            if (i < h) {
                const float kv = k_ptr[i];
                const float qv = residual[i];
                const float vv = v_ptr[i];
                k_reg[u] = kv;
                q_reg[u] = qv;
                v_reg[u] = vv;
                kss = fma(kv, kv, kss);
                qss = fma(qv, qv, qss);
                vss = fma(vv, vv, vss);
            }
        }
        kss = simd_sum(kss);
        qss = simd_sum(qss);
        vss = simd_sum(vss);
        if (lane == 0) {
            pk[sg] = kss;
            pq[sg] = qss;
            pv[sg] = vss;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float inv_key = rsqrt(sum_simds(pk) / float(h) + p.rms_eps);
        const float inv_query = rsqrt(sum_simds(pq) / float(h) + p.rms_eps);
        const float v_sq_sum = sum_simds(pv);

        // Pass 2: Normalized key-query dot product (from registers, zero re-reads of k/q).
        float dot_val = 0.0f;
        #pragma clang loop unroll(full)
        for (uint u = 0; u < elems_per_thread; ++u) {
            const uint i = u * group_threads + tid;
            if (i < h) {
                const float kn = (k_reg[u] * inv_key) * (1.0f + float(norm_key[hc + i]));
                const float qn = (q_reg[u] * inv_query) * (1.0f + float(norm_query[hc + i]));
                dot_val = fma(kn, qn, dot_val);
            }
        }
        dot_val = simd_sum(dot_val);
        if (lane == 0) pd[sg] = dot_val;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float score = sum_simds(pd) * rsqrt(float(h));
        const float signed_root = score == 0.0f ? 0.0f : copysign(sqrt(max(abs(score), p.gate_floor)), score);
        const float gate = sigmoid(signed_root);
        const float inv_conv = rsqrt((v_sq_sum * (gate * gate)) / float(h) + p.rms_eps);

        // Pass 3: Dilated causal conv1d + SiLU, history shift, FP32 residual update, and stream_sq_out.
        float out_ss = 0.0f;
        #pragma clang loop unroll(full)
        for (uint u = 0; u < elems_per_thread; ++u) {
            const uint i = u * group_threads + tid;
            if (i < h) {
                const uint channel = hc + i;
                const float direct = v_reg[u] * gate;
                const float conv_in = (direct * inv_conv) * (1.0f + float(norm_conv[channel]));
                device float* hist = history + ulong(i) * history_len;
                device const half* w = conv_w + ulong(channel) * taps;
                float conv = 0.0f;
                for (uint j = 0; j + 1 < taps; ++j)
                    conv = fma(hist[history_len - kernel_history + j * dilation], float(w[j]), conv);
                conv = fma(conv_in, float(w[taps - 1]), conv);
                for (uint j = 1; j < history_len; ++j) hist[j - 1] = hist[j];
                if (history_len != 0) hist[history_len - 1] = conv_in;
                const float updated = q_reg[u] + (direct + conv * sigmoid(conv));
                residual[i] = updated;
                out_ss = fma(updated, updated, out_ss);
            }
        }
        out_ss = simd_sum(out_ss);
        if (lane == 0) po[sg] = out_ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0) stream_sq_out[row * p.hc_count + stream] = sum_simds(po);
        if (t + 1 < p.seq_len) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// Part C: Speculative Batch-M (M = 1..5) FP32 PLE Injection & History Rollback
// ============================================================================

// Batched FP32-native PLE Engram injection for speculative verification (M = 1..5 tokens).
// Snapshots conv_history (295 KiB at B=1, 4 streams, H=2048, history_len=9) into
// conv_history_backup via coalesced float4 copies BEFORE stepping, then sequentially steps
// the causal dilated conv1d across m = 0..M-1 per channel, updates streams_inout [B, M, 4, H]
// in FP32, and writes stream_sq_out [B, M, 4].
// On partial acceptance (0 <= accepted < M <= conv_history_len), call ple_history_rollback_kernel
// to restore conv_history to the exact post-accepted state in < 5 us without recomputing PLE.
//
// Grid:        {hc_count, batch_size}  ({4, 1} for Qwen4 decode/verify)
// Threadgroup: {256}                   (8 SIMD32 groups; 8 elements/thread at H=2048)
//
// Buffer ABI:
//   0: constant PLEParams& p              (batch_size, seq_len=M, hidden_size<=2048, hc_count=4, conv_kernel_size=4, conv_dilation=3, conv_history_len=9, rms_eps, gate_floor)
//   1: device float* streams_inout        [B, M, hc_count, H] FP32 in/out ([M, 4, H] for B=1)
//   2: device const float* key            [B, M, hc_count, H] FP32 in
//   3: device const float* value          [B, M, H]           FP32 in
//   4: device const half* norm_key        [hc_count, H]       FP16 in
//   5: device const half* norm_query      [hc_count, H]       FP16 in
//   6: device const half* norm_conv       [hc_count, H]       FP16 in
//   7: device const half* conv_w          [hc_count, H, conv_kernel_size] FP16 in
//   8: device float* conv_history         [B, hc_count, H, conv_history_len] FP32 in/out (chronological)
//   9: device float* conv_history_backup  [B, hc_count, H, conv_history_len] FP32 out (pre-step snapshot)
//  10: device float* stream_sq_out        [B, M, hc_count]    FP32 out ([M, 4] for B=1)
kernel void ple_engram_inject_fp32_batch_kernel(
    constant PLEParams& p [[buffer(0)]],
    device float* streams_inout [[buffer(1)]],
    device const float* key [[buffer(2)]],
    device const float* value [[buffer(3)]],
    device const half* norm_key [[buffer(4)]],
    device const half* norm_query [[buffer(5)]],
    device const half* norm_conv [[buffer(6)]],
    device const half* conv_w [[buffer(7)]],
    device float* conv_history [[buffer(8)]],
    device float* conv_history_backup [[buffer(9)]],
    device float* stream_sq_out [[buffer(10)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint stream = group.x, batch = group.y;
    const uint h = p.hidden_size;
    if (stream >= p.hc_count || batch >= p.batch_size ||
        h == 0 || h > max_width || p.conv_kernel_size == 0 || p.conv_dilation == 0 ||
        p.conv_history_len < (p.conv_kernel_size - 1u) * p.conv_dilation)
        return;

    const uint hc = stream * h;
    const uint channels = p.hc_count * h;
    const uint history_len = p.conv_history_len;
    const uint taps = p.conv_kernel_size;
    const uint dilation = p.conv_dilation;
    const uint kernel_history = (taps - 1u) * dilation;

    const ulong hist_base_off = (ulong(batch) * channels + hc) * history_len;
    device float* history = conv_history + hist_base_off;
    device float* history_backup = conv_history_backup + hist_base_off;

    // Snapshot pre-step conv_history into conv_history_backup BEFORE mutating any channel.
    const ulong stream_hist_elems = ulong(h) * history_len;
    if ((stream_hist_elems & 3ul) == 0ul &&
        (reinterpret_cast<ulong>(history) & 15ul) == 0ul &&
        (reinterpret_cast<ulong>(history_backup) & 15ul) == 0ul) {
        auto h4 = reinterpret_cast<device const float4*>(history);
        auto b4 = reinterpret_cast<device float4*>(history_backup);
        const ulong vec_count = stream_hist_elems >> 2;
        for (ulong idx = tid; idx < vec_count; idx += group_threads) b4[idx] = h4[idx];
    } else {
        for (ulong idx = tid; idx < stream_hist_elems; idx += group_threads) history_backup[idx] = history[idx];
    }
    threadgroup_barrier(mem_flags::mem_device);

    threadgroup float pk[simds], pq[simds], pv[simds], pd[simds], po[simds];

    for (uint m = 0; m < p.seq_len; ++m) {
        const ulong row = ulong(batch) * p.seq_len + m;
        device float* residual = streams_inout + row * channels + hc;
        device const float* k_ptr = key + row * channels + hc;
        device const float* v_ptr = value + row * h;

        // Pass 1: Load key, query (FP32 stream), value ONCE into registers; compute RMS sums.
        constexpr uint elems_per_thread = max_width / group_threads; // 8
        float k_reg[elems_per_thread], q_reg[elems_per_thread], v_reg[elems_per_thread];
        float kss = 0.0f, qss = 0.0f, vss = 0.0f;
        #pragma clang loop unroll(full)
        for (uint u = 0; u < elems_per_thread; ++u) {
            const uint i = u * group_threads + tid;
            if (i < h) {
                const float kv = k_ptr[i];
                const float qv = residual[i];
                const float vv = v_ptr[i];
                k_reg[u] = kv;
                q_reg[u] = qv;
                v_reg[u] = vv;
                kss = fma(kv, kv, kss);
                qss = fma(qv, qv, qss);
                vss = fma(vv, vv, vss);
            }
        }
        kss = simd_sum(kss);
        qss = simd_sum(qss);
        vss = simd_sum(vss);
        if (lane == 0) {
            pk[sg] = kss;
            pq[sg] = qss;
            pv[sg] = vss;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float inv_key = rsqrt(sum_simds(pk) / float(h) + p.rms_eps);
        const float inv_query = rsqrt(sum_simds(pq) / float(h) + p.rms_eps);
        const float v_sq_sum = sum_simds(pv);

        // Pass 2: Normalized key-query dot product from registers.
        float dot_val = 0.0f;
        #pragma clang loop unroll(full)
        for (uint u = 0; u < elems_per_thread; ++u) {
            const uint i = u * group_threads + tid;
            if (i < h) {
                const float kn = (k_reg[u] * inv_key) * (1.0f + float(norm_key[hc + i]));
                const float qn = (q_reg[u] * inv_query) * (1.0f + float(norm_query[hc + i]));
                dot_val = fma(kn, qn, dot_val);
            }
        }
        dot_val = simd_sum(dot_val);
        if (lane == 0) pd[sg] = dot_val;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float score = sum_simds(pd) * rsqrt(float(h));
        const float signed_root = score == 0.0f ? 0.0f : copysign(sqrt(max(abs(score), p.gate_floor)), score);
        const float gate = sigmoid(signed_root);
        const float inv_conv = rsqrt((v_sq_sum * (gate * gate)) / float(h) + p.rms_eps);

        // Pass 3: Causal dilated conv1d + SiLU, history shift, FP32 residual update, and stream_sq_out.
        float out_ss = 0.0f;
        #pragma clang loop unroll(full)
        for (uint u = 0; u < elems_per_thread; ++u) {
            const uint i = u * group_threads + tid;
            if (i < h) {
                const uint channel = hc + i;
                const float direct = v_reg[u] * gate;
                const float conv_in = (direct * inv_conv) * (1.0f + float(norm_conv[channel]));
                device float* hist = history + ulong(i) * history_len;
                device const half* w = conv_w + ulong(channel) * taps;
                float conv = 0.0f;
                for (uint j = 0; j + 1u < taps; ++j)
                    conv = fma(hist[history_len - kernel_history + j * dilation], float(w[j]), conv);
                conv = fma(conv_in, float(w[taps - 1u]), conv);
                for (uint j = 1u; j < history_len; ++j) hist[j - 1u] = hist[j];
                if (history_len != 0) hist[history_len - 1u] = conv_in;
                const float updated = q_reg[u] + (direct + conv * sigmoid(conv));
                residual[i] = updated;
                out_ss = fma(updated, updated, out_ss);
            }
        }
        out_ss = simd_sum(out_ss);
        if (lane == 0) po[sg] = out_ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0) stream_sq_out[row * p.hc_count + stream] = sum_simds(po);
        if (m + 1u < p.seq_len) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Restores PLE conv_history on partial acceptance (0 <= accepted < M <= conv_history_len) in < 5 us.
// Because M <= conv_history_len (1..5 <= 9), post-batch conv_history[L-M .. L-1] already holds the
// exact normalized conv inputs conv_in[0..M-1], while conv_history_backup holds pre-step H_0[0..L-1].
// Shifts conv_in[0..accepted-1] into [L-accepted .. L-1] (backwards to avoid clobbering) and copies
// H_0[accepted .. L-1] from conv_history_backup into [0 .. L-accepted-1].
//
// Grid:        {ceil_div(batch_size * hc_count * hidden_size, 256)}  ({32} for Qwen4: 8192 channels)
// Threadgroup: {256}
//
// Buffer ABI:
//   0: constant PLEParams& p                   (batch_size, seq_len=M, hidden_size, hc_count, conv_history_len=L)
//   1: device const float* conv_history_backup [B, hc_count, H, L] FP32 in (pre-step snapshot)
//   2: device float* conv_history              [B, hc_count, H, L] FP32 in/out (post-batch in -> post-accepted out)
//   3: constant uint& accepted                 number of accepted tokens (0 <= accepted <= M)
kernel void ple_history_rollback_kernel(
    constant PLEParams& p [[buffer(0)]],
    device const float* conv_history_backup [[buffer(1)]],
    device float* conv_history [[buffer(2)]],
    constant uint& accepted [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    const ulong total_channels = ulong(p.batch_size) * p.hc_count * p.hidden_size;
    const uint L = p.conv_history_len;
    const uint M = p.seq_len;
    if (ulong(gid) >= total_channels || L == 0 || M == 0 || M > L) return;

    const uint acc = min(accepted, M);
    if (acc == M) return;

    device const float* bak = conv_history_backup + ulong(gid) * L;
    device float* hist = conv_history + ulong(gid) * L;

    const uint shift = M - acc;
    for (uint j = L; j > L - acc; --j) {
        const uint dst = j - 1u;
        hist[dst] = hist[dst - shift];
    }
    for (uint j = 0; j < L - acc; ++j) {
        hist[j] = bak[j + acc];
    }
}
