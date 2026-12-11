#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "qwen4/shader_types.h"

using namespace metal;
using namespace mpp::tensor_ops;
using namespace qwen4::shader;

namespace {
enum : uint { delta_width = 128, delta_threads = 256, simd_width = 32 };

struct DeltaScratch {
    float q[delta_width], k[delta_width];
    float q_sq[delta_width / simd_width], k_sq[delta_width / simd_width];
    float out_sq[delta_threads / simd_width];
    float q_inv, k_inv;
    float decay[2], beta[2], out_inv[2];
};

inline float sigmoid(float x) {
    const float t = exp(-abs(x));
    return (x < 0.0f ? t : 1.0f) / (1.0f + t);
}

inline float softplus(float x) {
    if (x > 20.0f) return x; // PyTorch's default threshold.
    const float e = exp(-abs(x));
    // Metal has no log1p. Use its Taylor polynomial where 1+e loses precision.
    const float correction = e < 0.01f ? e * (1.0f + e * (-0.5f + e * (1.0f/3.0f - 0.25f * e)))
                                       : log(1.0f + e);
    return max(x, 0.0f) + correction;
}

inline float convolve(float x, device half* history, device const half* weight,
                      uint taps, uint history_len) {
    float s = 0.0f;
    for (uint j = 0; j + 1 < taps; ++j)
        s += float(history[history_len - (taps - 1) + j]) * float(weight[j]);
    s += x * float(weight[taps - 1]);
    // Chronological state: only the last taps-1 values participate in the next dot.
    for (uint j = 1; j < history_len; ++j) history[j - 1] = history[j];
    if (history_len != 0) history[history_len - 1] = half(x);
    return s * sigmoid(s);
}

inline void delta_scan(constant DeltaNetParams& p, device const half* qkv,
                       device const half* z, device const half* a, device const half* b,
                       device half* conv_state, device const half* conv_w,
                       device const float* a_log, device const float* dt_bias,
                       device const half* norm_w, device float* state, device half* out,
                       threadgroup DeltaScratch& s, uint2 group, uint lane, uint simd_lane,
                       uint tokens, uint chunk_size) {
    if (group.x >= p.num_key_heads || group.y >= p.batch_size ||
        p.num_key_heads == 0 || p.num_value_heads % p.num_key_heads != 0 ||
        p.num_value_heads == 0 || p.num_value_heads / p.num_key_heads > 2 ||
        p.key_head_dim == 0 || p.key_head_dim > delta_width ||
        p.value_head_dim == 0 || p.value_head_dim > delta_width ||
        p.conv_kernel_size == 0 || p.conv_state_len < p.conv_kernel_size - 1)
        return;

    const uint copies = p.num_value_heads / p.num_key_heads;
    const uint key_dim = p.num_key_heads * p.key_head_dim;
    const uint value_dim = p.num_value_heads * p.value_head_dim;
    const uint conv_dim = 2 * key_dim + value_dim;
    const uint vh_local = lane / delta_width, vd = lane % delta_width;
    const uint vh = group.x * copies + vh_local;
    const bool active_v = vh_local < copies && vd < p.value_head_dim;
    const uint v_channel = 2 * key_dim + vh * p.value_head_dim + vd;
    device half* history = conv_state + ulong(group.y) * conv_dim * p.conv_state_len;
    const ulong batch_row = ulong(group.y) * p.seq_len;

    // The recurrent scan is algebraically equivalent to the unit-triangular
    // chunk solve. No padding or state rounding is needed between chunks.
    for (uint start = 0; start < tokens; ) {
        const uint end = start + min(chunk_size, tokens - start);
        for (uint t = start; t < end; ++t) {
            const ulong row = batch_row + t;
            device const half* x = qkv + row * conv_dim;
            float q = 0.0f, k = 0.0f;
            if (lane < p.key_head_dim) {
                const uint qc = group.x * p.key_head_dim + lane, kc = qc + key_dim;
                q = convolve(float(x[qc]), history + ulong(qc) * p.conv_state_len,
                             conv_w + qc * p.conv_kernel_size, p.conv_kernel_size, p.conv_state_len);
                k = convolve(float(x[kc]), history + ulong(kc) * p.conv_state_len,
                             conv_w + kc * p.conv_kernel_size, p.conv_kernel_size, p.conv_state_len);
                s.q[lane] = q;
                s.k[lane] = k;
            }
            const float q_ss = simd_sum(q * q), k_ss = simd_sum(k * k);
            if (simd_lane == 0 && lane < delta_width) {
                s.q_sq[lane / simd_width] = q_ss;
                s.k_sq[lane / simd_width] = k_ss;
            }
            float v = 0.0f;
            if (active_v)
                v = convolve(float(x[v_channel]), history + ulong(v_channel) * p.conv_state_len,
                             conv_w + v_channel * p.conv_kernel_size, p.conv_kernel_size, p.conv_state_len);
            if (vd == 0 && vh_local < copies) {
                const ulong h = row * p.num_value_heads + vh;
                s.decay[vh_local] = exp(-exp(a_log[vh]) * softplus(float(a[h]) + dt_bias[vh]));
                s.beta[vh_local] = sigmoid(float(b[h]));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lane == 0) {
                float q_sum = 0.0f, k_sum = 0.0f;
                for (uint i = 0; i < delta_width / simd_width; ++i) {
                    q_sum += s.q_sq[i];
                    k_sum += s.k_sq[i];
                }
                s.q_inv = p.normalize_qk != 0 ? rsqrt(q_sum + p.l2_eps) : 1.0f;
                s.k_inv = p.normalize_qk != 0 ? rsqrt(k_sum + p.l2_eps) : 1.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float result = 0.0f;
            if (active_v) {
                // One lane owns this column for the entire sequence.
                device float* column = state +
                    ((ulong(group.y) * p.num_value_heads + vh) * p.key_head_dim) * p.value_head_dim + vd;
                const float decay = s.decay[vh_local];
                float prediction = 0.0f;
                for (uint i = 0; i < p.key_head_dim; ++i) {
                    const float decayed = column[i * p.value_head_dim] * decay;
                    prediction += decayed * (s.k[i] * s.k_inv);
                }
                const float delta = (v - prediction) * s.beta[vh_local];
                for (uint i = 0; i < p.key_head_dim; ++i) {
                    const uint idx = i * p.value_head_dim;
                    const float updated = column[idx] * decay + (s.k[i] * s.k_inv) * delta;
                    column[idx] = updated;
                    result += updated * ((s.q[i] * s.q_inv) * p.query_scale);
                }
            }
            const float out_ss = simd_sum(result * result);
            if (simd_lane == 0) s.out_sq[lane / simd_width] = out_ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (vd == 0 && vh_local < copies) {
                float sum = 0.0f;
                for (uint i = 0; i < delta_width / simd_width; ++i)
                    sum += s.out_sq[lane / simd_width + i];
                s.out_inv[vh_local] = rsqrt(sum / float(p.value_head_dim) + p.rms_eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (active_v) {
                const ulong offset = row * value_dim + vh * p.value_head_dim + vd;
                out[offset] = half((result * s.out_inv[vh_local]) * float(norm_w[vd]) * sigmoid(float(z[offset])));
            }
            // Ensure all lanes are done with shared data before reusing it.
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        start = end;
    }
}

inline float projection_weight(device const uchar* w, uint col, bool q4) {
    if (!q4) return float(reinterpret_cast<device const half*>(w)[col]);
    const uint block = (col / 32) * 18, i = col % 32;
    const uint nibble = (uint(w[block + 2 + i / 2]) >> ((i & 1u) * 4)) & 15u;
    return float(reinterpret_cast<device const half*>(w + block)[0]) * float(int(nibble ^ 8u) - 8);
}

inline uint dn_q4_g64_row_bytes(uint k) { return k / 2 + 4 * (k / 64); }

template <uint Words>
inline uint4 dn_q4_load(device const uchar* w, uint i) {
    if constexpr (Words == 4) return reinterpret_cast<device const uint4*>(w)[i];
    if constexpr (Words == 2) return uint4(reinterpret_cast<device const uint2*>(w)[i], 0u, 0u);
    return uint4(reinterpret_cast<device const uint*>(w)[i], 0u, 0u, 0u);
}

inline half4 dn_q4_even_nibbles(uint u) {
    const half2 lo = as_type<half2>((u & 0x000f000fu) | 0x64006400u);
    const half2 hi = as_type<half2>(((u >> 8) & 0x000f000fu) | 0x64006400u);
    return half4(lo, hi) - half4(1024.0h);
}

inline half4 dn_q4_odd_nibbles(uint u) {
    const half2 lo = as_type<half2>(((u >> 4) & 0x000f000fu) | 0x64006400u);
    const half2 hi = as_type<half2>(((u >> 12) & 0x000f000fu) | 0x64006400u);
    return half4(lo, hi) - half4(1024.0h);
}

// Factored affine Q4_G64 2-row-per-SIMD dot product:
// sum_m x_m * (q_m * s + b) = s * sum_m(x_m * q_m) + b * sum_m(x_m),
// sharing activation loads and x_sum across both output rows.
template <uint Words, uint Unroll = 1>
inline float2 dn_q4_g64_dot2_words(device const float* x, device const uchar* w0,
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
        const uint4 p0 = dn_q4_load<Words>(w0, i);
        const uint4 p1 = dn_q4_load<Words>(w1, i);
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
            ae0 = fma(xe, float4(dn_q4_even_nibbles(p0[word])), ae0);
            ao0 = fma(xo, float4(dn_q4_odd_nibbles(p0[word])), ao0);
            ae1 = fma(xe, float4(dn_q4_even_nibbles(p1[word])), ae1);
            ao1 = fma(xo, float4(dn_q4_odd_nibbles(p1[word])), ao1);
        }
        const float xs = dot(xsum4, float4(1.0f));
        acc0 = fma(dot(ae0 + ao0, float4(1.0f)), sb0.x, fma(xs, sb0.y, acc0));
        acc1 = fma(dot(ae1 + ao1, float4(1.0f)), sb1.x, fma(xs, sb1.y, acc1));
    }
    return float2(simd_sum(acc0), simd_sum(acc1));
}

inline float2 dn_q4_g64_dot2(device const float* x, device const uchar* w0,
                             device const uchar* w1, uint k, uint lane) {
    const ulong addr = dn_q4_g64_row_bytes(k) | reinterpret_cast<ulong>(w0) | reinterpret_cast<ulong>(w1);
    if ((addr & 15ul) == 0) {
        if (k == 2048) return dn_q4_g64_dot2_words<4, 2>(x, w0, w1, 2048, lane);
        return dn_q4_g64_dot2_words<4, 1>(x, w0, w1, k, lane);
    }
    if ((addr & 7ul) == 0) return dn_q4_g64_dot2_words<2, 1>(x, w0, w1, k, lane);
    return dn_q4_g64_dot2_words<1, 1>(x, w0, w1, k, lane);
}

inline device const uchar* dn_proj_weight_row(uint row, uint qkv_dim, uint z_dim, uint ab_dim,
                                              uint stride, device const uchar* w_qkv,
                                              device const uchar* w_z, device const uchar* w_a,
                                              device const uchar* w_b) {
    if (row < qkv_dim) return w_qkv + ulong(row) * stride;
    row -= qkv_dim;
    if (row < z_dim) return w_z + ulong(row) * stride;
    row -= z_dim;
    if (row < ab_dim) return w_a + ulong(row) * stride;
    return w_b + ulong(row - ab_dim) * stride;
}

inline void dn_proj_store_row(uint row, uint batch, float val, uint qkv_dim, uint z_dim, uint ab_dim,
                              uint taps, uint history_len, device half* conv_state,
                              device const half* conv_w, device float* convolved_out,
                              device float* z_out, device float* a_out, device float* b_out) {
    if (row < qkv_dim) {
        const ulong chan = ulong(batch) * qkv_dim + row;
        device half* hist = conv_state + chan * history_len;
        device const half* cw = conv_w + ulong(row) * taps;
        float s;
        if (taps == 4 && history_len == 3) {
            const half h0 = hist[0], h1 = hist[1], h2 = hist[2];
            s = fma(float(h0), float(cw[0]),
                fma(float(h1), float(cw[1]),
                fma(float(h2), float(cw[2]), val * float(cw[3]))));
            hist[0] = h1;
            hist[1] = h2;
            hist[2] = half(val);
            convolved_out[chan] = s * sigmoid(s);
        } else if (taps == 4 && history_len == 4) {
            const half h1 = hist[1], h2 = hist[2], h3 = hist[3];
            s = fma(float(h1), float(cw[0]),
                fma(float(h2), float(cw[1]),
                fma(float(h3), float(cw[2]), val * float(cw[3]))));
            hist[0] = h1;
            hist[1] = h2;
            hist[2] = h3;
            hist[3] = half(val);
            convolved_out[chan] = s * sigmoid(s);
        } else {
            convolved_out[chan] = convolve(val, hist, cw, taps, history_len);
        }
        return;
    }
    row -= qkv_dim;
    if (row < z_dim) {
        z_out[ulong(batch) * z_dim + row] = val;
        return;
    }
    row -= z_dim;
    if (row < ab_dim) {
        a_out[ulong(batch) * ab_dim + row] = val;
        return;
    }
    b_out[ulong(batch) * ab_dim + (row - ab_dim)] = val;
}
} // namespace

// Dispatch threadgroups (num_key_heads, B) of 256 threads, SIMD width 32.
// Decode requires seq_len=1; both entry points use the same buffer ABI.
// 0 params; 1 qkv[B,T,2*key_dim+value_dim]; 2 z[B,T,value_dim];
// 3 a, 4 b (each [B,T,num_value_heads]); 5 conv_state[B,conv_dim,conv_state_len];
// 6 conv_w[conv_dim,k]; 7 A_log, 8 dt_bias (FP32, each [num_value_heads]);
// 9 norm_w[value_head_dim]; 10 recurrent_state[B,num_value_heads,Dk,Dv] FP32;
// 11 out_before_oproj[B,T,value_dim]. Other buffers are FP16. Initialize caches to zero.
kernel void deltanet_decode_step_kernel(
    constant DeltaNetParams& p [[buffer(0)]], device const half* qkv [[buffer(1)]],
    device const half* z [[buffer(2)]], device const half* a [[buffer(3)]],
    device const half* b [[buffer(4)]], device half* conv_state [[buffer(5)]],
    device const half* conv_w [[buffer(6)]], device const float* a_log [[buffer(7)]],
    device const float* dt_bias [[buffer(8)]], device const half* norm_w [[buffer(9)]],
    device float* recurrent_state [[buffer(10)]], device half* out [[buffer(11)]],
    uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]]) {
    if (p.seq_len != 1) return;
    threadgroup DeltaScratch scratch;
    delta_scan(p, qkv, z, a, b, conv_state, conv_w, a_log, dt_bias, norm_w,
               recurrent_state, out, scratch, group, lane, simd_lane, 1, 1);
}

// Decode only: (ceil(conv_dim/128), B) threadgroups of 128 threads.
// 0 params; 1 qkv[B,conv_dim] FP16; 2 conv_state[B,conv_dim,conv_state_len]
// in/out FP16; 3 conv_w[conv_dim,k] FP16; 4 convolved[B,conv_dim] FP32.
// One thread updates each channel's history, including shared Q/K channels.
kernel void deltanet_conv1d_decode_kernel(
    constant DeltaNetParams& p [[buffer(0)]], device const half* qkv [[buffer(1)]],
    device half* conv_state [[buffer(2)]], device const half* conv_w [[buffer(3)]],
    device float* convolved [[buffer(4)]], uint2 pos [[thread_position_in_grid]]) {
    const uint conv_dim = 2 * p.num_key_heads * p.key_head_dim + p.num_value_heads * p.value_head_dim;
    if (p.seq_len != 1 || pos.x >= conv_dim || pos.y >= p.batch_size ||
        p.conv_kernel_size == 0 || p.conv_state_len < p.conv_kernel_size - 1) return;
    const ulong channel = ulong(pos.y) * conv_dim + pos.x;
    convolved[channel] = convolve(float(qkv[channel]), conv_state + channel * p.conv_state_len,
                                  conv_w + ulong(pos.x) * p.conv_kernel_size,
                                  p.conv_kernel_size, p.conv_state_len);
}

// Decode only: (num_value_heads, B) threadgroups of 128 threads, SIMD width 32.
// Dispatch after conv1d_decode (synchronize convolved for untracked resources).
// 0 params; 1 convolved (FP32); 2 z[B,Hv,Dv], 3 a, 4 b (FP16 [B,Hv]);
// 5 A_log, 6 dt_bias (FP32 [Hv]); 7 norm_w[Dv] FP16;
// 8 state[B,Hv,Dk,Dv] FP32 in/out; 9 out[B,Hv,Dv] FP16 before output projection.
kernel void deltanet_decode_fast_kernel(
    constant DeltaNetParams& p [[buffer(0)]], device const float* convolved [[buffer(1)]],
    device const half* z [[buffer(2)]], device const half* a [[buffer(3)]],
    device const half* b [[buffer(4)]], device const float* a_log [[buffer(5)]],
    device const float* dt_bias [[buffer(6)]], device const half* norm_w [[buffer(7)]],
    device float* state [[buffer(8)]], device half* out [[buffer(9)]],
    uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint dk = p.key_head_dim, dv = p.value_head_dim;
    if (p.seq_len != 1 || group.x >= p.num_value_heads || group.y >= p.batch_size ||
        p.num_key_heads == 0 || p.num_value_heads % p.num_key_heads != 0 ||
        dk == 0 || dk > delta_width || dv == 0 || dv > delta_width) return;

    const uint key_dim = p.num_key_heads * dk, value_dim = p.num_value_heads * dv;
    const uint kh = group.x / (p.num_value_heads / p.num_key_heads);
    const ulong head = ulong(group.y) * p.num_value_heads + group.x;
    device const float* x = convolved + ulong(group.y) * (2 * key_dim + value_dim);
    threadgroup float q[delta_width], k[delta_width];
    threadgroup float2 qk_ss[delta_width / simd_width];
    threadgroup float decay, beta;
    const float q_raw = tid < dk ? x[kh * dk + tid] : 0.0f;
    const float k_raw = tid < dk ? x[key_dim + kh * dk + tid] : 0.0f;
    if (p.normalize_qk != 0) {
        const float qs = simd_sum(q_raw * q_raw), ks = simd_sum(k_raw * k_raw);
        if (lane == 0) qk_ss[sg] = float2(qs, ks);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < dk) {
        float2 inv(1.0f);
        if (p.normalize_qk != 0)
            inv = rsqrt(qk_ss[0] + qk_ss[1] + qk_ss[2] + qk_ss[3] + p.l2_eps);
        q[tid] = (q_raw * inv.x) * p.query_scale;
        k[tid] = k_raw * inv.y;
    }
    if (tid == 0) {
        decay = exp(-exp(a_log[group.x]) * softplus(float(a[head]) + dt_bias[group.x]));
        beta = sigmoid(float(b[head]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float accum = 0.0f;
    const ulong offset = head * dv + tid;
    if (tid < dv) {
        // Each lane owns one V column; each SIMD load/store covers 32 adjacent
        // FP32 cells. Neither scan loop needs cross-lane synchronization.
        device float* column = state + head * dk * dv + tid;
        float prediction = 0.0f;
        #pragma unroll(4)
        for (uint i = 0; i < dk; ++i) prediction += column[i * dv] * k[i];
        const float d = decay;
        const float delta = (x[2 * key_dim + group.x * dv + tid] - d * prediction) * beta;
        #pragma unroll(4)
        for (uint i = 0; i < dk; ++i) {
            const uint at = i * dv;
            const float updated = column[at] * d + k[i] * delta;
            column[at] = updated;
            accum += updated * q[i];
        }
    }
    threadgroup float out_ss[delta_width / simd_width];
    const float ss = simd_sum(accum * accum);
    if (lane == 0) out_ss[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < dv) {
        const float sum = out_ss[0] + out_ss[1] + out_ss[2] + out_ss[3];
        const float inv = rsqrt(sum / float(dv) + p.rms_eps);
        out[offset] = half((accum * inv) * float(norm_w[tid]) * sigmoid(float(z[offset])));
    }
}

// Same dispatch and buffers as decode; processes all seq_len input tokens in order.
kernel void deltanet_prefill_chunk_kernel(
    constant DeltaNetParams& p [[buffer(0)]], device const half* qkv [[buffer(1)]],
    device const half* z [[buffer(2)]], device const half* a [[buffer(3)]],
    device const half* b [[buffer(4)]], device half* conv_state [[buffer(5)]],
    device const half* conv_w [[buffer(6)]], device const float* a_log [[buffer(7)]],
    device const float* dt_bias [[buffer(8)]], device const half* norm_w [[buffer(9)]],
    device float* recurrent_state [[buffer(10)]], device half* out [[buffer(11)]],
    uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]]) {
    threadgroup DeltaScratch scratch;
    delta_scan(p, qkv, z, a, b, conv_state, conv_w, a_log, dt_bias, norm_w,
               recurrent_state, out, scratch, group, lane, simd_lane, p.seq_len, max(p.chunk_size, 1u));
}

// Dispatch (ceil(hidden_size/8), T, B) threadgroups of 256 threads (8 SIMD groups).
// 0 params; 1 FP16 input[B,T,value_dim]; 2 weight[hidden_size,value_dim];
// 3 FP16 output[B,T,hidden_size]; 4 uint encoding (0=FP16, 1=Q4_BLOCK32).
kernel void deltanet_out_proj_kernel(
    constant DeltaNetParams& p [[buffer(0)]], device const half* input [[buffer(1)]],
    device const uchar* weight [[buffer(2)]], device half* output [[buffer(3)]],
    constant uint& encoding [[buffer(4)]], uint3 group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint c = group.x * 8 + sg;
    if (c >= p.hidden_size || group.y >= p.seq_len || group.z >= p.batch_size) return;
    const uint width = p.num_value_heads * p.value_head_dim;
    const ulong row = ulong(group.z) * p.seq_len + group.y;
    const bool q4 = encoding == 1;
    const uint row_bytes = q4 ? ((width + 31) / 32) * 18 : width * 2;
    device const uchar* w = weight + ulong(c) * row_bytes;
    float sum = 0.0f;
    for (uint i = lane; i < width; i += simd_width)
        sum += float(input[row * width + i]) * projection_weight(w, i, q4);
    sum = simd_sum(sum);
    if (lane == 0) output[row * p.hidden_size + c] = half(sum);
}

// ============================================================================
// P2.3 Fused Decode Kernels
// ============================================================================

// Unified Q4_G64 input projection (QKV + Z + A + B) + fused causal conv1d + SiLU
// + in-place conv_state update (decode only: seq_len == 1, 2 output rows / SIMD).
//
// Grid:        {ceil_div(qkv_dim + z_dim + 2 * ab_dim, 2 * simds), batch_size}
//              For Qwen4 (qkv=8192, z=4096, a=32, b=32 -> total=12352):
//              with TG=128 (4 SIMDs, 8 rows/TG):  grid = {1544, B}, tg = {128}
//              with TG=256 (8 SIMDs, 16 rows/TG): grid = {772,  B}, tg = {256}
// Threadgroup: 128 or 256 threads (full SIMD32 groups; recommended 128).
//
// Buffer ABI:
//   0: constant DeltaNetParams& p         (seq_len==1; hidden_size%64==0; conv_state_len>=conv_kernel_size-1)
//   1: device const float* mixed_in       [B, H] FP32 (H=2048)
//   2: device const uchar* w_qkv_q4_g64   [qkv_dim, q4_g64_row_bytes(H)]  ([8192, 1152])
//   3: device const uchar* w_z_q4_g64     [z_dim,   q4_g64_row_bytes(H)]  ([4096, 1152])
//   4: device const uchar* w_a_q4_g64     [ab_dim,  q4_g64_row_bytes(H)]  ([32,   1152])
//   5: device const uchar* w_b_q4_g64     [ab_dim,  q4_g64_row_bytes(H)]  ([32,   1152])
//   6: device half* conv_state            [B, qkv_dim, conv_state_len] FP16 in/out (len=3 or 4)
//   7: device const half* conv_w          [qkv_dim, conv_kernel_size] FP16 ([8192, 4])
//   8: device float* convolved_out        [B, qkv_dim] FP32 out (SiLU(conv1d(qkv)))
//   9: device float* z_out                [B, z_dim]   FP32 out
//  10: device float* a_out                [B, ab_dim]  FP32 out
//  11: device float* b_out                [B, ab_dim]  FP32 out
kernel void deltanet_in_proj_conv1d_q4_g64_kernel(
    constant DeltaNetParams& p [[buffer(0)]],
    device const float* mixed_in [[buffer(1)]],
    device const uchar* w_qkv_q4_g64 [[buffer(2)]],
    device const uchar* w_z_q4_g64 [[buffer(3)]],
    device const uchar* w_a_q4_g64 [[buffer(4)]],
    device const uchar* w_b_q4_g64 [[buffer(5)]],
    device half* conv_state [[buffer(6)]],
    device const half* conv_w [[buffer(7)]],
    device float* convolved_out [[buffer(8)]],
    device float* z_out [[buffer(9)]],
    device float* a_out [[buffer(10)]],
    device float* b_out [[buffer(11)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_count [[simdgroups_per_threadgroup]]) {
    const uint batch = group.y;
    const uint h = p.hidden_size;
    const uint key_dim = p.num_key_heads * p.key_head_dim;
    const uint value_dim = p.num_value_heads * p.value_head_dim;
    const uint qkv_dim = 2 * key_dim + value_dim;
    const uint z_dim = value_dim;
    const uint ab_dim = p.num_value_heads;
    const uint total_rows = qkv_dim + z_dim + 2 * ab_dim;
    if (p.seq_len != 1 || batch >= p.batch_size || h == 0 || h % 64 != 0 ||
        p.conv_kernel_size == 0 || p.conv_state_len < p.conv_kernel_size - 1)
        return;

    const uint row0 = (group.x * simd_count + sg) * 2;
    if (row0 >= total_rows) return;
    const uint row1 = row0 + 1;

    const uint stride = dn_q4_g64_row_bytes(h);
    device const uchar* w0 = dn_proj_weight_row(row0, qkv_dim, z_dim, ab_dim, stride,
                                                w_qkv_q4_g64, w_z_q4_g64, w_a_q4_g64, w_b_q4_g64);
    device const uchar* w1 = row1 < total_rows
        ? dn_proj_weight_row(row1, qkv_dim, z_dim, ab_dim, stride,
                             w_qkv_q4_g64, w_z_q4_g64, w_a_q4_g64, w_b_q4_g64)
        : w0;

    device const float* x = mixed_in + ulong(batch) * h;
    const float2 y = dn_q4_g64_dot2(x, w0, w1, h, lane);

    if (lane < 2) {
        const uint row = lane == 0 ? row0 : row1;
        if (row < total_rows) {
            const float val = lane == 0 ? y.x : y.y;
            dn_proj_store_row(row, batch, val, qkv_dim, z_dim, ab_dim,
                              p.conv_kernel_size, p.conv_state_len,
                              conv_state, conv_w, convolved_out, z_out, a_out, b_out);
        }
    }
}

// Single-pass register-tiled FP32 DeltaNet decode scan (1R + 1W state traffic).
// Multiplies state by decay on load (C6(c) Inf*0 safe), keeps 32 FP32 state
// elements per thread in registers, writes state once, runs gated RMSNorm, and
// outputs FP16 directly for half-input out_proj + HC inject.
//
// Grid:        {num_value_heads, batch_size}   ({32, B} for Qwen4)
// Threadgroup: {512} (4 row tiles x 128 V columns; row_tile = tid / 128, v_col = tid % 128)
//
// Buffer ABI:
//   0: constant DeltaNetParams& p      (seq_len==1; dk, dv <= 128)
//   1: device const float* convolved   [B, 2*key_dim + value_dim] FP32 ([B, 8192])
//   2: device const float* z           [B, value_dim] FP32             ([B, 4096])
//   3: device const float* a           [B, num_value_heads] FP32       ([B, 32])
//   4: device const float* b           [B, num_value_heads] FP32       ([B, 32])
//   5: device const half* a_log        [num_value_heads] FP16          ([32])
//   6: device const half* dt_bias      [num_value_heads] FP16          ([32])
//   7: device const half* norm_w       [value_head_dim] FP16           ([128])
//   8: device float* recurrent_state   [B, num_value_heads, dk, dv] FP32 in/out ([B, 32, 128, 128])
//   9: device half* out_half           [B, value_dim] FP16 out         ([B, 4096])
kernel void deltanet_decode_regtiled_kernel(
    constant DeltaNetParams& p [[buffer(0)]],
    device const float* convolved [[buffer(1)]],
    device const float* z [[buffer(2)]],
    device const float* a [[buffer(3)]],
    device const float* b [[buffer(4)]],
    device const half* a_log [[buffer(5)]],
    device const half* dt_bias [[buffer(6)]],
    device const half* norm_w [[buffer(7)]],
    device float* recurrent_state [[buffer(8)]],
    device half* out_half [[buffer(9)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint dk = p.key_head_dim, dv = p.value_head_dim;
    if (p.seq_len != 1 || group.x >= p.num_value_heads || group.y >= p.batch_size ||
        p.num_key_heads == 0 || p.num_value_heads % p.num_key_heads != 0 ||
        dk == 0 || dk > delta_width || dv == 0 || dv > delta_width)
        return;

    const uint key_dim = p.num_key_heads * dk;
    const uint value_dim = p.num_value_heads * dv;
    const uint kh = group.x / (p.num_value_heads / p.num_key_heads);
    const ulong head = ulong(group.y) * p.num_value_heads + group.x;
    device const float* x = convolved + ulong(group.y) * (2 * key_dim + value_dim);
    device float* state_head = recurrent_state + head * ulong(dk) * dv;

    // Uniform head scalars computed in registers (zero TG traffic).
    const float decay = exp(-exp(float(a_log[group.x])) * softplus(a[head] + float(dt_bias[group.x])));
    const float beta = sigmoid(b[head]);

    // Shared TG SRAM: 9.5 KiB total (< 16 KiB -> fits 2 TGs/core = all 32 TGs concurrent on M5 Pro!).
    alignas(16) threadgroup float q_tg[delta_width];
    alignas(16) threadgroup float k_tg[delta_width];
    alignas(16) threadgroup float v_tg[delta_width];
    alignas(16) threadgroup float2 pred_tg2[8][64]; // 4 KiB
    alignas(16) threadgroup float2 out_tg2[8][64];  // 4 KiB

    // Fast path for Qwen4 (dk == 128, dv == 128):
    // 8 row tiles x 64 float2 columns (512 threads): each thread owns 16 K-rows x 2 V-cols (32 regs).
    // Only 9.5 KiB TG SRAM (2 TGs/core -> 1 single wave of 32 TGs across 16 cores!) and 3 barriers!
    if (dk == 128 && dv == 128 && (reinterpret_cast<ulong>(state_head) & 15ul) == 0) {
        auto v_tg2 = reinterpret_cast<threadgroup float2*>(v_tg);

        // Step 1: SIMD 0 loads & L2-normalizes q[128], k[128] and caches v[128] (zero extra barrier).
        if (sg == 0) {
            const float4 q_raw = float4(reinterpret_cast<device const packed_float4*>(x + kh * 128)[lane]);
            const float4 k_raw = float4(reinterpret_cast<device const packed_float4*>(x + key_dim + kh * 128)[lane]);
            const float4 v_raw = float4(reinterpret_cast<device const packed_float4*>(x + 2 * key_dim + group.x * 128)[lane]);
            float q_inv = p.query_scale;
            float k_inv = 1.0f;
            if (p.normalize_qk != 0) {
                q_inv = rsqrt(simd_sum(dot(q_raw, q_raw)) + p.l2_eps) * p.query_scale;
                k_inv = rsqrt(simd_sum(dot(k_raw, k_raw)) + p.l2_eps);
            }
            reinterpret_cast<threadgroup float4*>(q_tg)[lane] = q_raw * q_inv;
            reinterpret_cast<threadgroup float4*>(k_tg)[lane] = k_raw * k_inv;
            reinterpret_cast<threadgroup float4*>(v_tg)[lane] = v_raw;
        }

        // Step 2: Issue all 16 float2 DRAM state loads BEFORE Barrier 1 to overlap with Step 1!
        const uint rtile = tid >> 6;     // 0..7
        const uint col2 = tid & 63u;     // 0..63
        const uint k0 = rtile * 16;
        auto state2 = reinterpret_cast<device float2*>(state_head);
        float2 s[16];
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 16; ++i) {
            s[i] = state2[(k0 + i) * 64 + col2] * decay;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step 3: Partial prediction across 16 K-rows -> 8-way reduction across row tiles.
        float2 pred_part = float2(0.0f);
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 16; ++i) {
            pred_part = fma(s[i], k_tg[k0 + i], pred_part);
        }
        pred_tg2[rtile][col2] = pred_part;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float2 p0 = (pred_tg2[0][col2] + pred_tg2[1][col2]) + (pred_tg2[2][col2] + pred_tg2[3][col2]);
        const float2 p1 = (pred_tg2[4][col2] + pred_tg2[5][col2]) + (pred_tg2[6][col2] + pred_tg2[7][col2]);
        const float2 delta = (v_tg2[col2] - (p0 + p1)) * beta;

        // Step 4: Update state in registers, write back ONCE (64-bit coalesced stores), accumulate output.
        float2 out_part = float2(0.0f);
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 16; ++i) {
            const float2 updated = fma(delta, k_tg[k0 + i], s[i]);
            state2[(k0 + i) * 64 + col2] = updated;
            out_part = fma(updated, q_tg[k0 + i], out_part);
        }
        out_tg2[rtile][col2] = out_part;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step 5: SIMD 0 reduces output across 8 tiles (as float4), runs zero-barrier gated RMSNorm, writes half4.
        if (sg == 0) {
            auto out_tg4 = reinterpret_cast<threadgroup float4*>(out_tg2); // [8][32] float4
            const float4 o0 = (out_tg4[0 * 32 + lane] + out_tg4[1 * 32 + lane]) +
                              (out_tg4[2 * 32 + lane] + out_tg4[3 * 32 + lane]);
            const float4 o1 = (out_tg4[4 * 32 + lane] + out_tg4[5 * 32 + lane]) +
                              (out_tg4[6 * 32 + lane] + out_tg4[7 * 32 + lane]);
            const float4 out_val = o0 + o1;
            const float inv = rsqrt(simd_sum(dot(out_val, out_val)) / 128.0f + p.rms_eps);
            const ulong head_off = head * 128;
            const float4 zv = float4(reinterpret_cast<device const packed_float4*>(z + head_off)[lane]);
            const float4 nw = float4(reinterpret_cast<device const packed_half4*>(norm_w)[lane]);
            const float4 g = float4(sigmoid(zv.x), sigmoid(zv.y), sigmoid(zv.z), sigmoid(zv.w));
            reinterpret_cast<device packed_half4*>(out_half + head_off)[lane] = half4((out_val * inv) * nw * g);
        }
        return;
    }

    // General fallback for dk, dv <= 128 (4 row tiles x 128 V columns, 32 scalars/thread).
    const uint row_tile = tid / delta_width; // 0..3
    const uint v_col = tid % delta_width;    // 0..127
    const uint k0 = row_tile * 32;

    auto pred_tg = reinterpret_cast<threadgroup float*>(pred_tg2);         // [4 * 128]
    auto out_tg = reinterpret_cast<threadgroup float*>(out_tg2);           // [4 * 128]
    threadgroup float2 qk_ss[4];
    threadgroup float out_ss[4];

    float q_raw = 0.0f, k_raw = 0.0f;
    if (row_tile == 0) {
        if (v_col < dk) {
            q_raw = x[kh * dk + v_col];
            k_raw = x[key_dim + kh * dk + v_col];
        }
        if (v_col < dv) {
            v_tg[v_col] = x[2 * key_dim + group.x * dv + v_col];
        }
    }
    if (p.normalize_qk != 0) {
        const float qs = simd_sum(q_raw * q_raw);
        const float ks = simd_sum(k_raw * k_raw);
        if (row_tile == 0 && lane == 0) qk_ss[sg] = float2(qs, ks);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row_tile == 0 && v_col < dk) {
        float2 inv(1.0f);
        if (p.normalize_qk != 0)
            inv = rsqrt((qk_ss[0] + qk_ss[1]) + (qk_ss[2] + qk_ss[3]) + p.l2_eps);
        q_tg[v_col] = (q_raw * inv.x) * p.query_scale;
        k_tg[v_col] = k_raw * inv.y;
    }

    float s[32];
    if (v_col < dv) {
        device float* col = state_head + ulong(k0) * dv + v_col;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 32; ++i) {
            s[i] = (k0 + i < dk) ? (col[i * dv] * decay) : 0.0f;
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 32; ++i) s[i] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float pred_part = 0.0f;
    if (v_col < dv) {
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 32; ++i) {
            if (k0 + i < dk) pred_part = fma(s[i], k_tg[k0 + i], pred_part);
        }
    }
    pred_tg[row_tile * delta_width + v_col] = pred_part;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float pred = (pred_tg[0 * delta_width + v_col] + pred_tg[1 * delta_width + v_col]) +
                       (pred_tg[2 * delta_width + v_col] + pred_tg[3 * delta_width + v_col]);
    const float delta = (v_col < dv ? (v_tg[v_col] - pred) : 0.0f) * beta;

    float out_part = 0.0f;
    if (v_col < dv) {
        device float* col = state_head + ulong(k0) * dv + v_col;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 32; ++i) {
            if (k0 + i < dk) {
                const float updated = fma(k_tg[k0 + i], delta, s[i]);
                col[i * dv] = updated;
                out_part = fma(updated, q_tg[k0 + i], out_part);
            }
        }
    }
    out_tg[row_tile * delta_width + v_col] = out_part;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float out_val = 0.0f;
    if (row_tile == 0 && v_col < dv) {
        out_val = (out_tg[0 * delta_width + v_col] + out_tg[1 * delta_width + v_col]) +
                  (out_tg[2 * delta_width + v_col] + out_tg[3 * delta_width + v_col]);
    }
    const float ss = simd_sum(out_val * out_val);
    if (row_tile == 0 && lane == 0) out_ss[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (row_tile == 0 && v_col < dv) {
        const float sum = (out_ss[0] + out_ss[1]) + (out_ss[2] + out_ss[3]);
        const float inv = rsqrt(sum / float(dv) + p.rms_eps);
        const ulong out_off = head * dv + v_col;
        out_half[out_off] = half((out_val * inv) * float(norm_w[v_col]) * sigmoid(z[out_off]));
    }
}

// ============================================================================
// Part C: Batched M=1..8 1x-Weight-Read DeltaNet + Ping-Pong Verify & Rollback
// ============================================================================
namespace {
struct DnQ4Nibbles {
    half2 q04, q15, q26, q37;
};

inline DnQ4Nibbles dn_q4_decode_word(uint packed) {
    const half2 q04 = as_type<half2>((packed & 0x000f000fu) | 0x64006400u) - half2(1032.0h);
    const half2 q15 = as_type<half2>((packed & 0x00f000f0u) | 0x54005400u) - half2(72.0h);
    const uint p8 = packed >> 8;
    const half2 q26 = as_type<half2>((p8 & 0x000f000fu) | 0x64006400u) - half2(1032.0h);
    const half2 q37 = as_type<half2>((p8 & 0x00f000f0u) | 0x54005400u) - half2(72.0h);
    return {q04, q15, q26, q37};
}

inline void dn_q4_nibbles_accum2(DnQ4Nibbles qn, float4 x0, float4 x1, thread float2& acc) {
    acc.x = fma(x0.x, float(qn.q04.x), acc.x);
    acc.y = fma(x0.y, float(qn.q15.x), acc.y);
    acc.x = fma(x0.z, float(qn.q26.x), acc.x);
    acc.y = fma(x0.w, float(qn.q37.x), acc.y);
    acc.x = fma(x1.x, float(qn.q04.y), acc.x);
    acc.y = fma(x1.y, float(qn.q15.y), acc.y);
    acc.x = fma(x1.z, float(qn.q26.y), acc.x);
    acc.y = fma(x1.w, float(qn.q37.y), acc.y);
}

inline void dn_q4_decode_word_f16(uint packed, half scale, half bias8,
                                  thread half4& w0, thread half4& w1) {
    const half2 q04 = fma(as_type<half2>((packed & 0x000f000fu) | 0x64006400u) - half2(1032.0h), scale, bias8);
    const half2 q15 = fma(as_type<half2>((packed & 0x00f000f0u) | 0x54005400u) - half2(72.0h), scale, bias8);
    const uint p8 = packed >> 8;
    const half2 q26 = fma(as_type<half2>((p8 & 0x000f000fu) | 0x64006400u) - half2(1032.0h), scale, bias8);
    const half2 q37 = fma(as_type<half2>((p8 & 0x00f000f0u) | 0x54005400u) - half2(72.0h), scale, bias8);
    w0 = half4(q04.x, q15.x, q26.x, q37.x);
    w1 = half4(q04.y, q15.y, q26.y, q37.y);
}

inline float dn_fma_dot4_h(float4 a, half4 b, float acc) {
    acc = fma(a.x, float(b.x), acc);
    acc = fma(a.y, float(b.y), acc);
    acc = fma(a.z, float(b.z), acc);
    acc = fma(a.w, float(b.w), acc);
    return acc;
}

// 1x-weight-read batched 2-row Q4_G64 dot (aligned uint4 fast path, 13-bit-op half4 weights -> zero spill!).
template <uint M>
inline void dn_q4_g64_dot2_batch_aligned(device const float4* x_base, uint row_vecs,
                                         device const uchar* w0, device const uchar* w1,
                                         uint k, uint lane,
                                         thread float out0[M], thread float out1[M]) {
    constexpr uint values = 32u;
    constexpr uint lanes_per_group = 64u / values;
    const uint meta_off = k >> 1;
    const uint leader = lane & ~(lanes_per_group - 1u);
    #pragma clang loop unroll(full)
    for (uint m = 0; m < M; ++m) { out0[m] = 0.0f; out1[m] = 0.0f; }

    #pragma clang loop unroll(disable)
    for (uint i = lane; i < k / values; i += simd_width) {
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
            dn_q4_decode_word_f16(u0, s0, bias0, w0a, w0b);
            dn_q4_decode_word_f16(u1, s1, bias1, w1a, w1b);
            const uint j = i * 8u + 2u * word;
            #pragma clang loop unroll(full)
            for (uint m = 0; m < M; ++m) {
                const ulong off = ulong(m) * row_vecs + j;
                const float4 x0 = x_base[off];
                out0[m] = dn_fma_dot4_h(x0, w0a, out0[m]);
                out1[m] = dn_fma_dot4_h(x0, w1a, out1[m]);
                const float4 x1 = x_base[off + 1u];
                out0[m] = dn_fma_dot4_h(x1, w0b, out0[m]);
                out1[m] = dn_fma_dot4_h(x1, w1b, out1[m]);
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint m = 0; m < M; ++m) {
        out0[m] = simd_sum(out0[m]);
        out1[m] = simd_sum(out1[m]);
    }
}

template <uint M>
inline void dn_q4_g64_dot2_batch_fallback(device const float* x_base, uint k,
                                          device const uchar* w0, device const uchar* w1,
                                          uint lane, thread float out0[M], thread float out1[M]) {
    auto pw0 = reinterpret_cast<device const uint*>(w0);
    auto pw1 = reinterpret_cast<device const uint*>(w1);
    auto m0 = reinterpret_cast<device const half2*>(w0 + k / 2u);
    auto m1 = reinterpret_cast<device const half2*>(w1 + k / 2u);
    #pragma clang loop unroll(full)
    for (uint m = 0; m < M; ++m) { out0[m] = 0.0f; out1[m] = 0.0f; }

    for (uint i = lane; i < k / 8u; i += simd_width) {
        const DnQ4Nibbles qn0 = dn_q4_decode_word(pw0[i]);
        const DnQ4Nibbles qn1 = dn_q4_decode_word(pw1[i]);
        const float2 sb0 = float2(m0[i / 8u]);
        const float2 sb1 = float2(m1[i / 8u]);
        const float bias0 = fma(8.0f, sb0.x, sb0.y);
        const float bias1 = fma(8.0f, sb1.x, sb1.y);
        #pragma clang loop unroll(full)
        for (uint m = 0; m < M; ++m) {
            auto xm = reinterpret_cast<device const packed_float4*>(x_base + ulong(m) * k);
            const float4 x0 = float4(xm[2u * i]);
            const float4 x1 = float4(xm[2u * i + 1u]);
            const float4 s01 = x0 + x1;
            const float xs = (s01.x + s01.y) + (s01.z + s01.w);
            float2 q0 = 0.0f, q1 = 0.0f;
            dn_q4_nibbles_accum2(qn0, x0, x1, q0);
            dn_q4_nibbles_accum2(qn1, x0, x1, q1);
            out0[m] = fma(q0.x + q0.y, sb0.x, fma(xs, bias0, out0[m]));
            out1[m] = fma(q1.x + q1.y, sb1.x, fma(xs, bias1, out1[m]));
        }
    }
    #pragma clang loop unroll(full)
    for (uint m = 0; m < M; ++m) {
        out0[m] = simd_sum(out0[m]);
        out1[m] = simd_sum(out1[m]);
    }
}

template <uint M>
inline void dn_proj_store_row_batch(uint row, uint batch, uint seq_len, uint t0,
                                    thread const float vals[M],
                                    uint qkv_dim, uint z_dim, uint ab_dim,
                                    uint taps, uint history_len,
                                    device half* conv_state, device half* conv_state_backup,
                                    device const half* conv_w,
                                    device float* convolved_out, device float* z_out,
                                    device float* a_out, device float* b_out,
                                    device half* qkv_raw_out) {
    if (row < qkv_dim) {
        const ulong chan = ulong(batch) * qkv_dim + row;
        device half* hist = conv_state + chan * history_len;
        device half* bkup = conv_state_backup + chan * history_len;
        if (t0 == 0u) {
            for (uint j = 0; j < history_len; ++j) bkup[j] = hist[j];
        }
        device const half* cw = conv_w + ulong(row) * taps;
        if (taps == 4u && (history_len == 3u || history_len == 4u)) {
            const float cw0 = float(cw[0]), cw1 = float(cw[1]), cw2 = float(cw[2]), cw3 = float(cw[3]);
            half h_old = history_len == 4u ? hist[0] : half(0.0h);
            half h0 = hist[history_len - 3u];
            half h1 = hist[history_len - 2u];
            half h2 = hist[history_len - 1u];
            #pragma clang loop unroll(full)
            for (uint t = 0; t < M; ++t) {
                const float vt = vals[t];
                const ulong tok_off = (ulong(batch) * seq_len + t0 + t) * qkv_dim + row;
                qkv_raw_out[tok_off] = half(vt);
                const float s = fma(float(h0), cw0,
                                fma(float(h1), cw1,
                                fma(float(h2), cw2, vt * cw3)));
                convolved_out[tok_off] = s * sigmoid(s);
                h_old = h0;
                h0 = h1;
                h1 = h2;
                h2 = half(vt);
            }
            if (history_len == 3u) {
                hist[0] = h0;
                hist[1] = h1;
                hist[2] = h2;
            } else {
                hist[0] = h_old;
                hist[1] = h0;
                hist[2] = h1;
                hist[3] = h2;
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint t = 0; t < M; ++t) {
                const float vt = vals[t];
                const ulong tok_off = (ulong(batch) * seq_len + t0 + t) * qkv_dim + row;
                qkv_raw_out[tok_off] = half(vt);
                convolved_out[tok_off] = convolve(vt, hist, cw, taps, history_len);
            }
        }
        return;
    }
    row -= qkv_dim;
    if (row < z_dim) {
        #pragma clang loop unroll(full)
        for (uint t = 0; t < M; ++t) {
            z_out[(ulong(batch) * seq_len + t0 + t) * z_dim + row] = vals[t];
        }
        return;
    }
    row -= z_dim;
    if (row < ab_dim) {
        #pragma clang loop unroll(full)
        for (uint t = 0; t < M; ++t) {
            a_out[(ulong(batch) * seq_len + t0 + t) * ab_dim + row] = vals[t];
        }
        return;
    }
    const uint b_row = row - ab_dim;
    #pragma clang loop unroll(full)
    for (uint t = 0; t < M; ++t) {
        b_out[(ulong(batch) * seq_len + t0 + t) * ab_dim + b_row] = vals[t];
    }
}

template <uint M>
inline void dn_in_proj_conv1d_batch_chunk(constant DeltaNetParams& p,
                                          device const float* mixed_in,
                                          device const uchar* w0, device const uchar* w1,
                                          device half* conv_state, device half* conv_state_backup,
                                          device const half* conv_w,
                                          device float* convolved_out, device float* z_out,
                                          device float* a_out, device float* b_out,
                                          device half* qkv_raw_out,
                                          uint batch, uint t0, uint row0, uint row1, uint total_rows,
                                          uint qkv_dim, uint z_dim, uint ab_dim, uint stride, uint lane) {
    const uint h = p.hidden_size;
    device const float* x_base = mixed_in + (ulong(batch) * p.seq_len + t0) * h;
    const ulong addr = ulong(stride) | reinterpret_cast<ulong>(w0) | reinterpret_cast<ulong>(w1) |
                       reinterpret_cast<ulong>(x_base) | ulong(h * 4u);
    float y0[M], y1[M];
    if (h >= 1024u && (addr & 15ul) == 0ul) {
        dn_q4_g64_dot2_batch_aligned<M>(reinterpret_cast<device const float4*>(x_base), h / 4u,
                                        w0, w1, h, lane, y0, y1);
    } else {
        dn_q4_g64_dot2_batch_fallback<M>(x_base, h, w0, w1, lane, y0, y1);
    }
    if (lane < 2u) {
        const uint row = (lane == 0u) ? row0 : row1;
        if (row < total_rows) {
            float y[M];
            #pragma clang loop unroll(full)
            for (uint m = 0; m < M; ++m) y[m] = (lane == 0u) ? y0[m] : y1[m];
            dn_proj_store_row_batch<M>(row, batch, p.seq_len, t0, y, qkv_dim, z_dim, ab_dim,
                                       p.conv_kernel_size, p.conv_state_len, conv_state, conv_state_backup,
                                       conv_w, convolved_out, z_out, a_out, b_out, qkv_raw_out);
        }
    }
}
} // namespace

// Each SIMD computes eight output channels for up to eight verifier positions.
// Metal's SIMD matrix layout distributes two neighboring columns per lane.
template <uint M, bool Packed = false>
inline void dn_project_verify_matrix(constant DeltaNetParams& p,
        device const float* mixed, device const uchar* first_weight, uint first_row, uint batch,
        uint qkv_dim, uint z_dim, uint ab_dim, uint lane,
        device half* conv_state, device half* conv_state_backup, device const half* conv_w,
        device float* convolved_out, device float* z_out, device float* a_out,
        device float* b_out, device half* qkv_raw_out) {
    constexpr uint k = 2048, stride = 1152;
    const uint row = ((lane >> 1) & 3u) | ((lane >> 2) & 4u);
    const uint col = ((lane & 1u) << 1) | ((lane >> 1) & 4u);
    device const uchar* weight = first_weight + row * stride;
    device const float* x = mixed + ulong(batch) * M * k;
    // Unused columns duplicate the last input. The store only advances the live rows.
    device const float* x_even = x + min(col, M - 1u) * k;
    device const float* x_odd = x + min(col + 1u, M - 1u) * k;
    auto acc = make_filled_simdgroup_matrix<float, 8, 8>(0);
    for (uint b = 0; b < k / 64; ++b) {
        const half2 affine = Packed ? reinterpret_cast<device const half2*>(first_weight + 8192u)[b * 8u + row]
                                           : reinterpret_cast<device const half2*>(weight + k / 2)[b];
        const half bias = Packed ? affine.y : half(fma(8.0f, float(affine.x), float(affine.y)));
        const auto packed = reinterpret_cast<device const uint*>(first_weight + b * 256u);
        const uint lo = Packed ? packed[lane] : 0u;
        const uint hi = Packed ? packed[lane + 32u] : 0u;
        #pragma clang loop unroll(full)
        for (uint step = 0; step < 8; ++step) {
            const uint pair = Packed ? ((step < 4u ? lo : hi) >> (8u * (step & 3u))) & 255u
                                            : weight[b * 32 + step * 4 + col / 2];
            const uint codes = (pair & 15u) | ((pair & 240u) << 12);
            const half2 q = as_type<half2>(codes | 0x64006400u) - half2(1032.0h);
            const half2 value = fma(q, half2(affine.x), half2(bias));
            simdgroup_matrix<float, 8, 8> w_frag, x_frag;
            w_frag.thread_elements()[0] = float(value.x);
            w_frag.thread_elements()[1] = float(value.y);
            const uint j = b * 64 + step * 8 + row;
            if constexpr (Packed) {
                const float2 inputs = reinterpret_cast<device const float2*>(mixed)[(b * 8u + step) * 32u + lane];
                x_frag.thread_elements()[0] = inputs.x;
                x_frag.thread_elements()[1] = inputs.y;
            } else {
                x_frag.thread_elements()[0] = x_even[j];
                x_frag.thread_elements()[1] = x_odd[j];
            }
            simdgroup_multiply_accumulate(acc, w_frag, x_frag, acc);
        }
    }

    // Gather each row's positions in order for the existing convolution, state backup and rollback stores.
    float values[M];
    const uint first_lane = ((row & 3u) << 1) | ((row & 4u) << 2);
    #pragma clang loop unroll(full)
    for (uint m = 0; m < M; ++m) {
        const uint source_lane = first_lane | ((m >> 1) & 1u) | ((m & 4u) << 1);
        values[m] = simd_shuffle(acc.thread_elements()[m & 1u], source_lane);
    }
    if (col == 0) {
        dn_proj_store_row_batch<M>(first_row + row, batch, M, 0u, values, qkv_dim, z_dim, ab_dim,
                        p.conv_kernel_size, p.conv_state_len, conv_state, conv_state_backup,
                        conv_w, convolved_out, z_out, a_out, b_out, qkv_raw_out);
    }
}

// Part C: Batched M=1..8 1x-weight-read DeltaNet QKV+Z+A+B projection + causal conv1d + SiLU + backup snapshot.
// Reads QKV(8192) + Z(4096) + A(32) + B(32) Q4_G64 weights ONCE across all M = p.seq_len tokens (2 rows/SIMD).
// Snapshots pre-step conv_state into conv_state_backup and writes pre-conv raw FP16 QKV into qkv_raw_out
// so partial speculative rejection rolls back conv_state bit-exactly via deltanet_conv1d_rollback_kernel.
//
// Grid:        {ceil_div(qkv_dim + z_dim + 2 * ab_dim, 2 * simd_count), batch_size}
//              With matrix projection each SIMD processes eight channels, so divide by 8 * simd_count.
// Threadgroup: {128} (4 SIMDs/TG, recommended) or {256} (8 SIMDs/TG)
//
// Buffer ABI:
//   0: constant DeltaNetParams& p         (seq_len=M in 1..8; hidden_size%64==0; conv_state_len>=conv_kernel_size-1)
//   1: device const float* mixed_in       [B, M, H] FP32
//   2: device const uchar* w_qkv_q4_g64   [qkv_dim, q4_g64_row_bytes(H)]
//   3: device const uchar* w_z_q4_g64     [z_dim,   q4_g64_row_bytes(H)]
//   4: device const uchar* w_a_q4_g64     [ab_dim,  q4_g64_row_bytes(H)]
//   5: device const uchar* w_b_q4_g64     [ab_dim,  q4_g64_row_bytes(H)]
//   6: device half* conv_state            [B, qkv_dim, conv_state_len] FP16 in/out
//   7: device half* conv_state_backup     [B, qkv_dim, conv_state_len] FP16 out (pre-step snapshot)
//   8: device const half* conv_w          [qkv_dim, conv_kernel_size] FP16
//   9: device float* convolved_out        [B, M, qkv_dim] FP32 out (SiLU(conv1d(qkv)))
//  10: device float* z_out                [B, M, z_dim]   FP32 out
//  11: device float* a_out                [B, M, ab_dim]  FP32 out
//  12: device float* b_out                [B, M, ab_dim]  FP32 out
//  13: device half* qkv_raw_out           [B, M, qkv_dim] FP16 out (pre-conv raw QKV for rollback)
template <bool Packed>
inline void dn_project_verify_matrix_rows(constant DeltaNetParams& p, device const float* mixed_in,
    device const uchar* weight, uint first, uint batch, uint qkv_dim, uint z_dim, uint ab_dim, uint lane,
    device half* conv_state, device half* conv_state_backup, device const half* conv_w,
    device float* convolved_out, device float* z_out, device float* a_out, device float* b_out,
    device half* qkv_raw_out) {
    switch (p.seq_len) {
    case 2u:
        dn_project_verify_matrix<2, Packed>(p, mixed_in, weight, first, batch, qkv_dim, z_dim, ab_dim, lane,
                     conv_state, conv_state_backup, conv_w, convolved_out, z_out, a_out, b_out, qkv_raw_out);
        break;
    case 3u:
        dn_project_verify_matrix<3, Packed>(p, mixed_in, weight, first, batch, qkv_dim, z_dim, ab_dim, lane,
                     conv_state, conv_state_backup, conv_w, convolved_out, z_out, a_out, b_out, qkv_raw_out);
        break;
    case 4u:
        dn_project_verify_matrix<4, Packed>(p, mixed_in, weight, first, batch, qkv_dim, z_dim, ab_dim, lane,
                     conv_state, conv_state_backup, conv_w, convolved_out, z_out, a_out, b_out, qkv_raw_out);
        break;
    case 5u:
        dn_project_verify_matrix<5, Packed>(p, mixed_in, weight, first, batch, qkv_dim, z_dim, ab_dim, lane,
                     conv_state, conv_state_backup, conv_w, convolved_out, z_out, a_out, b_out, qkv_raw_out);
        break;
    case 6u:
        dn_project_verify_matrix<6, Packed>(p, mixed_in, weight, first, batch, qkv_dim, z_dim, ab_dim, lane,
                     conv_state, conv_state_backup, conv_w, convolved_out, z_out, a_out, b_out, qkv_raw_out);
        break;
    case 7u:
        dn_project_verify_matrix<7, Packed>(p, mixed_in, weight, first, batch, qkv_dim, z_dim, ab_dim, lane,
                     conv_state, conv_state_backup, conv_w, convolved_out, z_out, a_out, b_out, qkv_raw_out);
        break;
    case 8u:
        dn_project_verify_matrix<8, Packed>(p, mixed_in, weight, first, batch, qkv_dim, z_dim, ab_dim, lane,
                     conv_state, conv_state_backup, conv_w, convolved_out, z_out, a_out, b_out, qkv_raw_out);
        break;
    }
}

kernel void deltanet_in_proj_conv1d_q4_g64_batch_kernel(
    constant DeltaNetParams& p [[buffer(0)]],
    device const float* mixed_in [[buffer(1)]],
    device const uchar* w_qkv_q4_g64 [[buffer(2)]],
    device const uchar* w_z_q4_g64 [[buffer(3)]],
    device const uchar* w_a_q4_g64 [[buffer(4)]],
    device const uchar* w_b_q4_g64 [[buffer(5)]],
    device half* conv_state [[buffer(6)]],
    device half* conv_state_backup [[buffer(7)]],
    device const half* conv_w [[buffer(8)]],
    device float* convolved_out [[buffer(9)]],
    device float* z_out [[buffer(10)]],
    device float* a_out [[buffer(11)]],
    device float* b_out [[buffer(12)]],
    device half* qkv_raw_out [[buffer(13)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_count [[simdgroups_per_threadgroup]]) {
    const uint batch = group.y;
    const uint h = p.hidden_size;
    const uint key_dim = p.num_key_heads * p.key_head_dim;
    const uint value_dim = p.num_value_heads * p.value_head_dim;
    const uint qkv_dim = 2u * key_dim + value_dim;
    const uint z_dim = value_dim;
    const uint ab_dim = p.num_value_heads;
    const uint total_rows = qkv_dim + z_dim + 2u * ab_dim;
    if (p.seq_len == 0 || batch >= p.batch_size || h == 0 || h % 64u != 0u ||
        p.conv_kernel_size == 0 || p.conv_state_len < p.conv_kernel_size - 1u)
        return;

    if (p.reserved_tail == 1u && p.seq_len >= 2u && p.seq_len <= 8u && h == 2048u &&
        ((qkv_dim | z_dim | ab_dim) & 7u) == 0u) {
        const uint first = (group.x * simd_count + sg) * 8u;
        if (first >= total_rows) return;
        device const uchar* weight = dn_proj_weight_row(first, qkv_dim, z_dim, ab_dim, 1152u,
                                            w_qkv_q4_g64, w_z_q4_g64, w_a_q4_g64, w_b_q4_g64);
        dn_project_verify_matrix_rows<false>(p, mixed_in, weight, first, batch, qkv_dim, z_dim, ab_dim, lane,
            conv_state, conv_state_backup, conv_w, convolved_out, z_out, a_out, b_out, qkv_raw_out);
        return;
    }

    const uint row0 = (group.x * simd_count + sg) * 2u;
    if (row0 >= total_rows) return;
    const uint row1 = row0 + 1u;

    const uint stride = dn_q4_g64_row_bytes(h);
    device const uchar* w0 = dn_proj_weight_row(row0, qkv_dim, z_dim, ab_dim, stride,
                                                w_qkv_q4_g64, w_z_q4_g64, w_a_q4_g64, w_b_q4_g64);
    device const uchar* w1 = row1 < total_rows
        ? dn_proj_weight_row(row1, qkv_dim, z_dim, ab_dim, stride,
                             w_qkv_q4_g64, w_z_q4_g64, w_a_q4_g64, w_b_q4_g64)
        : w0;

    for (uint t0 = 0; t0 < p.seq_len; t0 += 8u) {
        const uint tc = min(8u, p.seq_len - t0);
        switch (tc) {
            case 1u: dn_in_proj_conv1d_batch_chunk<1>(p, mixed_in, w0, w1, conv_state, conv_state_backup, conv_w,
                convolved_out, z_out, a_out, b_out, qkv_raw_out, batch, t0, row0, row1, total_rows,
                qkv_dim, z_dim, ab_dim, stride, lane); break;
            case 2u: dn_in_proj_conv1d_batch_chunk<2>(p, mixed_in, w0, w1, conv_state, conv_state_backup, conv_w,
                convolved_out, z_out, a_out, b_out, qkv_raw_out, batch, t0, row0, row1, total_rows,
                qkv_dim, z_dim, ab_dim, stride, lane); break;
            case 3u: dn_in_proj_conv1d_batch_chunk<3>(p, mixed_in, w0, w1, conv_state, conv_state_backup, conv_w,
                convolved_out, z_out, a_out, b_out, qkv_raw_out, batch, t0, row0, row1, total_rows,
                qkv_dim, z_dim, ab_dim, stride, lane); break;
            case 4u: dn_in_proj_conv1d_batch_chunk<4>(p, mixed_in, w0, w1, conv_state, conv_state_backup, conv_w,
                convolved_out, z_out, a_out, b_out, qkv_raw_out, batch, t0, row0, row1, total_rows,
                qkv_dim, z_dim, ab_dim, stride, lane); break;
            case 5u: dn_in_proj_conv1d_batch_chunk<5>(p, mixed_in, w0, w1, conv_state, conv_state_backup, conv_w,
                convolved_out, z_out, a_out, b_out, qkv_raw_out, batch, t0, row0, row1, total_rows,
                qkv_dim, z_dim, ab_dim, stride, lane); break;
            case 6u: dn_in_proj_conv1d_batch_chunk<6>(p, mixed_in, w0, w1, conv_state, conv_state_backup, conv_w,
                convolved_out, z_out, a_out, b_out, qkv_raw_out, batch, t0, row0, row1, total_rows,
                qkv_dim, z_dim, ab_dim, stride, lane); break;
            case 7u: dn_in_proj_conv1d_batch_chunk<7>(p, mixed_in, w0, w1, conv_state, conv_state_backup, conv_w,
                convolved_out, z_out, a_out, b_out, qkv_raw_out, batch, t0, row0, row1, total_rows,
                qkv_dim, z_dim, ab_dim, stride, lane); break;
            default: dn_in_proj_conv1d_batch_chunk<8>(p, mixed_in, w0, w1, conv_state, conv_state_backup, conv_w,
                convolved_out, z_out, a_out, b_out, qkv_raw_out, batch, t0, row0, row1, total_rows,
                qkv_dim, z_dim, ab_dim, stride, lane); break;
        }
    }
}

kernel void deltanet_in_proj_conv1d_q4_g64_packed_kernel(
    constant DeltaNetParams& p [[buffer(0)]],
    device const float* mixed_in [[buffer(1)]],
    device const uchar* w_qkv_q4_g64 [[buffer(2)]],
    device const uchar* w_z_q4_g64 [[buffer(3)]],
    device const uchar* w_a_q4_g64 [[buffer(4)]],
    device const uchar* w_b_q4_g64 [[buffer(5)]],
    device half* conv_state [[buffer(6)]],
    device half* conv_state_backup [[buffer(7)]],
    device const half* conv_w [[buffer(8)]],
    device float* convolved_out [[buffer(9)]],
    device float* z_out [[buffer(10)]],
    device float* a_out [[buffer(11)]],
    device float* b_out [[buffer(12)]],
    device half* qkv_raw_out [[buffer(13)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_count [[simdgroups_per_threadgroup]]) {
    if (group.y != 0 || p.batch_size != 1u || p.hidden_size != 2048u || p.seq_len < 2u || p.seq_len > 8u) return;
    const uint value_dim = p.num_value_heads * p.value_head_dim;
    const uint qkv_dim = 2u * p.num_key_heads * p.key_head_dim + value_dim;
    const uint ab_dim = p.num_value_heads;
    const uint first = (group.x * simd_count + sg) * 8u;
    if (first >= qkv_dim + value_dim + 2u * ab_dim) return;
    device const uchar* weight = dn_proj_weight_row(first, qkv_dim, value_dim, ab_dim, 1152u,
                                    w_qkv_q4_g64, w_z_q4_g64, w_a_q4_g64, w_b_q4_g64);
    dn_project_verify_matrix_rows<true>(p, mixed_in, weight, first, 0u, qkv_dim, value_dim, ab_dim, lane,
        conv_state, conv_state_backup, conv_w, convolved_out, z_out, a_out, b_out, qkv_raw_out);
}

kernel void deltanet_pack_verify_fragments_kernel(
    constant DeltaNetParams& p [[buffer(0)]], device const float* mixed [[buffer(1)]],
    device float2* packed [[buffer(2)]], uint2 t [[thread_position_in_grid]]) {
    const uint lane = t.x, block = t.y;
    if (lane >= 32u || block >= 256u || p.seq_len == 0u || p.hidden_size != 2048u) return;
    const uint row = ((lane >> 1) & 3u) | ((lane >> 2) & 4u);
    const uint col = ((lane & 1u) << 1) | ((lane >> 1) & 4u);
    const auto j = block * 8u + row;
    packed[block * 32u + lane] = float2(mixed[min(col, p.seq_len - 1u) * 2048u + j],
                                         mixed[min(col + 1u, p.seq_len - 1u) * 2048u + j]);
}


// Part C: Tiny conv1d state rollback kernel (called ONLY on partial speculative rejection: 0 <= accepted < M).
// Restores conv_state bit-exactly from conv_state_backup + first `p.seq_len` (= accepted) raw FP16 QKV tokens.
//
// Grid:        {ceil_div(qkv_dim, 256), batch_size}   ({32, 1} for Qwen4 qkv_dim=8192)
// Threadgroup: {256} (1 thread per QKV channel)
//
// Buffer ABI:
//   0: constant DeltaNetParams& p        (seq_len=accepted; reserved=orig_M optional for B>1, 0 -> seq_len)
//   1: device const half* conv_state_backup [B, qkv_dim, conv_state_len] FP16
//   2: device const half* qkv_raw           [B, orig_M, qkv_dim] FP16
//   3: device half* conv_state              [B, qkv_dim, conv_state_len] FP16 out
kernel void deltanet_conv1d_rollback_kernel(
    constant DeltaNetParams& p [[buffer(0)]],
    device const half* conv_state_backup [[buffer(1)]],
    device const half* qkv_raw [[buffer(2)]],
    device half* conv_state [[buffer(3)]],
    uint2 pos [[thread_position_in_grid]]) {
    const uint qkv_dim = 2u * p.num_key_heads * p.key_head_dim + p.num_value_heads * p.value_head_dim;
    if (pos.x >= qkv_dim || pos.y >= p.batch_size || p.conv_state_len == 0) return;

    const uint accepted = p.seq_len;
    const uint raw_stride = p.reserved != 0u ? p.reserved : accepted;
    const uint history_len = p.conv_state_len;
    const ulong chan = ulong(pos.y) * qkv_dim + pos.x;
    device const half* bkup = conv_state_backup + chan * history_len;
    device half* dst = conv_state + chan * history_len;

    if (history_len == 3u) {
        half h0 = bkup[0], h1 = bkup[1], h2 = bkup[2];
        for (uint t = 0; t < accepted; ++t) {
            const half vt = qkv_raw[(ulong(pos.y) * raw_stride + t) * qkv_dim + pos.x];
            h0 = h1;
            h1 = h2;
            h2 = vt;
        }
        dst[0] = h0;
        dst[1] = h1;
        dst[2] = h2;
        return;
    }
    if (history_len == 4u) {
        half h0 = bkup[0], h1 = bkup[1], h2 = bkup[2], h3 = bkup[3];
        for (uint t = 0; t < accepted; ++t) {
            const half vt = qkv_raw[(ulong(pos.y) * raw_stride + t) * qkv_dim + pos.x];
            h0 = h1;
            h1 = h2;
            h2 = h3;
            h3 = vt;
        }
        dst[0] = h0;
        dst[1] = h1;
        dst[2] = h2;
        dst[3] = h3;
        return;
    }
    for (uint j = 0; j < history_len; ++j) dst[j] = bkup[j];
    for (uint t = 0; t < accepted; ++t) {
        for (uint j = 1u; j < history_len; ++j) dst[j - 1u] = dst[j];
        dst[history_len - 1u] = qkv_raw[(ulong(pos.y) * raw_stride + t) * qkv_dim + pos.x];
    }
}

// Part C: Ping-Pong Single-Pass Register-Tiled Multi-Token DeltaNet Verify Kernel (M = p.seq_len >= 1).
// Loads state_in (state[cur]) ONCE into float2 s[16] registers, loops t = 0..M-1 ENTIRELY IN REGISTERS
// with ZERO intermediate DRAM writes/reads of the 62.9 MB recurrent state, writes final state ONCE to
// state_out (state[cur ^ 1]), and writes gated FP16 out_half[B, M, value_dim]!
// On full acceptance, host simply swaps cur ^= 1 (0.00 ms rollback).
//
// Grid:        {num_value_heads, batch_size}   ({32, B} for Qwen4)
// Threadgroup: {512} (8 row tiles x 64 float2 columns -> 9.5 KiB TG SRAM = 2 TGs/core = 1 wave!)
//
// Buffer ABI:
//   0: constant DeltaNetParams& p     (seq_len=M >= 1; dk, dv <= 128)
//   1: device const float* convolved  [B, M, 2*key_dim + value_dim] FP32
//   2: device const float* z          [B, M, value_dim] FP32
//   3: device const float* a          [B, M, num_value_heads] FP32
//   4: device const float* b          [B, M, num_value_heads] FP32
//   5: device const half* a_log       [num_value_heads] FP16
//   6: device const half* dt_bias     [num_value_heads] FP16
//   7: device const half* norm_w      [value_head_dim] FP16
//   8: device const float* state_in   [B, num_value_heads, dk, dv] FP32 (state[cur], read-only)
//   9: device float* state_out        [B, num_value_heads, dk, dv] FP32 (state[cur ^ 1], write-only; may alias state_in)
//  10: device half* out_half          [B, M, value_dim] FP16 out
kernel void deltanet_decode_regtiled_verify_kernel(
    constant DeltaNetParams& p [[buffer(0)]],
    device const float* convolved [[buffer(1)]],
    device const float* z [[buffer(2)]],
    device const float* a [[buffer(3)]],
    device const float* b [[buffer(4)]],
    device const half* a_log [[buffer(5)]],
    device const half* dt_bias [[buffer(6)]],
    device const half* norm_w [[buffer(7)]],
    device const float* state_in [[buffer(8)]],
    device float* state_out [[buffer(9)]],
    device half* out_half [[buffer(10)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint dk = p.key_head_dim, dv = p.value_head_dim, tokens = p.seq_len;
    if (tokens == 0 || group.x >= p.num_value_heads || group.y >= p.batch_size ||
        p.num_key_heads == 0 || p.num_value_heads % p.num_key_heads != 0 ||
        dk == 0 || dk > delta_width || dv == 0 || dv > delta_width)
        return;

    const uint key_dim = p.num_key_heads * dk;
    const uint value_dim = p.num_value_heads * dv;
    const uint conv_dim = 2u * key_dim + value_dim;
    const uint kh = group.x / (p.num_value_heads / p.num_key_heads);
    const ulong state_head_idx = ulong(group.y) * p.num_value_heads + group.x;
    device const float* s_in_head = state_in + state_head_idx * ulong(dk) * dv;
    device float* s_out_head = state_out + state_head_idx * ulong(dk) * dv;

    const float exp_a_log = exp(float(a_log[group.x]));
    const float dt_bias_h = float(dt_bias[group.x]);

    // 9.5 KiB TG SRAM (same as M=1 regtiled kernel -> 2 TGs/core = all 32 heads in 1 single wave!).
    alignas(16) threadgroup float q_tg[delta_width];
    alignas(16) threadgroup float k_tg[delta_width];
    alignas(16) threadgroup float v_tg[delta_width];
    alignas(16) threadgroup float2 pred_tg2[8][64]; // 4 KiB
    alignas(16) threadgroup float2 out_tg2[8][64];  // 4 KiB

    if (dk == 128u && dv == 128u &&
        ((reinterpret_cast<ulong>(s_in_head) | reinterpret_cast<ulong>(s_out_head)) & 15ul) == 0ul) {
        auto v_tg2 = reinterpret_cast<threadgroup float2*>(v_tg);
        auto out_tg4 = reinterpret_cast<threadgroup float4*>(out_tg2); // [8][32] float4
        auto state_in2 = reinterpret_cast<device const float2*>(s_in_head);
        auto state_out2 = reinterpret_cast<device float2*>(s_out_head);

        const uint rtile = tid >> 6; // 0..7
        const uint col2 = tid & 63u; // 0..63
        const uint k0 = rtile * 16u;
        const float4 nw = sg == 0 ? float4(reinterpret_cast<device const packed_half4*>(norm_w)[lane]) : float4(0.0f);

        float2 s[16];
        for (uint t = 0; t < tokens; ++t) {
            const ulong tok = ulong(group.y) * tokens + t;
            const ulong tok_head = tok * p.num_value_heads + group.x;
            device const float* x = convolved + tok * conv_dim;

            const float decay = exp(-exp_a_log * softplus(a[tok_head] + dt_bias_h));
            const float beta = sigmoid(b[tok_head]);

            // Step 1: SIMD 0 loads & L2-normalizes q[128], k[128] and caches v[128].
            if (sg == 0) {
                const float4 q_raw = float4(reinterpret_cast<device const packed_float4*>(x + kh * 128u)[lane]);
                const float4 k_raw = float4(reinterpret_cast<device const packed_float4*>(x + key_dim + kh * 128u)[lane]);
                const float4 v_raw = float4(reinterpret_cast<device const packed_float4*>(x + 2u * key_dim + group.x * 128u)[lane]);
                float q_inv = p.query_scale;
                float k_inv = 1.0f;
                if (p.normalize_qk != 0) {
                    q_inv = rsqrt(simd_sum(dot(q_raw, q_raw)) + p.l2_eps) * p.query_scale;
                    k_inv = rsqrt(simd_sum(dot(k_raw, k_raw)) + p.l2_eps);
                }
                reinterpret_cast<threadgroup float4*>(q_tg)[lane] = q_raw * q_inv;
                reinterpret_cast<threadgroup float4*>(k_tg)[lane] = k_raw * k_inv;
                reinterpret_cast<threadgroup float4*>(v_tg)[lane] = v_raw;
            }

            // Step 2: Load state_in ONCE at t == 0 (overlapping DRAM loads with Step 1), else decay in registers!
            if (t == 0u) {
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 16u; ++i) {
                    s[i] = state_in2[(k0 + i) * 64u + col2] * decay;
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 16u; ++i) {
                    s[i] *= decay;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier 1

            // Step 3: Partial prediction across 16 K-rows -> 8-way reduction across row tiles.
            float2 pred_part = float2(0.0f);
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 16u; ++i) {
                pred_part = fma(s[i], k_tg[k0 + i], pred_part);
            }
            pred_tg2[rtile][col2] = pred_part;
            threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier 2

            const float2 p0 = (pred_tg2[0][col2] + pred_tg2[1][col2]) + (pred_tg2[2][col2] + pred_tg2[3][col2]);
            const float2 p1 = (pred_tg2[4][col2] + pred_tg2[5][col2]) + (pred_tg2[6][col2] + pred_tg2[7][col2]);
            const float2 delta = (v_tg2[col2] - (p0 + p1)) * beta;

            // Step 4: Update state ENTIRELY IN REGISTERS (ZERO intermediate DRAM write!) & accumulate output.
            float2 out_part = float2(0.0f);
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 16u; ++i) {
                const float2 updated = fma(delta, k_tg[k0 + i], s[i]);
                s[i] = updated;
                out_part = fma(updated, q_tg[k0 + i], out_part);
            }
            out_tg2[rtile][col2] = out_part;
            threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier 3

            // Step 5: SIMD 0 reduces output across 8 tiles, applies gated RMSNorm, writes FP16 out_half.
            // Race-free with t+1: sg!=0 enters Barrier 1 before touching pred_tg2/out_tg2; sg==0 finishes
            // reading out_tg4 before overwriting q_tg/k_tg/v_tg for t+1 (all threads already passed Barrier 3).
            if (sg == 0) {
                const float4 o0 = (out_tg4[0 * 32 + lane] + out_tg4[1 * 32 + lane]) +
                                  (out_tg4[2 * 32 + lane] + out_tg4[3 * 32 + lane]);
                const float4 o1 = (out_tg4[4 * 32 + lane] + out_tg4[5 * 32 + lane]) +
                                  (out_tg4[6 * 32 + lane] + out_tg4[7 * 32 + lane]);
                const float4 out_val = o0 + o1;
                const float inv = rsqrt(simd_sum(dot(out_val, out_val)) / 128.0f + p.rms_eps);
                const ulong head_off = tok_head * 128ul;
                const float4 zv = float4(reinterpret_cast<device const packed_float4*>(z + head_off)[lane]);
                const float4 g = float4(sigmoid(zv.x), sigmoid(zv.y), sigmoid(zv.z), sigmoid(zv.w));
                reinterpret_cast<device packed_half4*>(out_half + head_off)[lane] = half4((out_val * inv) * nw * g);
            }
        }

        // Write final state ONCE to state_out (state[cur ^ 1]).
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 16u; ++i) {
            state_out2[(k0 + i) * 64u + col2] = s[i];
        }
        return;
    }

    // General fallback for arbitrary dk, dv <= 128 (4 row tiles x 128 V columns, 32 scalars/thread).
    const uint row_tile = tid / delta_width; // 0..3
    const uint v_col = tid % delta_width;    // 0..127
    const uint k0 = row_tile * 32u;

    auto pred_tg = reinterpret_cast<threadgroup float*>(pred_tg2);
    auto out_tg = reinterpret_cast<threadgroup float*>(out_tg2);
    threadgroup float2 qk_ss[4];
    threadgroup float out_ss[4];

    float s[32];
    if (v_col < dv) {
        device const float* col_in = s_in_head + ulong(k0) * dv + v_col;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 32u; ++i) {
            s[i] = (k0 + i < dk) ? col_in[i * dv] : 0.0f;
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 32u; ++i) s[i] = 0.0f;
    }

    for (uint t = 0; t < tokens; ++t) {
        const ulong tok = ulong(group.y) * tokens + t;
        const ulong tok_head = tok * p.num_value_heads + group.x;
        device const float* x = convolved + tok * conv_dim;

        const float decay = exp(-exp_a_log * softplus(a[tok_head] + dt_bias_h));
        const float beta = sigmoid(b[tok_head]);

        float q_raw = 0.0f, k_raw = 0.0f;
        if (row_tile == 0) {
            if (v_col < dk) {
                q_raw = x[kh * dk + v_col];
                k_raw = x[key_dim + kh * dk + v_col];
            }
            if (v_col < dv) v_tg[v_col] = x[2u * key_dim + group.x * dv + v_col];
        }
        if (p.normalize_qk != 0) {
            const float qs = simd_sum(q_raw * q_raw);
            const float ks = simd_sum(k_raw * k_raw);
            if (row_tile == 0 && lane == 0) qk_ss[sg] = float2(qs, ks);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (row_tile == 0 && v_col < dk) {
            float2 inv(1.0f);
            if (p.normalize_qk != 0)
                inv = rsqrt((qk_ss[0] + qk_ss[1]) + (qk_ss[2] + qk_ss[3]) + p.l2_eps);
            q_tg[v_col] = (q_raw * inv.x) * p.query_scale;
            k_tg[v_col] = k_raw * inv.y;
        }
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 32u; ++i) s[i] *= decay;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float pred_part = 0.0f;
        if (v_col < dv) {
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 32u; ++i) {
                if (k0 + i < dk) pred_part = fma(s[i], k_tg[k0 + i], pred_part);
            }
        }
        pred_tg[row_tile * delta_width + v_col] = pred_part;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float pred = (pred_tg[0 * delta_width + v_col] + pred_tg[1 * delta_width + v_col]) +
                           (pred_tg[2 * delta_width + v_col] + pred_tg[3 * delta_width + v_col]);
        const float delta = (v_col < dv ? (v_tg[v_col] - pred) : 0.0f) * beta;

        float out_part = 0.0f;
        if (v_col < dv) {
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 32u; ++i) {
                if (k0 + i < dk) {
                    const float updated = fma(k_tg[k0 + i], delta, s[i]);
                    s[i] = updated;
                    out_part = fma(updated, q_tg[k0 + i], out_part);
                }
            }
        }
        out_tg[row_tile * delta_width + v_col] = out_part;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float out_val = 0.0f;
        if (row_tile == 0 && v_col < dv) {
            out_val = (out_tg[0 * delta_width + v_col] + out_tg[1 * delta_width + v_col]) +
                      (out_tg[2 * delta_width + v_col] + out_tg[3 * delta_width + v_col]);
        }
        const float ss = simd_sum(out_val * out_val);
        if (row_tile == 0 && lane == 0) out_ss[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (row_tile == 0 && v_col < dv) {
            const float sum = (out_ss[0] + out_ss[1]) + (out_ss[2] + out_ss[3]);
            const float inv = rsqrt(sum / float(dv) + p.rms_eps);
            const ulong out_off = tok_head * dv + v_col;
            out_half[out_off] = half((out_val * inv) * float(norm_w[v_col]) * sigmoid(z[out_off]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (v_col < dv) {
        device float* col_out = s_out_head + ulong(k0) * dv + v_col;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 32u; ++i) {
            if (k0 + i < dk) col_out[i * dv] = s[i];
        }
    }
}

// Part C: Ping-Pong Register-Tiled Partial-Acceptance Commit Kernel (called ONLY when 0 <= accepted < M).
// Replays t = 0..accepted-1 from untouched state_in (state[cur]) entirely in registers and writes committed
// state ONCE to state_out (state[cur ^ 1]). No output projection/RMSNorm needed; uses double-buffered
// k_tg[2]/v_tg[2] (only 6 KiB TG SRAM and 2 barriers/token!).
// Pair with deltanet_conv1d_rollback_kernel on partial rejection; 0.00 ms on full acceptance!
//
// Grid:        {num_value_heads, batch_size}   ({32, B} for Qwen4)
// Threadgroup: {512} (8 row tiles x 64 float2 columns -> 6 KiB TG SRAM = 2 TGs/core = 1 wave!)
//
// Buffer ABI:
//   0: constant DeltaNetParams& p     (seq_len=accepted; reserved=orig_M optional for B>1, 0 -> seq_len)
//   1: device const float* convolved  [B, orig_M, 2*key_dim + value_dim] FP32 (reads k, v only)
//   2: device const float* a          [B, orig_M, num_value_heads] FP32
//   3: device const float* b          [B, orig_M, num_value_heads] FP32
//   4: device const half* a_log       [num_value_heads] FP16
//   5: device const half* dt_bias     [num_value_heads] FP16
//   6: device const float* state_in   [B, num_value_heads, dk, dv] FP32 (untouched state[cur])
//   7: device float* state_out        [B, num_value_heads, dk, dv] FP32 (committed state[cur ^ 1])
kernel void deltanet_decode_regtiled_commit_kernel(
    constant DeltaNetParams& p [[buffer(0)]],
    device const float* convolved [[buffer(1)]],
    device const float* a [[buffer(2)]],
    device const float* b [[buffer(3)]],
    device const half* a_log [[buffer(4)]],
    device const half* dt_bias [[buffer(5)]],
    device const float* state_in [[buffer(6)]],
    device float* state_out [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint dk = p.key_head_dim, dv = p.value_head_dim, accepted = p.seq_len;
    if (group.x >= p.num_value_heads || group.y >= p.batch_size ||
        p.num_key_heads == 0 || p.num_value_heads % p.num_key_heads != 0 ||
        dk == 0 || dk > delta_width || dv == 0 || dv > delta_width)
        return;

    const uint seq_stride = p.reserved != 0u ? p.reserved : accepted;
    const uint key_dim = p.num_key_heads * dk;
    const uint value_dim = p.num_value_heads * dv;
    const uint conv_dim = 2u * key_dim + value_dim;
    const uint kh = group.x / (p.num_value_heads / p.num_key_heads);
    const ulong state_head_idx = ulong(group.y) * p.num_value_heads + group.x;
    device const float* s_in_head = state_in + state_head_idx * ulong(dk) * dv;
    device float* s_out_head = state_out + state_head_idx * ulong(dk) * dv;

    const float exp_a_log = exp(float(a_log[group.x]));
    const float dt_bias_h = float(dt_bias[group.x]);

    // 6 KiB TG SRAM total: double-buffered k_tg/v_tg eliminates 3rd barrier cleanly!
    alignas(16) threadgroup float k_tg[2][delta_width];
    alignas(16) threadgroup float v_tg[2][delta_width];
    alignas(16) threadgroup float2 pred_tg2[8][64];

    if (dk == 128u && dv == 128u &&
        ((reinterpret_cast<ulong>(s_in_head) | reinterpret_cast<ulong>(s_out_head)) & 15ul) == 0ul) {
        auto state_in2 = reinterpret_cast<device const float2*>(s_in_head);
        auto state_out2 = reinterpret_cast<device float2*>(s_out_head);
        const uint rtile = tid >> 6; // 0..7
        const uint col2 = tid & 63u; // 0..63
        const uint k0 = rtile * 16u;

        if (accepted == 0u) {
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 16u; ++i) {
                state_out2[(k0 + i) * 64u + col2] = state_in2[(k0 + i) * 64u + col2];
            }
            return;
        }

        float2 s[16];
        for (uint t = 0; t < accepted; ++t) {
            const uint buf = t & 1u;
            const ulong tok = ulong(group.y) * seq_stride + t;
            const ulong tok_head = tok * p.num_value_heads + group.x;
            device const float* x = convolved + tok * conv_dim;

            const float decay = exp(-exp_a_log * softplus(a[tok_head] + dt_bias_h));
            const float beta = sigmoid(b[tok_head]);

            if (sg == 0) {
                const float4 k_raw = float4(reinterpret_cast<device const packed_float4*>(x + key_dim + kh * 128u)[lane]);
                const float4 v_raw = float4(reinterpret_cast<device const packed_float4*>(x + 2u * key_dim + group.x * 128u)[lane]);
                float k_inv = 1.0f;
                if (p.normalize_qk != 0) k_inv = rsqrt(simd_sum(dot(k_raw, k_raw)) + p.l2_eps);
                reinterpret_cast<threadgroup float4*>(k_tg[buf])[lane] = k_raw * k_inv;
                reinterpret_cast<threadgroup float4*>(v_tg[buf])[lane] = v_raw;
            }
            if (t == 0u) {
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 16u; ++i) s[i] = state_in2[(k0 + i) * 64u + col2] * decay;
            } else {
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 16u; ++i) s[i] *= decay;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier 1

            float2 pred_part = float2(0.0f);
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 16u; ++i) {
                pred_part = fma(s[i], k_tg[buf][k0 + i], pred_part);
            }
            pred_tg2[rtile][col2] = pred_part;
            threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier 2

            auto v_tg2 = reinterpret_cast<threadgroup float2*>(v_tg[buf]);
            const float2 p0 = (pred_tg2[0][col2] + pred_tg2[1][col2]) + (pred_tg2[2][col2] + pred_tg2[3][col2]);
            const float2 p1 = (pred_tg2[4][col2] + pred_tg2[5][col2]) + (pred_tg2[6][col2] + pred_tg2[7][col2]);
            const float2 delta = (v_tg2[col2] - (p0 + p1)) * beta;

            #pragma clang loop unroll(full)
            for (uint i = 0; i < 16u; ++i) {
                s[i] = fma(delta, k_tg[buf][k0 + i], s[i]);
            }
        }

        #pragma clang loop unroll(full)
        for (uint i = 0; i < 16u; ++i) {
            state_out2[(k0 + i) * 64u + col2] = s[i];
        }
        return;
    }

    // General fallback for arbitrary dk, dv <= 128.
    const uint row_tile = tid / delta_width;
    const uint v_col = tid % delta_width;
    const uint k0 = row_tile * 32u;
    auto pred_tg = reinterpret_cast<threadgroup float*>(pred_tg2);
    threadgroup float k_ss[4];

    float s[32];
    if (v_col < dv) {
        device const float* col_in = s_in_head + ulong(k0) * dv + v_col;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 32u; ++i) s[i] = (k0 + i < dk) ? col_in[i * dv] : 0.0f;
    } else {
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 32u; ++i) s[i] = 0.0f;
    }

    for (uint t = 0; t < accepted; ++t) {
        const ulong tok = ulong(group.y) * seq_stride + t;
        const ulong tok_head = tok * p.num_value_heads + group.x;
        device const float* x = convolved + tok * conv_dim;
        const float decay = exp(-exp_a_log * softplus(a[tok_head] + dt_bias_h));
        const float beta = sigmoid(b[tok_head]);

        float k_raw = 0.0f;
        if (row_tile == 0) {
            if (v_col < dk) k_raw = x[key_dim + kh * dk + v_col];
            if (v_col < dv) v_tg[0][v_col] = x[2u * key_dim + group.x * dv + v_col];
        }
        if (p.normalize_qk != 0) {
            const float ks = simd_sum(k_raw * k_raw);
            if (row_tile == 0 && lane == 0) k_ss[sg] = ks;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (row_tile == 0 && v_col < dk) {
            const float k_inv = p.normalize_qk != 0
                ? rsqrt((k_ss[0] + k_ss[1]) + (k_ss[2] + k_ss[3]) + p.l2_eps) : 1.0f;
            k_tg[0][v_col] = k_raw * k_inv;
        }
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 32u; ++i) s[i] *= decay;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float pred_part = 0.0f;
        if (v_col < dv) {
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 32u; ++i) {
                if (k0 + i < dk) pred_part = fma(s[i], k_tg[0][k0 + i], pred_part);
            }
        }
        pred_tg[row_tile * delta_width + v_col] = pred_part;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float pred = (pred_tg[0 * delta_width + v_col] + pred_tg[1 * delta_width + v_col]) +
                           (pred_tg[2 * delta_width + v_col] + pred_tg[3 * delta_width + v_col]);
        const float delta = (v_col < dv ? (v_tg[0][v_col] - pred) : 0.0f) * beta;

        if (v_col < dv) {
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 32u; ++i) {
                if (k0 + i < dk) s[i] = fma(k_tg[0][k0 + i], delta, s[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (v_col < dv) {
        device float* col_out = s_out_head + ulong(k0) * dv + v_col;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 32u; ++i) {
            if (k0 + i < dk) col_out[i * dv] = s[i];
        }
    }
}

// ============================================================================
// For the native 128x128 state and short verifier batches, each of the first M SIMDs
// prepares a token's key/query and head scalars. Two banks of tile partials allow one
// threadgroup barrier per recurrent step without changing the eight-tile FP32 sum.
inline void dn_emit_regtiled_output(threadgroup const float2 partials[8][64],
                                    device const float* z, device half* output,
                                    float4 norm_weight, float eps, uint lane) {
    auto parts = reinterpret_cast<threadgroup const float4*>(partials);
    const float4 o0 = (parts[lane] + parts[32 + lane]) + (parts[64 + lane] + parts[96 + lane]);
    const float4 o1 = (parts[128 + lane] + parts[160 + lane]) + (parts[192 + lane] + parts[224 + lane]);
    const float4 value = o0 + o1;
    const float inv = rsqrt(simd_sum(dot(value, value)) / 128.0f + eps);
    const float4 zv = float4(reinterpret_cast<device const packed_float4*>(z)[lane]);
    const float4 gate(sigmoid(zv.x), sigmoid(zv.y), sigmoid(zv.z), sigmoid(zv.w));
    reinterpret_cast<device packed_half4*>(output)[lane] = half4((value * inv) * norm_weight * gate);
}

template<bool emit_output, bool fork_tail = false>
inline void dn_regtiled_rows(constant DeltaNetParams& p, device const float* convolved,
                             device const float* z, device const float* a, device const float* b,
                             device const half* a_log, device const half* dt_bias, device const half* norm_w,
                             device const float* state_in, device float* state_out, device half* out_half,
                             threadgroup float keys[8][128], threadgroup float queries[8][128],
                             threadgroup float2 control[8], threadgroup float2 pred_banks[2][8][64],
                             threadgroup float2 out_banks[2][8][64], uint2 group, uint tid, uint sg, uint lane,
                             device float* alternate_state = nullptr,
                             threadgroup float2 alternate_pred[8][64] = nullptr) {
    static_assert(emit_output || !fork_tail);
    const uint tokens = p.seq_len, heads = p.num_value_heads;
    if (tokens < (fork_tail ? 4u : 3u) || tokens > 8 || group.x >= heads || group.y >= p.batch_size ||
        p.key_head_dim != 128 || p.value_head_dim != 128 || p.num_key_heads == 0 || heads % p.num_key_heads)
        return;
    const uint key_dim = p.num_key_heads * 128u;
    const uint conv_dim = 2u * key_dim + heads * 128u;
    const uint kh = group.x / (heads / p.num_key_heads);
    const uint stride = !emit_output && p.reserved ? p.reserved : tokens;
    const ulong row0 = ulong(group.y) * stride;
    if (sg < tokens) {
        const ulong row = row0 + sg, head = row * heads + group.x;
        device const float* x = convolved + row * conv_dim + kh * 128u;
        const float4 kr = float4(reinterpret_cast<device const packed_float4*>(x + key_dim)[lane]);
        const float ki = p.normalize_qk ? rsqrt(simd_sum(dot(kr, kr)) + p.l2_eps) : 1.0f;
        reinterpret_cast<threadgroup float4*>(keys[sg])[lane] = kr * ki;
        if constexpr (emit_output) {
            const float4 qr = float4(reinterpret_cast<device const packed_float4*>(x)[lane]);
            const float qi = p.normalize_qk ? rsqrt(simd_sum(dot(qr, qr)) + p.l2_eps) * p.query_scale : p.query_scale;
            reinterpret_cast<threadgroup float4*>(queries[sg])[lane] = qr * qi;
        }
        if (lane == 0) {
            const float decay = exp(-exp(float(a_log[group.x])) * softplus(a[head] + float(dt_bias[group.x])));
            control[sg] = float2(decay, sigmoid(b[head]));
        }
    }
    const ulong state_offset = (ulong(group.y) * heads + group.x) * 128ul * 128ul;
    auto input = reinterpret_cast<device const float2*>(state_in + state_offset);
    auto output = reinterpret_cast<device float2*>(state_out + state_offset);
    const uint tile = tid >> 6, col = tid & 63u, k0 = tile * 16u;
    float4 norm_weight = 0.0f;
    if constexpr (emit_output) {
        if (sg == 0) norm_weight = float4(reinterpret_cast<device const packed_half4*>(norm_w)[lane]);
    }
    float2 state[16];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 16; ++i) state[i] = input[(k0 + i) * 64u + col];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint trunk = tokens - (fork_tail ? 2u : 0u);
    for (uint t = 0; t < trunk; ++t) {
        const ulong row = row0 + t;
        const float2 scalars = control[t];
        float2 partial = 0.0f;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 16; ++i) {
            state[i] *= scalars.x;
            partial = fma(state[i], keys[t][k0 + i], partial);
        }
        auto pred = pred_banks[t & 1u];
        pred[tile][col] = partial;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if constexpr (emit_output) {
            // This barrier makes the previous row's output and the current prediction visible.
            if (t && sg == 0) {
                const ulong off = ((row - 1u) * heads + group.x) * 128ul;
                dn_emit_regtiled_output(out_banks[(t - 1u) & 1u], z + off, out_half + off,
                                        norm_weight, p.rms_eps, lane);
            }
        }
        const float2 p0 = (pred[0][col] + pred[1][col]) + (pred[2][col] + pred[3][col]);
        const float2 p1 = (pred[4][col] + pred[5][col]) + (pred[6][col] + pred[7][col]);
        const auto v = convolved + row * conv_dim + 2u * key_dim + group.x * 128u;
        const float2 delta = (float2(reinterpret_cast<device const packed_float2*>(v)[col]) - (p0 + p1)) * scalars.y;
        float2 y = 0.0f;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 16; ++i) {
            state[i] = fma(delta, keys[t][k0 + i], state[i]);
            if constexpr (emit_output) y = fma(state[i], queries[t][k0 + i], y);
        }
        if constexpr (emit_output) out_banks[t & 1u][tile][col] = y;
    }
    if constexpr (fork_tail) {
        // Each leaf reads the same parent. Both predictions cross one barrier.
        #pragma clang loop unroll(full)
        for (uint leaf = 0; leaf < 2u; ++leaf) {
            const uint t = trunk + leaf;
            const float decay = control[t].x;
            float2 partial = 0.0f;
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 16u; ++i)
                partial = fma(state[i] * decay, keys[t][k0 + i], partial);
            auto pred = leaf ? alternate_pred : pred_banks[trunk & 1u];
            pred[tile][col] = partial;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const ulong trunk_off = ((row0 + trunk - 1u) * heads + group.x) * 128ul;
        if (sg == 0)
            dn_emit_regtiled_output(out_banks[(trunk - 1u) & 1u], z + trunk_off, out_half + trunk_off,
                                    norm_weight, p.rms_eps, lane);
        #pragma clang loop unroll(full)
        for (uint leaf = 0; leaf < 2u; ++leaf) {
            const uint t = trunk + leaf;
            const float2 scalars = control[t];
            auto pred = leaf ? alternate_pred : pred_banks[trunk & 1u];
            const float2 p0 = (pred[0][col] + pred[1][col]) + (pred[2][col] + pred[3][col]);
            const float2 p1 = (pred[4][col] + pred[5][col]) + (pred[6][col] + pred[7][col]);
            const auto v = convolved + (row0 + t) * conv_dim + 2u * key_dim + group.x * 128u;
            const float2 delta = (float2(reinterpret_cast<device const packed_float2*>(v)[col]) - (p0 + p1)) * scalars.y;
            const auto leaf_state = leaf ? reinterpret_cast<device float2*>(alternate_state + state_offset) : output;
            float2 y = 0.0f;
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 16u; ++i) {
                const float2 next = fma(delta, keys[t][k0 + i], state[i] * scalars.x);
                leaf_state[(k0 + i) * 64u + col] = next;
                y = fma(next, queries[t][k0 + i], y);
            }
            // The barrier retired the last trunk prediction bank, so the
            // second leaf can write its output partials there.
            auto parts = leaf ? pred_banks[(trunk - 1u) & 1u] : out_banks[trunk & 1u];
            parts[tile][col] = y;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            const ulong off = trunk_off + heads * 128ul;
            dn_emit_regtiled_output(out_banks[trunk & 1u], z + off, out_half + off, norm_weight, p.rms_eps, lane);
            const auto next = off + heads * 128ul;
            dn_emit_regtiled_output(pred_banks[(trunk - 1u) & 1u], z + next, out_half + next,
                                    norm_weight, p.rms_eps, lane);
        }
        return;
    }
    if constexpr (emit_output) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            const ulong off = ((row0 + tokens - 1u) * heads + group.x) * 128ul;
            dn_emit_regtiled_output(out_banks[(tokens - 1u) & 1u], z + off, out_half + off,
                                    norm_weight, p.rms_eps, lane);
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 16; ++i) output[(k0 + i) * 64u + col] = state[i];
}

kernel void deltanet_regtiled_verify_rows_kernel(
    constant DeltaNetParams& p [[buffer(0)]], device const float* x [[buffer(1)]],
    device const float* z [[buffer(2)]], device const float* a [[buffer(3)]], device const float* b [[buffer(4)]],
    device const half* log_a [[buffer(5)]], device const half* dt [[buffer(6)]], device const half* norm [[buffer(7)]],
    device const float* state_in [[buffer(8)]], device float* state_out [[buffer(9)]], device half* out [[buffer(10)]],
    uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float keys[8][128], queries[8][128];
    alignas(16) threadgroup float2 pred[2][8][64], partials[2][8][64];
    threadgroup float2 control[8];
    dn_regtiled_rows<true>(p, x, z, a, b, log_a, dt, norm, state_in, state_out, out, keys, queries,
                          control, pred, partials, group, tid, sg, lane);
}

// Fixed tail fork: M-2 already-convolved trunk rows, then two sibling rows.
// Buffers 9 and 11 hold the respective leaf states in the regular state layout.
kernel void deltanet_regtiled_verify_tail_fork_kernel(
    constant DeltaNetParams& p [[buffer(0)]], device const float* x [[buffer(1)]],
    device const float* z [[buffer(2)]], device const float* a [[buffer(3)]], device const float* b [[buffer(4)]],
    device const half* log_a [[buffer(5)]], device const half* dt [[buffer(6)]], device const half* norm [[buffer(7)]],
    device const float* state_in [[buffer(8)]], device float* state_out [[buffer(9)]], device half* out [[buffer(10)]],
    device float* alternate_state [[buffer(11)]],
    uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float keys[8][128], queries[8][128];
    alignas(16) threadgroup float2 pred[2][8][64], partials[2][8][64];
    alignas(16) threadgroup float2 alternate_pred[8][64];
    threadgroup float2 control[8];
    dn_regtiled_rows<true, true>(p, x, z, a, b, log_a, dt, norm, state_in, state_out, out, keys, queries,
                                control, pred, partials, group, tid, sg, lane, alternate_state, alternate_pred);
}

kernel void deltanet_regtiled_commit_rows_kernel(
    constant DeltaNetParams& p [[buffer(0)]], device const float* x [[buffer(1)]],
    device const float* a [[buffer(2)]], device const float* b [[buffer(3)]],
    device const half* log_a [[buffer(4)]], device const half* dt [[buffer(5)]],
    device const float* state_in [[buffer(6)]], device float* state_out [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float keys[8][128];
    alignas(16) threadgroup float2 pred[2][8][64];
    threadgroup float2 control[8];
    dn_regtiled_rows<false>(p, x, nullptr, a, b, log_a, dt, nullptr, state_in, state_out, nullptr,
                           keys, nullptr, control, pred, nullptr, group, tid, sg, lane);
}

// Wave 1A: Chunkwise WY Parallel Gated DeltaNet Prefill (C = 64, Apple M5 MPP)
// ============================================================================
// 4-kernel pipeline replacing serial deltanet_prefill_chunk_kernel for T >= 1:
//   1. deltanet_prefill_conv_prep_kernel    : parallel causal conv1d + SiLU + Q/K L2-norm + g_log/beta + conv_state update
//   2. deltanet_prefill_wy_factor_kernel    : parallel over (Hv, num_chunks, B); computes KK, QK_causal, exact FP32 A^{-1}, W, U
//   3. deltanet_prefill_wy_recurrence_kernel: 128 TGs ({Hv, ceil_div(Dv,32), B}); keeps S_tile[128,32] 100% resident in FP32
//                                             registers across ALL chunks (reads S ONCE, writes S ONCE!), computes O_raw
//   4. deltanet_prefill_out_norm_gate_kernel: barrier-free SIMD32 RMSNorm + * norm_w * sigmoid(z) -> FP16 out
//
// Scratch sizing for C = ceil_div(T, 64), T_pad = C * 64, B = batch_size, Hk = num_key_heads, Hv = num_value_heads:
//   q_hat     [B, Hk, T_pad, 128] FP16   (2.0 MB at T=512, B=1, Hk=16)
//   k_hat     [B, Hk, T_pad, 128] FP16   (2.0 MB)
//   v_conv    [B, Hv, T_pad, 128] FP16   (4.0 MB)
//   g_log     [B, Hv, T_pad]      FP32   (64 KB)
//   beta      [B, Hv, T_pad]      FP32   (64 KB)
//   W         [B, Hv, T_pad, 128] FP16   (4.0 MB)
//   U         [B, Hv, T_pad, 128] FP16   (4.0 MB)
//   qk_causal [B, Hv, C, 64, 64]  FP16   (2.0 MB)
//   G_last    [B, Hv, C]          FP32   (1 KB)
//   q_scaled  [B, Hv, T_pad, 128] FP16   (4.0 MB)
//   k_decay   [B, Hv, T_pad, 128] FP16   (4.0 MB)
//   o_raw     [B, T, Hv, Dv]      FP32   (8.0 MB)
namespace {
using DnMppExt2 = dextents<int, 2>;
using DnMppHalfInline = tensor<device half, DnMppExt2, tensor_inline>;
using DnMppTgHalfInline = tensor<threadgroup half, DnMppExt2, tensor_inline>;

inline array<int, 2> dn_row_major(uint stride) { return {1, int(stride)}; }
} // namespace

// Wave 1A Stage 1: Parallel causal conv1d (FIR over T tokens) + SiLU + Q/K L2-norm + g_log/beta + conv_state update.
// Writes head-major, 64-row-padded FP16 q_hat (WITHOUT query_scale), k_hat, v_conv and FP32 g_log, beta.
//
// Grid:        {2 * num_key_heads + num_value_heads, batch_size}   ({64, B} for Qwen4)
// Threadgroup: {256} (8 SIMD32 groups for high DRAM MLP; only 1 TG barrier for the entire T-token sequence!)
//
// Buffer ABI:
//   0: constant DeltaNetParams& p     (batch_size, seq_len=T>=1, num_key_heads, key_head_dim<=128, num_value_heads, value_head_dim<=128, conv_kernel_size, conv_state_len, normalize_qk, l2_eps)
//   1: device const half* qkv         [B, T, 2*Hk*Dk + Hv*Dv] FP16
//   2: device const half* a           [B, T, Hv] FP16
//   3: device const half* b           [B, T, Hv] FP16
//   4: device half* conv_state        [B, 2*Hk*Dk + Hv*Dv, conv_state_len] FP16 in/out
//   5: device const half* conv_w      [2*Hk*Dk + Hv*Dv, conv_kernel_size] FP16
//   6: device const float* a_log      [Hv] FP32
//   7: device const float* dt_bias    [Hv] FP32
//   8: device half* q_hat_out         [B, Hk, T_pad, 128] FP16 out (zero-padded for t in [T, T_pad) and d in [Dk, 128))
//   9: device half* k_hat_out         [B, Hk, T_pad, 128] FP16 out (zero-padded for t in [T, T_pad) and d in [Dk, 128))
//  10: device half* v_conv_out        [B, Hv, T_pad, 128] FP16 out (zero-padded for t in [T, T_pad) and d in [Dv, 128))
//  11: device float* g_log_out        [B, Hv, T_pad] FP32 out (0.0f for t in [T, T_pad))
//  12: device float* beta_out         [B, Hv, T_pad] FP32 out (0.0f for t in [T, T_pad))
kernel void deltanet_prefill_conv_prep_kernel(
    constant DeltaNetParams& p [[buffer(0)]],
    device const half* qkv [[buffer(1)]],
    device const half* a [[buffer(2)]],
    device const half* b [[buffer(3)]],
    device half* conv_state [[buffer(4)]],
    device const half* conv_w [[buffer(5)]],
    device const float* a_log [[buffer(6)]],
    device const float* dt_bias [[buffer(7)]],
    device half* q_hat_out [[buffer(8)]],
    device half* k_hat_out [[buffer(9)]],
    device half* v_conv_out [[buffer(10)]],
    device float* g_log_out [[buffer(11)]],
    device float* beta_out [[buffer(12)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_count [[simdgroups_per_threadgroup]]) {
    const uint T = p.seq_len;
    const uint Hk = p.num_key_heads, Hv = p.num_value_heads;
    const uint dk = p.key_head_dim, dv = p.value_head_dim;
    const uint taps = p.conv_kernel_size, hist_len = p.conv_state_len;
    const uint batch = group.y;
    if (T == 0u || batch >= p.batch_size || group.x >= 2u * Hk + Hv ||
        Hk == 0u || Hv == 0u || dk == 0u || dk > 128u || dv == 0u || dv > 128u ||
        taps == 0u || hist_len < taps - 1u)
        return;

    const uint key_dim = Hk * dk;
    const uint value_dim = Hv * dv;
    const uint conv_dim = 2u * key_dim + value_dim;
    const uint T_pad = ((T + 63u) / 64u) * 64u;

    uint kind, h, dim, ch_base;
    if (group.x < Hk) {
        kind = 0u; h = group.x; dim = dk; ch_base = h * dk;
    } else if (group.x < 2u * Hk) {
        kind = 1u; h = group.x - Hk; dim = dk; ch_base = key_dim + h * dk;
    } else {
        kind = 2u; h = group.x - 2u * Hk; dim = dv; ch_base = 2u * key_dim + h * dv;
    }

    const float exp_a_log = (kind == 2u) ? exp(a_log[h]) : 0.0f;
    const float dt_bias_h = (kind == 2u) ? dt_bias[h] : 0.0f;
    device half* dst_head = (kind == 0u)
        ? (q_hat_out + (ulong(batch) * Hk + h) * T_pad * 128ul)
        : ((kind == 1u)
            ? (k_hat_out + (ulong(batch) * Hk + h) * T_pad * 128ul)
            : (v_conv_out + (ulong(batch) * Hv + h) * T_pad * 128ul));

    // Fast path for Qwen4 (dim == 128, taps == 4, hist_len in {3, 4}):
    // 4 SIMDs process 4 tokens concurrently; each SIMD32 handles all 128 dims via float4/lane
    // with ZERO L2-norm barriers and ONLY 1 barrier total across the entire sequence!
    if (dim == 128u && taps == 4u && (hist_len == 3u || hist_len == 4u)) {
        alignas(16) threadgroup half cw_tg[4][128];
        alignas(16) threadgroup half hist_tg[4][128];

        const ulong chan_global = ulong(batch) * conv_dim + ch_base + tid;
        device half* h_ptr = tid < 128u ? (conv_state + chan_global * hist_len) : nullptr;
        if (tid < 128u) {
            device const half* cw_ptr = conv_w + ulong(ch_base + tid) * 4ul;
            cw_tg[0][tid] = cw_ptr[0];
            cw_tg[1][tid] = cw_ptr[1];
            cw_tg[2][tid] = cw_ptr[2];
            cw_tg[3][tid] = cw_ptr[3];
            for (uint j = 0u; j < hist_len; ++j) hist_tg[j][tid] = h_ptr[j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint c4 = lane * 4u;
        const float4 w0 = float4(*reinterpret_cast<threadgroup const half4*>(&cw_tg[0][c4]));
        const float4 w1 = float4(*reinterpret_cast<threadgroup const half4*>(&cw_tg[1][c4]));
        const float4 w2 = float4(*reinterpret_cast<threadgroup const half4*>(&cw_tg[2][c4]));
        const float4 w3 = float4(*reinterpret_cast<threadgroup const half4*>(&cw_tg[3][c4]));

        auto load_tap4 = [&](int idx) -> float4 {
            if (idx < 0) {
                return float4(*reinterpret_cast<threadgroup const half4*>(&hist_tg[uint(int(hist_len) + idx)][c4]));
            }
            device const half* src = qkv + (ulong(batch) * T + uint(idx)) * conv_dim + ch_base + c4;
            return float4(*reinterpret_cast<device const packed_half4*>(src));
        };

        // Contiguous slice per SIMD with sliding-window registers (1x qkv DRAM read + 8x SIMD MLP!).
        const uint q_chunk = (T + simd_count - 1u) / simd_count;
        const uint t_start = min(sg * q_chunk, T);
        const uint t_end = min(t_start + q_chunk, T);
        if (t_start < t_end) {
            float4 x0 = load_tap4(int(t_start) - 3);
            float4 x1 = load_tap4(int(t_start) - 2);
            float4 x2 = load_tap4(int(t_start) - 1);
            for (uint t = t_start; t < t_end; ++t) {
                device const half* src = qkv + (ulong(batch) * T + t) * conv_dim + ch_base + c4;
                const float4 x3 = float4(*reinterpret_cast<device const packed_half4*>(src));
                const float4 s = fma(x0, w0, fma(x1, w1, fma(x2, w2, x3 * w3)));
                float4 y = float4(s.x * sigmoid(s.x), s.y * sigmoid(s.y), s.z * sigmoid(s.z), s.w * sigmoid(s.w));
                if (kind < 2u && p.normalize_qk != 0u) {
                    const float inv = rsqrt(simd_sum(dot(y, y)) + p.l2_eps);
                    y *= inv;
                }
                *reinterpret_cast<device half4*>(dst_head + ulong(t) * 128ul + c4) = half4(y);
                if (kind == 2u && lane == 0u) {
                    const ulong ab_idx = (ulong(batch) * T + t) * Hv + h;
                    const ulong out_idx = (ulong(batch) * Hv + h) * T_pad + t;
                    g_log_out[out_idx] = -exp_a_log * softplus(float(a[ab_idx]) + dt_bias_h);
                    beta_out[out_idx] = sigmoid(float(b[ab_idx]));
                }
                x0 = x1;
                x1 = x2;
                x2 = x3;
            }
        }

        for (uint t = T + sg; t < T_pad; t += simd_count) {
            *reinterpret_cast<device half4*>(dst_head + ulong(t) * 128ul + c4) = half4(0.0h);
            if (kind == 2u && lane == 0u) {
                const ulong out_idx = (ulong(batch) * Hv + h) * T_pad + t;
                g_log_out[out_idx] = 0.0f;
                beta_out[out_idx] = 0.0f;
            }
        }

        // Write updated conv_state directly (hist_tg already holds pre-step history; no extra barrier needed).
        if (tid < 128u) {
            for (uint j = 0u; j < hist_len; ++j) {
                const int idx = int(T) - int(hist_len) + int(j);
                const half val = idx < 0
                    ? hist_tg[uint(int(hist_len) + idx)][tid]
                    : qkv[(ulong(batch) * T + uint(idx)) * conv_dim + ch_base + tid];
                h_ptr[j] = val;
            }
        }
        return;
    }

    // General fallback for arbitrary dim <= 128, taps >= 1, hist_len >= taps - 1.
    threadgroup float ss_tg[4];
    const ulong chan_global = ulong(batch) * conv_dim + ch_base + tid;
    device half* h_ptr = tid < dim ? (conv_state + chan_global * hist_len) : nullptr;
    device const half* cw_ptr = tid < dim ? (conv_w + ulong(ch_base + tid) * taps) : nullptr;

    for (uint t = 0u; t < T; ++t) {
        float y = 0.0f;
        if (tid < dim) {
            const float x = float(qkv[(ulong(batch) * T + t) * conv_dim + ch_base + tid]);
            y = convolve(x, h_ptr, cw_ptr, taps, hist_len);
        }
        if (kind < 2u && p.normalize_qk != 0u) {
            const float ps = simd_sum(y * y);
            if (tid < 128u && lane == 0u) ss_tg[sg] = ps;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float inv = rsqrt((ss_tg[0] + ss_tg[1]) + (ss_tg[2] + ss_tg[3]) + p.l2_eps);
            y *= inv;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid < 128u) dst_head[ulong(t) * 128ul + tid] = tid < dim ? half(y) : half(0.0h);
        if (kind == 2u && tid == 0u) {
            const ulong ab_idx = (ulong(batch) * T + t) * Hv + h;
            const ulong out_idx = (ulong(batch) * Hv + h) * T_pad + t;
            g_log_out[out_idx] = -exp_a_log * softplus(float(a[ab_idx]) + dt_bias_h);
            beta_out[out_idx] = sigmoid(float(b[ab_idx]));
        }
    }
    for (uint t = T; t < T_pad; ++t) {
        if (tid < 128u) dst_head[ulong(t) * 128ul + tid] = half(0.0h);
        if (kind == 2u && tid == 0u) {
            const ulong out_idx = (ulong(batch) * Hv + h) * T_pad + t;
            g_log_out[out_idx] = 0.0f;
            beta_out[out_idx] = 0.0f;
        }
    }
}

// Wave 1A Stage 2: Chunkwise WY Factorization (100% parallel across all (Hv, num_chunks, B)!).
// Computes per 64-token chunk:
//   - G[i] = sum_{m=0..i} g_log[m]
//   - KK = K @ K^T, QK = Q @ K^T via Apple M5 MPP Neural Accelerators (64x64x128)
//   - QK_causal[i,j] = (j <= i) ? exp(G[i] - G[j]) * QK[i,j] : 0
//   - Exact FP32 in-place 64x64 block-triangular inversion M = A^{-1} (16x16 SIMD -> 32x32 -> 64x64 simdgroup_matrix)
//   - W = M @ (diag(beta * exp(G)) @ K) and U = M @ (diag(beta) @ V) via Apple M5 MPP Neural Accelerators
//   - Pre-scaled Q_scaled = exp(G) * Q and K_decay = exp(G_last - G) * K (so Stage 3 needs ZERO TG staging!)
//
// Grid:        {num_value_heads, ceil_div(T, 64), batch_size}   ({32, ceil_div(T, 64), B} for Qwen4)
// Threadgroup: {128} (EXACTLY 4 SIMDs/TG = execution_simdgroups<4>)
//
// Buffer ABI:
//   0: constant DeltaNetParams& p     (batch_size, seq_len=T>=1, num_key_heads, num_value_heads)
//   1: device half* q_hat             [B, Hk, T_pad, 128] FP16 (read-only)
//   2: device half* k_hat             [B, Hk, T_pad, 128] FP16 (read-only)
//   3: device half* v_conv            [B, Hv, T_pad, 128] FP16 (read-only)
//   4: device const float* g_log      [B, Hv, T_pad] FP32
//   5: device const float* beta       [B, Hv, T_pad] FP32
//   6: device half* W_out             [B, Hv, T_pad, 128] FP16 out
//   7: device half* U_out             [B, Hv, T_pad, 128] FP16 out
//   8: device half* qk_causal_out     [B, Hv, C, 64, 64] FP16 out (C = ceil_div(T, 64))
//   9: device float* G_last_out       [B, Hv, C] FP32 out (chunk total log-decay G[L-1])
//  10: device half* q_scaled_out      [B, Hv, T_pad, 128] FP16 out (exp(G[i]) * q_hat[i])
//  11: device half* k_decay_out       [B, Hv, T_pad, 128] FP16 out (exp(G_last - G[i]) * k_hat[i])
kernel void deltanet_prefill_wy_factor_kernel(
    constant DeltaNetParams& p [[buffer(0)]],
    device half* q_hat [[buffer(1)]],
    device half* k_hat [[buffer(2)]],
    device half* v_conv [[buffer(3)]],
    device const float* g_log [[buffer(4)]],
    device const float* beta [[buffer(5)]],
    device half* W_out [[buffer(6)]],
    device half* U_out [[buffer(7)]],
    device half* qk_causal_out [[buffer(8)]],
    device float* G_last_out [[buffer(9)]],
    device half* q_scaled_out [[buffer(10)]],
    device half* k_decay_out [[buffer(11)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_count [[simdgroups_per_threadgroup]]) {
    const uint T = p.seq_len;
    const uint Hk = p.num_key_heads, Hv = p.num_value_heads;
    const uint num_chunks = (T + 63u) / 64u;
    const uint vh = group.x, chunk = group.y, batch = group.z;
    if (T == 0u || vh >= Hv || chunk >= num_chunks || batch >= p.batch_size ||
        Hk == 0u || Hv % Hk != 0u || simd_count != 4u)
        return;

    const uint T_pad = num_chunks * 64u;
    const uint kh = vh / (Hv / Hk);
    const uint t0 = chunk * 64u;
    const uint L = min(64u, T - t0);

    // 25.0 KiB TG SRAM (< 32 KiB limit):
    //   M_tg   (16 KiB): holds FP32 A -> in-place FP32 M = A^{-1} -> reused as FP16 rhs_tg[64, 128]
    //   buf_tg ( 8 KiB): holds FP16 QK_causal -> reused as FP16 M_half[64, 64]
    alignas(16) threadgroup float M_tg[64 * 64];
    alignas(16) threadgroup half  buf_tg[64 * 64];
    alignas(16) threadgroup float G_tg[64];
    alignas(16) threadgroup float beta_tg[64];
    alignas(16) threadgroup float eg_tg[64];
    alignas(16) threadgroup float ek_tg[64];
    threadgroup float g_sg0_total;

    const ulong vh_t_base = (ulong(batch) * Hv + vh) * T_pad + t0;
    const ulong kh_row_base = ((ulong(batch) * Hk + kh) * T_pad + t0) * 128ul;
    const ulong vh_row_base = vh_t_base * 128ul;

    // Step 1: Load g_log[64] & beta[64], compute exact chunk-local inclusive prefix sum G[0..63] + exp scales.
    if (tid < 64u) {
        const float gv = tid < L ? g_log[vh_t_base + tid] : 0.0f;
        const float bv = tid < L ? beta[vh_t_base + tid] : 0.0f;
        const float ps = simd_prefix_inclusive_sum(gv);
        if (tid == 31u) g_sg0_total = ps;
        G_tg[tid] = ps;
        beta_tg[tid] = bv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid >= 32u && tid < 64u) {
        G_tg[tid] += g_sg0_total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float G_last = G_tg[L - 1u];
    if (tid == 0u) {
        G_last_out[(ulong(batch) * Hv + vh) * num_chunks + chunk] = G_last;
    }
    if (tid < 64u) {
        const float g = G_tg[tid];
        const float dg = G_last - g;
        eg_tg[tid] = (tid < L && g > -80.0f) ? exp(g) : 0.0f;
        ek_tg[tid] = (tid < L && dg > -80.0f) ? exp(dg) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 2: Compute KK = K @ K^T and QK = Q @ K^T via Apple M5 MPP Neural Accelerators.
    device half* q_chunk = q_hat + kh_row_base;
    device half* k_chunk = k_hat + kh_row_base;
    device half* v_chunk = v_conv + vh_row_base;

    constexpr auto desc_qk = matmul2d_descriptor(
        64, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    auto tQ = DnMppHalfInline(q_chunk, DnMppExt2(128, 64), dn_row_major(128));
    auto tK = DnMppHalfInline(k_chunk, DnMppExt2(128, 64), dn_row_major(128));

    auto kk_acc = op_qk.get_destination_cooperative_tensor<decltype(tK), decltype(tK), float>();
    op_qk.run(tK, tK, kk_acc);
    for (auto it = kk_acc.begin(); it != kk_acc.end(); ++it) {
        const auto coord = it.get_multidimensional_index();
        const uint j = uint(coord[0]), i = uint(coord[1]);
        float val = 0.0f;
        if (i == j) {
            val = 1.0f;
        } else if (j < i && i < L) {
            const float dg = G_tg[i] - G_tg[j];
            val = (dg > -80.0f) ? (beta_tg[i] * exp(dg) * (*it)) : 0.0f;
        }
        M_tg[i * 64u + j] = val;
    }

    auto qk_acc = op_qk.get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
    op_qk.run(tQ, tK, qk_acc);
    for (auto it = qk_acc.begin(); it != qk_acc.end(); ++it) {
        const auto coord = it.get_multidimensional_index();
        const uint j = uint(coord[0]), i = uint(coord[1]);
        float val = 0.0f;
        if (j <= i && i < L) {
            const float dg = G_tg[i] - G_tg[j];
            val = (dg > -80.0f) ? (exp(dg) * (*it)) : 0.0f;
        }
        buf_tg[i * 64u + j] = half(val);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stream QK_causal [64, 64] out with coalesced half4 stores.
    {
        auto qk_dst4 = reinterpret_cast<device half4*>(
            qk_causal_out + (((ulong(batch) * Hv + vh) * num_chunks + chunk) * 64ul * 64ul));
        auto buf4 = reinterpret_cast<threadgroup const half4*>(buf_tg);
        #pragma clang loop unroll(full)
        for (uint i = tid; i < 1024u; i += 128u) {
            qk_dst4[i] = buf4[i];
        }
    }

    // Step 3: Exact FP32 in-place 64x64 unit lower-triangular inversion M = A^{-1} in M_tg.
    // Step 3a: 4 SIMDs invert the four 16x16 diagonal blocks in parallel (zero TG barriers!).
    {
        const uint b0 = sg * 16u;
        for (uint i = 1u; i < 16u; ++i) {
            float sum = 0.0f;
            if (lane < i) {
                sum = -M_tg[(b0 + i) * 64u + (b0 + lane)];
                for (uint k = lane + 1u; k < i; ++k) {
                    sum = fma(-M_tg[(b0 + i) * 64u + (b0 + k)], M_tg[(b0 + k) * 64u + (b0 + lane)], sum);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (lane < i) {
                M_tg[(b0 + i) * 64u + (b0 + lane)] = sum;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 3b: Merge four 16x16 inverses into two 32x32 inverses via FP32 simdgroup_matrix<float,8,8>.
    // Temporarily stores T10 in M_tg[0..15][16..31] and T32 in M_tg[32..47][48..63] (strictly zero upper blocks!).
    {
        const uint base = (sg >> 1) * 32u;
        const uint sub = sg & 1u;
        #pragma clang loop unroll(full)
        for (uint c8 = 0u; c8 < 2u; ++c8) {
            simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma clang loop unroll(full)
            for (uint k8 = c8; k8 < 2u; ++k8) {
                simdgroup_matrix<float, 8, 8> ma, mb;
                simdgroup_load(ma, &M_tg[(base + 16u + sub * 8u) * 64u + (base + k8 * 8u)], 64);
                simdgroup_load(mb, &M_tg[(base + k8 * 8u) * 64u + (base + c8 * 8u)], 64);
                simdgroup_multiply_accumulate(acc, ma, mb, acc);
            }
            simdgroup_store(acc, &M_tg[(base + sub * 8u) * 64u + (base + 16u + c8 * 8u)], 64);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Negate T10 and T32 in-place (512 floats / 128 threads = 4 floats/thread).
        {
            const uint blk_base = (tid >> 6) * 32u;
            const uint r = (tid >> 2) & 15u;
            const uint c4 = (tid & 3u) * 4u;
            threadgroup float* p4 = &M_tg[(blk_base + r) * 64u + (blk_base + 16u + c4)];
            p4[0] = -p4[0]; p4[1] = -p4[1]; p4[2] = -p4[2]; p4[3] = -p4[3];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // M10 = M11 @ (-T10), M32 = M33 @ (-T32).
        #pragma clang loop unroll(full)
        for (uint c8 = 0u; c8 < 2u; ++c8) {
            simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma clang loop unroll(full)
            for (uint k8 = 0u; k8 <= sub; ++k8) {
                simdgroup_matrix<float, 8, 8> ma, mb;
                simdgroup_load(ma, &M_tg[(base + 16u + sub * 8u) * 64u + (base + 16u + k8 * 8u)], 64);
                simdgroup_load(mb, &M_tg[(base + k8 * 8u) * 64u + (base + 16u + c8 * 8u)], 64);
                simdgroup_multiply_accumulate(acc, ma, mb, acc);
            }
            simdgroup_store(acc, &M_tg[(base + 16u + sub * 8u) * 64u + (base + c8 * 8u)], 64);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Zero upper temp blocks T10, T32 before 32x32 merge reads M_top/M_bot.
        {
            const uint blk_base = (tid >> 6) * 32u;
            const uint r = (tid >> 2) & 15u;
            const uint c4 = (tid & 3u) * 4u;
            threadgroup float* p4 = &M_tg[(blk_base + r) * 64u + (blk_base + 16u + c4)];
            p4[0] = 0.0f; p4[1] = 0.0f; p4[2] = 0.0f; p4[3] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Step 3c: Merge two 32x32 inverses into the full 64x64 inverse via FP32 simdgroup_matrix<float,8,8>.
    // Temporarily stores T_bl in M_tg[0..31][32..63].
    {
        #pragma clang loop unroll(full)
        for (uint c8 = 0u; c8 < 4u; ++c8) {
            simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma clang loop unroll(full)
            for (uint k8 = c8; k8 < 4u; ++k8) {
                simdgroup_matrix<float, 8, 8> ma, mb;
                simdgroup_load(ma, &M_tg[(32u + sg * 8u) * 64u + k8 * 8u], 64);
                simdgroup_load(mb, &M_tg[(k8 * 8u) * 64u + c8 * 8u], 64);
                simdgroup_multiply_accumulate(acc, ma, mb, acc);
            }
            simdgroup_store(acc, &M_tg[(sg * 8u) * 64u + (32u + c8 * 8u)], 64);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Negate T_bl in M_tg[0..31][32..63] (1024 floats / 128 threads = 8 floats/thread).
        {
            const uint r = tid >> 2;        // 0..31
            const uint c8 = (tid & 3u) * 8u; // 0, 8, 16, 24
            threadgroup float* p8 = &M_tg[r * 64u + 32u + c8];
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 8u; ++i) p8[i] = -p8[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // M_bl = M_bot @ (-T_bl).
        #pragma clang loop unroll(full)
        for (uint c8 = 0u; c8 < 4u; ++c8) {
            simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma clang loop unroll(full)
            for (uint k8 = 0u; k8 <= sg; ++k8) {
                simdgroup_matrix<float, 8, 8> ma, mb;
                simdgroup_load(ma, &M_tg[(32u + sg * 8u) * 64u + (32u + k8 * 8u)], 64);
                simdgroup_load(mb, &M_tg[(k8 * 8u) * 64u + (32u + c8 * 8u)], 64);
                simdgroup_multiply_accumulate(acc, ma, mb, acc);
            }
            simdgroup_store(acc, &M_tg[(32u + sg * 8u) * 64u + c8 * 8u], 64);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Step 4: Cast lower-triangular FP32 M_tg -> FP16 buf_tg (simultaneously zeroing upper triangle!).
    for (uint idx = tid; idx < 64u * 64u; idx += 128u) {
        const uint r = idx >> 6, col = idx & 63u;
        buf_tg[idx] = (col <= r) ? half(M_tg[idx]) : half(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 5: Reuse M_tg (16 KiB) as FP16 rhs_tg[64 * 128] to compute W and U via MPP Neural Accelerators!
    threadgroup half* rhs_tg = reinterpret_cast<threadgroup half*>(M_tg);
    auto rhs_tg4 = reinterpret_cast<threadgroup half4*>(rhs_tg);

    constexpr auto desc_wu = matmul2d_descriptor(
        64, 64, 64, false, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc_wu, execution_simdgroups<4>> op_wu;
    auto tM = DnMppTgHalfInline(buf_tg, DnMppExt2(64, 64), dn_row_major(64));
    auto tR0 = DnMppTgHalfInline(rhs_tg, DnMppExt2(64, 64), dn_row_major(128));
    auto tR1 = DnMppTgHalfInline(rhs_tg + 64, DnMppExt2(64, 64), dn_row_major(128));

    // 5a: W = M @ (diag(beta * exp(G)) @ K) + emit pre-scaled Q_scaled & K_decay while q/k are hot in L1!
    {
        auto q4 = reinterpret_cast<device const half4*>(q_chunk);
        auto k4 = reinterpret_cast<device const half4*>(k_chunk);
        auto qsc_dst4 = reinterpret_cast<device half4*>(q_scaled_out + vh_row_base);
        auto kdec_dst4 = reinterpret_cast<device half4*>(k_decay_out + vh_row_base);
        const uint col4 = tid & 31u; // 0..31 -> 128 halfs
        const uint r0 = tid >> 5;    // 0..3
        #pragma clang loop unroll(full)
        for (uint r = r0; r < 64u; r += 4u) {
            const float eg = eg_tg[r];
            const float ek = ek_tg[r];
            const float4 kv = float4(k4[r * 32u + col4]);
            const float4 qv = float4(q4[r * 32u + col4]);
            qsc_dst4[r * 32u + col4] = half4(qv * eg);
            kdec_dst4[r * 32u + col4] = half4(kv * ek);
            rhs_tg4[r * 32u + col4] = half4(kv * (beta_tg[r] * eg));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto w_acc = op_wu.get_destination_cooperative_tensor<decltype(tM), decltype(tR0), float>();
        op_wu.run(tM, tR0, w_acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (auto it = w_acc.begin(); it != w_acc.end(); ++it) {
            const auto coord = it.get_multidimensional_index();
            const uint c_idx = uint(coord[0]), r_idx = uint(coord[1]);
            rhs_tg[r_idx * 128u + c_idx] = r_idx < L ? half(*it) : half(0.0h);
        }

        op_wu.run(tM, tR1, w_acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (auto it = w_acc.begin(); it != w_acc.end(); ++it) {
            const auto coord = it.get_multidimensional_index();
            const uint c_idx = uint(coord[0]), r_idx = uint(coord[1]);
            rhs_tg[r_idx * 128u + 64u + c_idx] = r_idx < L ? half(*it) : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto w_dst4 = reinterpret_cast<device half4*>(W_out + vh_row_base);
        #pragma clang loop unroll(full)
        for (uint r = r0; r < 64u; r += 4u) {
            w_dst4[r * 32u + col4] = rhs_tg4[r * 32u + col4];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 5b: U = M @ (diag(beta) @ V) — staged back via rhs_tg for 100% coalesced half4 stores!
    {
        auto v4 = reinterpret_cast<device const half4*>(v_chunk);
        const uint col4 = tid & 31u;
        const uint r0 = tid >> 5;
        #pragma clang loop unroll(full)
        for (uint r = r0; r < 64u; r += 4u) {
            const float sc = r < L ? beta_tg[r] : 0.0f;
            rhs_tg4[r * 32u + col4] = half4(float4(v4[r * 32u + col4]) * sc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto u_acc = op_wu.get_destination_cooperative_tensor<decltype(tM), decltype(tR0), float>();
        op_wu.run(tM, tR0, u_acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (auto it = u_acc.begin(); it != u_acc.end(); ++it) {
            const auto coord = it.get_multidimensional_index();
            const uint c_idx = uint(coord[0]), r_idx = uint(coord[1]);
            rhs_tg[r_idx * 128u + c_idx] = r_idx < L ? half(*it) : half(0.0h);
        }

        op_wu.run(tM, tR1, u_acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (auto it = u_acc.begin(); it != u_acc.end(); ++it) {
            const auto coord = it.get_multidimensional_index();
            const uint c_idx = uint(coord[0]), r_idx = uint(coord[1]);
            rhs_tg[r_idx * 128u + 64u + c_idx] = r_idx < L ? half(*it) : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto u_dst4 = reinterpret_cast<device half4*>(U_out + vh_row_base);
        #pragma clang loop unroll(full)
        for (uint r = r0; r < 64u; r += 4u) {
            u_dst4[r * 32u + col4] = rhs_tg4[r * 32u + col4];
        }
    }
}

// Wave 1A Stage 3: V-Column-Tiled Resident-State WY Recurrence (12 KiB TG SRAM -> MAX occupancy on M5 Pro!).
// Each TG owns one (vh, v_tile) covering 32 V-columns of S[128, 32] kept 100% resident in FP32
// MPP cooperative tensor registers across all chunks c = 0 .. ceil_div(T, 64) - 1!
// Reads recurrent_state ONCE before the loop, writes updated recurrent_state ONCE after the loop.
// Reads pre-scaled q_scaled & k_decay directly via MPP (ZERO staging, ONLY 12 KiB TG SRAM & 4 barriers/chunk!).
//
// Grid:        {num_value_heads, ceil_div(value_head_dim, 32), batch_size}  ({32, 4, B} = 128 TGs for Qwen4)
// Threadgroup: {128} (EXACTLY 4 SIMDs/TG = execution_simdgroups<4>)
//
// Buffer ABI:
//   0: constant DeltaNetParams& p     (batch_size, seq_len=T>=1, num_key_heads, key_head_dim<=128, num_value_heads, value_head_dim<=128, query_scale)
//   1: device half* q_scaled          [B, Hv, T_pad, 128] FP16 (read-only)
//   2: device half* k_decay           [B, Hv, T_pad, 128] FP16 (read-only)
//   3: device half* W                 [B, Hv, T_pad, 128] FP16 (read-only)
//   4: device half* U                 [B, Hv, T_pad, 128] FP16 (read-only)
//   5: device half* qk_causal         [B, Hv, C, 64, 64] FP16 (read-only)
//   6: device const float* G_last     [B, Hv, C] FP32
//   7: device float* recurrent_state  [B, Hv, Dk, Dv] FP32 in/out
//   8: device float* o_raw_out        [B, T, Hv, Dv] FP32 out (scaled by query_scale; feed to out_norm_gate)
kernel void deltanet_prefill_wy_recurrence_kernel(
    constant DeltaNetParams& p [[buffer(0)]],
    device half* q_scaled [[buffer(1)]],
    device half* k_decay [[buffer(2)]],
    device half* W [[buffer(3)]],
    device half* U [[buffer(4)]],
    device half* qk_causal [[buffer(5)]],
    device const float* G_last [[buffer(6)]],
    device float* recurrent_state [[buffer(7)]],
    device float* o_raw_out [[buffer(8)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_count [[simdgroups_per_threadgroup]]) {
    const uint T = p.seq_len;
    const uint Hv = p.num_value_heads;
    const uint dk = p.key_head_dim, dv = p.value_head_dim;
    const uint vh = group.x, vt = group.y, batch = group.z;
    const uint v0 = vt * 32u;
    if (T == 0u || vh >= Hv || v0 >= dv || batch >= p.batch_size ||
        dk == 0u || dk > 128u || dv == 0u || dv > 128u || simd_count != 4u)
        return;

    const uint num_chunks = (T + 63u) / 64u;
    const uint T_pad = num_chunks * 64u;
    const uint value_dim = Hv * dv;

    // ONLY 12.0 KiB TG SRAM (< 16 KiB -> max occupancy on Apple M5 Pro!):
    //   S_half_tg  (8 KiB): FP16 S_tile[128, 32] -> aliased as FP32 stage_f[64, 32] (8 KiB) for coalesced O_raw & S I/O!
    //   U_delta_tg (4 KiB): FP16 U_c -> U_delta[64, 32]
    alignas(16) threadgroup half S_half_tg[128 * 32];
    alignas(16) threadgroup half U_delta_tg[64 * 32];

    threadgroup float* stage_f = reinterpret_cast<threadgroup float*>(S_half_tg);
    auto ud4 = reinterpret_cast<threadgroup half4*>(U_delta_tg);

    constexpr auto desc_ws = matmul2d_descriptor(
        64, 32, 128, false, false, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_o_qk = matmul2d_descriptor(
        64, 32, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_s = matmul2d_descriptor(
        64, 32, 64, true, false, false, matmul2d_descriptor::mode::multiply_accumulate);

    matmul2d<desc_ws,   execution_simdgroups<4>> op_ws;
    matmul2d<desc_o_qk, execution_simdgroups<4>> op_o_qk;
    matmul2d<desc_s,    execution_simdgroups<4>> op_s;

    auto tS_full = DnMppTgHalfInline(S_half_tg,  DnMppExt2(32, 128), dn_row_major(32));
    auto tUd     = DnMppTgHalfInline(U_delta_tg, DnMppExt2(32, 64),  dn_row_major(32));

    const ulong vh_head_base = (ulong(batch) * Hv + vh) * T_pad * 128ul;
    const ulong vh_c_base = (ulong(batch) * Hv + vh) * num_chunks;
    const ulong vh_qk_base = vh_c_base * 64ul * 64ul;

    // Dummy inline view for cooperative tensor type deduction (tK_lo/hi have identical layout).
    auto tK_dummy = DnMppHalfInline(k_decay + vh_head_base, DnMppExt2(64, 64), dn_row_major(128));
    auto S_top = op_s.get_destination_cooperative_tensor<decltype(tK_dummy), decltype(tUd), float>();
    auto S_bot = op_s.get_destination_cooperative_tensor<decltype(tK_dummy), decltype(tUd), float>();

    device float* state_head = recurrent_state + (ulong(batch) * Hv + vh) * ulong(dk) * dv;
    const bool full_dv_tile = (v0 + 32u <= dv);
    const uint s_col4 = tid & 7u;  // 0..7 -> 32 floats
    const uint s_r0 = tid >> 3;    // 0..15

    // Load initial FP32 recurrent_state ONCE from DRAM into resident FP32 registers S_top, S_bot!
    {
        auto st_f4 = reinterpret_cast<threadgroup float4*>(stage_f);
        #pragma clang loop unroll(full)
        for (uint r = s_r0; r < 64u; r += 16u) {
            float4 v = float4(0.0f);
            if (r < dk) {
                if (full_dv_tile) {
                    v = float4(*reinterpret_cast<device const packed_float4*>(state_head + ulong(r) * dv + v0 + s_col4 * 4u));
                } else {
                    for (uint j = 0u; j < 4u; ++j) {
                        const uint vc = v0 + s_col4 * 4u + j;
                        v[j] = vc < dv ? state_head[ulong(r) * dv + vc] : 0.0f;
                    }
                }
            }
            st_f4[r * 8u + s_col4] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (auto it = S_top.begin(); it != S_top.end(); ++it) {
            const auto coord = it.get_multidimensional_index();
            *it = stage_f[uint(coord[1]) * 32u + uint(coord[0])];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint r = s_r0; r < 64u; r += 16u) {
            const uint gr = 64u + r;
            float4 v = float4(0.0f);
            if (gr < dk) {
                if (full_dv_tile) {
                    v = float4(*reinterpret_cast<device const packed_float4*>(state_head + ulong(gr) * dv + v0 + s_col4 * 4u));
                } else {
                    for (uint j = 0u; j < 4u; ++j) {
                        const uint vc = v0 + s_col4 * 4u + j;
                        v[j] = vc < dv ? state_head[ulong(gr) * dv + vc] : 0.0f;
                    }
                }
            }
            st_f4[r * 8u + s_col4] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (auto it = S_bot.begin(); it != S_bot.end(); ++it) {
            const auto coord = it.get_multidimensional_index();
            *it = stage_f[uint(coord[1]) * 32u + uint(coord[0])];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint c = 0u; c < num_chunks; ++c) {
        const uint t0 = c * 64u;
        const uint L = min(64u, T - t0);
        const ulong chunk_off = vh_head_base + ulong(t0) * 128ul;

        // Populate S_half_tg from resident FP32 S_top/S_bot & stage U_c[64, v0..v0+31] into U_delta_tg.
        for (auto it = S_top.begin(); it != S_top.end(); ++it) {
            const auto coord = it.get_multidimensional_index();
            S_half_tg[uint(coord[1]) * 32u + uint(coord[0])] = half(*it);
        }
        for (auto it = S_bot.begin(); it != S_bot.end(); ++it) {
            const auto coord = it.get_multidimensional_index();
            S_half_tg[(64u + uint(coord[1])) * 32u + uint(coord[0])] = half(*it);
        }
        {
            device const half* u_chunk = U + chunk_off;
            #pragma clang loop unroll(full)
            for (uint r = s_r0; r < 64u; r += 16u) {
                ud4[r * 8u + s_col4] = *reinterpret_cast<device const half4*>(u_chunk + r * 128u + v0 + s_col4 * 4u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier 1

        // 1. U_delta[64, 32] = U_c[64, 32] - W_c[64, 128] @ S_half_tg[128, 32]
        // 2a. Start O_raw[64, 32] = Q_scaled[64, 128] @ S_half_tg[128, 32] right while S_half_tg is hot!
        auto tW   = DnMppHalfInline(W + chunk_off,        DnMppExt2(128, 64), dn_row_major(128));
        auto tQsc = DnMppHalfInline(q_scaled + chunk_off, DnMppExt2(128, 64), dn_row_major(128));
        auto ws_acc = op_ws.get_destination_cooperative_tensor<decltype(tW), decltype(tS_full), float>();
        auto o_acc  = op_ws.get_destination_cooperative_tensor<decltype(tQsc), decltype(tS_full), float>();
        op_ws.run(tW,   tS_full, ws_acc);
        op_ws.run(tQsc, tS_full, o_acc);

        for (auto it = ws_acc.begin(); it != ws_acc.end(); ++it) {
            const auto coord = it.get_multidimensional_index();
            const uint vi = uint(coord[0]), i = uint(coord[1]);
            const float u_val = float(U_delta_tg[i * 32u + vi]);
            U_delta_tg[i * 32u + vi] = (i < L) ? half(u_val - (*it)) : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier 2 (S_half_tg is now FREE to reuse as stage_f!)

        // 2b. O_raw += QK_causal[64, 64] @ U_delta[64, 32], stage coalesced via stage_f -> DRAM!
        {
            device half* qk_chunk = qk_causal + vh_qk_base + ulong(c) * 64ul * 64ul;
            auto tQK = DnMppHalfInline(qk_chunk, DnMppExt2(64, 64), dn_row_major(64));
            op_o_qk.run(tQK, tUd, o_acc);

            const float qscale = p.query_scale;
            for (auto it = o_acc.begin(); it != o_acc.end(); ++it) {
                const auto coord = it.get_multidimensional_index();
                stage_f[uint(coord[1]) * 32u + uint(coord[0])] = (*it) * qscale;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier 3

            auto st_f4 = reinterpret_cast<threadgroup const float4*>(stage_f);
            #pragma clang loop unroll(full)
            for (uint r = s_r0; r < 64u; r += 16u) {
                if (r < L) {
                    const ulong dst_base = (ulong(batch) * T + t0 + r) * value_dim + ulong(vh) * dv + v0;
                    const float4 ov = st_f4[r * 8u + s_col4];
                    if (full_dv_tile) {
                        *reinterpret_cast<device packed_float4*>(o_raw_out + dst_base + s_col4 * 4u) = packed_float4(ov);
                    } else {
                        for (uint j = 0u; j < 4u; ++j) {
                            const uint vc = v0 + s_col4 * 4u + j;
                            if (vc < dv) o_raw_out[dst_base + s_col4 * 4u + j] = ov[j];
                        }
                    }
                }
            }
        }

        // 3. S_next = exp(G_last) * S + K_decay^T @ U_delta (directly from device K_decay -> ZERO extra barriers!)
        {
            const float gl = G_last[vh_c_base + c];
            const float decay_chunk = (gl > -80.0f) ? exp(gl) : 0.0f;
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < S_top.get_capacity(); ++i) {
                if (S_top.is_valid_element(i)) S_top[i] *= decay_chunk;
            }
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < S_bot.get_capacity(); ++i) {
                if (S_bot.is_valid_element(i)) S_bot[i] *= decay_chunk;
            }

            auto tK_lo = DnMppHalfInline(k_decay + chunk_off,        DnMppExt2(64, 64), dn_row_major(128));
            auto tK_hi = DnMppHalfInline(k_decay + chunk_off + 64ul, DnMppExt2(64, 64), dn_row_major(128));
            op_s.run(tK_lo, tUd, S_top);
            op_s.run(tK_hi, tUd, S_bot);
            if (c + 1u < num_chunks) threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier 4
        }
    }

    // Write final FP32 recurrent_state ONCE back to DRAM via coalesced stage_f!
    {
        auto st_f4 = reinterpret_cast<threadgroup const float4*>(stage_f);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (auto it = S_top.begin(); it != S_top.end(); ++it) {
            const auto coord = it.get_multidimensional_index();
            stage_f[uint(coord[1]) * 32u + uint(coord[0])] = *it;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint r = s_r0; r < 64u; r += 16u) {
            if (r < dk) {
                const float4 sv = st_f4[r * 8u + s_col4];
                if (full_dv_tile) {
                    *reinterpret_cast<device packed_float4*>(state_head + ulong(r) * dv + v0 + s_col4 * 4u) = packed_float4(sv);
                } else {
                    for (uint j = 0u; j < 4u; ++j) {
                        const uint vc = v0 + s_col4 * 4u + j;
                        if (vc < dv) state_head[ulong(r) * dv + vc] = sv[j];
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (auto it = S_bot.begin(); it != S_bot.end(); ++it) {
            const auto coord = it.get_multidimensional_index();
            stage_f[uint(coord[1]) * 32u + uint(coord[0])] = *it;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint r = s_r0; r < 64u; r += 16u) {
            const uint gr = 64u + r;
            if (gr < dk) {
                const float4 sv = st_f4[r * 8u + s_col4];
                if (full_dv_tile) {
                    *reinterpret_cast<device packed_float4*>(state_head + ulong(gr) * dv + v0 + s_col4 * 4u) = packed_float4(sv);
                } else {
                    for (uint j = 0u; j < 4u; ++j) {
                        const uint vc = v0 + s_col4 * 4u + j;
                        if (vc < dv) state_head[ulong(gr) * dv + vc] = sv[j];
                    }
                }
            }
        }
    }
}

// Wave 1A Stage 4: Barrier-free SIMD32 Gated RMSNorm epilogue for WY DeltaNet prefill.
// Computes out[b,t,vh,vi] = half((o_raw * rsqrt(mean(o_raw^2) + rms_eps)) * norm_w[vi] * sigmoid(z)).
//
// Grid:        {ceil_div(batch_size * seq_len * num_value_heads, simd_count)}
//              For Qwen4 with TG={256} (8 SIMDs/TG): {ceil_div(B * T * 32, 8)} = {B * T * 4}
// Threadgroup: {256} (8 SIMD32 groups; 1 SIMD32 per (b, t, vh) head, ZERO TG barriers!)
//
// Buffer ABI:
//   0: constant DeltaNetParams& p  (batch_size, seq_len=T, num_value_heads, value_head_dim<=128, rms_eps)
//   1: device const float* o_raw   [B, T, Hv, Dv] FP32
//   2: device const half* z        [B, T, Hv, Dv] FP16
//   3: device const half* norm_w   [Dv] FP16
//   4: device half* out            [B, T, Hv, Dv] FP16 out
kernel void deltanet_prefill_out_norm_gate_kernel(
    constant DeltaNetParams& p [[buffer(0)]],
    device const float* o_raw [[buffer(1)]],
    device const half* z [[buffer(2)]],
    device const half* norm_w [[buffer(3)]],
    device half* out [[buffer(4)]],
    uint group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_count [[simdgroups_per_threadgroup]]) {
    const uint dv = p.value_head_dim;
    const ulong total_heads = ulong(p.batch_size) * p.seq_len * p.num_value_heads;
    const ulong head_idx = ulong(group) * simd_count + sg;
    if (head_idx >= total_heads || dv == 0u || dv > 128u) return;

    const ulong base = head_idx * dv;
    if (dv == 128u) {
        const float4 ov = float4(reinterpret_cast<device const packed_float4*>(o_raw + base)[lane]);
        const float inv = rsqrt(simd_sum(dot(ov, ov)) / 128.0f + p.rms_eps);
        const float4 zv = float4(reinterpret_cast<device const packed_half4*>(z + base)[lane]);
        const float4 nw = float4(reinterpret_cast<device const packed_half4*>(norm_w)[lane]);
        const float4 gv = float4(sigmoid(zv.x), sigmoid(zv.y), sigmoid(zv.z), sigmoid(zv.w));
        reinterpret_cast<device packed_half4*>(out + base)[lane] = packed_half4(half4((ov * inv) * nw * gv));
        return;
    }

    float ss = 0.0f;
    for (uint i = lane; i < dv; i += 32u) {
        const float v = o_raw[base + i];
        ss = fma(v, v, ss);
    }
    const float inv = rsqrt(simd_sum(ss) / float(dv) + p.rms_eps);
    for (uint i = lane; i < dv; i += 32u) {
        out[base + i] = half((o_raw[base + i] * inv) * float(norm_w[i]) * sigmoid(float(z[base + i])));
    }
}
