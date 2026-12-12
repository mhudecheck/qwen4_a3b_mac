#ifdef QWEN4_HOST_TIMING
#include "host_timing.hpp"
#endif
#ifdef QWEN4_DRAFT_COLLECTOR
#include "draft_distill/capture.hpp"
#endif
#include "engine_sampling.hpp"
#include "fused_layers.hpp"
#include "mtp.hpp"
#include "spec_verify.hpp"
#include "dflash2.hpp"
#include "verify/engine_checks.hpp"
#include "verify/indexer_lm.hpp"
#include "verify/matmul.hpp"
#include "engram_lease.hpp"
#include "bench/bench_internal.hpp"
#include <Metal/Metal.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string_view>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <system_error>
#include <thread>
#include <unordered_map>
#include <unistd.h>

#ifdef QWEN4_COLLECT_HESSIAN
#include "precision/hessian.hpp"
#endif

namespace qwen4 {
namespace engine_detail {
using gpu_detail::TicketLease;
constexpr std::array stage_names{"HC mix", "DeltaNet proj", "DeltaNet scan", "DeltaNet out", "QSA proj+attn+out",
                                 "Router", "MoE gate_up", "MoE down+inject", "PLE/Engram", "Final HC mix", "LM Head + argmax"};
static_assert(stage_names.size() == static_cast<unsigned>(Stage::count));
struct StageProfile {
    struct Sample { unsigned count = 0, timed = 0; double gpu_ms = 0; };
    std::array<Sample, stage_names.size()> stages{};
    bool combined_moe = false;
    void record(Stage stage, const Timing& timing) {
        auto& s = stages[static_cast<unsigned>(stage)];
        ++s.count;
        if (timing.gpu_ms) { ++s.timed; s.gpu_ms += *timing.gpu_ms; }
    }
};
// CLI-only, synchronous and thread-local. The public API still returns full
// logits (and checks their finiteness), including for Q4_G64 checkpoints.
struct DecodeScope {
    static thread_local DecodeScope* active;
    StageProfile* profile;
    explicit DecodeScope(StageProfile* capture) : profile(capture), previous(active) { active = this; }
    ~DecodeScope() { active = previous; }
private:
    DecodeScope* previous;
};
thread_local DecodeScope* DecodeScope::active = nullptr;

void fill_weight(std::span<std::byte> data, const WeightSpec& w, Random& rng) {
    if (w.expert) {
        const auto scale = static_cast<Half>(0.035f / std::sqrt(static_cast<float>(w.shape.back())));
        for (std::size_t i = 0; i < data.size(); i += sizeof(format::Q4Block32)) {
            const auto a = rng.next(), b = rng.next();
            std::memcpy(data.data() + i, &scale, 2);
            std::memcpy(data.data() + i + 2, &a, 8);
            std::memcpy(data.data() + i + 10, &b, 8);
        }
    } else {
        auto out = std::span(reinterpret_cast<Half*>(data.data()), data.size() / sizeof(Half));
        const auto amplitude = w.shape.size() == 1 ? 0.04f :
            0.55f / std::sqrt(static_cast<float>(w.shape.back()));
        const auto baseline = w.name.ends_with("linear_attn.norm.weight") ? 1.0f :
                              w.name.ends_with(".A_log") ? -2.0f : 0.0f;
        std::array<Half, 256> values{};
        for (std::size_t i = 0; i < values.size(); ++i)
            values[i] = static_cast<Half>(baseline + amplitude * (static_cast<float>(i) / 128.0f - 1.0f));
        for (std::size_t i = 0; i < out.size();) {
            auto r = rng.next();
            for (unsigned j = 0; j < 8 && i < out.size(); ++j, ++i, r >>= 8) out[i] = values[r & 255];
        }
    }
}

std::string synthetic_key(const WeightSpec& w, SyntheticMode mode) {
    if (mode == SyntheticMode::full_footprint) return w.name;
    if (w.name == hf_keys::embed_tokens || w.name == hf_keys::lm_head) return "synthetic vocabulary slab";
    if (w.layer < 0 || w.name.ends_with("mlp.gate.weight")) return w.name;
    const auto suffix = w.name.substr(w.name.find('.', hf_keys::layer_prefix.size()) + 1);
    const auto group = w.expert ? w.layer % 4 : w.layer % 12;
    // Delta/QSA alternate at a period of 4, so aliasing cannot mix their shapes.
    return std::to_string(group) + "." + suffix;
}

void fill_engram(Metal4Runtime& rt, BufferSlice dest, std::span<const engram::HeadRows> rows, std::uint64_t seed) {
    auto data = rt.map_shared(dest);
    for (std::size_t t = 0; t < rows.size(); ++t) {
        for (std::size_t h = 0; h < ngram_heads; ++h) {
            Random rng{seed ^ rows[t][h] ^ (h << 32)};
            format::EngramRow page{};
            for (auto& block : page.blocks) {
                block.scale_fp16 = std::bit_cast<std::uint16_t>(static_cast<Half>(0.001f));
                for (auto& nibble : block.packed) nibble = static_cast<std::uint8_t>(rng.next() >> 56);
            }
            std::memcpy(data.data() + (t * ngram_heads + h) * sizeof(page), &page, sizeof(page));
        }
    }
}

// Compile the activation adapters and decomposed decode stages through the
// same runtime; intermediates stay on the GPU.
void compile_adapters(Metal4Runtime& rt, ShaderCompileOptions options) {
    auto path = (std::filesystem::temp_directory_path() / "qwen4-bridge-XXXXXX").string();
    if (!mkdtemp(path.data())) throw std::runtime_error("cannot create shader adapter directory");
    struct Temp {
        std::filesystem::path path;
        ~Temp() { std::error_code ec; std::filesystem::remove_all(path, ec); }
    } tmp{path};
    std::ofstream out(tmp.path / "adapters.metal");
    out << R"MSL(#include <metal_stdlib>
#include "qwen4/shader_types.h"
using namespace metal;
using namespace qwen4::shader;

inline float dot_half(device const half* x, device const half* w, uint k, uint lane, uint width) {
    float sum = 0.0f;
    for (uint j = lane; j < k; j += width) sum = fma(float(x[j]), float(w[j]), sum);
    return simd_sum(sum);
}

inline float dot_float(device const float* x, device const half* w, uint k, uint lane, uint width) {
    float sum = 0.0f;
    for (uint j = lane; j < k; j += width) sum = fma(x[j], float(w[j]), sum);
    return simd_sum(sum);
}

inline float sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }

kernel void q4e_to_half(constant uint& n [[buffer(0)]], device const float* x [[buffer(1)]],
                       device half* y [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < n) y[i] = half(x[i]);
}
kernel void q4e_to_float(constant uint& n [[buffer(0)]], device const half* x [[buffer(1)]],
                        device float* y [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < n) y[i] = float(x[i]);
}
// [T,K] float times [N,K] half, accumulating in float to [T,N] half.
kernel void q4e_delta_proj(constant uint4& shape [[buffer(0)]], device const float* x [[buffer(1)]],
                          device const half* w [[buffer(2)]], device half* y [[buffer(3)]],
                          uint2 g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]], uint simds [[simdgroups_per_threadgroup]],
                          uint width [[threads_per_simdgroup]]) {
    const uint c = g.x * simds + sg, t = g.y, n = shape.x, k = shape.y;
    if (c >= n || t >= shape.z) return;
    const float sum = dot_float(x + ulong(t) * k, w + ulong(c) * k, k, lane, width);
    if (!lane) y[ulong(t) * n + c] = half(sum);
}

// A SIMD owns one HC down-projection or injection gate. Keep the per-stream
// sums separate, as in the fused HC kernel, before averaging.
kernel void q4e_hc_down(constant HyperConnParams& p [[buffer(0)]], device const float* normed [[buffer(1)]],
                        device const half* down [[buffer(2)]], device const half* inject [[buffer(3)]],
                        device float* rank_out [[buffer(4)]], device float* gates [[buffer(5)]],
                        uint2 g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]], uint simds [[simdgroups_per_threadgroup]],
                        uint width [[threads_per_simdgroup]]) {
    const uint r = g.x * simds + sg, row = g.y;
    const uint h = p.hidden_size, s = p.hc_count, rank = p.hc_lowrank;
    if (row >= p.rows || r >= rank + (p.compute_injection ? s : 0)) return;
    device const float* x = normed + ulong(row) * s * h;
    device const half* w = r < rank ? down + ulong(r) * s * h : inject + ulong(r - rank) * s * h;
    float sum = 0.0f;
    for (uint i = 0; i < s; ++i) sum += dot_float(x + i * h, w + i * h, h, lane, width);
    if (!lane) {
        const float z = sum * (1.0f / float(s));
        if (r < rank) rank_out[ulong(row) * rank + r] = z * sigmoid(z);
        else gates[ulong(row) * s + r - rank] = 2.0f * sigmoid(z);
    }
}

// One SIMD owns one output feature and mixes it across the streams.
kernel void q4e_hc_up(constant HyperConnParams& p [[buffer(0)]], device const float* normed [[buffer(1)]],
                      device const float* low [[buffer(2)]], device const half* up [[buffer(3)]],
                      device float* out [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                      uint simds [[simdgroups_per_threadgroup]], uint width [[threads_per_simdgroup]]) {
    const uint c = g.x * simds + sg, row = g.y;
    const uint h = p.hidden_size, s = p.hc_count, rank = p.hc_lowrank;
    if (row >= p.rows || c >= h) return;
    device const float* x = normed + ulong(row) * s * h;
    device const float* l = low + ulong(row) * rank;
    float sum = 0.0f;
    for (uint i = 0; i < s; ++i) {
        const uint j = i * h + c;
        const float d = dot_float(l, up + ulong(j) * rank, rank, lane, width);
        if (!lane) sum = fma(sigmoid(d), x[j], sum);
    }
    if (!lane) out[ulong(row) * h + c] = sum * (1.0f / float(s));
}

// Below the indexer budget every causal token is selected. Only project the
// raw key for future scoring; each SIMD writes one channel (or a RoPE slot).
// Dispatch this only for the engine's single-token, single-batch fast path.
kernel void q4e_qsa_raw_key(constant QSAIndexerParams& p [[buffer(0)]], device const half* hidden [[buffer(1)]],
                           device const half* wqk [[buffer(2)]], device const half* cos_pos [[buffer(3)]],
                           device const half* sin_pos [[buffer(4)]], device half* cache [[buffer(5)]],
                           uint g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]], uint simds [[simdgroups_per_threadgroup]],
                           uint width [[threads_per_simdgroup]]) {
    const uint c = g * simds + sg, d = p.head_dim, r = p.rotary_dim;
    if (c >= d + 2 * r) return;
    device half* raw = cache + ulong(p.kv_len - 1) * (d + 2 * r);
    if (c < d) {
        const uint wrow = p.query_heads * d + c;
        const float k = dot_half(hidden, wqk + ulong(wrow) * p.hidden_size, p.hidden_size, lane, width);
        if (!lane) raw[c] = half(k);
    } else if (!lane) {
        raw[c] = c < d + r ? cos_pos[c - d] : sin_pos[c - d - r];
    }
}
// HC post-processing for independently dispatched projections.
kernel void q4e_hc_activate(constant HyperConnParams& p [[buffer(0)]], device float* rank_values [[buffer(1)]],
                           device float* gates [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < p.rows * p.hc_lowrank) {
        const float x = rank_values[i] / float(p.hc_count);
        rank_values[i] = x * sigmoid(x);
    }
    if (p.compute_injection && i < p.rows * p.hc_count)
        gates[i] = 2.0f * sigmoid(gates[i] / float(p.hc_count));
}
kernel void q4e_hc_reduce(constant HyperConnParams& p [[buffer(0)]], device const float* normed [[buffer(1)]],
                         device const float* up [[buffer(2)]], device float* out [[buffer(3)]],
                         uint i [[thread_position_in_grid]]) {
    const uint h = p.hidden_size, s = p.hc_count;
    if (i >= p.rows * h) return;
    const ulong offset = ulong(i / h) * s * h + (i % h);
    float sum = 0.0f;
    for (uint j = 0; j < s; ++j) sum = fma(sigmoid(up[offset + j * h]), normed[offset + j * h], sum);
    out[i] = sum / float(s);
}
kernel void q4e_hc_reduce_repacked(constant HyperConnParams& p [[buffer(0)]], device const float* normed [[buffer(1)]],
                                   device const float* up_repacked [[buffer(2)]], device float* out [[buffer(3)]],
                                   uint i [[thread_position_in_grid]]) {
    const uint h = p.hidden_size, s = p.hc_count;
    if (i >= p.rows * h) return;
    const uint row = i / h, col = i % h;
    const ulong norm_base = ulong(row) * s * h + col;
    const ulong up_base = (ulong(row) * h + col) * s;
    float sum = 0.0f;
    for (uint j = 0; j < s; ++j) sum = fma(sigmoid(up_repacked[up_base + j]), normed[norm_base + j * h], sum);
    out[i] = sum / float(s);
}

// Each SIMD consumes one already projected head and writes normalized, rotated FP16.
inline void cache_norm_rope(device const float* src, device const half* norm,
                            device const half* ct, device const half* st, device half* out,
                            uint d, uint r, float eps, uint lane, uint width) {
    float ss = 0.0f;
    for (uint i = lane; i < d; i += width) ss = fma(src[i], src[i], ss);
    const float inv = rsqrt(simd_sum(ss) / float(d) + eps);
    for (uint i = lane; i < d; i += width) {
        float y = src[i] * inv * (1.0f + float(norm[i]));
        if (i < r) {
            const uint mate = i < r / 2 ? i + r / 2 : i - r / 2;
            const float z = src[mate] * inv * (1.0f + float(norm[mate]));
            y = y * float(ct[i]) + (i < r / 2 ? -z : z) * float(st[i]);
        }
        out[i] = half(y);
    }
}
kernel void q4e_qsa_cache(constant QSAParams& p [[buffer(0)]], device const float* qg [[buffer(1)]],
                         device const float* k [[buffer(2)]], device const float* v [[buffer(3)]],
                         device const half* qnorm [[buffer(4)]], device const half* knorm [[buffer(5)]],
                         device const half* ct [[buffer(6)]], device const half* st [[buffer(7)]],
                         device half* q [[buffer(8)]], device half* gate [[buffer(9)]],
                         device half* keys [[buffer(10)]], device half* values [[buffer(11)]],
                         uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                         uint width [[threads_per_simdgroup]]) {
    const uint d = p.head_dim, r = p.rotary_dim, t = g.y;
    if (g.x < p.query_heads) {
        const ulong off = (ulong(t) * p.query_heads + g.x) * d;
        cache_norm_rope(qg + 2 * off, qnorm, ct + t * r, st + t * r, q + off, d, r, p.rms_eps, lane, width);
        for (uint i = lane; i < d; i += width) gate[off + i] = half(qg[2 * off + d + i]);
    } else {
        const uint head = g.x - p.query_heads;
        const ulong off = (ulong(t) * p.kv_heads + head) * d;
        const ulong dst = (ulong(p.kv_len - p.query_len + t) * p.kv_heads + head) * d;
        cache_norm_rope(k + off, knorm, ct + t * r, st + t * r, keys + dst, d, r, p.rms_eps, lane, width);
        for (uint i = lane; i < d; i += width) values[dst + i] = half(v[off + i]);
    }
}
kernel void q4e_index_cache(constant QSAIndexerParams& p [[buffer(0)]], device const float* qk [[buffer(1)]],
                            device const half* norm [[buffer(2)]], device const half* ct [[buffer(3)]],
                            device const half* st [[buffer(4)]], device half* q [[buffer(5)]],
                            device half* raw [[buffer(6)]], uint2 g [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]], uint width [[threads_per_simdgroup]]) {
    const uint d = p.head_dim, r = p.rotary_dim, t = g.y, heads = p.query_heads;
    device const float* src = qk + (ulong(t) * (heads + 1) + g.x) * d;
    if (g.x < heads) {
        cache_norm_rope(src, norm, ct + t * r, st + t * r, q + (ulong(t) * heads + g.x) * d,
                        d, r, p.rms_eps, lane, width);
    } else {
        device half* dst = raw + ulong(p.kv_len - p.query_len + t) * (d + 2 * r);
        for (uint i = lane; i < d; i += width) dst[i] = half(src[i]);
        for (uint i = lane; i < r; i += width) { dst[d + i] = ct[t * r + i]; dst[d + r + i] = st[t * r + i]; }
    }
}

// P2.5: Decode's FP16 router computes 2 experts per SIMD32 (reusing float4 x loads).
// For K=2048, N=256, M=1: dispatch 32 TGs x 128 threads (4 SIMDs/TG -> 8 experts/TG).
kernel void q4e_router_proj(device const float4* x [[buffer(0)]],
                           device const half4* w [[buffer(1)]], device float* logits [[buffer(2)]],
                           uint group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                           uint simds [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint e0 = 2u * (group * simds + sg);
    const uint e1 = e0 + 1u;
    device const half4* row0 = w + ulong(e0) * 512u;
    device const half4* row1 = row0 + 512u;
    float4 a0 = 0, b0 = 0, c0 = 0, d0 = 0;
    float4 a1 = 0, b1 = 0, c1 = 0, d1 = 0;
    #pragma unroll
    for (uint i = lane; i < 512; i += 128) {
        const float4 x0 = x[i];
        const float4 x1 = x[i + 32];
        const float4 x2 = x[i + 64];
        const float4 x3 = x[i + 96];
        a0 = fma(x0, float4(row0[i]),      a0);
        a1 = fma(x0, float4(row1[i]),      a1);
        b0 = fma(x1, float4(row0[i + 32]), b0);
        b1 = fma(x1, float4(row1[i + 32]), b1);
        c0 = fma(x2, float4(row0[i + 64]), c0);
        c1 = fma(x2, float4(row1[i + 64]), c1);
        d0 = fma(x3, float4(row0[i + 96]), d0);
        d1 = fma(x3, float4(row1[i + 96]), d1);
    }
    const float s0 = simd_sum(dot((a0 + b0) + (c0 + d0), float4(1)));
    const float s1 = simd_sum(dot((a1 + b1) + (c1 + d1), float4(1)));
    if (lane == 0) {
        logits[e0] = s0;
        logits[e1] = s1;
    }
}

// 256 threads: each lane owns one expert. Pick a local top-k per SIMD,
// then merge eight sorted lists, breaking ties by the original expert ID.
kernel void q4e_router_topk(constant MoEParams& p [[buffer(0)]], device const float* logits [[buffer(1)]],
                            device int* ids [[buffer(2)]], device float* weights [[buffer(3)]],
                            uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    if (row >= p.rows || p.top_k == 0 || p.top_k > 8 || p.num_experts > 256) return;
    threadgroup float candidates[8][8], partial[8];
    threadgroup uint experts[8][8];
    const float score = tid < p.num_experts ? logits[ulong(row) * p.num_experts + tid] : -INFINITY;
    uint index = tid < p.num_experts ? tid : ~0u;
    float value = score;
    for (uint i = 0; i < p.top_k; ++i) {
        const float best = simd_max(value);
        const uint expert = simd_min(value == best ? index : ~0u);
        if (lane == 0) { candidates[sg][i] = best; experts[sg][i] = expert; }
        if (index == expert) { value = -INFINITY; index = ~0u; }
        if (i == 0 && !p.norm_topk_prob) {
            const float mass = simd_sum(best == -INFINITY ? 0.0f : exp(score - best));
            if (lane == 0) partial[sg] = mass;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        uint next = 0, selected = ~0u;
        float local_mass = 0.0f;
        const float first = simd_max(lane < 8 ? candidates[lane][0] : -INFINITY);
        for (uint i = 0; i < p.top_k; ++i) {
            // No list can be exhausted before selecting p.top_k winners.
            const float v = lane < 8 ? candidates[lane][next] : -INFINITY;
            const uint id = lane < 8 ? experts[lane][next] : ~0u;
            const float best = simd_max(v);
            const uint winner = simd_min(v == best ? id : ~0u);
            if (id == winner && v == best) ++next;
            if (lane == i) { selected = winner; local_mass = exp(best - first); }
        }
        // Rescale each SIMD's softmax mass from its local max to the global max.
        const float denom = simd_sum(p.norm_topk_prob ? local_mass :
            (lane < 8 ? partial[lane] * exp(candidates[lane][0] - first) : 0.0f));
        if (lane < p.top_k) {
            const ulong offset = ulong(row) * p.top_k + lane;
            ids[offset] = int(selected);
            weights[offset] = local_mass / denom;
        }
    }
}
kernel void q4e_swiglu(constant uint& count [[buffer(0)]], device float* gate [[buffer(1)]],
                      device const float* up [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < count) gate[i] *= sigmoid(gate[i]) * up[i];
}
kernel void q4e_sigmoid_inplace(constant uint& count [[buffer(0)]], device float* x [[buffer(1)]],
                                uint i [[thread_position_in_grid]]) {
    if (i < count) x[i] = sigmoid(x[i]);
}
kernel void q4e_shared_add(constant MoEParams& p [[buffer(0)]], device const float* shared_out [[buffer(1)]],
                          device const float* shared_gate [[buffer(2)]], device float* out [[buffer(3)]],
                          uint i [[thread_position_in_grid]]) {
    if (i < p.rows * p.hidden_size) out[i] = fma(sigmoid(shared_gate[i / p.hidden_size]), shared_out[i], out[i]);
}

// Unpack compact or legacy heads before quantized PLE projections and
// apply the same gating and state update as the fused PLE.
kernel void q4e_ple_unpack(constant PLEParams& p [[buffer(0)]], device const uchar* staged [[buffer(1)]],
                          device float* embed [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.seq_len * p.embed_dim) return;
    const bool q3 = p.engram_row_bytes == p.ngram_heads * ((p.ngram_head_dim + 63) / 64) * 28;
    const uint stride = p.engram_row_bytes == 4096 ? 4096 : p.engram_row_bytes / p.ngram_heads;
    device const uchar* row = staged + ulong(i / p.ngram_head_dim) * stride;
    const uint c = i % p.ngram_head_dim;
    if (p.reserved[0] == 7u) {
        const uint q = (uint(row[c / 2]) >> (4 * (c & 1))) & 15u;
        device const half* affine = reinterpret_cast<device const half*>(row + p.ngram_head_dim / 2);
        embed[i] = fma(float(q), float(affine[2 * (c / 64)]), float(affine[2 * (c / 64) + 1]));
    } else if (q3) {
        device const uchar* block = row + c / 64 * 28;
        device const uint* packed = reinterpret_cast<device const uint*>(block + 4);
        const uint bit = 3 * (c % 64), word = bit / 32, shift = bit % 32;
        uint q = packed[word] >> shift;
        if (shift > 29) q |= packed[word + 1] << (32 - shift);
        device const half* affine = reinterpret_cast<device const half*>(block);
        embed[i] = fma(float(q & 7u), float(affine[0]), float(affine[1]));
    } else {
        device const uchar* block = row + c / 32 * 18;
        const uint q = (uint(block[2 + (c % 32) / 2]) >> (4 * (c % 2))) & 15u;
        embed[i] = float(int(q ^ 8u) - 8) * float(*reinterpret_cast<device const half*>(block));
    }
}
inline float ple_sum(float x, threadgroup float* partial, uint tid, uint lane, uint sg) {
    x = simd_sum(x);
    if (lane == 0) partial[sg] = x;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) for (uint j = 1; j < 8; ++j) partial[0] += partial[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float sum = partial[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sum;
}
kernel void q4e_ple_apply(constant PLEParams& p [[buffer(0)]], device half* streams [[buffer(1)]],
                         device const float* key [[buffer(2)]], device const float* value [[buffer(3)]],
                         device const half* nk [[buffer(4)]], device const half* nq [[buffer(5)]],
                         device const half* nc [[buffer(6)]], device const half* conv [[buffer(7)]],
                         device float* history [[buffer(8)]], uint stream [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint h = p.hidden_size, channels = p.hc_count * h, hc = stream * h;
    const uint len = p.conv_history_len, taps = p.conv_kernel_size, dilation = p.conv_dilation;
    threadgroup float partial[8];
    for (uint t = 0; t < p.seq_len; ++t) {
        device half* residual = streams + ulong(t) * channels + hc;
        device const float* k = key + ulong(t) * channels + hc;
        device const float* v = value + ulong(t) * h;
        float kss = 0.0f, qss = 0.0f, vss = 0.0f;
        for (uint i = tid; i < h; i += 256) {
            const float q = float(residual[i]);
            kss += k[i] * k[i]; qss += q * q; vss += v[i] * v[i];
        }
        const float ki = rsqrt(ple_sum(kss, partial, tid, lane, sg) / float(h) + p.rms_eps);
        const float qi = rsqrt(ple_sum(qss, partial, tid, lane, sg) / float(h) + p.rms_eps);
        float dot = 0.0f;
        for (uint i = tid; i < h; i += 256)
            dot += (k[i] * ki * (1.0f + float(nk[hc + i]))) *
                   (float(residual[i]) * qi * (1.0f + float(nq[hc + i])));
        const float score = ple_sum(dot, partial, tid, lane, sg) * rsqrt(float(h));
        const float root = score == 0.0f ? 0.0f : copysign(sqrt(max(abs(score), p.gate_floor)), score);
        const float gate = sigmoid(root);
        const float vi = rsqrt(ple_sum(vss, partial, tid, lane, sg) * gate * gate / float(h) + p.rms_eps);
        for (uint i = tid; i < h; i += 256) {
            const uint channel = hc + i;
            const float direct = v[i] * gate;
            const float x = direct * vi * (1.0f + float(nc[channel]));
            device float* hist = history + ulong(channel) * len;
            device const half* w = conv + ulong(channel) * taps;
            float out = x * float(w[taps - 1]);
            for (uint j = 0; j + 1 < taps; ++j) out += hist[len - (taps - 1 - j) * dilation] * float(w[j]);
            for (uint j = 1; j < len; ++j) hist[j - 1] = hist[j];
            hist[len - 1] = x;
            residual[i] = half(float(residual[i]) + (direct + out * sigmoid(out)));
        }
    }
}
kernel void q4e_scatter_tap(constant uint4& p [[buffer(0)]], device const float4* src [[buffer(1)]],
                            device float4* dst [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    const uint h4 = p.y >> 2;
    const uint total = p.x * h4;
    if (gid >= total) return;
    const uint row = gid / h4;
    const uint col = gid % h4;
    dst[(ulong(row) * p.z + p.w) * h4 + col] = src[gid];
}
)MSL";
    out.close();
    if (!out) throw std::runtime_error("cannot write shader adapters");
    options.source_dir = tmp.path;
    rt.compile_shaders(bridge_entries, options);
}

// A decode call uses compile-time indices, never a runtime kernel-name lookup.
void repack_hc_mix_up(const std::byte* src, std::byte* dst) {
    constexpr std::size_t row_bytes = format::q4_g64_row_bytes(R);
    for (std::uint32_t col = 0; col < H; ++col) {
        for (std::uint32_t s = 0; s < S; ++s) {
            std::memcpy(dst + (std::size_t{col} * S + s) * row_bytes,
                        src + (std::size_t{s} * H + col) * row_bytes, row_bytes);
        }
    }
}

void pack_delta_projection(const std::byte* src, std::byte* dst, std::uint32_t outputs) {
    constexpr std::uint32_t tile_rows = 8, tile_payload = tile_rows * H / 2u;
    for (std::uint32_t first = 0; first < outputs; first += tile_rows) {
        auto* tile = dst + first * packed_delta_row_bytes;
        for (std::uint32_t b = 0; b < H / 64u; ++b) {
            for (std::uint32_t row = 0; row < tile_rows; ++row) {
                const auto* w = src + (first + row) * packed_delta_row_bytes;
                const auto* affine = reinterpret_cast<const Half*>(w + H / 2u) + 2u * b;
                auto* packed_affine = reinterpret_cast<Half*>(tile + tile_payload) + 2u * (b * tile_rows + row);
                packed_affine[0] = affine[0];
                packed_affine[1] = static_cast<Half>(std::fma(8.0f, float(affine[0]), float(affine[1])));
            }
            for (std::uint32_t lane = 0; lane < 32u; ++lane) {
                const std::uint32_t row = ((lane >> 1u) & 3u) | ((lane >> 2u) & 4u);
                const std::uint32_t pair = (lane & 1u) | ((lane >> 2u) & 2u);
                const auto* w = src + (first + row) * packed_delta_row_bytes + b * 32u;
                for (std::uint32_t i = 0; i < 8u; ++i)
                    tile[b * 256u + (i / 4u) * 128u + lane * 4u + i % 4u] = w[i * 4u + pair];
            }
        }
    }
}

struct PrefixCheckpoint {
    std::vector<TokenId> tokens;
    std::vector<float> next_logits;
    std::vector<std::byte> blob;
    std::uint32_t mtp_pos = 0;
    bool has_last_trunk_h = false;
    bool has_mtp_state = false;
    std::uint32_t dflash2_kv_pos = 0;
    std::uint32_t dflash2_pending_count = 0;
    bool has_dflash2_state = false;
    bool valid = false;
};

std::uint64_t bytes_for_weights(SyntheticMode mode);

std::uint64_t prefill_work_bytes(const Metal4Runtime& rt, const EngineOptions& opts) {
    const auto mpp = opts.prefill_chunk_tokens >= 32u && rt.device_info().supports_mpp_matmul
        ? (40ull << 20) : 0ull;
    return std::uint64_t{opts.prefill_chunk_tokens} * (450ull << 10) + (8ull << 20) + mpp;
}

void check_weight_budget(const Metal4Runtime& rt, std::uint64_t base_weights, const EngineOptions& opts,
                         std::uint64_t engram_row_stride = format::engram_row_q4_g64_bytes,
                         std::uint64_t base_extra_bytes = 0, bool with_mtp = false,
                         std::uint64_t mtp_weights = 0, std::uint64_t mtp_extra_bytes = 0,
                         bool with_dflash2 = false, std::uint64_t dflash2_gpu_bytes = 0) {
    // Dual per-command-buffer MTLResidencySet accounting: check residency_base and
    // residency_mtp independently against recommendedMaxWorkingSetSize since base and draft
    // command buffers never wire both sets simultaneously when unified residency is off.
    const bool has_spec = with_mtp || with_dflash2;
    const auto context = opts.max_context_tokens;
    constexpr auto full_layers = num_hidden_layers / full_attention_interval;
    const auto single_qsa_kv =
        std::uint64_t{context} * 2 * qsa_kv_bytes_per_token(opts.q4_kv_cache) +
        sizeof(Half) * (std::uint64_t{ceil_div(context, indexer_compress_ratio)} * indexer_head_dim +
                        std::uint64_t{indexer_compress_ratio} * qsa_raw_slot_elems);
    const auto base_kv_and_index = std::uint64_t{full_layers} * single_qsa_kv;
    const auto recurrent = std::uint64_t{num_hidden_layers - full_layers} *
        (DQKV * C * sizeof(Half) + DH * DKD * DVD * sizeof(float));
    const auto spec_state_est = has_spec
        ? (std::uint64_t{num_hidden_layers - full_layers} * (DH * DKD * DVD * sizeof(float) + (512ull << 10)) + (16ull << 20))
        : 0ull;
    const auto ple_history = std::uint64_t{SH} * ple_conv_history * sizeof(float) * (has_spec ? 2u : 1u);
    const auto engram_slots = std::uint64_t{opts.engram.slot_count} * opts.engram.tokens_per_slot *
                              ngram_heads * engram_row_stride;
    const auto decode_work_est = std::uint64_t{4} << 20; // Fused decode plan + legacy scratch
    const auto prefill_work_est = prefill_work_bytes(rt, opts);
    const auto constant_arenas = std::uint64_t{std::max<std::uint32_t>(opts.runtime.max_in_flight, 1u)} * (512ull << 10)
                                 + (1ull << 20);
    // Cold prefill releases verifier storage. Reuse needs a separate live
    // headroom check, so it cannot raise the minimum load-time budget.
    const auto base_total = base_weights + base_extra_bytes + recurrent + std::max(prefill_work_est, spec_state_est) +
                            base_kv_and_index + ple_history + engram_slots + decode_work_est + constant_arenas;
    const auto budget = rt.device_info().recommended_working_set_bytes;
    if (budget && base_total > budget)
        throw std::runtime_error("GPU base weights and sequence caches exceed the recommended Metal working set; reduce context or use a larger-memory Mac");
    if (has_spec) {
        const auto mtp_plan_est = with_mtp ? (16ull << 20) : 0ull;
        const auto df2_kv_and_plan = with_dflash2 ? (28ull << 20) : 0ull;
        const auto mtp_total = (with_mtp ? (mtp_weights + mtp_extra_bytes + single_qsa_kv) : mtp_weights) +
                               mtp_plan_est + dflash2_gpu_bytes + df2_kv_and_plan + constant_arenas;
        if (budget && mtp_total > budget)
            throw std::runtime_error("GPU draft (MTP/DFlash2) weights and cache exceed the recommended Metal working set; reduce context or use a larger-memory Mac");
    }
}

bool can_use_unified_residency(const Metal4Runtime& rt, std::uint64_t base_weights, const EngineOptions& opts,
                               std::uint64_t engram_row_stride, std::uint64_t base_extra_bytes,
                               bool with_mtp, std::uint64_t mtp_only_weights, std::uint64_t mtp_extra_bytes,
                               bool with_dflash2 = false, std::uint64_t dflash2_gpu_bytes = 0) {
    if (!with_mtp && !with_dflash2) return true;
    const auto budget = rt.device_info().recommended_working_set_bytes;
    if (!budget) return true;
    const auto context = opts.max_context_tokens;
    constexpr auto full_layers = num_hidden_layers / full_attention_interval;
    const auto single_qsa_kv =
        std::uint64_t{context} * 2 * qsa_kv_bytes_per_token(opts.q4_kv_cache) +
        sizeof(Half) * (std::uint64_t{ceil_div(context, indexer_compress_ratio)} * indexer_head_dim +
                        std::uint64_t{indexer_compress_ratio} * qsa_raw_slot_elems);
    const auto total_kv_and_index = std::uint64_t{full_layers + (with_mtp ? 1u : 0u)} * single_qsa_kv;
    const auto df2_kv_and_plan = with_dflash2 ? (28ull << 20) : 0ull;
    const auto recurrent = std::uint64_t{num_hidden_layers - full_layers} *
        (DQKV * C * sizeof(Half) + DH * DKD * DVD * sizeof(float));
    // Accurate spec_state + SpecVerifyPlan + ICB footprint (~84 MB at M=8, cold prefill).
    const auto spec_state_est = std::uint64_t{num_hidden_layers - full_layers} *
        (DH * DKD * DVD * sizeof(float) + (512ull << 10)) + (8ull << 20);
    const auto prefill_work_est = prefill_work_bytes(rt, opts);
    const auto ple_history = std::uint64_t{SH} * ple_conv_history * sizeof(float) * 2u;
    const auto engram_slots = std::uint64_t{opts.engram.slot_count} * opts.engram.tokens_per_slot *
                              ngram_heads * engram_row_stride;
    const auto plans_and_constants = (3ull << 20) + (with_mtp ? (2ull << 20) : 0ull) +
        std::uint64_t{std::max<std::uint32_t>(opts.runtime.max_in_flight, 1u)} * (512ull << 10) + (1ull << 20);
    constexpr std::uint64_t safety_margin = 10'000'000ull; // 10 MB margin under working set limit
    const auto unified_total = base_weights + base_extra_bytes + mtp_only_weights + mtp_extra_bytes +
                               dflash2_gpu_bytes + df2_kv_and_plan +
                               total_kv_and_index + recurrent + std::max(prefill_work_est, spec_state_est) +
                               ple_history + engram_slots + plans_and_constants + safety_margin;
    return unified_total <= budget;
}

EngineOptions validated(EngineOptions opts) {
    if (!opts.max_context_tokens || opts.max_context_tokens > max_position_embeddings ||
        !opts.prefill_chunk_tokens || !opts.engram.tokens_per_slot)
        throw std::invalid_argument("invalid context or chunk limit");
    opts.prefill_chunk_tokens = std::min({opts.prefill_chunk_tokens, opts.max_context_tokens, opts.engram.tokens_per_slot});
    return opts;
}

std::uint64_t peek_engram_row_stride(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    format::EngramHeader h{};
    if (!in.read(reinterpret_cast<char*>(&h), sizeof(h))) return format::engram_row_q4_g64_bytes;
    if (h.magic != format::engram_magic || h.version != format::engram_version) return format::engram_row_q4_g64_bytes;
    const auto stride = h.row_stride_bytes();
    return stride ? stride : format::engram_row_q4_g64_bytes;
}

void write_embed_row(const ModelCache& model_cache, TokenId token, float* dst) {
    const auto embed_type = model_cache.embed.type;
    const auto* table = model_cache.embed_data;
    const std::uint64_t id = token;
    switch (embed_type) {
    case DType::Q3_G64: {
        constexpr auto stride = q3_blocks(H);
        const auto* row = reinterpret_cast<const format::Q3Block64*>(table) + id * stride;
        cpu_ref::dequantize_q3_g64_row({row, stride}, {dst, H});
        break;
    }
    case DType::Q4_G64: {
        const auto* row = table + id * format::q4_g64_row_bytes(H);
        const auto* affine = reinterpret_cast<const Half*>(row + H / 2);
        for (std::uint32_t k = 0; k < H; ++k) {
            const auto q = (std::to_integer<unsigned>(row[k / 2]) >> (4 * (k & 1))) & 15;
            const auto g = k / format::q4_g64_elements;
            dst[k] = std::fma(float(q), float(affine[2 * g]), float(affine[2 * g + 1]));
        }
        break;
    }
    case DType::Q4_BLOCK32: {
        const auto* row = reinterpret_cast<const format::Q4Block32*>(table) + id * blocks(H);
        for (std::uint32_t k = 0; k < H; ++k) {
            const auto& b = row[k / 32];
            const auto q = (b.packed[k % 32 / 2] >> (4 * (k & 1))) & 15;
            dst[k] = float(std::bit_cast<Half>(b.scale_fp16)) * float((q ^ 8) - 8);
        }
        break;
    }
    case DType::FP16:
        std::copy_n(reinterpret_cast<const Half*>(table) + id * H, H, dst);
        break;
    case DType::FP32:
    case DType::BF16: {
        const auto width = embed_type == DType::BF16 ? 2u : 4u;
        const auto* row = table + id * H * width;
        for (std::uint32_t k = 0; k < H; ++k) {
            dst[k] = Q4M5File::to_fp16(row + k * width, width);
            if (!std::isfinite(dst[k])) throw std::runtime_error("nonfinite token embedding");
        }
        break;
    }
    default: throw std::logic_error("unsupported token embedding dtype");
    }
}

void write_embed_rows(const ModelCache& model_cache, std::span<const TokenId> input, float* embed_mem) {
    for (std::size_t j = 0; j < input.size(); ++j) write_embed_row(model_cache, input[j], embed_mem + j * H);
}

void write_embed_streams(const ModelCache& model_cache, std::span<const TokenId> input, float* stream_mem) {
    for (std::size_t j = 0; j < input.size(); ++j) {
        auto* first = stream_mem + j * SH;
        write_embed_row(model_cache, input[j], first);
        for (std::uint32_t stream = 1; stream < S; ++stream) std::copy_n(first, H, first + stream * H);
    }
}

DecodeStepState make_decode_step_state(std::uint32_t pos, std::uint32_t max_context, std::uint32_t query_tokens) {
    const std::uint32_t kv_len = pos + query_tokens;
    const std::uint32_t complete_groups = kv_len / indexer_compress_ratio;
    const std::uint32_t tail_len = kv_len % indexer_compress_ratio;
    DecodeStepState st{};
    st.pos = pos;
    st.kv_len = kv_len;
    st.complete_groups = complete_groups;
    st.tail_len = tail_len;
    st.query_tokens = query_tokens;
    st.use_identity_mask = complete_groups <= indexer_group_budget ? 1u : 0u;
    st.group_size = indexer_compress_ratio;
    st.token_budget = indexer_budget;
    st.rope_theta = config::rope_theta;
    st.rms_eps = config::rms_norm_eps;
    st.softmax_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    st.score_scale = 1.0f / std::sqrt(static_cast<float>(indexer_head_dim));
    st.rotary_dim = config::rotary_dim;
    st.head_dim = config::head_dim;
    st.kv_capacity = max_context;
    st.group_capacity = ceil_div(max_context, indexer_compress_ratio);
    return st;
}
template<class StageFn>
void encode_fused_batch_a(Metal4Runtime& rt, const ModelCache& model_cache, const Sequence& seq,
                          const FusedDecodePlan& plan, std::uint32_t state_bank, bool norm_topk,
                          bool interleaved_gate_up, bool end_barrier, StageFn&& on_stage) {
    static_assert(layer_types[0] == LayerType::linear_attention && ple_layer_ids[0] == 2);
    const auto& pipes = model_cache.pipes;
    const auto& layer0 = model_cache.layers[0];
    const auto& state0 = seq.layers[0];
    // Layer 0 Attn HC (reads sq[0], zeros sq[1]).
    encode_fused_hc(rt, pipes, plan, layer0.attn_mix, true, 0u, on_stage);
    // Layer 0 DeltaNet (accumulates sq[1]).
    encode_fused_deltanet(rt, pipes, plan, layer0.delta, state0, state_bank, 1u, on_stage);
    // Layer 0 MLP HC (reads sq[1], zeros sq[0]).
    encode_fused_hc(rt, pipes, plan, layer0.mlp_mix, true, 1u, on_stage);
    // Layer 0 Router + MoE (Layer 1 PLE overwrites sq[0] directly, so accum_stream_sq=false).
    encode_fused_moe(rt, pipes, plan, layer0.moe, norm_topk, interleaved_gate_up, 0u, end_barrier, on_stage);
}

void encode_scatter_tap(Metal4Runtime& rt, const PipelineCache& pipes, BufferSlice mixed, BufferSlice taps,
                        std::uint32_t rows, std::uint32_t tap_idx) {
    const std::array<std::uint32_t, 4> p{rows, H, static_cast<std::uint32_t>(dflash2_tap_layers.size()), tap_idx};
    launch(rt, pipes.get<scatter_tap>(), p, {rows * (H / 4u)}, tg256, threads, {mixed, taps}, false);
}

void project_ane_ple(Metal4Runtime& rt, AnePle& projection, BufferSlice staged, DType format,
                     std::uint32_t rows, BufferSlice keys, BufferSlice values) {
    projection.project(rt.map_shared(staged), rows, format, {mapped<float>(rt, keys), std::size_t{rows} * SH},
                       {mapped<float>(rt, values), std::size_t{rows} * H});
}

template<class StageFn>
void encode_fused_batch_b(Metal4Runtime& rt, const ModelCache& model_cache, const Sequence& seq,
                          const FusedDecodePlan& plan, BufferSlice engram_staged, DType engram_row_format,
                          std::uint32_t state_bank, std::uint32_t max_context, bool norm_topk,
                          bool interleaved_gate_up, bool include_qsa_topk, bool q4_kv, bool want_full_logits,
                          bool capture_dflash2, StageFn&& on_stage, BufferSlice token_seen = {}) {
    const auto& pipes = model_cache.pipes;
    // Layer 1 PLE (C6(a)): FP32-native Engram injection, emits fresh stream_sq[0] directly.
    const auto token_bytes = static_cast<std::uint32_t>(engram_staged.size_bytes);
    const auto pp = ple_params(1, token_bytes == page_bytes_per_token ? format::engram_page_bytes : token_bytes,
                               engram_row_format);
    const auto& ple_w = model_cache.ple;
    if (!model_cache.use_ane_ple(1)) {
        launch(rt, pipes.get<ple_unpack>(), pp, {ple_embed_dim}, tg128, threads, {engram_staged, plan.ple_embed});
        linear(rt, {1, ple_embed_dim, SH, 0}, plan.ple_embed, ple_w.key, plan.ple_keys, false);
        linear(rt, {1, ple_embed_dim, H, 0}, plan.ple_embed, ple_w.value, plan.ple_values, true);
    }
    launch(rt, pipes.get<ple_fp32>(), pp, {S, 1}, tg256, groups,
           {plan.streams, plan.ple_keys, plan.ple_values, ple_w.norm_key.slice, ple_w.norm_query.slice,
            ple_w.norm_conv.slice, ple_w.conv.slice, seq.ple_history, plan.stream_sq[0]});
    on_stage(Stage::ple);

    // Layers 1..39: stream_sq ping-pongs sq[0] -> sq[1] (attn) -> sq[0] (MLP) on every layer.
    for (std::uint32_t l = 1; l < num_hidden_layers; ++l) {
        const auto& layer = model_cache.layers[l];
        const auto& state = seq.layers[l];
        encode_fused_hc(rt, pipes, plan, layer.attn_mix, true, 0u, on_stage);
        if (capture_dflash2) {
            if (const int tap = dflash2_tap_index(l); tap >= 0) {
                encode_scatter_tap(rt, pipes, plan.mixed, plan.dflash2_taps, 1u, static_cast<std::uint32_t>(tap));
            }
        }
        if (layer_types[l] == LayerType::linear_attention) {
            encode_fused_deltanet(rt, pipes, plan, layer.delta, state, state_bank, 1u, on_stage);
        } else {
            encode_fused_qsa(rt, pipes, plan, layer.qsa, state, max_context, 1u, include_qsa_topk, q4_kv, on_stage);
        }
        encode_fused_hc(rt, pipes, plan, layer.mlp_mix, true, 1u, on_stage);
        encode_fused_moe(rt, pipes, plan, layer.moe, norm_topk, interleaved_gate_up, 0u, true, on_stage);
    }

    // Final HC (reads sq[0], compute_injection=0).
    encode_fused_hc(rt, pipes, plan, model_cache.final_mix, false, 0u, on_stage);

    // Final LM Head (+ NaN-safe fused Argmax for greedy, Penalized Top-K for sampling, or full FP32 logits).
    if (!want_full_logits && token_seen.buffer.id) {
        launch(rt, pipes.get<lm_topk_penalized_batch>(), plan.topk_params, {FusedDecodePlan::topk_groups},
               tg128, groups, {plan.mixed, model_cache.lm_head.slice, token_seen, plan.dummy,
                               plan.topk_partial_vals, plan.topk_partial_ids, plan.topk_partial_has_nan});
        launch(rt, pipes.get<lm_topk_merge_batch>(), plan.topk_params, {1}, tg256, groups,
               {plan.topk_partial_vals, plan.topk_partial_ids, plan.topk_partial_has_nan,
                plan.topk_out_vals, plan.topk_out_ids, plan.topk_out_has_nan}, false);
    } else if (!want_full_logits) {
        launch(rt, pipes.get<lm_q4_g64_argmax>(), LmHeadParams{1, H, V, 0}, {FusedDecodePlan::lm_groups, 1},
               tg256, groups, {plan.mixed, model_cache.lm_head.slice, plan.lm_partial_vals,
                               plan.lm_partial_idxs, plan.lm_partial_has_nan});
        launch(rt, pipes.get<argmax2_safe>(), FusedDecodePlan::lm_groups, {1}, tg256, groups,
               {plan.lm_partial_vals, plan.lm_partial_idxs, plan.lm_partial_has_nan, plan.argmax_out}, false);
    } else {
        linear(rt, {1, H, V, 0}, plan.mixed, model_cache.lm_head, plan.full_logits, false);
    }
}

} // namespace engine_detail

using namespace engine_detail;

void SamplingOptions::validate() const {
    if (!std::isfinite(temperature) || temperature < 0.0f)
        throw std::invalid_argument("sampling temperature must be finite and >= 0");
    if (!std::isfinite(top_p) || top_p <= 0.0f || top_p > 1.0f)
        throw std::invalid_argument("sampling top_p must be in (0, 1]");
    if (!std::isfinite(presence_penalty))
        throw std::invalid_argument("sampling presence_penalty must be finite");
    if (!std::isfinite(repeat_penalty) || repeat_penalty <= 0.0f)
        throw std::invalid_argument("sampling repeat_penalty must be finite and > 0");
}

struct Qwen4Engine::Impl {
    explicit Impl(EngineOptions opts)
        : options(validated(std::move(opts))), rt(options.runtime), weights(rt),
          mtp_weights(rt, false, ResidencyGroup::mtp), shared_weights(rt, false, ResidencyGroup::shared),
          decode_work(rt, true), decode_staging(rt), sampling(rt) {
        std::vector<std::string_view> entry_points(kernels.begin(), kernels.end());
        if (rt.device_info().supports_mpp_matmul) {
            entry_points.insert(entry_points.end(), mpp_prefill_kernels.begin(), mpp_prefill_kernels.end());
        }
        rt.compile_shaders(entry_points, options.shaders);
        compile_adapters(rt, options.shaders);
        engram_event = rt.create_shared_event("Qwen4 Engram ready");
    }
    ~Impl() {
        try { unload(); } catch (...) {}
        if (engram_event.id) { try { rt.release_shared_event(engram_event); } catch (...) {} engram_event = {}; }
    }
    EngineOptions options;
    // On exception, runtime teardown still releases all borrowed buffers
    // before these mappings are destroyed (reverse member declaration order).
    std::unique_ptr<Q4M5File> checkpoint;
    std::unique_ptr<Q4M5File> mtp_checkpoint;
    std::unique_ptr<Q4M5File> dflash2_checkpoint;
    Metal4Runtime rt;
    Arena weights, mtp_weights, shared_weights, decode_work, decode_staging;
    SamplingTracker sampling;
    std::vector<BufferHandle> wrapped_weights;
    ModelCache model_cache{};
    MtpCache mtp_cache{};
    DFlash2Cache dflash2_cache{};
    std::unique_ptr<engram::EngramStreamer> streamer;
    BufferSlice engram_slot0{};
    EventHandle engram_event{};
    std::uint64_t engram_event_value = 0;
    std::unique_ptr<Sequence> sequence;
    std::array<PrefixCheckpoint, 3> prefix_checkpoints{};
    PrefixCheckpoint lookup_checkpoint{};
    std::unique_ptr<FusedDecodePlan> fused_plan;
    std::unique_ptr<MtpPlan> mtp_plan;
    std::unique_ptr<DFlash2Plan> dflash2_plan;
    std::unique_ptr<SpecVerifyPlan> spec_plan;
    // Reusable batches retain bindings to these exact buffers, including the sampler mask.
    // Destroy batches before the sequence and sampler arenas.
    struct ParkedContext {
        explicit ParkedContext(Metal4Runtime& rt) : sampling(rt) {}
        SamplingTracker sampling;
        std::unique_ptr<Sequence> sequence;
        std::array<PrefixCheckpoint, 3> prefix_checkpoints{};
        PrefixCheckpoint lookup_checkpoint{};
        std::unique_ptr<FusedDecodePlan> fused_plan;
        std::unique_ptr<MtpPlan> mtp_plan;
        std::unique_ptr<DFlash2Plan> dflash2_plan;
        std::unique_ptr<SpecVerifyPlan> spec_plan;
        std::uint32_t capacity = 0, chunk = 0;
        void exchange(Impl& engine) noexcept {
            sampling.swap(engine.sampling);
            sequence.swap(engine.sequence);
            prefix_checkpoints.swap(engine.prefix_checkpoints);
            std::swap(lookup_checkpoint, engine.lookup_checkpoint);
            fused_plan.swap(engine.fused_plan);
            mtp_plan.swap(engine.mtp_plan);
            dflash2_plan.swap(engine.dflash2_plan);
            spec_plan.swap(engine.spec_plan);
            std::swap(capacity, engine.options.max_context_tokens);
            std::swap(chunk, engine.options.prefill_chunk_tokens);
        }
    };
    std::unique_ptr<ParkedContext> parked;
    bool norm_topk = true;
    bool interleaved_gate_up = false;
    bool loaded = false;
    std::uint64_t seed = 0;

    void unload() {
        loaded = false;
        // Release reusable batches FIRST before releasing any bound sequence/streamer/weight buffers!
        spec_plan.reset();
        dflash2_plan.reset();
        mtp_plan.reset();
        fused_plan.reset();
        engram_slot0 = {};
        for (auto& cp : prefix_checkpoints) cp = {};
        lookup_checkpoint = {};
        sequence.reset(); streamer.reset(); dflash2_cache = {}; mtp_cache = {}; model_cache = {};
        sampling.release();
        decode_staging.clear(); decode_work.clear();
        shared_weights.clear(); mtp_weights.clear(); weights.clear();
        while (!wrapped_weights.empty()) {
            rt.release_buffer(wrapped_weights.back());
            wrapped_weights.pop_back();
        }
        rt.commit_residency(false); // Retire removed allocations before a replacement checkpoint is allocated.
        dflash2_checkpoint.reset();
        mtp_checkpoint.reset();
        checkpoint.reset();
        interleaved_gate_up = false;
    }

    void build_fused_plan() {
        fused_plan.reset();
        if (!loaded || !sequence || !model_cache.all_q4) return;
        auto plan = std::make_unique<FusedDecodePlan>(rt);
        auto& mem = plan->arena;
        plan->step_state = mem.take(sizeof(DecodeStepState), "DecodeStepState", true);
        plan->streams = mem.elements(SH);
        plan->mixed = mem.elements(H);
        plan->inject = mem.elements(S);
        plan->low = mem.elements(R);
        plan->dummy = mem.take(16, "fused dummy", true);
        plan->stream_sq_backing = mem.take(512, "stream_sq ping-pong", true);
        plan->stream_sq[0] = sub_slice(plan->stream_sq_backing, 0, S * sizeof(float));
        plan->stream_sq[1] = sub_slice(plan->stream_sq_backing, 256, S * sizeof(float));
        // DeltaNet scratch
        plan->dn_convolved = mem.elements(DQKV);
        plan->dn_z = mem.elements(DV);
        plan->dn_a = mem.elements(DH);
        plan->dn_b = mem.elements(DH);
        plan->dn_out_half = mem.elements<Half>(DV);
        // QSA scratch
        const auto group_cap = ceil_div(options.max_context_tokens, indexer_compress_ratio);
        plan->qsa_qg = mem.elements(2 * Q);
        plan->qsa_k = mem.elements(KV);
        plan->qsa_v = mem.elements(KV);
        plan->qsa_iqk = mem.elements(indexer_qk_dim);
        plan->qsa_query = mem.elements<Half>(Q);
        plan->qsa_gate = mem.elements<Half>(Q);
        plan->qsa_idx_q = mem.elements<Half>(indexer_n_heads * indexer_head_dim);
        plan->qsa_idx_scores = mem.elements(group_cap);
        plan->qsa_selected = mem.elements<std::int32_t>(indexer_max_selected);
        plan->qsa_partial_o = mem.elements(std::uint64_t{num_attention_heads} * FusedDecodePlan::qsa_partitions * head_dim);
        plan->qsa_partial_ml = mem.elements(std::uint64_t{num_attention_heads} * FusedDecodePlan::qsa_partitions * 2);
        plan->qsa_out_half = mem.elements<Half>(Q);
        // Router + MoE scratch
        plan->router_logits = mem.elements(E);
        plan->ids = mem.elements<std::int32_t>(TopK);
        plan->probs = mem.elements(TopK);
        plan->moe_inter = mem.elements<Half>((TopK + 1) * std::max(I, SI));
        plan->moe_shared = mem.elements(1);
        // PLE scratch
        const auto engram_bytes = streamer ? streamer->staged_bytes() : std::uint64_t{page_bytes_per_token};
        plan->engram_local = mem.take(engram_bytes, "fused Engram local");
        plan->engram_slice = (streamer && engram_slot0.buffer.id) ? engram_slot0 : plan->engram_local;
        plan->ple_embed = mem.elements(ple_embed_dim);
        plan->ple_keys = mem.elements(SH);
        plan->ple_values = mem.elements(H);
        // Persistent LM Head + Safe Argmax scratch
        plan->lm_partial_vals = mem.elements(FusedDecodePlan::lm_groups);
        plan->lm_partial_idxs = mem.elements<std::uint32_t>(FusedDecodePlan::lm_groups);
        plan->lm_partial_has_nan = mem.elements<std::uint32_t>(FusedDecodePlan::lm_groups);
        plan->argmax_out = mem.elements<std::uint32_t>(2);
        if (dflash2_cache.loaded) plan->dflash2_taps = mem.elements(dflash2_fc_in_dim);

        const auto row_format = streamer ? streamer->header().row_format : DType::Q4_BLOCK32;
        const auto no_stage = [](Stage) {};
        try {
            rt.begin_reusable_batch("Qwen4 Batch A (Layer 0)");
            encode_fused_batch_a(rt, model_cache, *sequence, *plan, 0u, norm_topk, interleaved_gate_up, false, no_stage);
            plan->batch_a[0] = rt.finish_reusable_batch();

            rt.begin_reusable_batch("Qwen4 Batch B (Layers 1..39 + LM)");
            encode_fused_batch_b(rt, model_cache, *sequence, *plan, plan->engram_slice, row_format, 0u,
                                 options.max_context_tokens, norm_topk, interleaved_gate_up, false,
                                 options.q4_kv_cache, false, dflash2_cache.loaded, no_stage);
            plan->batch_b[0] = rt.finish_reusable_batch();
            plan->valid = true;
        } catch (...) {
            rt.cancel_batch();
            plan->release_batches();
            throw;
        }
        fused_plan = std::move(plan);
    }

    void ensure_mtp_plan() {
        if (mtp_plan || !mtp_cache.loaded || !sequence) return;
        auto plan = std::make_unique<MtpPlan>(rt);
        auto& mem = plan->arena;
        plan->step_state = mem.take(sizeof(DecodeStepState), "MTP DecodeStepState", true);
        plan->embed_in = mem.elements(std::uint64_t{max_spec_m} * H);
        plan->h_in = mem.elements(SH);
        plan->h_batch_in = mem.elements(std::uint64_t{max_spec_m} * SH);
        plan->e_norm = mem.elements(std::uint64_t{max_spec_m} * H);
        plan->h_norm = mem.elements(std::uint64_t{max_spec_m} * SH);
        plan->streams = mem.elements(std::uint64_t{max_spec_m} * SH);
        plan->mixed = mem.elements(std::uint64_t{max_spec_m} * H);
        plan->inject = mem.elements(S);
        plan->low = mem.elements(std::uint64_t{max_spec_m} * R);
        plan->dummy = mem.take(16, "MTP dummy", true);
        plan->stream_sq_backing = mem.take(512, "MTP stream_sq", true);
        plan->stream_sq[0] = sub_slice(plan->stream_sq_backing, 0, max_spec_m * S * sizeof(float));
        plan->stream_sq[1] = sub_slice(plan->stream_sq_backing, 256, max_spec_m * S * sizeof(float));
        const auto group_cap = ceil_div(options.max_context_tokens, indexer_compress_ratio);
        plan->qsa_qg = mem.elements(std::uint64_t{max_spec_m} * 2 * Q);
        plan->qsa_k = mem.elements(std::uint64_t{max_spec_m} * KV);
        plan->qsa_v = mem.elements(std::uint64_t{max_spec_m} * KV);
        plan->qsa_iqk = mem.elements(std::uint64_t{max_spec_m} * indexer_qk_dim);
        plan->qsa_query = mem.elements<Half>(std::uint64_t{max_spec_m} * Q);
        plan->qsa_gate = mem.elements<Half>(std::uint64_t{max_spec_m} * Q);
        plan->qsa_idx_q = mem.elements<Half>(std::uint64_t{max_spec_m} * indexer_n_heads * indexer_head_dim);
        plan->qsa_raw_backup = mem.elements<Half>(std::uint64_t{indexer_compress_ratio + max_spec_m} * qsa_raw_slot_elems);
        plan->qsa_idx_scores = mem.elements(group_cap);
        plan->qsa_selected = mem.elements<std::int32_t>(indexer_max_selected);
        plan->qsa_partial_o = mem.elements(std::uint64_t{num_attention_heads} * MtpPlan::qsa_partitions * head_dim);
        plan->qsa_partial_ml = mem.elements(std::uint64_t{num_attention_heads} * MtpPlan::qsa_partitions * 2);
        plan->qsa_out_half = mem.elements<Half>(Q);
        plan->router_logits = mem.elements(E);
        plan->ids = mem.elements<std::int32_t>(TopK);
        plan->probs = mem.elements(TopK);
        plan->moe_inter = mem.elements<Half>((TopK + 1) * std::max(I, SI));
        plan->moe_shared = mem.elements(1);
        plan->lm_partial_vals = mem.elements(MtpPlan::lm_groups);
        plan->lm_partial_idxs = mem.elements<std::uint32_t>(MtpPlan::lm_groups);
        plan->lm_partial_has_nan = mem.elements<std::uint32_t>(MtpPlan::lm_groups);
        plan->argmax_out = mem.elements<std::uint32_t>(2);
        mtp_plan = std::move(plan);
    }

    void ensure_mtp_shortlist(std::uint32_t requested_size) {
        ensure_mtp_plan();
        auto& mp = *mtp_plan;
        const std::uint32_t target = (requested_size == 0 || requested_size >= V) ? 0u : requested_size;
        if (target == 0) {
            mp.shortlist_len = 0;
            mp.shortlist_valid = true;
            return;
        }
        if (mp.shortlist_valid && mp.shortlist_len == target) return;
        if (target > mp.shortlist_capacity) {
            mp.release_batches();
            mp.shortlist_ids = mp.arena.elements<std::uint32_t>(target);
            mp.shortlist_capacity = target;
        }
        std::vector<std::uint32_t> ids;
        ids.reserve(target);
        std::vector<std::uint8_t> seen(V, 0);
        const auto add_id = [&](std::uint32_t id) {
            if (id < V && !seen[id] && ids.size() < target) {
                seen[id] = 1;
                ids.push_back(id);
            }
        };
        // Always include stop tokens and all prompt/history tokens, then lowest frequent BPE IDs.
        add_id(eos_token_id);
        add_id(248046u);
        if (sequence) {
            for (const TokenId tok : sequence->tokens) add_id(tok);
        }
        for (std::uint32_t id = 0; id < V && ids.size() < target; ++id) add_id(id);
        std::memcpy(mapped<std::uint32_t>(rt, mp.shortlist_ids), ids.data(), ids.size() * sizeof(std::uint32_t));
        mp.shortlist_len = target;
        mp.shortlist_valid = true;
    }

    std::optional<double> sync_mtp_kv_only(std::span<const TokenId> next_tokens, BufferSlice trunk_h_gpu,
                                           std::uint32_t start_pos) {
        if (!mtp_cache.loaded || !sequence || next_tokens.empty()) return 0.0;
        ensure_mtp_plan();
        auto& s = *sequence;
        auto& mp = *mtp_plan;
        const auto count = static_cast<std::uint32_t>(next_tokens.size());
        if (start_pos + count > options.max_context_tokens)
            throw std::runtime_error("MTP KV sync exceeds max_context_tokens");
        if (count <= max_spec_m) {
            write_embed_rows(model_cache, next_tokens, mapped<float>(rt, mp.embed_in));
            const auto h_bytes = std::uint64_t{count} * SH * sizeof(float);
            std::memcpy(mapped<float>(rt, mp.h_batch_in), mapped<const float>(rt, trunk_h_gpu), h_bytes);
            Batch batch(rt, "MTP KV sync", ResidencyGroup::mtp);
            encode_mtp_kv_sync_chunk(rt, model_cache.pipes, mtp_cache, s, mp, mp.embed_in,
                                     sub_slice(mp.h_batch_in, 0, h_bytes),
                                     count, start_pos, options.max_context_tokens, options.q4_kv_cache, false);
            const auto timing = batch.finish();
            s.mtp_pos = start_pos + count;
            return timing.gpu_ms;
        }
        Arena tmp(rt, false, ResidencyGroup::mtp);
        const auto embed_all = tmp.elements(std::uint64_t{count} * H);
        const auto h_all = tmp.elements(std::uint64_t{count} * SH);
        write_embed_rows(model_cache, next_tokens, mapped<float>(rt, embed_all));
        std::memcpy(mapped<float>(rt, h_all), mapped<const float>(rt, trunk_h_gpu),
                    std::uint64_t{count} * SH * sizeof(float));
        Batch batch(rt, "MTP KV prefill sync", ResidencyGroup::mtp);
        for (std::uint32_t off = 0; off < count; off += max_spec_m) {
            const auto m = std::min<std::uint32_t>(max_spec_m, count - off);
            encode_mtp_kv_sync_chunk(rt, model_cache.pipes, mtp_cache, s, mp,
                                     sub_slice(embed_all, std::uint64_t{off} * H * sizeof(float), std::uint64_t{m} * H * sizeof(float)),
                                     sub_slice(h_all, std::uint64_t{off} * SH * sizeof(float), std::uint64_t{m} * SH * sizeof(float)),
                                     m, start_pos + off, options.max_context_tokens, options.q4_kv_cache, off + m < count);
        }
        const auto timing = batch.finish();
        s.mtp_pos = start_pos + count;
        return timing.gpu_ms;
    }

    BufferSlice screen_scratch() {
        auto& scores = sequence->screen_scores;
        if (!scores.buffer.id)
            scores = sequence->arena.elements(std::uint64_t{dflash2_block_size - 1u} * V);
        return scores;
    }

    void ensure_dflash2_plan() {
        if (dflash2_plan || !dflash2_cache.loaded || !sequence) return;
        auto plan = std::make_unique<DFlash2Plan>(rt);
        auto& mem = plan->arena;
        constexpr std::uint64_t max_c = max_spec_m;
        constexpr std::uint64_t max_l = dflash2_block_size;
        constexpr std::uint64_t kv_dim = dflash2_num_kv_heads * dflash2_head_dim;
        constexpr std::uint64_t max_k_drafts = dflash2_block_size - 1u;
        plan->target_proj = mem.elements(max_c * H);
        if (dflash2_cache.ane_context)
            plan->ane_context_kv = mem.elements(AneDraftContext::tile * AneDraftContext::parts * AneDraftContext::kv_dim);
        plan->h_buf = mem.elements(max_l * H);
        plan->h_norm = mem.elements(max_l * H);
        plan->h_conv = mem.elements(max_l * H);
        plan->dyn_buf = mem.elements(max_l * dflash2_conv_proj_out);
        plan->q_buf = mem.elements(max_l * dflash2_num_q_heads * dflash2_head_dim);
        plan->k_ctx = mem.elements(max_c * kv_dim);
        plan->v_ctx = mem.elements(max_c * kv_dim);
        plan->k_noise_f32 = mem.elements(max_l * kv_dim);
        plan->v_noise_f32 = mem.elements(max_l * kv_dim);
        plan->k_noise = mem.elements(max_l * kv_dim);
        plan->v_noise = mem.elements(max_l * kv_dim);
        plan->attn_out = mem.elements(max_l * dflash2_num_q_heads * dflash2_head_dim);
        plan->attn_partial_o = mem.elements(
            std::uint64_t{DFlash2Plan::splitkv_parts} * max_l * dflash2_num_q_heads * dflash2_head_dim);
        plan->attn_partial_ml = mem.elements(
            std::uint64_t{DFlash2Plan::splitkv_parts} * max_l * dflash2_num_q_heads * 2u);
        plan->o_out = mem.elements(max_l * H);
        plan->mlp_inter = mem.elements(max_l * dflash2_intermediate_size);
        plan->mlp_down = mem.elements(max_l * H);
        plan->out_norm = mem.elements(max_l * H);
        plan->proj_h = mem.elements(max_k_drafts * dflash2_selector_rank);
        plan->topk_partial_vals = mem.elements(
            std::uint64_t{DFlash2Plan::topk_groups_full} * max_k_drafts * dflash2_selector_top_k);
        plan->topk_partial_ids = mem.elements<std::uint32_t>(
            std::uint64_t{DFlash2Plan::topk_groups_full} * max_k_drafts * dflash2_selector_top_k);
        plan->topk_out_vals = mem.elements(max_k_drafts * dflash2_selector_top_k);
        plan->topk_out_ids = mem.elements<std::uint32_t>(max_k_drafts * dflash2_selector_top_k);
        plan->dummy = mem.take(16, "DFlash2 dummy", true);
        if (dflash2_cache.screen.basis.buffer.id) {
            using W = DraftScreenWeights;
            plan->screen.projected = mem.elements(max_k_drafts * W::rank);
            plan->screen.scores = screen_scratch();
            plan->screen.rms = mem.elements(max_k_drafts);
            plan->screen.candidates = mem.elements<TokenId>(max_k_drafts * W::partitions * W::picks);
            plan->screen.ordered_vals = mem.elements(max_k_drafts * W::merge_groups * dflash2_selector_top_k);
            plan->screen.ordered_ids = mem.elements<TokenId>(max_k_drafts * W::merge_groups * dflash2_selector_top_k);
        }
        dflash2_plan = std::move(plan);
    }

    void ensure_dflash2_shortlist(std::uint32_t requested_size) {
        ensure_dflash2_plan();
        auto& dp = *dflash2_plan;
        const std::uint32_t target = (requested_size == 0 || requested_size >= V) ? 0u : requested_size;
        if (target == 0u) {
            dp.shortlist_len = 0;
            dp.shortlist_valid = true;
            return;
        }
        if (dp.shortlist_valid && dp.shortlist_len == target) return;
        if (target > dp.shortlist_capacity) {
            // A cached draft may still reference the smaller shortlist allocation.
            dp.release_drafts();
            dp.shortlist_ids = dp.arena.elements<std::uint32_t>(target);
            dp.shortlist_capacity = target;
        }
        constexpr std::array<std::uint32_t, 2> stops{eos_token_id, 248046u};
        const auto ids = draft_shortlist::build(target, V, stops, sequence->tokens, dflash2_cache.shortlist_prior);
        std::memcpy(mapped<std::uint32_t>(rt, dp.shortlist_ids), ids.data(), ids.size() * sizeof(std::uint32_t));
        dp.shortlist_len = target;
        dp.shortlist_valid = true;
    }

    bool use_ane_draft_context(std::uint32_t count) const {
        return dflash2_cache.ane_context && count >= options.ane_draft_min_rows;
    }

    void project_draft_context(BufferSlice taps, std::uint32_t rows) {
        dflash2_plan->pending_projected_rows = 0;
        dflash2_cache.ane_context->project(
            {mapped<const float>(rt, taps), std::size_t{rows} * dflash2_fc_in_dim}, rows,
            {mapped<float>(rt, dflash2_plan->ane_context_kv), std::size_t{rows} * AneDraftContext::parts * AneDraftContext::kv_dim});
    }

    std::optional<double> fill_dflash2_kv(BufferSlice taps_src, std::uint32_t count, std::uint32_t start_pos,
                                          bool src_in_mtp_group = false) {
        if (!dflash2_cache.loaded || !sequence || count == 0u) return 0.0;
        ensure_dflash2_plan();
        auto& s = *sequence;
        auto& dp = *dflash2_plan;
        if (use_ane_draft_context(count)) {
            std::optional<double> total = 0.0;
            for (std::uint32_t off = 0; off < count; off += AneDraftContext::tile) {
                const auto rows = std::min(count - off, AneDraftContext::tile);
                constexpr auto pitch = std::uint64_t{dflash2_fc_in_dim} * sizeof(float);
                project_draft_context(sub_slice(taps_src, off * pitch, rows * pitch), rows);
                Batch batch(rt, "DFlash2 ANE context KV fill", ResidencyGroup::mtp);
                encode_dflash2_projected_kv(rt, model_cache.pipes, dflash2_cache, s, dp.ane_context_kv,
                                            rows, rows, start_pos + off, false);
                const auto timing = batch.finish();
                if (total && timing.gpu_ms) *total += *timing.gpu_ms;
                else total.reset();
            }
            return total;
        }
        const bool can_read_directly = src_in_mtp_group || rt.unified_residency();
        if (count <= max_spec_m && can_read_directly) {
            Batch batch(rt, "DFlash2 KV fill (small)", ResidencyGroup::mtp);
            encode_dflash2_prefill_kv_chunk(rt, model_cache.pipes, dflash2_cache, s,
                                            taps_src, dp.target_proj, dp.k_ctx, dp.v_ctx,
                                            count, start_pos, false);
            return batch.finish().gpu_ms;
        }
        constexpr std::uint32_t max_chunk = 512u;
        constexpr std::uint64_t kv_dim = dflash2_num_kv_heads * dflash2_head_dim;
        const std::uint32_t chunk_cap = std::min(count, max_chunk);
        Arena tmp(rt, false, ResidencyGroup::mtp);
        const auto target_proj = tmp.elements(std::uint64_t{chunk_cap} * H);
        const auto k_ctx = tmp.elements(std::uint64_t{chunk_cap} * kv_dim);
        const auto v_ctx = tmp.elements(std::uint64_t{chunk_cap} * kv_dim);
        BufferSlice taps_copy{};
        if (!can_read_directly) taps_copy = tmp.elements(std::uint64_t{chunk_cap} * dflash2_fc_in_dim);
        double total_gpu = 0.0;
        bool has_gpu = true;
        for (std::uint32_t off = 0; off < count; off += chunk_cap) {
            const std::uint32_t c = std::min(chunk_cap, count - off);
            const auto row_bytes = std::uint64_t{c} * dflash2_fc_in_dim * sizeof(float);
            const auto src_sub = sub_slice(taps_src, std::uint64_t{off} * dflash2_fc_in_dim * sizeof(float), row_bytes);
            BufferSlice in_slice = src_sub;
            if (!can_read_directly) {
                std::memcpy(mapped<float>(rt, taps_copy), mapped<const float>(rt, src_sub), row_bytes);
                in_slice = sub_slice(taps_copy, 0, row_bytes);
            }
            Batch batch(rt, "DFlash2 KV prefill chunk", ResidencyGroup::mtp);
            encode_dflash2_prefill_kv_chunk(rt, model_cache.pipes, dflash2_cache, s,
                                            in_slice, target_proj, k_ctx, v_ctx,
                                            c, start_pos + off, false);
            const auto t = batch.finish();
            if (t.gpu_ms) total_gpu += *t.gpu_ms;
            else has_gpu = false;
        }
        return has_gpu ? std::optional<double>(total_gpu) : std::nullopt;
    }

    // A pending ANE result borrows the verifier's raw taps until the next
    // draft consumes it. The sequence and both plans park and resume together.
    // Only a mode change or continuation needs a private copy before reuse.
    bool borrowed_draft_taps() const noexcept {
        return dflash2_plan && dflash2_plan->pending_projected_rows != 0;
    }

    void materialize_draft_taps() {
        if (!borrowed_draft_taps()) return;
        auto& s = *sequence;
        std::memcpy(mapped<float>(rt, s.dflash2_pending_taps), mapped<const float>(rt, spec_plan->dflash2_taps),
                    std::size_t{s.dflash2_pending_count} * dflash2_fc_in_dim * sizeof(float));
        dflash2_plan->pending_projected_rows = 0;
    }

    std::optional<double> append_dflash2_pending_taps(BufferSlice taps_src, std::uint32_t count) {
        if (!dflash2_cache.loaded || !sequence || count == 0u) return 0.0;
        materialize_draft_taps();
        auto& s = *sequence;
        std::optional<double> gpu_ms = 0.0;
        if (s.dflash2_pending_count + count > max_spec_m) {
            if (s.dflash2_pending_count > 0u) {
                const auto pending_bytes = std::uint64_t{s.dflash2_pending_count} * dflash2_fc_in_dim * sizeof(float);
                gpu_ms = fill_dflash2_kv(sub_slice(s.dflash2_pending_taps, 0, pending_bytes),
                                         s.dflash2_pending_count, s.dflash2_kv_pos, true);
                s.dflash2_kv_pos += s.dflash2_pending_count;
                s.dflash2_pending_count = 0;
            }
            if (count > max_spec_m) {
                const auto g2 = fill_dflash2_kv(taps_src, count, s.dflash2_kv_pos, false);
                if (gpu_ms && g2) *gpu_ms += *g2;
                else gpu_ms.reset();
                s.dflash2_kv_pos += count;
                return gpu_ms;
            }
        }
        const auto dst_off = std::size_t{s.dflash2_pending_count} * dflash2_fc_in_dim;
        std::memcpy(mapped<float>(rt, s.dflash2_pending_taps) + dst_off,
                    mapped<const float>(rt, taps_src),
                    std::size_t{count} * dflash2_fc_in_dim * sizeof(float));
        s.dflash2_pending_count += count;
        return gpu_ms;
    }

    void ensure_spec_state() {
        if (!sequence) throw std::logic_error("no active sequence");
        auto& s = *sequence;
        if (!s.spec_allocated) {
            for (std::size_t i = 0; i < num_hidden_layers; ++i) {
                auto& l = s.layers[i];
                if (layer_types[i] == LayerType::linear_attention) {
                    l.recurrent_alt = s.arena.elements(DH * DKD * DVD, true);
                    l.conv_backup = s.arena.elements<Half>(DQKV * C, true);
                    l.verify_convolved = s.arena.elements(std::uint64_t{max_spec_m} * DQKV);
                    l.verify_a = s.arena.elements(std::uint64_t{max_spec_m} * DH);
                    l.verify_b = s.arena.elements(std::uint64_t{max_spec_m} * DH);
                    l.verify_qkv_raw = s.arena.elements<Half>(std::uint64_t{max_spec_m} * DQKV);
                } else {
                    l.raw_keys_backup = s.arena.elements<Half>(
                        std::uint64_t{indexer_compress_ratio + max_spec_m} * qsa_raw_slot_elems, true);
                }
            }
            s.ple_history_backup = s.arena.elements(SH * ple_conv_history, true);
            s.spec_allocated = true;
        }
        if (!spec_plan && model_cache.all_q4) {
            auto plan = std::make_unique<SpecVerifyPlan>(rt);
            plan->matrix_delta_verify = options.matrix_delta_verify;
            plan->consistent_verify = options.consistent_verify;
            auto& mem = plan->arena;
            plan->step_state = mem.take(sizeof(DecodeStepState), "Spec DecodeStepState", true);
            plan->dense_qsa_params = mem.take(sizeof(QSAParams), "verifier QSA parameters", true);
            if (options.q4_kv_cache && model_cache.pipes.has_mpp) {
                static_assert(indexer_compress_ratio == 4u && indexer_group_budget + 1u == qsa_union_groups_per_row);
                constexpr auto tiles = ceil_div(max_spec_m, qsa_union_rows);
                plan->qsa_union_keys = mem.elements<std::uint32_t>(tiles * qsa_union_rows * qsa_union_groups_per_row);
                plan->qsa_union_counts = mem.elements<std::uint32_t>(tiles);
            }
            plan->streams = mem.elements(std::uint64_t{max_spec_m} * SH);
            plan->mixed = mem.elements(std::uint64_t{max_spec_m} * H, true);
            plan->inject = mem.elements(std::uint64_t{max_spec_m} * S);
            plan->low = mem.elements(std::uint64_t{max_spec_m} * R);
            plan->dummy = mem.take(16, "spec dummy", true);
            plan->stream_sq_backing = mem.take(512, "spec stream_sq ping-pong", true);
            plan->stream_sq[0] = sub_slice(plan->stream_sq_backing, 0, max_spec_m * S * sizeof(float));
            plan->stream_sq[1] = sub_slice(plan->stream_sq_backing, 256, max_spec_m * S * sizeof(float));
            plan->dn_z = mem.elements(std::uint64_t{max_spec_m} * DV);
            plan->dn_out_half = mem.elements<Half>(std::uint64_t{max_spec_m} * DV);
            const auto group_cap = ceil_div(options.max_context_tokens, indexer_compress_ratio);
            plan->qsa_qg = mem.elements(std::uint64_t{max_spec_m} * 2 * Q);
            plan->qsa_k = mem.elements(std::uint64_t{max_spec_m} * KV);
            plan->qsa_v = mem.elements(std::uint64_t{max_spec_m} * KV);
            plan->qsa_iqk = mem.elements(std::uint64_t{max_spec_m} * indexer_qk_dim);
            plan->qsa_query = mem.elements<Half>(std::uint64_t{max_spec_m} * Q);
            plan->qsa_gate = mem.elements<Half>(std::uint64_t{max_spec_m} * Q);
            plan->qsa_idx_q = mem.elements<Half>(std::uint64_t{max_spec_m} * indexer_n_heads * indexer_head_dim);
            // The draft has finished before target verification. All attention
            // layers finish before an optional target screen uses these bytes.
            const auto index_bytes = std::uint64_t{max_spec_m} * group_cap * sizeof(float);
            const auto scores = dflash2_cache.screen.basis.buffer.id ? screen_scratch() : BufferSlice{};
            plan->qsa_idx_scores = scores.size_bytes >= index_bytes
                ? sub_slice(scores, 0, index_bytes) : mem.take(index_bytes, "QSA index scores");
            plan->qsa_selected = mem.elements<std::int32_t>(std::uint64_t{max_spec_m} * indexer_max_selected);
            plan->qsa_partial_o = mem.elements(
                std::uint64_t{max_spec_m} * num_attention_heads * SpecVerifyPlan::qsa_partitions * head_dim);
            plan->qsa_partial_ml = mem.elements(
                std::uint64_t{max_spec_m} * num_attention_heads * SpecVerifyPlan::qsa_partitions * 2);
            plan->qsa_out_half = mem.elements<Half>(std::uint64_t{max_spec_m} * Q);
            plan->moe_logits = mem.elements(std::uint64_t{max_spec_m} * E);
            plan->moe_topk_idx = mem.elements<std::int32_t>(std::uint64_t{max_spec_m} * TopK);
            plan->moe_topk_w = mem.elements(std::uint64_t{max_spec_m} * TopK);
            plan->moe_unique_count = mem.elements<std::uint32_t>(1);
            plan->moe_unique_ids = mem.elements<std::uint32_t>(max_spec_unique_experts);
            plan->moe_unique_mask = mem.elements<std::uint32_t>(max_spec_unique_experts);
            plan->moe_unique_slot_map = mem.elements<std::int32_t>(max_spec_unique_experts * max_spec_m);
            plan->moe_indirect_args = mem.elements<std::uint32_t>(3);
            plan->moe_inter = mem.elements<Half>(std::uint64_t{max_spec_m} * (TopK + 1) * std::max(I, SI));
            plan->moe_shared = mem.elements(max_spec_m);
            const auto engram_bytes_tok = streamer ? streamer->staged_bytes() : std::uint64_t{page_bytes_per_token};
            plan->engram_local = mem.take(std::uint64_t{max_spec_m} * engram_bytes_tok, "spec Engram local");
            plan->ple_embed = mem.elements(std::uint64_t{max_spec_m} * ple_embed_dim);
            plan->ple_keys = mem.elements(std::uint64_t{max_spec_m} * SH);
            plan->ple_values = mem.elements(std::uint64_t{max_spec_m} * H);
            plan->lm_partial_vals = mem.elements(std::uint64_t{max_spec_m} * SpecVerifyPlan::lm_groups);
            plan->lm_partial_idxs = mem.elements<std::uint32_t>(std::uint64_t{max_spec_m} * SpecVerifyPlan::lm_groups);
            plan->lm_partial_has_nan = mem.elements<std::uint32_t>(std::uint64_t{max_spec_m} * SpecVerifyPlan::lm_groups);
            plan->argmax_out = mem.elements<std::uint32_t>(std::uint64_t{max_spec_m} * 2);
            if (dflash2_cache.loaded) plan->dflash2_taps = mem.elements(std::uint64_t{max_spec_m} * dflash2_fc_in_dim);
            if (options.approx_target_screen) {
                plan->head_screen = dflash2_cache.screen;
                plan->head_scores = scores;
            }
            spec_plan = std::move(plan);
        }
        rt.commit_residency(false);
    }

    SpecVerifyPlan::BatchSlot& ensure_spec_batch_slot(std::uint32_t M, std::uint32_t bank,
                                                      bool need_qsa_topk, bool sampled = false, bool early_context = false) {
        auto& plan = *spec_plan;
        const auto pos = sequence->tokens.size();
        const auto key_count = pos + M;
        const bool partitioned_mpp = !plan.consistent_verify && options.q4_kv_cache && !need_qsa_topk &&
                                     M >= 5 && key_count >= 512 && model_cache.pipes.has_mpp;
        auto path = partitioned_mpp ? SpecQsaPath::partitioned_mpp : SpecQsaPath::split;
        if (options.q4_kv_cache && !need_qsa_topk && M >= 3 && key_count <= qsa_query_pair_cache_tokens) {
            const bool extra_group = M % 2u == 0 && qsa_query_pair_starts_with_single(static_cast<std::uint32_t>(pos), M);
            if (key_count <= qsa_short_cache_tokens)
                path = extra_group ? SpecQsaPath::shifted_queries : SpecQsaPath::paired_queries;
            else
                path = extra_group ? SpecQsaPath::wide_shifted_queries : SpecQsaPath::wide_paired_queries;
        }
        auto& batch_a = plan.batch_a[M - 2][bank];
        auto& slot = plan.slots[M - 2][bank + SpecVerifyPlan::state_banks * static_cast<std::size_t>(path)];
        const auto row_format = streamer ? streamer->header().row_format : DType::Q4_BLOCK32;
        if (!slot.bound_engram.buffer.id) {
            const auto bytes_tok = streamer ? streamer->staged_bytes() : std::uint64_t{page_bytes_per_token};
            if (streamer && engram_slot0.buffer.id && M <= options.engram.tokens_per_slot) {
                slot.bound_engram = BufferSlice{engram_slot0.buffer, 0, std::uint64_t{M} * bytes_tok};
            } else {
                slot.bound_engram = sub_slice(plan.engram_local, 0, std::uint64_t{M} * bytes_tok);
            }
        }
        const auto begin = [&](std::string_view label) {
#ifdef QWEN4_HOST_TIMING
            ++host_timing::request.slot_builds;
#endif
            rt.begin_reusable_batch(label);
        };
        try {
            if (!batch_a.id) {
                begin("Qwen4 Spec Batch A (Layer 0)");
                encode_spec_batch_a(rt, model_cache, *sequence, plan, M, bank, norm_topk, interleaved_gate_up);
                batch_a = rt.finish_reusable_batch();
            }
            if (early_context) {
                const auto key = std::size_t{need_qsa_topk};
                constexpr auto after_taps = dflash2_tap_layers.back() + 1;
                if (!slot.early_context[key].id) {
                    begin("Qwen4 verifier through DFlash2 taps");
                    encode_spec_batch_b(rt, model_cache, *sequence, plan, slot.bound_engram, row_format,
                                        M, bank, options.max_context_tokens, norm_topk, interleaved_gate_up,
                                        need_qsa_topk, options.q4_kv_cache, path, true, {}, 1u, after_taps);
                    slot.early_context[key] = rt.finish_reusable_batch();
                }
                if (!slot.after_context[key].id) {
                    begin("Qwen4 verifier after DFlash2 taps");
                    encode_spec_batch_b(rt, model_cache, *sequence, plan, slot.bound_engram, row_format,
                                        M, bank, options.max_context_tokens, norm_topk, interleaved_gate_up,
                                        need_qsa_topk, options.q4_kv_cache, path, false, {},
                                        after_taps, num_hidden_layers);
                    slot.after_context[key] = rt.finish_reusable_batch();
                }
                return slot;
            }
            if (sampled) {
                sampling.ensure_buffers(rt);
                plan.ensure_topk_buffers();
                if (!need_qsa_topk && !slot.batch_b_sample.id) {
                    begin("Qwen4 Spec Batch B Sample (Layers 1..39 + TopK)");
                    encode_spec_batch_b(rt, model_cache, *sequence, plan, slot.bound_engram, row_format,
                                        M, bank, options.max_context_tokens, norm_topk, interleaved_gate_up, false,
                                        options.q4_kv_cache, path, dflash2_cache.loaded, sampling.token_seen_buf);
                    slot.batch_b_sample = rt.finish_reusable_batch();
                }
                if (need_qsa_topk && !slot.batch_b_long_sample.id) {
                    begin("Qwen4 Spec Batch B Long-Ctx Sample (Layers 1..39 + TopK)");
                    encode_spec_batch_b(rt, model_cache, *sequence, plan, slot.bound_engram, row_format,
                                        M, bank, options.max_context_tokens, norm_topk, interleaved_gate_up, true,
                                        options.q4_kv_cache, path, dflash2_cache.loaded, sampling.token_seen_buf);
                    slot.batch_b_long_sample = rt.finish_reusable_batch();
                }
            } else {
                if (!need_qsa_topk && !slot.batch_b.id) {
                    begin("Qwen4 Spec Batch B (Layers 1..39 + LM)");
                    encode_spec_batch_b(rt, model_cache, *sequence, plan, slot.bound_engram, row_format,
                                        M, bank, options.max_context_tokens, norm_topk, interleaved_gate_up, false,
                                        options.q4_kv_cache, path, dflash2_cache.loaded);
                    slot.batch_b = rt.finish_reusable_batch();
                }
                if (need_qsa_topk && !slot.batch_b_long.id) {
                    begin("Qwen4 Spec Batch B Long-Ctx (Layers 1..39 + LM)");
                    encode_spec_batch_b(rt, model_cache, *sequence, plan, slot.bound_engram, row_format,
                                        M, bank, options.max_context_tokens, norm_topk, interleaved_gate_up, true,
                                        options.q4_kv_cache, path, dflash2_cache.loaded);
                    slot.batch_b_long = rt.finish_reusable_batch();
                }
            }
        } catch (...) {
            rt.cancel_batch();
            throw;
        }
        return slot;
    }

    bool can_reuse_verifier() const {
        // The checkpoint, KV layout, Engram binding and execution options
        // are fixed for this sequence. A parked context owns different arenas.
        if (!loaded || parked || !sequence || !sequence->valid || !sequence->spec_allocated ||
            !dflash2_cache.loaded || mtp_cache.loaded || !spec_plan || sampling.opts.active() ||
            spec_plan->topk_params.buffer.id) return false;
#ifdef QWEN4_HOST_TIMING
        if (host_timing::force_cold_prefill || std::getenv("QWEN4_PROFILE_COLD_PREFILL")) return false;
#endif
        // Keep enough headroom for the full configured chunk (including
        // later appends), transient allocation rounding and command storage.
        const auto budget = rt.device_info().recommended_working_set_bytes;
        const auto allocated = rt.current_allocated_bytes();
        const auto reserve = prefill_work_bytes(rt, options) + (32ull << 20);
        return allocated < budget && reserve <= budget - allocated;
    }

    void reset(bool fresh_prefill = false) {
        const bool reuse = fresh_prefill && can_reuse_verifier();
#ifdef QWEN4_HOST_TIMING
        if (fresh_prefill) host_timing::reused_verifier = reuse;
#endif
        for (auto& cp : prefix_checkpoints) cp.valid = false;
        lookup_checkpoint.valid = false;
        if (!reuse) spec_plan.reset();
        // Draft shortlist allocations and pending ANE projections are
        // request-local. Verifier commands never bind those buffers.
        dflash2_plan.reset();
        mtp_plan.reset();
        fused_plan.reset();
        sampling.reset_history(rt, true);
        if (!loaded) { sequence.reset(); return; }
        if (reuse) {
            sequence->restart_dflash2();
            rt.commit_residency(false);
            return;
        }
        if (sequence) { sequence.reset(); rt.commit_residency(); }
        auto s = std::make_unique<Sequence>(rt);
        const auto cap = options.max_context_tokens;
        for (std::size_t i = 0; i < num_hidden_layers; ++i) {
            auto& l = s->layers[i];
            if (layer_types[i] == LayerType::linear_attention) {
                l.conv = s->arena.elements<Half>(DQKV * C, true);
                l.recurrent = s->arena.elements(DH * DKD * DVD, true);
            } else {
                l = qsa_state(s->arena, cap, options.q4_kv_cache);
            }
        }
        s->ple_history = s->arena.elements(SH * ple_conv_history, true);
        if (mtp_cache.loaded) {
            s->mtp_qsa = qsa_state(s->mtp_arena, cap, options.q4_kv_cache);
            s->last_trunk_h = s->mtp_arena.elements(SH, true);
        }
        if (dflash2_cache.loaded) {
            constexpr std::uint64_t kv_elems =
                std::uint64_t{dflash2_sliding_window} * dflash2_num_kv_heads * dflash2_head_dim;
            for (std::uint32_t l = 0; l < dflash2_num_layers; ++l) {
                s->dflash2_k_cache[l] = s->mtp_arena.elements(kv_elems, true);
                s->dflash2_v_cache[l] = s->mtp_arena.elements(kv_elems, true);
            }
            s->dflash2_pending_taps = s->mtp_arena.elements(std::uint64_t{max_spec_m} * dflash2_fc_in_dim, true);
        }
        sequence = std::move(s);
        if (model_cache.all_q4 && !mtp_cache.loaded && !dflash2_cache.loaded) build_fused_plan();
        rt.commit_residency(false);
    }

    DecodeResult forward_fused_q4_m1(TokenId token, bool greedy_only, StageProfile* profile);
    DecodeResult forward(std::span<const TokenId> input, bool logits, std::span<const TokenId> mtp_next_tokens = {},
                         Arena* shared_prefill_work = nullptr, engram::PrefetchTicket* pipelined_ticket = nullptr,
                         std::span<const TokenId> next_chunk_tokens = {},
                         std::uint32_t dflash2_keep_from = ~0u, std::vector<TokenId>* row_predictions = nullptr);
    DecodeResult append_tokens(std::span<const TokenId> tokens, std::vector<TokenId>* row_predictions,
                               const std::function<void(std::size_t)>& after_chunk = {}, std::uint32_t chunk_limit = 0);
    void save_state(PrefixCheckpoint& cp, std::span<const float> next_logits);
    void restore_state(const PrefixCheckpoint& cp);
    std::optional<SpeculativeStepResult> verify_prompt_copy(TokenId current, const SpeculativeOptions& spec);
    SpeculativeStepResult decode_speculative_internal(
        TokenId current_token, const SpeculativeOptions& spec,
        TokenId* first_draft_out = nullptr, std::vector<float>* logits_out = nullptr,
        std::span<const TokenId> prompt_drafts = {});
    VerifyReport verify(const VerifyOptions& opts);
};

Qwen4Engine::Qwen4Engine(const EngineOptions& options) : impl_(std::make_unique<Impl>(options)) {}
Qwen4Engine::~Qwen4Engine() = default;

void Qwen4Engine::load_checkpoint(const CheckpointFiles& files) {
    auto& p = *impl_;
    if (p.parked) throw std::logic_error("cannot replace weights during a temporary request");
    auto checkpoint = std::make_unique<Q4M5File>(files.q4m5);
    const auto& file = *checkpoint;
    const auto specs = weight_specs();
    const auto page = static_cast<std::uint64_t>(::getpagesize());
    std::unordered_map<std::string, DType> types;
    for (const auto& w : specs) types.emplace(w.name, file.storage_dtype(w));
    std::map<std::string_view, const format::TensorDirectoryEntry*> skipped_hc_up;
    for (const auto& w : specs) {
        if (should_skip_gpu_hc_up(file, w, page)) skipped_hc_up.emplace(w.name, &file.lookup(w));
    }
    const auto chunks = plan_mapped_chunks(file, specs, p.rt.device_info().max_buffer_bytes, true);
    std::uint64_t base_bytes = 0, lm_head_bytes = 0;
    std::vector<const WeightSpec*> copied;
    std::map<std::string_view, bool> will_wrap;
    for (const auto& chunk : chunks) {
        const auto sz = chunk.end - chunk.first;
        base_bytes += sz;
        if (chunk.is_shared) lm_head_bytes += sz;
        for (const auto* w : chunk.tensors) will_wrap.emplace(w->name, true);
    }
    for (const auto& w : specs) {
        if (w.name != hf_keys::embed_tokens && !skipped_hc_up.contains(w.name) && !will_wrap.contains(w.name)) {
            const auto sz = encoded_bytes(w.shape, types.at(w.name));
            base_bytes += sz;
            if (w.name == hf_keys::lm_head) lm_head_bytes += sz;
            copied.push_back(&w);
        }
    }
    for (std::uint32_t l = 0; l < num_hidden_layers; ++l) {
        const auto prefix = std::string(hf_keys::layer_prefix) + std::to_string(l) + ".mlp.experts.";
        if (types.at(prefix + "gate_up_proj") != types.at(prefix + "down_proj"))
            throw std::runtime_error("routed gate/up and down projections must use the same encoding: " + prefix);
    }

    // Optional MTP checkpoint validation & chunk planning before modifying live state.
    const bool has_mtp = !files.mtp_q4m5.empty();
    std::unique_ptr<Q4M5File> mtp_checkpoint;
    std::vector<WeightSpec> mtp_specs;
    std::unordered_map<std::string, DType> mtp_types;
    std::vector<MappedChunk> mtp_chunks;
    std::vector<const WeightSpec*> mtp_copied;
    std::map<std::string_view, const format::TensorDirectoryEntry*> mtp_skipped_hc_up;
    std::uint64_t mtp_bytes = 0;
    if (has_mtp) {
        mtp_checkpoint = std::make_unique<Q4M5File>(files.mtp_q4m5);
        const auto& mf = *mtp_checkpoint;
        mtp_specs = mtp_weight_specs();
        for (const auto& w : mtp_specs) {
            mtp_types.emplace(w.name, mf.storage_dtype(w));
            if (should_skip_gpu_hc_up(mf, w, page)) mtp_skipped_hc_up.emplace(w.name, &mf.lookup(w));
        }
        mtp_chunks = plan_mapped_chunks(mf, mtp_specs, p.rt.device_info().max_buffer_bytes, true);
        std::map<std::string_view, bool> mtp_will_wrap;
        for (const auto& chunk : mtp_chunks) {
            mtp_bytes += chunk.end - chunk.first;
            for (const auto* w : chunk.tensors) mtp_will_wrap.emplace(w->name, true);
        }
        for (const auto& w : mtp_specs) {
            if (!mtp_skipped_hc_up.contains(w.name) && !mtp_will_wrap.contains(w.name)) {
                mtp_bytes += encoded_bytes(w.shape, mtp_types.at(w.name));
                mtp_copied.push_back(&w);
            }
        }
        const std::string mtp_exp_prefix = std::string(hf_keys::mtp_layer_prefix) + "0.mlp.experts.";
        if (mtp_types.at(mtp_exp_prefix + "gate_up_proj") != mtp_types.at(mtp_exp_prefix + "down_proj"))
            throw std::runtime_error("MTP gate/up and down experts must use the same encoding");
    }

    // Optional DFlash2 checkpoint validation before modifying live state.
    const std::filesystem::path df2_path = !files.dflash2_q4m5.empty()
        ? files.dflash2_q4m5
        : (!p.options.dflash2_checkpoint_path.empty()
               ? std::filesystem::path(p.options.dflash2_checkpoint_path)
               : std::filesystem::path{});
    const bool has_dflash2 = !df2_path.empty();
    if (!p.options.draft_screen.empty() && (!has_dflash2 || !p.rt.device_info().supports_mpp_matmul))
        throw std::invalid_argument("the projected draft vocabulary requires DFlash2 and Metal matrix pipelines");
    if (p.options.approx_target_screen && (p.options.draft_screen.empty() || !p.options.consistent_verify))
        throw std::invalid_argument("--approx-target-screen requires --draft-screen and --consistent-verify");
    std::vector<std::uint32_t> draft_prior;
    if (!p.options.draft_shortlist_prior.empty()) {
        if (!has_dflash2) throw std::invalid_argument("draft shortlist prior requires a DFlash2 checkpoint");
        std::ifstream input(p.options.draft_shortlist_prior);
        if (!input) throw std::runtime_error("cannot open draft shortlist prior: " + p.options.draft_shortlist_prior.string());
        draft_prior = draft_shortlist::read_prior(input, V);
    }
    if (!p.options.ane_draft_context_model.empty() && (!has_dflash2 || !p.options.ane_draft_min_rows))
        throw std::invalid_argument("ANE draft context requires a DFlash2 checkpoint and positive minimum rows");
    std::unique_ptr<Q4M5File> dflash2_checkpoint;
    DFlash2FileLayout dflash2_layout{};
    if (has_dflash2) {
        dflash2_checkpoint = std::make_unique<Q4M5File>(df2_path);
        dflash2_layout = validate_dflash2_file(*dflash2_checkpoint, page);
        if (dflash2_layout.gpu_prefix_bytes > p.rt.device_info().max_buffer_bytes)
            throw std::runtime_error("DFlash2 GPU weight prefix exceeds Metal max buffer length");
        if (dflash2_layout.is_q4 && !p.rt.device_info().supports_mpp_matmul)
            throw std::runtime_error("Q4_G64 DFlash2 checkpoint requires Metal 4 MPP support");
    }

    // Keep the verifier working set flat. Only pack HC normalization when
    // sharing the index scratch with draft scores saves at least that much.
    constexpr auto mixers = 2u * num_hidden_layers + 1u;
    constexpr auto norms_bytes = std::uint64_t{mixers} * SH * sizeof(Half);
    constexpr auto draft_scores = std::uint64_t{dflash2_block_size - 1u} * V * sizeof(float);
    const auto index_bytes = std::uint64_t{max_spec_m} *
        ceil_div(p.options.max_context_tokens, indexer_compress_ratio) * sizeof(float);
    const bool q4_head = types.at(std::string(hf_keys::lm_head)) == DType::Q4_G64;
    const bool pack_norms = q4_head && !p.options.draft_screen.empty() && p.options.consistent_verify &&
                            norms_bytes <= index_bytes && index_bytes <= draft_scores;
    const auto hc_extra = (q4_head ? mixers * hc_repacked_up_bytes : 0u) + (pack_norms ? norms_bytes : 0u);
    const std::uint64_t mtp_extra = has_mtp ? 3 * hc_repacked_up_bytes : 0;
    const auto engram_stride = peek_engram_row_stride(files.engram);
    const auto screen_bytes = p.options.draft_screen.empty() ? 0u
        : DraftScreenWeights::payload_bytes + DraftScreenWeights::scratch_bytes;
    const auto draft_bytes = dflash2_layout.gpu_prefix_bytes + screen_bytes;
    // Retain a second layout only when it fits the unified target and draft working set.
    const auto& gpu = p.rt.device_info();
#ifdef QWEN4_HOST_TIMING
    const char* mode = std::getenv("QWEN4_PROFILE_DELTA");
    const std::string_view delta_mode = mode ? mode : "packed";
    if (delta_mode != "packed" && delta_mode != "reserve" && delta_mode != "off")
        throw std::invalid_argument("expected QWEN4_PROFILE_DELTA=packed, reserve or off");
#endif
    const bool pack_delta = has_dflash2 && (p.options.consistent_verify || p.options.matrix_delta_verify) &&
#ifdef QWEN4_HOST_TIMING
        delta_mode != "off" &&
#endif
        gpu.supports_mpp_matmul && packed_delta_bytes <= gpu.max_buffer_bytes &&
        can_use_unified_residency(p.rt, base_bytes, p.options, engram_stride, hc_extra + packed_delta_bytes,
                                  has_mtp, mtp_bytes, mtp_extra, has_dflash2, draft_bytes);
    const auto base_extra = hc_extra + (pack_delta ? packed_delta_bytes : 0u);
    check_weight_budget(p.rt, base_bytes, p.options, engram_stride,
                        base_extra, has_mtp, (has_mtp || has_dflash2) ? (mtp_bytes + lm_head_bytes) : 0, mtp_extra,
                        has_dflash2, draft_bytes);
    const bool use_unified = can_use_unified_residency(
        p.rt, base_bytes, p.options, engram_stride, base_extra, has_mtp, mtp_bytes, mtp_extra,
        has_dflash2, draft_bytes);
    p.unload();
    p.rt.set_unified_residency(use_unified);
    try {
        p.streamer = std::make_unique<engram::EngramStreamer>(p.rt, files.engram, p.options.engram);
        {
            // Probe slot 0's pinned Metal slice once so reusable Batch B binds it directly (zero-copy).
            engram::HeadRows zero_row{};
            if (auto ticket = p.streamer->prefetch(std::span(&zero_row, 1))) {
                TicketLease lease{p.streamer.get(), *ticket};
                p.engram_slot0 = p.streamer->staged(*ticket).slice;
                (void)p.streamer->wait(*ticket);
            }
        }
        p.checkpoint = std::move(checkpoint);
        p.wrapped_weights.reserve(chunks.size() + mtp_chunks.size() + (has_dflash2 ? 1 : 0));
        std::map<std::string_view, BufferSlice> slices;
        for (const auto& chunk : chunks) {
            file.advise(chunk.first, chunk.end - chunk.first, MADV_WILLNEED);
            const auto group = chunk.is_shared ? ResidencyGroup::shared : ResidencyGroup::base;
            const auto buffer = p.rt.wrap_shared_nocopy(file.address(chunk.first), chunk.end - chunk.first,
                                                       chunk.tensors.front()->name, group);
            p.wrapped_weights.push_back(buffer);
            for (const auto* w : chunk.tensors) {
                const auto& e = file.lookup(*w);
                slices.emplace(w->name, BufferSlice{buffer, e.offset - chunk.first, e.byte_size});
            }
        }
        for (const auto* w : copied) {
            const auto size = encoded_bytes(w->shape, types.at(w->name));
            auto& target_arena = (w->name == hf_keys::lm_head) ? p.shared_weights : p.weights;
            const auto s = target_arena.take(size, w->name);
            file.read(*w, p.rt.map_shared(s).first(size));
            slices.emplace(w->name, s);
        }
        const auto embed = std::ranges::find(specs, hf_keys::embed_tokens, &WeightSpec::name);
        const auto lookup = [&](std::string_view prefix, std::string_view suffix) {
            const auto name = std::string(prefix) + std::string(suffix);
            const bool host_only = (name == hf_keys::embed_tokens) || skipped_hc_up.contains(name);
            return WeightSlice{host_only ? BufferSlice{} : slices.at(name), types.at(name)};
        };
        const auto host_hc_up = [&](std::string_view name) -> const std::byte* {
            const auto it = skipped_hc_up.find(name);
            return it == skipped_hc_up.end() ? nullptr : file.address(it->second->offset);
        };
        p.model_cache.resolve(p.weights, lookup, file.address(file.lookup(*embed).offset),
                              p.streamer.get(), 0, host_hc_up, pack_norms);
        if (pack_delta) p.model_cache.pack_delta_verifier_weights(p.weights);
#ifdef QWEN4_HOST_TIMING
        if (delta_mode == "reserve") {
            if (!pack_delta || !p.model_cache.all_q4)
                throw std::runtime_error("cannot reserve packed DeltaNet weights for this checkpoint");
            // The arena stays resident. Clear only the references used for dispatch.
            for (auto& layer : p.model_cache.layers) layer.delta.packed_proj = {};
        }
        std::cerr << "DeltaNet profile " << delta_mode << " packed_bytes="
                  << (pack_delta ? packed_delta_bytes : 0) << '\n';
#endif
        if (!p.options.ane_ple_model.empty()) {
            if (p.options.ane_min_rows == 0) throw std::invalid_argument("ane_min_rows must be positive");
            p.model_cache.ane_min_rows = p.options.ane_min_rows;
            if (p.model_cache.ple.key.type != DType::Q4_G64 || p.model_cache.ple.value.type != DType::Q4_G64)
                throw std::invalid_argument("Neural Engine Engram projections require Q4_G64 key and value weights");
            p.model_cache.ane_ple = std::make_unique<AnePle>(p.options.ane_ple_model,
                p.rt.map_shared(p.model_cache.ple.key.slice), p.rt.map_shared(p.model_cache.ple.value.slice));
            std::clog << "Engram projection: MLNeuralEngineComputeDevice (Core ML compute plan)\n";
        }
        for (const auto& [_, entry] : skipped_hc_up) file.advise(entry->offset, entry->byte_size, MADV_DONTNEED);
        p.norm_topk = file.normalize_topk();
        p.interleaved_gate_up = file.interleaved_gate_up();

        if (has_mtp) {
            if (!p.model_cache.all_q4)
                throw std::runtime_error("MTP requires a Q4_G64 dense (Q4_G128 or Q3_G64 expert) base checkpoint");
            p.mtp_checkpoint = std::move(mtp_checkpoint);
            const auto& mf = *p.mtp_checkpoint;
            std::map<std::string_view, BufferSlice> mtp_slices;
            for (const auto& chunk : mtp_chunks) {
                mf.advise(chunk.first, chunk.end - chunk.first, MADV_WILLNEED);
                const auto buffer = p.rt.wrap_shared_nocopy(mf.address(chunk.first), chunk.end - chunk.first,
                                                           chunk.tensors.front()->name, ResidencyGroup::mtp);
                p.wrapped_weights.push_back(buffer);
                for (const auto* w : chunk.tensors) {
                    const auto& e = mf.lookup(*w);
                    mtp_slices.emplace(w->name, BufferSlice{buffer, e.offset - chunk.first, e.byte_size});
                }
            }
            for (const auto* w : mtp_copied) {
                const auto size = encoded_bytes(w->shape, mtp_types.at(w->name));
                const auto s = p.mtp_weights.take(size, w->name);
                mf.read(*w, p.rt.map_shared(s).first(size));
                mtp_slices.emplace(w->name, s);
            }
            const auto mtp_lookup = [&](std::string_view prefix, std::string_view suffix) {
                const auto name = std::string(prefix) + std::string(suffix);
                const bool host_only = mtp_skipped_hc_up.contains(name);
                return WeightSlice{host_only ? BufferSlice{} : mtp_slices.at(name), mtp_types.at(name)};
            };
            const auto mtp_host_hc_up = [&](std::string_view name) -> const std::byte* {
                const auto it = mtp_skipped_hc_up.find(name);
                return it == mtp_skipped_hc_up.end() ? nullptr : mf.address(it->second->offset);
            };
            p.mtp_cache.resolve(p.mtp_weights, p.model_cache.pipes, mtp_lookup,
                                mf.normalize_topk(), mf.interleaved_gate_up(), mtp_host_hc_up);
            for (const auto& [_, entry] : mtp_skipped_hc_up) mf.advise(entry->offset, entry->byte_size, MADV_DONTNEED);
        }

        if (has_dflash2) {
            if (!p.model_cache.all_q4)
                throw std::runtime_error("DFlash2 requires a Q4_G64 dense (Q4_G128 or Q3_G64 expert) base checkpoint");
            p.dflash2_checkpoint = std::move(dflash2_checkpoint);
            const auto& df = *p.dflash2_checkpoint;
            // Map ONLY the GPU weight prefix onto Metal (0 MB GPU RAM for the 254 MB CPU codebooks!).
            df.advise(0, dflash2_layout.gpu_prefix_bytes, MADV_WILLNEED);
            if (df.file_bytes() > dflash2_layout.gpu_prefix_bytes) {
                df.advise(dflash2_layout.gpu_prefix_bytes,
                          df.file_bytes() - dflash2_layout.gpu_prefix_bytes, MADV_RANDOM);
            }
            const auto df_buf = p.rt.wrap_shared_nocopy(df.address(0), dflash2_layout.gpu_prefix_bytes,
                                                        "dflash2_gpu_prefix", ResidencyGroup::mtp);
            p.wrapped_weights.push_back(df_buf);
            p.dflash2_cache.resolve(df, df_buf, dflash2_layout.gpu_prefix_bytes, dflash2_layout.is_q4);
            if (p.options.approx_target_screen)
                std::cerr << "Approximate target vocabulary enabled for batched greedy verification. "
                             "Outputs can differ from full verification.\n";
            if (!p.options.draft_screen.empty()) {
                p.dflash2_cache.screen = load_draft_screen(p.mtp_weights, p.options.draft_screen,
                                                           p.rt.map_shared(p.model_cache.lm_head.slice), df);
                std::clog << "DFlash2 projected vocabulary active for greedy drafts\n";
            }
            p.dflash2_cache.shortlist_prior = std::move(draft_prior);
            if (!p.options.ane_draft_context_model.empty()) {
                AneDraftContext::Weights source;
                const auto& cache = p.dflash2_cache;
                source[0] = p.rt.map_shared(cache.fc.slice);
                source[1] = p.rt.map_shared(cache.hidden_norm.slice);
                for (std::uint32_t l = 0; l < dflash2_num_layers; ++l) {
                    source[2 + 2*l] = p.rt.map_shared(cache.layers[l].k_proj.slice);
                    source[3 + 2*l] = p.rt.map_shared(cache.layers[l].v_proj.slice);
                }
                p.dflash2_cache.ane_context = std::make_unique<AneDraftContext>(p.options.ane_draft_context_model, source);
            }
            write_embed_row(p.model_cache, dflash2_mask_token_id, p.dflash2_cache.mask_embed.data());
        }

        p.loaded = true;
        p.reset();
    } catch (...) { p.unload(); throw; }
}

void Qwen4Engine::load_synthetic(const SyntheticOptions& options) {
    auto& p = *impl_;
    if (p.parked) throw std::logic_error("cannot replace weights during a temporary request");
    check_weight_budget(p.rt, bytes_for_weights(options.mode), p.options,
                        options.engram_file ? format::engram_page_bytes : 0);
    p.unload();
    p.rt.set_unified_residency(true);
    try {
        if (options.engram_file)
            p.streamer = std::make_unique<engram::EngramStreamer>(p.rt, *options.engram_file, p.options.engram);
        std::map<std::string, BufferSlice> slabs;
        const auto specs = weight_specs();
        std::map<std::string_view, WeightSlice> tensors;
        Random rng{options.seed};
        for (const auto& w : specs) {
            const auto key = synthetic_key(w, options.mode);
            auto it = slabs.find(key);
            if (it == slabs.end()) {
                const auto s = p.weights.take(encoded_bytes(w.shape, w.expert ? DType::Q4_BLOCK32 : DType::FP16), key);
                fill_weight(p.rt.map_shared(s), w, rng);
                it = slabs.emplace(key, s).first;
            }
            tensors.emplace(w.name, WeightSlice{it->second, w.expert ? DType::Q4_BLOCK32 : DType::FP16});
        }
        const auto lookup = [&](std::string_view prefix, std::string_view suffix) {
            return tensors.at(std::string(prefix) + std::string(suffix));
        };
        p.model_cache.resolve(p.weights, lookup, nullptr, p.streamer.get(), options.seed);
        p.norm_topk = true;
        p.interleaved_gate_up = false;
        p.seed = options.seed;
        p.loaded = true;
        p.reset();
    } catch (...) { p.unload(); throw; }
}

std::uint64_t Qwen4Engine::ane_draft_rows() const noexcept {
    const auto& projection = impl_->dflash2_cache.ane_context;
    return projection ? projection->rows_processed() : 0;
}

std::uint64_t Qwen4Engine::ane_ple_rows() const noexcept {
    return impl_->model_cache.ane_ple ? impl_->model_cache.ane_ple->rows_processed() : 0;
}

bool Qwen4Engine::mtp_available() const noexcept { return impl_->loaded && impl_->mtp_cache.loaded; }
bool Qwen4Engine::dflash2_available() const noexcept { return impl_->loaded && impl_->dflash2_cache.loaded; }
Qwen4Engine::ShortContext Qwen4Engine::try_short_context(std::uint32_t capacity) {
    auto& p = *impl_;
    if (p.parked || !p.loaded || !p.sequence || !p.sequence->valid || !capacity ||
        capacity > std::min(8192u, p.options.max_context_tokens)) return ShortContext(nullptr);

    const auto chunk = std::min(p.options.prefill_chunk_tokens, capacity);
    const auto layers = num_hidden_layers / full_attention_interval + (p.mtp_cache.loaded ? 1u : 0u);
    const auto kv = std::uint64_t{capacity} * layers * (2 * qsa_kv_bytes_per_token(p.options.q4_kv_cache)
                    + indexer_head_dim * sizeof(Half) / indexer_compress_ratio);
    // Allow for both recurrent banks, verifier, draft KV, ICBs, prompt-lookup host snapshot,
    // prefill staging and allocator slack, in addition to this sequence's bounded QSA KV.
    const auto extra = (512ull << 20) + kv + std::uint64_t{chunk} * (450ull << 10);
    const auto budget = p.rt.device_info().recommended_working_set_bytes;
    const auto allocated = p.rt.current_allocated_bytes();
    if (!budget || allocated >= budget || extra > budget - allocated) return ShortContext(nullptr);

    auto parked = std::make_unique<Impl::ParkedContext>(p.rt);
    parked->capacity = capacity;
    parked->chunk = chunk;
    parked->sampling.opts = p.sampling.opts;
    parked->exchange(p);
    p.parked = std::move(parked);
    return ShortContext(this);
}

Qwen4Engine::ShortContext::~ShortContext() {
    if (!owner_) return;
    auto& p = *owner_->impl_;
    p.parked->exchange(p);
    p.parked.reset();
}

void Qwen4Engine::reset_sequence() { impl_->reset(); }
void Qwen4Engine::set_sampling(const SamplingOptions& options) { impl_->sampling.set_options(options); }
void Qwen4Engine::reset_sampling_history() { impl_->sampling.reset_history(impl_->rt, false); }

DecodeResult Qwen4Engine::decode_step(TokenId token) {
    return impl_->forward(std::span(&token, 1), true);
}

MtpStepResult Qwen4Engine::decode_mtp_step(TokenId token) {
    auto& p = *impl_;
    if (!p.loaded || !p.mtp_cache.loaded)
        throw std::logic_error("MTP unavailable: load an MTP checkpoint via CheckpointFiles::mtp_q4m5");
    TokenId draft_tok = 0;
    MtpStepResult out{};
    const auto spec_res = p.decode_speculative_internal(
        token, SpeculativeOptions{SpeculativeMode::mtp, 1u, 0u}, &draft_tok, &out.base.logits);
    out.draft_token = draft_tok;
    out.draft_accepted = spec_res.accepted_count > 0;
    out.base.greedy_token = spec_res.tokens.back();
    out.base.context_tokens = static_cast<std::uint32_t>(p.sequence->tokens.size());
    out.base.wall_ms = spec_res.wall_ms;
    out.base.gpu_ms = spec_res.gpu_ms;
    out.base.stats.engram_stall_ms = spec_res.engram_stall_ms;
    return out;
}

SpeculativeStepResult Qwen4Engine::decode_speculative_step(TokenId current_token, const SpeculativeOptions& spec) {
    return impl_->decode_speculative_internal(current_token, spec);
}

DecodeResult Qwen4Engine::prefill(std::span<const TokenId> tokens,
                                  const std::function<void(std::size_t)>& after_chunk,
                                  std::uint32_t chunk_limit) {
    auto& p = *impl_;
    if (!p.loaded) throw std::logic_error("no weights loaded");
    if (tokens.empty() || tokens.size() > p.options.max_context_tokens ||
        std::ranges::any_of(tokens, [](TokenId t) { return t >= V; }))
        throw std::invalid_argument("prompt must contain 1..max_context_tokens valid text token IDs");
    const auto start = Clock::now();
    p.reset(/*fresh_prefill=*/true);
    DecodeResult result{};
    double total_stall_ms = 0.0;
    std::optional<double> total_gpu = 0.0;
    const std::uint32_t prompt_len = static_cast<std::uint32_t>(tokens.size());
    const std::uint32_t df2_keep_from = p.dflash2_cache.loaded
        ? (prompt_len > (dflash2_sliding_window - 1u) ? (prompt_len - (dflash2_sliding_window - 1u)) : 0u)
        : ~0u;
    {
        Arena prefill_work(p.rt);
        TicketLease next_lease{p.streamer.get()};
        const auto chunk_size = chunk_limit ? std::min(chunk_limit, p.options.prefill_chunk_tokens)
                                            : p.options.prefill_chunk_tokens;
        std::size_t chunk_start = 0;
        while (chunk_start < tokens.size()) {
            const auto n = std::min<std::size_t>(tokens.size() - chunk_start, chunk_size);
            const auto sync_n = (p.mtp_cache.loaded && chunk_start + 1 < tokens.size())
                ? std::min<std::size_t>(n, tokens.size() - 1 - chunk_start) : 0;
            const auto mtp_next = sync_n > 0 ? tokens.subspan(chunk_start + 1, sync_n) : std::span<const TokenId>{};
            const auto next_start = chunk_start + n;
            const auto next_n = next_start < tokens.size()
                ? std::min<std::size_t>(tokens.size() - next_start, chunk_size) : 0;
            const auto next_chunk = next_n > 0 ? tokens.subspan(next_start, next_n) : std::span<const TokenId>{};
            result = p.forward(tokens.subspan(chunk_start, n), next_start == tokens.size(), mtp_next,
                               &prefill_work, &next_lease.ticket, next_chunk, df2_keep_from);
            total_stall_ms += result.stats.engram_stall_ms;
            if (total_gpu && result.gpu_ms) *total_gpu += *result.gpu_ms;
            else total_gpu.reset();
            chunk_start = next_start;
            if (after_chunk && chunk_start < tokens.size()) after_chunk(p.sequence->tokens.size());
        }
    }
    if (p.mtp_plan) p.mtp_plan->shortlist_valid = false;
    if (p.dflash2_plan) p.dflash2_plan->shortlist_valid = false;
    // Retire transient prefill_work allocations from the residency set before decode/spec_state.
    p.rt.commit_residency(false);
    p.sequence->prompt_length = p.sequence->tokens.size();
    result.wall_ms = ms_since(start);
    result.gpu_ms = total_gpu;
    result.stats.engram_stall_ms = total_stall_ms;
    return result;
}

DecodeResult Qwen4Engine::prefill_continue(std::span<const TokenId> tokens,
                                           const std::function<void(std::size_t)>& after_chunk,
                                           std::uint32_t chunk_limit) {
    auto result = impl_->append_tokens(tokens, nullptr, after_chunk, chunk_limit);
    impl_->sequence->prompt_length = impl_->sequence->tokens.size();
    impl_->sequence->next_copy_position = 0;
    return result;
}

DecodeResult Qwen4Engine::Impl::append_tokens(std::span<const TokenId> tokens, std::vector<TokenId>* row_predictions,
                                                  const std::function<void(std::size_t)>& after_chunk,
                                        std::uint32_t chunk_limit) {
    auto& p = *this;
    if (!p.loaded || !p.sequence || !p.sequence->valid)
        throw std::logic_error("no active sequence for prefill_continue");
    if (tokens.empty() || p.sequence->tokens.size() + tokens.size() > p.options.max_context_tokens ||
        std::ranges::any_of(tokens, [](TokenId t) { return t >= V; }))
        throw std::invalid_argument("prefill_continue tokens invalid or exceed max_context_tokens");
    const auto start = Clock::now();
    if (!row_predictions) p.sampling.reset_history(p.rt, false);
    DecodeResult result{};
    double total_stall_ms = 0.0;
    std::optional<double> total_gpu = 0.0;
    const std::uint32_t old_len = static_cast<std::uint32_t>(p.sequence->tokens.size());
    const std::uint32_t final_len = old_len + static_cast<std::uint32_t>(tokens.size());
    const std::uint32_t df2_keep_from = p.dflash2_cache.loaded
        ? (final_len > (dflash2_sliding_window - 1u) ? (final_len - (dflash2_sliding_window - 1u)) : 0u)
        : ~0u;
    // Flush any pending DFlash2 target taps from earlier decode steps into the sliding KV ring before appending.
    if (p.dflash2_cache.loaded && p.sequence->dflash2_pending_count > 0u) {
        auto& s = *p.sequence;
        p.materialize_draft_taps();
        if (old_len > df2_keep_from) {
            const std::uint32_t off = (df2_keep_from > s.dflash2_kv_pos) ? (df2_keep_from - s.dflash2_kv_pos) : 0u;
            const std::uint32_t cnt = s.dflash2_pending_count - off;
            const auto g = p.fill_dflash2_kv(
                sub_slice(s.dflash2_pending_taps,
                          std::uint64_t{off} * dflash2_fc_in_dim * sizeof(float),
                          std::uint64_t{cnt} * dflash2_fc_in_dim * sizeof(float)),
                cnt, s.dflash2_kv_pos + off, true);
            if (total_gpu && g) *total_gpu += *g;
            else total_gpu.reset();
        }
        s.dflash2_kv_pos = old_len;
        s.dflash2_pending_count = 0u;
    }
    // Bridge MTP KV slot pos_prev = s.tokens.size() - 1 using saved last_trunk_h + tokens[0]
    // so MTP KV cache stays bit-exact across prefix reuse and multi-turn continuation!
    if (p.mtp_cache.loaded && p.sequence->has_last_trunk_h && !p.sequence->tokens.empty()) {
        const auto prev_pos = static_cast<std::uint32_t>(p.sequence->tokens.size() - 1);
        if (p.sequence->mtp_pos == prev_pos) {
            const auto bridge_gpu = p.sync_mtp_kv_only(tokens.first(1), p.sequence->last_trunk_h, prev_pos);
            if (total_gpu && bridge_gpu) *total_gpu += *bridge_gpu;
            else total_gpu.reset();
        }
    }
    {
        Arena prefill_work(p.rt);
        TicketLease next_lease{p.streamer.get()};
        const auto chunk_size = chunk_limit ? std::min(chunk_limit, p.options.prefill_chunk_tokens)
                                            : p.options.prefill_chunk_tokens;
        std::size_t chunk_start = 0;
        while (chunk_start < tokens.size()) {
            const auto n = std::min<std::size_t>(tokens.size() - chunk_start, chunk_size);
            const auto sync_n = (p.mtp_cache.loaded && chunk_start + 1 < tokens.size())
                ? std::min<std::size_t>(n, tokens.size() - 1 - chunk_start) : 0;
            const auto mtp_next = sync_n > 0 ? tokens.subspan(chunk_start + 1, sync_n) : std::span<const TokenId>{};
            const auto next_start = chunk_start + n;
            const auto next_n = next_start < tokens.size()
                ? std::min<std::size_t>(tokens.size() - next_start, chunk_size) : 0;
            const auto next_chunk = next_n > 0 ? tokens.subspan(next_start, next_n) : std::span<const TokenId>{};
            result = p.forward(tokens.subspan(chunk_start, n), next_start == tokens.size(), mtp_next,
                               &prefill_work, &next_lease.ticket, next_chunk, df2_keep_from, row_predictions);
            total_stall_ms += result.stats.engram_stall_ms;
            if (total_gpu && result.gpu_ms) *total_gpu += *result.gpu_ms;
            else total_gpu.reset();
            chunk_start = next_start;
            if (after_chunk && chunk_start < tokens.size()) after_chunk(p.sequence->tokens.size());
        }
    }
    if (p.mtp_plan) p.mtp_plan->shortlist_valid = false;
    if (p.dflash2_plan) p.dflash2_plan->shortlist_valid = false;
    p.rt.commit_residency(false);
    result.wall_ms = ms_since(start);
    result.gpu_ms = total_gpu;
    result.stats.engram_stall_ms = total_stall_ms;
    return result;
}

void Qwen4Engine::save_prefix_checkpoint(std::uint32_t slot, std::span<const float> next_logits) {
    auto& p = *impl_;
    if (slot >= p.prefix_checkpoints.size()) throw std::out_of_range("invalid prefix checkpoint slot");
    if (!p.loaded || !p.sequence || !p.sequence->valid || p.sequence->tokens.empty())
        throw std::logic_error("no active sequence to checkpoint");
    if (!next_logits.empty() && next_logits.size() != V)
        throw std::invalid_argument("checkpoint logits must cover the vocabulary");
    p.save_state(p.prefix_checkpoints[slot], next_logits);
}

void Qwen4Engine::Impl::save_state(PrefixCheckpoint& cp, std::span<const float> next_logits) {
    auto& p = *this;
    auto& s = *p.sequence;
    cp.valid = false;
    std::size_t total = s.ple_history.size_bytes;
    for (std::size_t i = 0; i < num_hidden_layers; ++i) {
        if (layer_types[i] == LayerType::linear_attention) {
            const auto rec = s.state_bank == 0 ? s.layers[i].recurrent : s.layers[i].recurrent_alt;
            total += s.layers[i].conv.size_bytes + rec.size_bytes;
        } else {
            total += s.layers[i].raw_keys.size_bytes;
        }
    }
    if (p.mtp_cache.loaded) {
        total += s.mtp_qsa.raw_keys.size_bytes + s.last_trunk_h.size_bytes;
    }
    if (p.dflash2_cache.loaded) {
        for (std::uint32_t l = 0; l < dflash2_num_layers; ++l) {
            total += s.dflash2_k_cache[l].size_bytes + s.dflash2_v_cache[l].size_bytes;
        }
        total += s.dflash2_pending_taps.size_bytes;
    }
    cp.blob.resize(total);
    std::size_t off = 0;
    const auto copy_out = [&](BufferSlice slice) {
        const auto view = p.rt.map_shared(slice);
        std::memcpy(cp.blob.data() + off, view.data(), slice.size_bytes);
        off += slice.size_bytes;
    };
    for (std::size_t i = 0; i < num_hidden_layers; ++i) {
        if (layer_types[i] == LayerType::linear_attention) {
            copy_out(s.layers[i].conv);
            copy_out(s.state_bank == 0 ? s.layers[i].recurrent : s.layers[i].recurrent_alt);
        } else {
            copy_out(s.layers[i].raw_keys);
        }
    }
    copy_out(s.ple_history);
    if (p.mtp_cache.loaded) {
        copy_out(s.mtp_qsa.raw_keys);
        copy_out(s.last_trunk_h);
        cp.mtp_pos = s.mtp_pos;
        cp.has_last_trunk_h = s.has_last_trunk_h;
        cp.has_mtp_state = true;
    } else {
        cp.mtp_pos = 0;
        cp.has_last_trunk_h = false;
        cp.has_mtp_state = false;
    }
    if (p.dflash2_cache.loaded) {
        for (std::uint32_t l = 0; l < dflash2_num_layers; ++l) {
            copy_out(s.dflash2_k_cache[l]);
            copy_out(s.dflash2_v_cache[l]);
        }
        copy_out(borrowed_draft_taps() ? spec_plan->dflash2_taps : s.dflash2_pending_taps);
        cp.dflash2_kv_pos = s.dflash2_kv_pos;
        cp.dflash2_pending_count = s.dflash2_pending_count;
        cp.has_dflash2_state = true;
    } else {
        cp.dflash2_kv_pos = 0;
        cp.dflash2_pending_count = 0;
        cp.has_dflash2_state = false;
    }
    cp.tokens = s.tokens;
    cp.next_logits.assign(next_logits.begin(), next_logits.end());
    cp.valid = true;
}

std::size_t Qwen4Engine::restore_prefix_checkpoint(std::span<const TokenId> tokens,
                                                   std::uint32_t slot, TokenId* exact_token) {
    auto& p = *impl_;
    if (slot >= p.prefix_checkpoints.size()) return 0;
    const auto& cp = p.prefix_checkpoints[slot];
    if (!p.loaded || !p.sequence || !p.sequence->valid || !cp.valid ||
        cp.tokens.empty() || tokens.size() < cp.tokens.size())
        return 0;
    const bool exact = tokens.size() == cp.tokens.size();
    if (exact && (!exact_token || cp.next_logits.empty())) return 0;
    if (cp.has_mtp_state != p.mtp_cache.loaded) return 0;
    if (cp.has_dflash2_state != p.dflash2_cache.loaded) return 0;
    if (!std::equal(cp.tokens.begin(), cp.tokens.end(), tokens.begin())) return 0;
    p.restore_state(cp);
    p.sequence->prompt_length = cp.tokens.size();
    if (exact) {
        p.sequence->valid = false;
        p.sampling.reset_history(p.rt, true);
        if (p.sampling.opts.active()) {
            *exact_token = sample_from_full_logits(cp.next_logits, p.sampling, p.rt);
            p.sampling.record_token(p.rt, *exact_token);
        } else {
            *exact_token = static_cast<TokenId>(std::ranges::max_element(cp.next_logits) - cp.next_logits.begin());
        }
        p.sequence->valid = true;
    }
    return cp.tokens.size();
}

void Qwen4Engine::Impl::restore_state(const PrefixCheckpoint& cp) {
    auto& p = *this;
    if (dflash2_plan) dflash2_plan->pending_projected_rows = 0;
    auto& s = *p.sequence;
    // Replaying a different suffix may overwrite KV used by later snapshots.
    for (auto& other : p.prefix_checkpoints)
        if (other.tokens.size() > cp.tokens.size()) other.valid = false;
    s.next_copy_position = 0;
    s.valid = false;
    std::size_t off = 0;
    const auto copy_in = [&](BufferSlice slice) {
        const auto view = p.rt.map_shared(slice);
        std::memcpy(view.data(), cp.blob.data() + off, slice.size_bytes);
        off += slice.size_bytes;
    };
    for (std::size_t i = 0; i < num_hidden_layers; ++i) {
        if (layer_types[i] == LayerType::linear_attention) {
            copy_in(s.layers[i].conv);
            copy_in(s.state_bank == 0 ? s.layers[i].recurrent : s.layers[i].recurrent_alt);
        } else {
            copy_in(s.layers[i].raw_keys);
        }
    }
    copy_in(s.ple_history);
    if (p.mtp_cache.loaded) {
        copy_in(s.mtp_qsa.raw_keys);
        copy_in(s.last_trunk_h);
        s.mtp_pos = cp.mtp_pos;
        s.has_last_trunk_h = cp.has_last_trunk_h;
    }
    if (p.dflash2_cache.loaded) {
        for (std::uint32_t l = 0; l < dflash2_num_layers; ++l) {
            copy_in(s.dflash2_k_cache[l]);
            copy_in(s.dflash2_v_cache[l]);
        }
        copy_in(s.dflash2_pending_taps);
        s.dflash2_kv_pos = cp.dflash2_kv_pos;
        s.dflash2_pending_count = cp.dflash2_pending_count;
    }
    if (p.mtp_plan) p.mtp_plan->shortlist_valid = false;
    if (p.dflash2_plan) p.dflash2_plan->shortlist_valid = false;
    s.tokens = cp.tokens;
    s.valid = true;
}

DecodeResult Qwen4Engine::Impl::forward_fused_q4_m1(TokenId token, bool greedy_only, StageProfile* profile) {
    auto& s = *sequence;
    auto& plan = *fused_plan;
    const auto start = Clock::now();
    const auto pos = static_cast<std::uint32_t>(s.tokens.size());
    const auto end = pos + 1;
    const auto bank = s.state_bank;
    if (end > s.tokens.capacity()) s.tokens.reserve(std::min<std::size_t>(options.max_context_tokens,
        std::max<std::size_t>(end, s.tokens.capacity() * 2)));

    std::array<TokenId, ngram_size - 1> prior{};
    prior.fill(eos_token_id);
    std::copy(s.tokens.end() - std::min(s.tokens.size(), prior.size()), s.tokens.end(),
              prior.end() - std::min(s.tokens.size(), prior.size()));
    const engram::HeadRows single_row = engram::ngram_rows(
        engram::shift_ignore_eos(token, prior), model_cache.primes, model_cache.multipliers);

    // Prepare host-side token embedding (4x replicated) and 256-byte DecodeStepState before commit.
    write_embed_streams(model_cache, std::span(&token, 1), mapped<float>(rt, plan.streams));
    const auto step_st = make_decode_step_state(pos, options.max_context_tokens);
    *mapped<DecodeStepState>(rt, plan.step_state) = step_st;
    const bool need_qsa_topk = step_st.use_identity_mask == 0;

    TicketLease lease{streamer.get()};
    DecodeResult result{};
    auto& eng_wait_ms = result.stats.engram_stall_ms;
    const bool do_sample = sampling.opts.active();

    if (greedy_only && !profile) {
        // Lazily record bank 1 or long-context Batch B (with QSA Top-512) only when needed.
        const auto row_format = streamer ? streamer->header().row_format : DType::Q4_BLOCK32;
        const auto no_stage = [](Stage) {};
        if (!plan.batch_a[bank].id) {
            try {
                rt.begin_reusable_batch("Qwen4 Batch A (Layer 0)");
                encode_fused_batch_a(rt, model_cache, s, plan, bank, norm_topk, interleaved_gate_up, false, no_stage);
                plan.batch_a[bank] = rt.finish_reusable_batch();
            } catch (...) {
                rt.cancel_batch();
                throw;
            }
        }
        std::uint32_t eff_k = 1u;
        ReusableBatchHandle active_batch_b{};
        if (do_sample) {
            sampling.ensure_buffers(rt);
            plan.ensure_topk_buffers();
            eff_k = effective_top_k(sampling.opts);
            *mapped<LmHeadTopKParams>(rt, plan.topk_params) = LmHeadTopKParams{
                1u, H, V, 0u, eff_k, FusedDecodePlan::topk_groups,
                sampling.opts.presence_penalty, sampling.opts.repeat_penalty, 0u, 0u, 0u, 0u};
            if (!need_qsa_topk && !plan.batch_b_sample[bank].id) {
                try {
                    rt.begin_reusable_batch("Qwen4 Batch B Sample (Layers 1..39 + TopK)");
                    encode_fused_batch_b(rt, model_cache, s, plan, plan.engram_slice, row_format, bank,
                                         options.max_context_tokens, norm_topk, interleaved_gate_up, false,
                                         options.q4_kv_cache, false, dflash2_cache.loaded, no_stage,
                                         sampling.token_seen_buf);
                    plan.batch_b_sample[bank] = rt.finish_reusable_batch();
                } catch (...) {
                    rt.cancel_batch();
                    throw;
                }
            }
            if (need_qsa_topk && !plan.batch_b_long_sample[bank].id) {
                try {
                    rt.begin_reusable_batch("Qwen4 Batch B Long-Ctx Sample (Layers 1..39 + TopK)");
                    encode_fused_batch_b(rt, model_cache, s, plan, plan.engram_slice, row_format, bank,
                                         options.max_context_tokens, norm_topk, interleaved_gate_up, true,
                                         options.q4_kv_cache, false, dflash2_cache.loaded, no_stage,
                                         sampling.token_seen_buf);
                    plan.batch_b_long_sample[bank] = rt.finish_reusable_batch();
                } catch (...) {
                    rt.cancel_batch();
                    throw;
                }
            }
            active_batch_b = need_qsa_topk ? plan.batch_b_long_sample[bank] : plan.batch_b_sample[bank];
        } else {
            if (!need_qsa_topk && !plan.batch_b[bank].id) {
                try {
                    rt.begin_reusable_batch("Qwen4 Batch B (Layers 1..39 + LM)");
                    encode_fused_batch_b(rt, model_cache, s, plan, plan.engram_slice, row_format, bank,
                                         options.max_context_tokens, norm_topk, interleaved_gate_up, false,
                                         options.q4_kv_cache, false, dflash2_cache.loaded, no_stage);
                    plan.batch_b[bank] = rt.finish_reusable_batch();
                } catch (...) {
                    rt.cancel_batch();
                    throw;
                }
            }
            if (need_qsa_topk && !plan.batch_b_long[bank].id) {
                try {
                    rt.begin_reusable_batch("Qwen4 Batch B Long-Ctx (Layers 1..39 + LM)");
                    encode_fused_batch_b(rt, model_cache, s, plan, plan.engram_slice, row_format, bank,
                                         options.max_context_tokens, norm_topk, interleaved_gate_up, true,
                                         options.q4_kv_cache, false, dflash2_cache.loaded, no_stage);
                    plan.batch_b_long[bank] = rt.finish_reusable_batch();
                } catch (...) {
                    rt.cancel_batch();
                    throw;
                }
            }
            active_batch_b = need_qsa_topk ? plan.batch_b_long[bank] : plan.batch_b[bank];
        }
        // P1.1 + P1.2: Reusable Batch A (Layer 0) overlaps with QD=16 F_NOCACHE Engram reads;
        // Metal's GPU queue gates Batch B (Layers 1..39 + PLE + LM Head) on MTLSharedEvent!
        bool use_event_overlap = false;
        std::uint64_t wait_val = 0;
        if (streamer) {
            wait_val = ++engram_event_value;
            const auto start_prefetch = Clock::now();
            lease.ticket = streamer->prefetch(std::span(&single_row, 1),
                [rt_ptr = &rt, ev = engram_event, val = wait_val]() {
                    rt_ptr->signal_shared_event(ev, val);
                });
            eng_wait_ms = ms_since(start_prefetch);
            const auto active_slice = streamer->staged(lease.ticket).slice;
            if (active_slice.buffer.id == plan.engram_slice.buffer.id &&
                active_slice.offset_bytes == plan.engram_slice.offset_bytes &&
                active_slice.size_bytes == plan.engram_slice.size_bytes) {
                use_event_overlap = true;
            } else {
                // Defensive fallback if another ticket held slot 0: copy into bound slice before Batch B.
                const auto wait_start = Clock::now();
                const auto ready_slice = streamer->wait(lease.ticket).slice;
                eng_wait_ms += ms_since(wait_start);
                const auto src = rt.map_shared(ready_slice);
                std::memcpy(rt.map_shared(plan.engram_slice).data(), src.data(), src.size());
            }
        } else {
            fill_engram(rt, plan.engram_slice, std::span(&single_row, 1), seed);
        }

        // A GPU failure may have partially changed caches; require reset.
        s.valid = false;
        Submission sub_a{}, sub_b{};
        Timing timing_a{}, timing_b{};
        try {
            sub_a = rt.submit_reusable(plan.batch_a[bank]);
            if (model_cache.use_ane_ple(1)) {
                const auto source = streamer ? streamer->wait(lease.ticket).slice : plan.engram_slice;
                const auto format = streamer ? streamer->header().row_format : DType::Q4_BLOCK32;
                project_ane_ple(rt, *model_cache.ane_ple, source, format, 1, plan.ple_keys, plan.ple_values);
            }
            sub_b = use_event_overlap
                ? rt.submit_reusable(active_batch_b, std::pair{engram_event, wait_val})
                : rt.submit_reusable(active_batch_b);
            timing_b = rt.wait(sub_b);
            sub_b = {};
            timing_a = rt.wait(sub_a);
            sub_a = {};
        } catch (...) {
            if (sub_b.id) { try { (void)rt.wait(sub_b); } catch (...) {} }
            if (sub_a.id) { try { (void)rt.wait(sub_a); } catch (...) {} }
            throw;
        }
        if (streamer && lease.ticket.id) {
            // Propagate any background NVMe I/O error now that GPU reads have retired.
            const auto wait_start = Clock::now();
            (void)streamer->wait(lease.ticket);
            eng_wait_ms += ms_since(wait_start);
        }
        if (do_sample) {
            const auto* has_nan = mapped<const std::uint32_t>(rt, plan.topk_out_has_nan);
            if (has_nan[0] != 0u) throw std::runtime_error("nonfinite model logits");
            const TopKDist dist = build_target_probs(
                mapped<const float>(rt, plan.topk_out_vals),
                mapped<const std::uint32_t>(rt, plan.topk_out_ids), eff_k, sampling.opts);
            const TokenId tok = (sampling.opts.temperature <= 0.0f)
                ? dist.ids[0] : sample_from_dist(dist, sampling.next_uniform());
            sampling.record_token(rt, tok);
            result.greedy_token = tok;
        } else {
            // C6(b): NaN-safe GPU argmax check.
            const auto* out = mapped<const std::uint32_t>(rt, plan.argmax_out);
            if (out[1] != 0u) throw std::runtime_error("nonfinite model logits");
            if (out[0] >= V) throw std::runtime_error("GPU argmax returned no valid token");
            result.greedy_token = out[0];
        }
        result.stats.used_reusable_batches = true;
        result.stats.batch_a_gpu_ms = timing_a.gpu_ms;
        result.stats.batch_b_gpu_ms = timing_b.gpu_ms;
        if (timing_a.gpu_ms && timing_b.gpu_ms) result.gpu_ms = *timing_a.gpu_ms + *timing_b.gpu_ms;
    } else {
        // Profiled fused replay (greedy_only && profile) or public API full-logits decode (!greedy_only).
        BufferSlice engram_staged{};
        if (streamer) {
            const auto start_prefetch = Clock::now();
            auto issued = streamer->prefetch(std::span(&single_row, 1));
            eng_wait_ms = ms_since(start_prefetch);
            if (!issued) throw std::runtime_error("all Engram staging slots are busy");
            lease.ticket = *issued;
            const auto wait_start = Clock::now();
            engram_staged = streamer->wait(lease.ticket).slice;
            eng_wait_ms += ms_since(wait_start);
        } else {
            engram_staged = plan.engram_local;
            fill_engram(rt, engram_staged, std::span(&single_row, 1), seed);
        }
        const bool want_full_logits = !greedy_only;
        if (want_full_logits && !plan.full_logits.buffer.id) plan.full_logits = plan.arena.elements(V);
        std::uint32_t eff_k = 1u;
        BufferSlice seen_slice{};
        if (!want_full_logits && do_sample) {
            sampling.ensure_buffers(rt);
            plan.ensure_topk_buffers();
            eff_k = effective_top_k(sampling.opts);
            *mapped<LmHeadTopKParams>(rt, plan.topk_params) = LmHeadTopKParams{
                1u, H, V, 0u, eff_k, FusedDecodePlan::topk_groups,
                sampling.opts.presence_penalty, sampling.opts.repeat_penalty, 0u, 0u, 0u, 0u};
            seen_slice = sampling.token_seen_buf;
        }
        const auto row_format = streamer ? streamer->header().row_format : DType::Q4_BLOCK32;
        Batch batch(rt, profile ? "Qwen4 fused profile" : "Qwen4 fused decode");
        auto stage = [&](Stage id) {
            if (!profile) return;
            s.valid = false;
            profile->record(id, batch.finish());
            rt.begin_batch("Qwen4 profile stage");
        };
        encode_fused_batch_a(rt, model_cache, s, plan, bank, norm_topk, interleaved_gate_up, !profile, stage);
        if (model_cache.use_ane_ple(1)) {
            project_ane_ple(rt, *model_cache.ane_ple, engram_staged, row_format, 1, plan.ple_keys, plan.ple_values);
        }
        encode_fused_batch_b(rt, model_cache, s, plan, engram_staged, row_format, bank,
                             options.max_context_tokens, norm_topk, interleaved_gate_up, need_qsa_topk,
                             options.q4_kv_cache, want_full_logits, dflash2_cache.loaded, stage, seen_slice);
        s.valid = false;
        const auto timing = batch.finish();
        if (profile) profile->record(Stage::lm, timing);
        if (want_full_logits) {
            const auto* data = mapped<float>(rt, plan.full_logits);
            result.logits.assign(data, data + V);
            if (!std::ranges::all_of(result.logits, [](float x) { return std::isfinite(x); }))
                throw std::runtime_error("nonfinite model logits");
            if (do_sample) {
                const TokenId tok = sample_from_full_logits(result.logits, sampling, rt);
                sampling.record_token(rt, tok);
                result.greedy_token = tok;
            } else {
                result.greedy_token = static_cast<TokenId>(std::ranges::max_element(result.logits) - result.logits.begin());
            }
        } else if (do_sample) {
            const auto* has_nan = mapped<const std::uint32_t>(rt, plan.topk_out_has_nan);
            if (has_nan[0] != 0u) throw std::runtime_error("nonfinite model logits");
            const TopKDist dist = build_target_probs(
                mapped<const float>(rt, plan.topk_out_vals),
                mapped<const std::uint32_t>(rt, plan.topk_out_ids), eff_k, sampling.opts);
            const TokenId tok = (sampling.opts.temperature <= 0.0f)
                ? dist.ids[0] : sample_from_dist(dist, sampling.next_uniform());
            sampling.record_token(rt, tok);
            result.greedy_token = tok;
        } else {
            const auto* out = mapped<const std::uint32_t>(rt, plan.argmax_out);
            if (out[1] != 0u) throw std::runtime_error("nonfinite model logits");
            if (out[0] >= V) throw std::runtime_error("GPU argmax returned no valid token");
            result.greedy_token = out[0];
        }
        result.gpu_ms = timing.gpu_ms;
    }

    // Keep MTP KV cache and last_trunk_h synchronized ONLY when MTP is loaded (0 overhead for pure M=1!).
    if (mtp_cache.loaded) {
        if (s.has_last_trunk_h && pos >= 1 && s.mtp_pos == pos - 1) {
            (void)sync_mtp_kv_only(std::span(&token, 1), s.last_trunk_h, pos - 1);
        }
        std::memcpy(mapped<float>(rt, s.last_trunk_h), mapped<const float>(rt, plan.streams), SH * sizeof(float));
        s.has_last_trunk_h = true;
    }
    if (dflash2_cache.loaded) {
        const auto df2_gpu = append_dflash2_pending_taps(plan.dflash2_taps, 1u);
        if (df2_gpu && result.gpu_ms) *result.gpu_ms += *df2_gpu;
    }

    s.tokens.push_back(token);
    s.valid = true;
    result.context_tokens = end;
    result.wall_ms = ms_since(start);
    return result;
}

DecodeResult Qwen4Engine::Impl::forward(std::span<const TokenId> input, bool want_logits,
                                        std::span<const TokenId> mtp_next_tokens,
                                        Arena* shared_prefill_work, engram::PrefetchTicket* pipelined_ticket,
                                        std::span<const TokenId> next_chunk_tokens,
                                        std::uint32_t dflash2_keep_from, std::vector<TokenId>* row_predictions) {
    if (!sequence || !sequence->valid) throw std::logic_error("no usable sequence; load weights or reset");
    auto& s = *sequence;
    if (input.empty() || input.size() > options.max_context_tokens - s.tokens.size() ||
        std::ranges::any_of(input, [](TokenId id) { return id >= V; }))
        throw std::invalid_argument("invalid token ID or context limit exceeded");
    auto* profile = DecodeScope::active ? DecodeScope::active->profile : nullptr;
    const auto lm_type = model_cache.lm_head.type;
    const bool greedy_only = DecodeScope::active && lm_type == DType::Q4_G64;
    if (input.size() == 1 && want_logits && mtp_next_tokens.empty() && model_cache.all_q4) {
        if (!fused_plan || !fused_plan->valid) build_fused_plan();
        if (fused_plan && fused_plan->valid) return forward_fused_q4_m1(input[0], greedy_only, profile);
    }
    const auto start = Clock::now();
    const auto t = static_cast<std::uint32_t>(input.size());
    const auto pos = static_cast<std::uint32_t>(s.tokens.size());
    const auto end = pos + t;
    if (end > s.tokens.capacity()) s.tokens.reserve(std::min<std::size_t>(options.max_context_tokens,
        std::max<std::size_t>(end, s.tokens.capacity() * 2)));

    // Hash against a local rolling window so only successfully executed tokens
    // are committed. Start NVMe I/O before embedding and encoding layer zero.
    std::array<TokenId, ngram_size - 1> prior{};
    prior.fill(eos_token_id);
    std::copy(s.tokens.end() - std::min(s.tokens.size(), prior.size()), s.tokens.end(),
              prior.end() - std::min(s.tokens.size(), prior.size()));
    const auto& pipes = model_cache.pipes;
    engram::HeadRows single_row;
    std::vector<engram::HeadRows> prefill_rows;
    if (t != 1) prefill_rows.resize(t);
    auto rows = t == 1 ? std::span(&single_row, 1) : std::span(prefill_rows);
    std::size_t row_index = 0;
    for (const auto token : input) {
        rows[row_index++] = engram::ngram_rows(engram::shift_ignore_eos(token, prior), model_cache.primes, model_cache.multipliers);
        std::move(prior.begin() + 1, prior.end(), prior.begin());
        prior.back() = token;
    }
    TicketLease lease{streamer.get()};
    std::optional<Arena> local_prefill_work;
    Arena* work_ptr = nullptr;
    if (t == 1) {
        work_ptr = &decode_work;
    } else if (shared_prefill_work) {
        work_ptr = shared_prefill_work;
    } else {
        local_prefill_work.emplace(rt);
        work_ptr = &*local_prefill_work;
    }
    auto& work = *work_ptr;
    work.rewind();
    BufferSlice staged{};
    bool copy_staged = false;
    double eng_wait_ms = 0.0;
    if (streamer) {
        if (pipelined_ticket && pipelined_ticket->id) {
            lease.ticket = *pipelined_ticket;
            *pipelined_ticket = {};
        } else {
            const auto start_prefetch = Clock::now();
            auto issued = streamer->prefetch(rows);
            // A mapped streamer can do synchronous I/O in prefetch() itself.
            eng_wait_ms = ms_since(start_prefetch);
            if (!issued) throw std::runtime_error("all Engram staging slots are busy");
            lease.ticket = *issued;
        }
        if (streamer->ready(lease.ticket)) {
            staged = streamer->wait(lease.ticket).slice;
        } else if (!profile && !model_cache.use_ane_ple(t)) {
            // Keep encoding while the worker finishes asynchronous reads.
            auto& staging = t == 1 ? decode_staging : work;
            if (t == 1) staging.rewind();
            staged = staging.take(std::uint64_t{t} * ngram_heads * streamer->header().row_stride_bytes(), "Engram submission staging");
            copy_staged = true;
        }
    } else {
        staged = work.take(std::uint64_t{t} * page_bytes_per_token, "procedural Engram staging");
        fill_engram(rt, staged, rows, seed);
    }
    const auto streams = work.elements(t * SH), mixed = work.elements(t * H), inject = work.elements(t * S);
    const auto block = work.elements(t * H), dummy = work.take(16, "unused argument", true);
    const auto normed = work.elements(t * SH), low = work.elements(t * R);
    const auto half_streams = work.elements<Half>(t * SH), half_hidden = work.elements<Half>(t * H);
    const auto qkv = work.elements<Half>(t * DQKV), z = work.elements<Half>(t * DV);
    const auto a = work.elements<Half>(t * DH), b = work.elements<Half>(t * DH);
    const auto recurrent_out = work.elements<Half>(t * DV);
    const auto ids = work.elements<std::int32_t>(t * TopK), probs = work.elements(t * TopK);
    const bool wide_lm = row_predictions && pipes.has_mpp && lm_type == DType::Q4_G64 && t >= 24u;
    const auto logits = wide_lm ? work.elements(std::uint64_t{t} * V) :
        (want_logits && !row_predictions ? work.elements(V) : dummy);
    std::optional<ArgmaxWork> argmax;
    if (want_logits && !row_predictions && lm_type == DType::Q4_G64) argmax.emplace(work);
    BufferSlice partial_values{}, partial_indices{}, partial_nan{}, row_ids{};
    constexpr auto lm_groups = SpecVerifyPlan::lm_groups;
    if (row_predictions) {
        partial_values = work.elements(t * lm_groups);
        partial_indices = work.elements<std::uint32_t>(t * lm_groups);
        partial_nan = work.elements<std::uint32_t>(t * lm_groups);
        row_ids = work.elements<std::uint32_t>(2 * t);
    }
    const bool dense_q4_skip_idx = (t >= 4u && options.q4_kv_cache && pipes.has_mpp && model_cache.all_q4);
    QsaWork qsa(work, pos, t, options.max_context_tokens, options.q4_kv_cache, dense_q4_skip_idx);
    MppPrefillScratch mpp{};
    if (t >= 32u && model_cache.all_q4 && pipes.has_mpp) {
        mpp.w_half = work.elements<Half>(MppPrefillScratch::max_w_elems);
        mpp.x_half = work.elements<Half>(std::uint64_t{t} * SH);
        mpp.enabled = true;
    }

    // Host gathers only requested embedding rows; all inter-layer data stays on GPU.
    write_embed_streams(model_cache, input, mapped<float>(rt, streams));

    const auto dp = delta_params(t);
    const HyperConnParams hp{t, H, S, R, rms_norm_eps, 1, {}};
    BufferSlice hc_projected{}, delta_float{}, delta_state_float{}, delta_packed{}, convolved{};
    BufferSlice wy_q_hat{}, wy_k_hat{}, wy_v_conv{}, wy_g_log{}, wy_beta{};
    BufferSlice wy_W{}, wy_U{}, wy_qk_causal{}, wy_G_last{}, wy_q_scaled{}, wy_k_decay{}, wy_o_raw{};
    BufferSlice router_logits{}, shared_zero{}, shared_g{}, shared_u{}, shared_d{}, shared_coeff{};
    BufferSlice moe_inter{}, moe_shared{}, shared_zero_q4{}, hc_sq_buf{}, hc_sq_dummy{};
    BufferSlice moe_grp_offsets{}, moe_grp_pair_tok{}, moe_grp_pair_w{}, moe_grp_slot_pair{};
    BufferSlice moe_grp_active{}, moe_grp_active_cnt{}, moe_grp_max_rows{};
    BufferSlice moe_grp_in{}, moe_grp_inter{}, moe_grp_down{};
    const bool capture_df2_taps = dflash2_cache.loaded && (dflash2_keep_from == ~0u || end > dflash2_keep_from);
    BufferSlice df2_taps = capture_df2_taps ? work.elements(std::uint64_t{t} * dflash2_fc_in_dim) : BufferSlice{};
    auto mix = [&](const MixerWeights& w, bool injection) {
        auto params = hp;
        params.compute_injection = injection;
        if (mpp.enabled && w.affine_q4 && w.up_repacked.buffer.id) {
            if (!hc_projected.buffer.id) hc_projected = work.elements(t * SH);
            const RMSNormParams rms{t, SH, H, RMSNormMode::one_plus_weight, rms_norm_eps, {}};
            const auto& rms_pipe = pipes.get<rms_kernel>();
            launch(rt, rms_pipe, rms, {t * S}, simd_group(rms_pipe), groups, {streams, w.norm.slice, normed, normed});
            linear_prefill_mpp(rt, pipes, mpp, {t, SH, R, 0}, normed, w.down, low, !injection);
            if (injection) linear(rt, {t, SH, S, 0}, normed, w.inject, inject);
            launch(rt, pipes.get<hc_activate>(), params, {t * R}, tg128, threads, {low, injection ? inject : dummy});
            const LinearWeight up_repacked_w{pipes, {w.up_repacked, DType::Q4_G64}};
            linear_prefill_mpp(rt, pipes, mpp, {t, R, SH, 0}, low, up_repacked_w, hc_projected);
            launch(rt, pipes.get<hc_reduce_repacked>(), params, {t * H}, tg128, threads, {normed, hc_projected, mixed});
            return;
        }
        if (w.up_repacked.buffer.id) {
            if (!hc_sq_buf.buffer.id) hc_sq_buf = work.elements(t * S);
            if (!hc_sq_dummy.buffer.id) hc_sq_dummy = work.elements(t * S);
            params.reserved[0] = hc_flag_stream_sq_norm | hc_flag_repacked_mix_up;
            launch(rt, pipes.get<stream_sq_init>(), params, {S, t}, tg256, groups, {streams, hc_sq_buf});
            const std::uint32_t projections = R + (injection ? S : 0u);
            launch(rt, pipes.get<hc_q4_down_fused>(), params, {ceil_div(projections, 2u), t}, tg128, groups,
                   {streams, w.norm.slice, hc_sq_buf, w.down.slice,
                    injection ? w.inject.slice : dummy, low, injection ? inject : dummy});
            launch(rt, pipes.get<hc_q4_up_repacked>(), params, {ceil_div(H, 16u), t}, tg256, groups,
                   {streams, w.norm.slice, hc_sq_buf, low, w.up_repacked, hc_sq_dummy, mixed});
            return;
        }
        if (w.affine_q4 || w.fp16) {
            mix_streams(rt, pipes, params, streams, w.norm.slice, w.down.slice, w.up.slice, injection ? w.inject.slice : dummy,
                        mixed, injection ? inject : dummy, normed, low, w.affine_q4);
            return;
        }
        if (!hc_projected.buffer.id) hc_projected = work.elements(t * SH);
        const RMSNormParams rms{t, SH, H, RMSNormMode::one_plus_weight, rms_norm_eps, {}};
        const auto& pipe = pipes.get<rms_kernel>();
        launch(rt, pipe, rms, {t * S}, simd_group(pipe), groups, {streams, w.norm.slice, normed, normed});
        linear(rt, {t, SH, R, 0}, normed, w.down, low, !injection);
        if (injection) linear(rt, {t, SH, S, 0}, normed, w.inject, inject);
        launch(rt, pipes.get<hc_activate>(), params, {t * R}, tg128, threads, {low, injection ? inject : dummy});
        linear(rt, {t, R, SH, 0}, low, w.up, hc_projected);
        launch(rt, pipes.get<hc_reduce>(), params, {t * H}, tg128, threads, {normed, hc_projected, mixed});
    };
    auto residual = [&] {
        const auto& pipe = pipes.get<hc_inject>();
        launch(rt, pipe, hp, {t * SH}, simd_group(pipe), threads, {streams, block, inject, streams});
    };

    auto finish_engram_staging = [&] {
        if (!copy_staged) return;
        const auto wait_start = Clock::now();
        const auto rows_ready = streamer->wait(lease.ticket).slice;
        eng_wait_ms += ms_since(wait_start);
        const auto bytes = rt.map_shared(rows_ready);
        std::memcpy(rt.map_shared(staged).data(), bytes.data(), bytes.size());
        streamer->release(lease.ticket);
        lease.ticket = {};
        copy_staged = false;
    };
    // Bound command-buffer duration for large prefills and long-context sparse attention.
    // Keep the original token tiles and split only at complete layer boundaries.
    const bool split_prefill = !profile && (t >= 128 || (t >= 16 && end >= 32768));
    std::optional<double> preceding_gpu_ms = 0.0;
    Batch batch(rt, t == 1 ? "Qwen4 decode" : "Qwen4 prefill chunk");
    // Submit only once in normal decode. In the diagnostic replay, split at
    // stage boundaries and use Metal's GPU feedback, not CPU submit/wait time.
    auto stage = [&](Stage id) {
        if (!profile) return;
        s.valid = false; // Earlier stage submissions may already have modified the caches.
        profile->record(id, batch.finish());
        rt.begin_batch("Qwen4 profile stage");
    };
    for (std::uint32_t l = 0; l < num_hidden_layers; ++l) {
        const auto& layer = model_cache.layers[l];
        auto& state = s.layers[l];
        if (l + 1 == ple_layer_ids[0]) {
            if (!staged.buffer.id && lease.ticket.id) {
                const auto wait_start = Clock::now();
                staged = streamer->wait(lease.ticket).slice;
                eng_wait_ms += ms_since(wait_start);
            }
            // The streamer returns exactly the requested bytes. The shader uses a packed
            // token stride for compact rows and a per-head stride for legacy wire pages.
            const auto token_bytes = static_cast<std::uint32_t>(staged.size_bytes / t);
            const auto row_format = streamer ? streamer->header().row_format : DType::Q4_BLOCK32;
            const auto pp = ple_params(t, token_bytes == page_bytes_per_token ? format::engram_page_bytes : token_bytes, row_format);
            const auto& w = model_cache.ple;
            const bool split_ple = w.key.type != DType::FP16 || w.value.type != DType::FP16;
            if (split_ple) {
                // C6(a): FP32-native PLE Engram injection (no FP32->FP16->FP32 stream round-trip!).
                const auto keys = work.elements(t * SH), values = work.elements(t * H);
                const auto ple_sq = work.elements(t * S);
                if (model_cache.use_ane_ple(t)) {
                    project_ane_ple(rt, *model_cache.ane_ple, staged, row_format, t, keys, values);
                } else {
                    const auto embeddings = work.elements(t * ple_embed_dim);
                    launch(rt, pipes.get<ple_unpack>(), pp, {t * ple_embed_dim}, tg128, threads, {staged, embeddings});
                    if (mpp.enabled && w.key.type == DType::Q4_G64 && w.value.type == DType::Q4_G64) {
                        const auto emb_half = cast_to_half_mpp(rt, pipes, mpp, t, ple_embed_dim, embeddings, 0, true);
                        linear_prefill_mpp(rt, pipes, mpp, {t, ple_embed_dim, SH, 0}, embeddings, w.key, keys, false, emb_half);
                        linear_prefill_mpp(rt, pipes, mpp, {t, ple_embed_dim, H, 0}, embeddings, w.value, values, true, emb_half);
                    } else {
                        linear(rt, {t, ple_embed_dim, SH, 0}, embeddings, w.key, keys, false);
                        linear(rt, {t, ple_embed_dim, H, 0}, embeddings, w.value, values);
                    }
                }
                launch(rt, pipes.get<ple_fp32>(), pp, {S, 1}, tg256, groups,
                    {streams, keys, values, w.norm_key.slice, w.norm_query.slice, w.norm_conv.slice, w.conv.slice,
                     s.ple_history, ple_sq});
            } else {
                cast(rt, pipes, true, streams, half_streams, t * SH);
                const auto flags = constant(rt, row_format == DType::Q4_BLOCK32 ? 1u : 0u);
                launch(rt, pipes.get<ple_kernel>(), pp, {S, 1}, tg256, groups,
                    {staged, half_streams, w.key.slice, w.value.slice, w.norm_key.slice, w.norm_query.slice,
                     w.norm_conv.slice, w.conv.slice, s.ple_history, flags, dummy});
                cast(rt, pipes, false, half_streams, streams, t * SH);
            }
            stage(Stage::ple);
        }
        mix(layer.attn_mix, true);
        stage(Stage::hc);
        if (capture_df2_taps) {
            if (const int tap = dflash2_tap_index(l); tap >= 0) {
                encode_scatter_tap(rt, pipes, mixed, df2_taps, t, static_cast<std::uint32_t>(tap));
            }
        }
        if (layer_types[l] == LayerType::linear_attention) {
            const auto& w = layer.delta;
            constexpr std::array widths{DQKV, DV, DH, DH};
            const auto ot = w.out.type;
            const bool fast = t == 1 && w.q4_proj && ot == DType::Q4_G64;
            auto qkv_in = qkv, z_in = z, a_in = a, b_in = b;
            if (w.q4_proj) {
                // Q2's scan ABI takes FP16 inputs. Round all independent
                // projections with one pack dispatch, after the projection join.
                constexpr auto total = DQKV + DV + 2 * DH;
                if (!delta_packed.buffer.id) delta_packed = work.elements<Half>(t * total);
                if (!delta_float.buffer.id || delta_float.size_bytes < t * total * sizeof(float))
                    delta_float = work.elements(t * total);
                BufferSlice mixed_half{};
                if (mpp.enabled) mixed_half = cast_to_half_mpp(rt, pipes, mpp, t, H, mixed, 0, true);
                for (std::uint32_t j = 0, offset = 0; j < widths.size(); ++j) {
                    const auto n = widths[j] * t;
                    const auto out_slice = sub_slice(delta_float, offset * sizeof(float), n * sizeof(float));
                    if (mpp.enabled) {
                        linear_prefill_mpp(rt, pipes, mpp, {t, H, widths[j], 0}, mixed, w.proj[j], out_slice, false, mixed_half);
                    } else {
                        linear(rt, {t, H, widths[j], 0}, mixed, w.proj[j], out_slice, false);
                    }
                    offset += n;
                }
                rt.barrier();
                cast(rt, pipes, true, delta_float, delta_packed, t * total);
                qkv_in = sub_slice(delta_packed, 0, t * DQKV * sizeof(Half));
                z_in = sub_slice(delta_packed, t * DQKV * sizeof(Half), t * DV * sizeof(Half));
                a_in = sub_slice(delta_packed, t * (DQKV + DV) * sizeof(Half), t * DH * sizeof(Half));
                b_in = sub_slice(delta_packed, t * (DQKV + DV + DH) * sizeof(Half), t * DH * sizeof(Half));
            } else {
                const std::array outputs{qkv, z, a, b};
                for (std::uint32_t j = 0; j < widths.size(); ++j) {
                    const auto& proj = w.proj[j];
                    const auto width = widths[j];
                    if (proj.type != DType::FP16) {
                        if (!delta_float.buffer.id) delta_float = work.elements(t * DQKV);
                        linear(rt, {t, H, width, 0}, mixed, proj, delta_float);
                        cast(rt, pipes, true, delta_float, outputs[j], t * width);
                    } else {
                        const auto& pipe = pipes.get<delta_proj>();
                        const auto tg = simd_group(pipe, width == DH ? 2 : 8);
                        launch(rt, pipe, std::array{width, H, t, 0u},
                               {ceil_div(width, simds_per_group(pipe, tg)), t}, tg, groups,
                               {mixed, proj.slice, outputs[j]}, j + 1 == widths.size());
                    }
                }
            }
            stage(Stage::delta_proj);
            const auto active_rec = s.state_bank == 0 ? state.recurrent : state.recurrent_alt;
            if (fast) {
                if (!convolved.buffer.id) convolved = work.elements(DQKV);
                delta_fast_scan(rt, pipes, dp, qkv_in, z_in, a_in, b_in, state.conv, w.conv.slice,
                                w.log_float, w.bias_float, w.norm.slice, active_rec, convolved, recurrent_out);
            } else if (t >= 16u && pipes.has_mpp) {
                const auto num_chunks = ceil_div(t, 64u);
                const auto t_pad = num_chunks * 64u;
                if (!wy_q_hat.buffer.id) {
                    wy_q_hat     = work.elements<Half>(std::uint64_t{linear_num_key_heads} * t_pad * 128u);
                    wy_k_hat     = work.elements<Half>(std::uint64_t{linear_num_key_heads} * t_pad * 128u);
                    wy_v_conv    = work.elements<Half>(std::uint64_t{DH} * t_pad * 128u);
                    wy_g_log     = work.elements(std::uint64_t{DH} * t_pad);
                    wy_beta      = work.elements(std::uint64_t{DH} * t_pad);
                    wy_W         = work.elements<Half>(std::uint64_t{DH} * t_pad * 128u);
                    wy_U         = work.elements<Half>(std::uint64_t{DH} * t_pad * 128u);
                    wy_qk_causal = work.elements<Half>(std::uint64_t{DH} * num_chunks * 64u * 64u);
                    wy_G_last    = work.elements(std::uint64_t{DH} * num_chunks);
                    wy_q_scaled  = work.elements<Half>(std::uint64_t{DH} * t_pad * 128u);
                    wy_k_decay   = work.elements<Half>(std::uint64_t{DH} * t_pad * 128u);
                    wy_o_raw     = work.elements(std::uint64_t{t} * DH * DVD);
                }
                const auto dp_buf = constant(rt, dp);
                launch(rt, pipes.get<dn_prefill_conv_prep>(), dp_buf,
                       {2u * linear_num_key_heads + DH, 1u}, tg256, groups,
                       {qkv_in, a_in, b_in, state.conv, w.conv.slice, w.log_float, w.bias_float,
                        wy_q_hat, wy_k_hat, wy_v_conv, wy_g_log, wy_beta});
                launch(rt, pipes.get_mpp<dn_prefill_wy_factor>(), dp_buf,
                       {DH, num_chunks, 1u}, tg128, groups,
                       {wy_q_hat, wy_k_hat, wy_v_conv, wy_g_log, wy_beta,
                        wy_W, wy_U, wy_qk_causal, wy_G_last, wy_q_scaled, wy_k_decay});
                launch(rt, pipes.get_mpp<dn_prefill_wy_rec>(), dp_buf,
                       {DH, ceil_div(DVD, 32u), 1u}, tg128, groups,
                       {wy_q_scaled, wy_k_decay, wy_W, wy_U, wy_qk_causal, wy_G_last, active_rec, wy_o_raw});
                launch(rt, pipes.get<dn_prefill_out_norm>(), dp_buf,
                       {ceil_div(t * DH, 8u)}, tg256, groups,
                       {wy_o_raw, z_in, w.norm.slice, recurrent_out});
            } else {
                launch(rt, t == 1 ? pipes.get<dn_decode>() : pipes.get<dn_prefill>(), dp, {linear_num_key_heads, 1}, tg256, groups,
                    {qkv_in, z_in, a_in, b_in, state.conv, w.conv.slice, w.log_float, w.bias_float,
                     w.norm.slice, active_rec, recurrent_out});
            }
            stage(Stage::delta_scan);
            bool delta_injected = false;
            if (ot != DType::FP16) {
                if (linear_prefill_mpp_half_in(rt, pipes, mpp, {t, DV, H, 0}, recurrent_out, w.out, block)) {
                    delta_injected = false;
                } else {
                    if (!delta_state_float.buffer.id) delta_state_float = work.elements(t * DV);
                    cast(rt, pipes, false, recurrent_out, delta_state_float, t * DV);
                    if (ot == DType::Q4_G64) {
                        linear_inject(rt, pipes, {t, DV, H, 0}, delta_state_float, w.out.slice, inject, streams);
                        delta_injected = true;
                    } else {
                        linear(rt, {t, DV, H, 0}, delta_state_float, w.out, block);
                    }
                }
            } else {
                launch(rt, pipes.get<dn_out>(), dp, {ceil_div(H, 8), t, 1}, tg256, groups,
                       {recurrent_out, w.out.slice, half_hidden, constant(rt, 0u)});
                cast(rt, pipes, false, half_hidden, block, t * H);
            }
            if (!delta_injected) residual();
            stage(Stage::delta_out);
        } else {
            // QSA dispatch uses the per-layer, fixed-capacity cache.
            if (!qsa.run(work, pipes, mixed, block, state, layer.qsa, streams, inject, mpp.enabled ? &mpp : nullptr))
                residual();
            stage(Stage::qsa);
        }
        mix(layer.mlp_mix, true);
        stage(Stage::hc);
        MoEParams moe{t, H, E, TopK, I, SI, std::uint32_t(norm_topk), 0};
        const auto& w = layer.moe;
        BufferSlice moe_mixed_half{};
        if (mpp.enabled && w.router.type == DType::FP16 && E >= 256u) {
            if (!router_logits.buffer.id) router_logits = work.elements(t * E);
            moe_mixed_half = cast_to_half_mpp(rt, pipes, mpp, t, H, mixed, 0, true);
            const MatMul2dParams rmp{t, E, H, matmul_transpose_b, H, H, E, 0};
            if (t >= 128u) {
                launch(rt, pipes.get_mpp<mm_half_64>(), rmp, {ceil_div(E, 64u), ceil_div(t, 64u)}, tg128, groups,
                       {moe_mixed_half, w.router.slice, router_logits});
            } else {
                launch(rt, pipes.get_mpp<mm_half>(), rmp, {ceil_div(E, 32u), ceil_div(t, 32u)}, tg128, groups,
                       {moe_mixed_half, w.router.slice, router_logits});
            }
            launch(rt, pipes.get<router_topk>(), moe, {t}, tg256, groups, {router_logits, ids, probs});
        } else if (w.router.type != DType::FP16 || t == 1) {
            // Distribute single-token projections across GPU cores before
            // stable Top-8 selection. Keep the fused FP16 router for prefill.
            if (!router_logits.buffer.id) router_logits = work.elements(t * E);
            route_projected(rt, pipes, moe, mixed, w.router, router_logits, ids, probs);
        } else {
            route(rt, pipes.get<router_kernel>(), moe, mixed, w.router.slice, ids, probs);
        }
        stage(Stage::router);
        const auto split_shared = w.split_shared;
        auto routed = w.fused;
        const bool use_grouped_moe = (t >= 8u) && pipes.has_mpp && (w.q4 || w.q3) && !split_shared &&
                                     (H % 128u == 0u) && (I % 128u == 0u);
        if (use_grouped_moe) {
            if (!shared_g.buffer.id) {
                shared_g = work.elements(t * SI);
                shared_u = work.elements(t * SI);
                shared_d = work.elements(t * H);
                shared_coeff = work.elements(t);
            }
            if (!moe_grp_offsets.buffer.id) {
                moe_grp_offsets = work.elements<std::uint32_t>(E + 1);
                moe_grp_pair_tok = work.elements<std::uint32_t>(t * TopK);
                moe_grp_pair_w = work.elements(t * TopK);
                moe_grp_slot_pair = work.elements<std::uint32_t>(t * TopK);
                moe_grp_active = work.elements<std::uint32_t>(E);
                moe_grp_active_cnt = work.elements<std::uint32_t>(1);
                moe_grp_max_rows = work.elements<std::uint32_t>(1);
                moe_grp_in = work.elements<Half>(std::uint64_t{t} * TopK * H);
                moe_grp_inter = work.elements<Half>(std::uint64_t{t} * TopK * I);
                moe_grp_down = work.elements(std::uint64_t{t} * TopK * H);
            }
            // Stage 1: GPU routing histogram + exclusive prefix sum + pair scatter (ZERO CPU sync).
            launch(rt, pipes.get<moe_prefill_plan>(), moe, {1}, tg256, groups,
                   {ids, probs, moe_grp_offsets, moe_grp_pair_tok, moe_grp_pair_w, moe_grp_slot_pair,
                    moe_grp_active, moe_grp_active_cnt, moe_grp_max_rows});
            // Stage 2: Gather FP32 hidden [t, H] -> grouped FP16 [total_pairs, H].
            launch(rt, pipes.get<moe_prefill_gather>(), moe, {t * TopK}, tg256, groups,
                   {mixed, moe_grp_offsets, moe_grp_pair_tok, moe_grp_in});
            // Shared expert (uses M5 MPP dense prefill when t >= 32, reusing moe_mixed_half).
            if (mpp.enabled && !moe_mixed_half.buffer.id) {
                moe_mixed_half = cast_to_half_mpp(rt, pipes, mpp, t, H, mixed, 0, true);
            }
            linear_prefill_mpp(rt, pipes, mpp, {t, H, SI, 0}, mixed, w.shared_gate, shared_g, false, moe_mixed_half);
            linear_prefill_mpp(rt, pipes, mpp, {t, H, SI, 0}, mixed, w.shared_up, shared_u, false, moe_mixed_half);
            linear(rt, {t, H, 1, 0}, mixed, w.shared_coeff, shared_coeff, true);
            launch(rt, pipes.get<swiglu_kernel>(), t * SI, {t * SI}, tg128, threads, {shared_g, shared_u}, false);
            launch(rt, pipes.get<sigmoid_inplace>(), t, {t}, tg128, threads, {shared_coeff}, true);
            linear_prefill_mpp(rt, pipes, mpp, {t, SI, H, 0}, shared_g, w.shared_down, shared_d, true);
            // Stage 3: Grouped 1x-weight-read Gate+Up+SwiGLU via M5 MPP Neural Accelerators.
            auto moe_gu = moe;
            if (interleaved_gate_up) moe_gu.reserved |= moe_flag_interleaved_gate_up;
            const auto& grp_gu = w.q3 ? pipes.get_mpp<moe_prefill_q3_gu>() : pipes.get_mpp<moe_prefill_q4_gu>();
            launch(rt, grp_gu, moe_gu, {ceil_div(I, 32u), E}, tg128, groups,
                   {moe_grp_in, moe_grp_offsets, w.gate_up.slice, moe_grp_inter});
#ifdef QWEN4_COLLECT_HESSIAN
            if (auto& moments = precision::moments[l]) {
                if (!w.q3) throw std::runtime_error("calibration requires Q3 routed weights");
                s.valid = false;
                static_cast<void>(batch.finish());
                moments->collect(t * TopK, mapped<const std::uint32_t>(rt, moe_grp_offsets),
                                 mapped<const Half>(rt, moe_grp_in), mapped<const Half>(rt, moe_grp_inter));
                rt.begin_batch("Qwen4 calibration continuation");
            }
#endif
            stage(Stage::moe_gate);
            // Stage 4a: Grouped 1x-weight-read Down projection via M5 MPP Neural Accelerators.
            const auto& grp_dn = w.q3 ? pipes.get_mpp<moe_prefill_q3_dn>() : pipes.get_mpp<moe_prefill_q4_dn>();
            launch(rt, grp_dn, moe, {ceil_div(H, 32u), E}, tg128, groups,
                   {moe_grp_inter, moe_grp_offsets, w.down.slice, moe_grp_down});
            // Stage 4b: Zero-atomic weighted Top-K + shared reduce + fused HC residual inject into streams.
            moe.reserved = moe_flag_fuse_hc_inject;
            launch(rt, pipes.get<moe_prefill_scatter>(), moe, {ceil_div(H, 256u), t}, tg256, groups,
                   {moe_grp_down, moe_grp_slot_pair, probs, shared_d, shared_coeff, streams, inject, dummy});
        } else if (w.q4 || (w.q3 && !split_shared)) {
            if (!moe_inter.buffer.id) {
                moe_inter = work.elements<Half>(t * (TopK + 1) * std::max(I, SI));
                moe_shared = work.elements(t);
            }
            if (split_shared) {
                // The affine ABI requires at least one G64 group in the shared
                // slot. Bind a zero matrix and run the real shared branch below.
                moe.shared_intermediate_size = format::q4_g64_elements;
                if (!shared_zero_q4.buffer.id) shared_zero_q4 = work.take(H * format::q4_g64_row_bytes(64), {}, true);
                std::fill(routed.begin() + 2, routed.end(), shared_zero_q4);
            }
            auto moe_gu = moe;
            if (interleaved_gate_up) moe_gu.reserved |= moe_flag_interleaved_gate_up;
            if (w.q3) {
                moe_gate_up_q3_v2(rt, pipes, moe_gu, mixed, dummy, ids, probs, routed, moe_inter, moe_shared);
                stage(Stage::moe_gate);
                if (!split_shared) moe.reserved = moe_flag_fuse_hc_inject;
                moe_down_q3_v2(rt, pipes, moe, moe_inter, ids, probs, moe_shared, routed,
                               split_shared ? block : streams, inject, dummy);
            } else {
                moe_gate_up_q4_v2(rt, pipes, moe_gu, mixed, dummy, ids, probs, routed, moe_inter, moe_shared);
                stage(Stage::moe_gate);
                if (!split_shared) moe.reserved = moe_flag_fuse_hc_inject;
                moe_down_q4_v2(rt, pipes, moe, moe_inter, ids, probs, moe_shared, routed,
                               split_shared ? block : streams, inject, dummy);
            }
        } else {
            if (profile) profile->combined_moe = true;
            const auto& fused = w.gate_up.type == DType::Q3_G64 ? pipes.get<moe_q3>() : pipes.get<moe_decode>();
            if (split_shared) {
                if (!shared_zero.buffer.id) shared_zero = work.elements<Half>(H, true);
                moe.shared_intermediate_size = 1;
                std::fill(routed.begin() + 2, routed.end(), shared_zero);
            }
            apply_moe(rt, fused, moe, mixed, ids, probs, routed, block, moe_output_splits(t));
        }
        if (split_shared) {
            if (!shared_g.buffer.id) {
                shared_g = work.elements(t * SI);
                shared_u = work.elements(t * SI);
                shared_d = work.elements(t * H);
                shared_coeff = work.elements(t);
            }
            linear(rt, {t, H, SI, 0}, mixed, w.shared_gate, shared_g, false);
            linear(rt, {t, H, SI, 0}, mixed, w.shared_up, shared_u, false);
            linear(rt, {t, H, 1, 0}, mixed, w.shared_coeff, shared_coeff);
            launch(rt, pipes.get<swiglu_kernel>(), t * SI, {t * SI}, tg128, threads, {shared_g, shared_u});
            linear(rt, {t, SI, H, 0}, shared_g, w.shared_down, shared_d);
            launch(rt, pipes.get<shared_add>(), moe, {t * H}, tg128, threads, {shared_d, shared_coeff, block});
        }
        if (!moe.reserved) residual();
        stage(Stage::moe_down);
        if (split_prefill && (l + 1) % full_attention_interval == 0 && l + 1 < num_hidden_layers) {
            finish_engram_staging();
            s.valid = false;
            const auto part = batch.finish();
            if (part.gpu_ms && preceding_gpu_ms) *preceding_gpu_ms += *part.gpu_ms;
            else preceding_gpu_ms.reset();
            rt.begin_batch("Qwen4 prefill chunk");
        }
    }
    if (want_logits) {
        mix(model_cache.final_mix, false);
        stage(Stage::final_hc);
        if (row_predictions) {
            if (wide_lm) {
                const LmHeadParams params{t, H, V, 0};
                launch(rt, pipes.get_mpp<linear_q4_mpp>(), params, {ceil_div(V, 64u), ceil_div(t, 64u)},
                       tg128, groups, {mixed, model_cache.lm_head.slice, logits});
                launch(rt, pipes.get<logits_argmax_stripes>(), params, {lm_groups, ceil_div(t, 8u)}, tg256, groups,
                       {logits, partial_values, partial_indices, partial_nan});
            } else {
                launch(rt, pipes.get<lm_q4_g64_argmax_batch>(), LmHeadParams{t, H, V, 0}, {lm_groups}, tg256, groups,
                       {mixed, model_cache.lm_head.slice, partial_values, partial_indices, partial_nan});
            }
            launch(rt, pipes.get<argmax2_safe_batch>(), lm_groups, {t}, tg256, groups,
                   {partial_values, partial_indices, partial_nan, row_ids}, false);
        } else {
            linear(rt, {1, H, V, t - 1}, mixed, model_cache.lm_head, logits, argmax.has_value());
            if (argmax) argmax->run(rt, pipes, V, logits);
        }
    }
    finish_engram_staging();
    // Pipeline the next prefill chunk's NVMe Engram reads while the GPU executes this chunk!
    if (streamer && pipelined_ticket && !pipelined_ticket->id && !next_chunk_tokens.empty()) {
        std::vector<engram::HeadRows> next_rows(next_chunk_tokens.size());
        auto next_prior = prior;
        for (std::size_t idx = 0; idx < next_chunk_tokens.size(); ++idx) {
            next_rows[idx] = engram::ngram_rows(
                engram::shift_ignore_eos(next_chunk_tokens[idx], next_prior),
                model_cache.primes, model_cache.multipliers);
            std::move(next_prior.begin() + 1, next_prior.end(), next_prior.begin());
            next_prior.back() = next_chunk_tokens[idx];
        }
        if (auto issued = streamer->prefetch(next_rows)) *pipelined_ticket = *issued;
    }
    // A GPU failure may have partially changed caches; require reset.
    s.valid = false;
    const auto timing = batch.finish();
    if (profile) profile->record(Stage::lm, timing);
    DecodeResult result{};
    result.stats.engram_stall_ms = eng_wait_ms;
    if (row_predictions) {
        const auto* ids = mapped<const TokenId>(rt, row_ids);
        row_predictions->resize(t);
        for (std::size_t row = 0; row < t; ++row) {
            if (ids[2 * row + 1] || ids[2 * row] >= V) throw std::runtime_error("invalid prompt verification logits");
            (*row_predictions)[row] = ids[2 * row];
        }
        result.greedy_token = row_predictions->back();
    } else if (greedy_only && argmax && !sampling.opts.active()) {
        result.greedy_token = *mapped<TokenId>(rt, argmax->token);
        if (result.greedy_token >= V) throw std::runtime_error("GPU argmax returned no valid token");
    } else if (want_logits) {
        const auto* data = mapped<float>(rt, logits);
        result.logits.assign(data, data + V);
        if (!std::ranges::all_of(result.logits, [](float x) { return std::isfinite(x); }))
            throw std::runtime_error("nonfinite model logits");
        if (sampling.opts.active()) {
            const TokenId tok = sample_from_full_logits(result.logits, sampling, rt);
            sampling.record_token(rt, tok);
            result.greedy_token = tok;
        } else {
            result.greedy_token = argmax ? *mapped<TokenId>(rt, argmax->token) :
                static_cast<TokenId>(std::ranges::max_element(result.logits) - result.logits.begin());
        }
    }
    s.tokens.insert(s.tokens.end(), input.begin(), input.end());
    s.valid = true;
    result.context_tokens = end;
    result.gpu_ms = timing.gpu_ms;
    if (result.gpu_ms && preceding_gpu_ms) *result.gpu_ms += *preceding_gpu_ms;
    else result.gpu_ms.reset();
    if (mtp_cache.loaded) {
        std::optional<double> sync_gpu;
        if (!mtp_next_tokens.empty()) {
            sync_gpu = sync_mtp_kv_only(mtp_next_tokens, streams, pos);
        } else if (t == 1 && s.has_last_trunk_h && pos >= 1 && s.mtp_pos == pos - 1) {
            sync_gpu = sync_mtp_kv_only(input, s.last_trunk_h, pos - 1);
        }
        if (sync_gpu && result.gpu_ms) *result.gpu_ms += *sync_gpu;
        std::memcpy(mapped<float>(rt, s.last_trunk_h),
                    mapped<const float>(rt, streams) + std::size_t{t - 1} * SH, SH * sizeof(float));
        s.has_last_trunk_h = true;
    }
    if (dflash2_cache.loaded) {
        std::optional<double> df2_gpu = 0.0;
        if (dflash2_keep_from != ~0u) {
            if (capture_df2_taps) {
                const std::uint32_t tail_off = (dflash2_keep_from > pos) ? (dflash2_keep_from - pos) : 0u;
                const std::uint32_t tail_cnt = t - tail_off;
                df2_gpu = fill_dflash2_kv(
                    sub_slice(df2_taps,
                              std::uint64_t{tail_off} * dflash2_fc_in_dim * sizeof(float),
                              std::uint64_t{tail_cnt} * dflash2_fc_in_dim * sizeof(float)),
                    tail_cnt, pos + tail_off, false);
            }
            s.dflash2_kv_pos = end;
            s.dflash2_pending_count = 0u;
        } else {
            df2_gpu = append_dflash2_pending_taps(df2_taps, t);
        }
        if (df2_gpu && result.gpu_ms) *result.gpu_ms += *df2_gpu;
    }
    result.wall_ms = ms_since(start);
    return result;
}

// Match a generated 12-token suffix against the most recent 16K prompt tokens.
// Every continuation comes from the prompt. The full target scores every output row.
std::optional<SpeculativeStepResult> Qwen4Engine::Impl::verify_prompt_copy(TokenId current, const SpeculativeOptions& spec) {
    constexpr std::size_t match_size = 12, min_block = 16, search_window = 16384;
    auto& s = *sequence;
    const auto width = std::min({spec.prompt_lookup_width, options.prefill_chunk_tokens,
                      options.max_context_tokens - static_cast<std::uint32_t>(s.tokens.size())});
    const auto end = std::min(s.prompt_length, s.tokens.size());
    if (width < min_block || end < match_size + min_block || s.tokens.size() < match_size - 1) return {};
    const auto start = end > search_window ? end - search_window : 0;
    const auto history_suffix = s.tokens.end() - (match_size - 1);
    std::vector<TokenId> block;
    std::size_t source_pos = 0;
    bool continuing = false;
    for (auto next = end - min_block + 1; next > start + match_size - 1;) {
        const auto pos = --next;
        if (s.tokens[pos] != current) continue;
        if (!std::equal(history_suffix, s.tokens.end(), s.tokens.begin() + (pos - (match_size - 1)))) continue;
        // Test a new source passage cheaply before spending a full verifier batch on it.
        continuing = s.next_copy_position == s.tokens.size() && s.next_copy_source == pos;
        const auto length = std::min<std::size_t>(continuing ? width : std::min(width, 32u), end - pos);
        source_pos = pos;
        block.assign(s.tokens.begin() + pos, s.tokens.begin() + pos + length);
        break;
    }
    if (block.empty()) return {};
    if (options.consistent_verify && !continuing) {
        // Confirm a new passage with the same verifier and state commit as regular DFlash2.
        // A short match can end before the wider prefill path recovers its setup cost.
        auto probe = spec;
        probe.prompt_lookup_width = 0;
        const auto count = std::min<std::size_t>(block.size(), max_spec_m);
        auto result = decode_speculative_internal(current, probe, nullptr, nullptr,
                                                  std::span(block).first(count).subspan(1));
        if (result.accepted_count == result.draft_count) {
            s.next_copy_position = s.tokens.size();
            s.next_copy_source = source_pos + count;
        } else {
            s.next_copy_position = 0;
        }
        return result;
    }
    const auto start_time = Clock::now();
    save_state(lookup_checkpoint, {});
    SpeculativeStepResult result{};
    result.draft_count = static_cast<std::uint32_t>(block.size() - 1);
    // Restoring and verifying a shorter batch can change rounding at a near-tie.
    // Return predictions from the batch whose state we actually commit.
    for (;;) {
        result.tokens.clear();
        const auto pass = append_tokens(block, &result.tokens);
        result.gpu_ms += pass.gpu_ms.value_or(0.0);
        if (block.size() == 1) result.tokens.assign(1, pass.greedy_token);
        if (result.tokens.size() != block.size()) {
            restore_state(lookup_checkpoint);
            throw std::logic_error("missing prompt verification rows");
        }
        const auto mismatch = std::mismatch(block.begin() + 1, block.end(), result.tokens.begin());
        const auto keep = static_cast<std::size_t>(mismatch.first - block.begin());
        if (keep == block.size()) break;
        restore_state(lookup_checkpoint);
        block.resize(keep);
    }
    result.accepted_count = static_cast<std::uint32_t>(result.tokens.size() - 1);
    if (result.accepted_count == result.draft_count) {
        s.next_copy_position = s.tokens.size();
        s.next_copy_source = source_pos + block.size();
    } else {
        s.next_copy_position = 0;
    }
    result.wall_ms = ms_since(start_time);
    result.verify_ms = result.wall_ms;
    return result;
}

SpeculativeStepResult Qwen4Engine::Impl::decode_speculative_internal(
    TokenId current_token, const SpeculativeOptions& spec,
    TokenId* first_draft_out, std::vector<float>* logits_out, std::span<const TokenId> prompt_drafts) {
    if (!sequence || !sequence->valid) throw std::logic_error("no usable sequence; load weights or reset");
    auto& s = *sequence;
    if (current_token >= V || s.tokens.size() >= options.max_context_tokens)
        throw std::invalid_argument("invalid token ID or context limit exceeded");
    if (!(spec.min_draft_confidence >= 0.0f && spec.min_draft_confidence <= 1.0f))
        throw std::invalid_argument("min_draft_confidence must be in [0, 1]");
    if (spec.min_draft_confidence > 0.0f && (!spec.parallel_verify || spec.mode != SpeculativeMode::dflash2))
        throw std::invalid_argument("min_draft_confidence requires parallel DFlash2 verification");
    if (spec.mode == SpeculativeMode::mtp && !mtp_cache.loaded)
        throw std::logic_error("MTP unavailable: load an MTP checkpoint via CheckpointFiles::mtp_q4m5");
    if (spec.mode == SpeculativeMode::mtp && !model_cache.all_q4)
        throw std::logic_error("MTP speculative decode requires a Q4_G64 dense (Q4_G128 or Q3_G64 expert) base checkpoint");
    if (spec.mode == SpeculativeMode::dflash2 && !dflash2_cache.loaded)
        throw std::logic_error("DFlash2 unavailable: load a DFlash2 checkpoint via CheckpointFiles::dflash2_q4m5 or --dflash2");
    if (spec.mode == SpeculativeMode::dflash2 && !model_cache.all_q4)
        throw std::logic_error("DFlash2 speculative decode requires a Q4_G64 dense (Q4_G128 or Q3_G64 expert) base checkpoint");

    const auto step_start = Clock::now();
    if (spec.prompt_lookup_width > 128) throw std::invalid_argument("prompt lookup width exceeds 128");
    if (spec.prompt_lookup_width >= 16 && spec.parallel_verify && spec.mode == SpeculativeMode::dflash2 &&
        !sampling.opts.active() && !logits_out) {
        if (auto result = verify_prompt_copy(current_token, spec)) {
            result->wall_ms = ms_since(step_start);
            return std::move(*result);
        }
    }
    const auto pos = static_cast<std::uint32_t>(s.tokens.size());
    const std::uint32_t max_extra = options.max_context_tokens - pos - 1;
    std::uint32_t K = 0;
    if (spec.mode != SpeculativeMode::none && model_cache.all_q4 && max_extra > 0) {
        K = std::min(std::clamp(spec.draft_tokens, 1u, max_spec_m - 1), max_extra);
    }

    // 1. Draft stage (CPU n-gram suffix match, GPU 1-layer MTP, or GPU 5-layer DFlash2).
    const bool do_sample = sampling.opts.active();
    // The canonical verifier draws every output from the target. Greedy proposals
    // leave its seeded random stream identical to ordinary single-token decoding.
    const bool sample_drafts = do_sample && spec.parallel_verify && !logits_out;
#ifdef QWEN4_HOST_TIMING
    host_timing::request.start(step_start);
#endif
    const auto draft_start = Clock::now();
    double draft_gpu_ms = 0.0;
    std::vector<TokenId> drafts;
    drafts.reserve(K);
    std::array<DraftProposal, max_spec_m> proposals{};

    if (!prompt_drafts.empty()) {
        drafts.assign(prompt_drafts.begin(), prompt_drafts.end());
    } else if (K > 0 && spec.mode == SpeculativeMode::ngram) {
        const auto& hist = s.tokens;
        const std::size_t len = hist.size();
        const auto tok_at = [&](std::size_t idx) -> TokenId { return idx < len ? hist[idx] : current_token; };
        for (std::size_t n = std::min<std::size_t>(4, len); n >= 2 && drafts.empty(); --n) {
            if (len < n + 1) continue;
            for (std::size_t match_end = len - 2; ; --match_end) {
                if (hist[match_end] == current_token) {
                    bool match = true;
                    for (std::size_t j = 1; j < n; ++j) {
                        if (hist[match_end - j] != hist[len - j]) { match = false; break; }
                    }
                    if (match) {
                        const std::size_t period = len - match_end;
                        for (std::uint32_t k = 0; k < K; ++k) {
                            const TokenId d = tok_at(match_end + 1 + (k % period));
                            if (d == eos_token_id || d == 248046u) break;
                            drafts.push_back(d);
                        }
                        break;
                    }
                }
                if (match_end == n - 1) break;
            }
        }
        if (sample_drafts) {
            for (std::uint32_t k = 0; k < drafts.size(); ++k) {
                proposals[k].token = drafts[k];
                proposals[k].q.count = 1u;
                proposals[k].q.ids[0] = drafts[k];
                proposals[k].q.probs[0] = 1.0;
            }
        }
    } else if (K > 0 && spec.mode == SpeculativeMode::mtp) {
        if (pos == 0 || !s.has_last_trunk_h || s.mtp_pos != pos - 1)
            throw std::logic_error("prefill must populate sequence state before MTP speculative decode");
        ensure_mtp_shortlist(spec.shortlist_size);
        auto& mp = *mtp_plan;
        std::array<std::byte, indexer_compress_ratio * qsa_raw_slot_bytes> mtp_ring_saved{};
        std::uint32_t mtp_eff_k = 1u;
        const std::uint8_t* seen_ptr = nullptr;
        std::array<TokenId, max_spec_m> mtp_extra_pen{};
        std::uint32_t mtp_extra_n = 0;
        if (sample_drafts) {
            sampling.ensure_buffers(rt);
            mp.ensure_topk_buffers();
            // Draft penalties for earlier proposals are applied after the GPU shortlist.
            mtp_eff_k = sampling.opts.top_k == 0u ? max_gpu_top_k : std::min(sampling.opts.top_k, max_gpu_top_k);
            seen_ptr = sampling.seen_ptr(rt);
        }
        s.valid = false;
        for (std::uint32_t k = 0; k < K; ++k) {
            const std::uint32_t mtp_p = pos - 1 + k;
            const auto mtp_st = make_decode_step_state(mtp_p, options.max_context_tokens, 1);
            *mapped<DecodeStepState>(rt, mp.step_state) = mtp_st;
            const bool need_topk = mtp_st.use_identity_mask == 0;
            ReusableBatchHandle active_draft{};
            if (sample_drafts) {
                const bool use_sl = (mp.shortlist_len > 0u && mp.shortlist_len < V);
                const std::uint32_t ntgs = use_sl ? MtpPlan::topk_groups_shortlist : MtpPlan::topk_groups_full;
                *mapped<LmHeadTopKParams>(rt, mp.topk_params) = LmHeadTopKParams{
                    1u, H, V, 0u, mtp_eff_k, ntgs,
                    sampling.opts.presence_penalty, sampling.opts.repeat_penalty,
                    use_sl ? mp.shortlist_len : 0u, 0u, 0u, 0u};
                if (!mp.draft_batch_sample.id || mp.cached_sample_shortlist_len != mp.shortlist_len ||
                    mp.cached_sample_include_topk != need_topk) {
                    if (mp.draft_batch_sample.id) {
                        try { rt.release_reusable_batch(mp.draft_batch_sample); } catch (...) {}
                        mp.draft_batch_sample = {};
                    }
                    try {
                        rt.begin_reusable_batch("Qwen4 MTP Draft Sample (1-layer + TopK)", ResidencyGroup::mtp);
                        encode_mtp_draft_step(rt, model_cache, mtp_cache, s, mp,
                                              options.max_context_tokens, mp.shortlist_len, need_topk,
                                              options.q4_kv_cache, sampling.token_seen_buf);
                        mp.draft_batch_sample = rt.finish_reusable_batch();
                        mp.cached_sample_shortlist_len = mp.shortlist_len;
                        mp.cached_sample_include_topk = need_topk;
                    } catch (...) {
                        rt.cancel_batch();
                        throw;
                    }
                }
                active_draft = mp.draft_batch_sample;
            } else {
                if (!mp.draft_batch.id || mp.cached_shortlist_len != mp.shortlist_len ||
                    mp.cached_include_topk != need_topk) {
                    mp.release_batches();
                    try {
                        rt.begin_reusable_batch("Qwen4 MTP Draft (1-layer)", ResidencyGroup::mtp);
                        encode_mtp_draft_step(rt, model_cache, mtp_cache, s, mp,
                                              options.max_context_tokens, mp.shortlist_len, need_topk,
                                              options.q4_kv_cache);
                        mp.draft_batch = rt.finish_reusable_batch();
                        mp.cached_shortlist_len = mp.shortlist_len;
                        mp.cached_include_topk = need_topk;
                    } catch (...) {
                        rt.cancel_batch();
                        throw;
                    }
                }
                active_draft = mp.draft_batch;
            }
            const TokenId in_tok = (k == 0) ? current_token : drafts[k - 1];
            write_embed_row(model_cache, in_tok, mapped<float>(rt, mp.embed_in));
            const float* h_src = (k == 0) ? mapped<const float>(rt, s.last_trunk_h)
                                          : mapped<const float>(rt, mp.streams);
            std::memcpy(mapped<float>(rt, mp.h_in), h_src, SH * sizeof(float));

            const auto timing = rt.wait(rt.submit_reusable(active_draft));
            if (timing.gpu_ms) draft_gpu_ms += *timing.gpu_ms;

            if (sample_drafts) {
                const auto* has_nan = mapped<const std::uint32_t>(rt, mp.topk_out_has_nan);
                if (has_nan[0] != 0u) throw std::runtime_error("nonfinite MTP draft logits");
                const TopKDist q = build_target_probs(
                    mapped<const float>(rt, mp.topk_out_vals),
                    mapped<const std::uint32_t>(rt, mp.topk_out_ids), mtp_eff_k,
                    sampling.opts, std::span(mtp_extra_pen.data(), mtp_extra_n));
                const TokenId d = (sampling.opts.temperature <= 0.0f)
                    ? q.ids[0] : sample_from_dist(q, sampling.next_uniform());
                drafts.push_back(d);
                proposals[k] = {d, q};
                if (!(seen_ptr && seen_ptr[d] != 0u)) {
                    bool dup = false;
                    for (std::uint32_t j = 0; j < mtp_extra_n; ++j) if (mtp_extra_pen[j] == d) { dup = true; break; }
                    if (!dup && mtp_extra_n < mtp_extra_pen.size()) mtp_extra_pen[mtp_extra_n++] = d;
                }
            } else {
                const auto* out = mapped<const std::uint32_t>(rt, mp.argmax_out);
                if (out[1] != 0u) throw std::runtime_error("nonfinite MTP draft logits");
                if (out[0] >= V) throw std::runtime_error("MTP argmax returned no valid token");
                drafts.push_back(out[0]);
            }

            // k==0 uses exact committed (current_token, last_trunk_h) -> slot pos-1 is permanently exact!
            if (k == 0 && K > 1) {
                std::memcpy(mtp_ring_saved.data(), rt.map_shared(s.mtp_qsa.raw_keys).data(), mtp_ring_saved.size());
            }
        }
        if (K > 1) {
            std::memcpy(rt.map_shared(s.mtp_qsa.raw_keys).data(), mtp_ring_saved.data(), mtp_ring_saved.size());
        }
        s.mtp_pos = pos;
        s.valid = true;
    } else if (K > 0 && spec.mode == SpeculativeMode::dflash2) {
        if (pos == 0 || s.dflash2_kv_pos + s.dflash2_pending_count != pos)
            throw std::logic_error("DFlash2 sequence state out of sync; run prefill before DFlash2 decode");
        ensure_dflash2_shortlist(spec.shortlist_size);
        auto& dp = *dflash2_plan;
        const std::uint32_t C = s.dflash2_pending_count;
        const std::uint32_t ctx_start_pos = s.dflash2_kv_pos;
        const std::uint32_t Llen = K + 1u; // 1 anchor + K MASK slots (2..8)
        float* h_dst = mapped<float>(rt, dp.h_buf);
        write_embed_row(model_cache, current_token, h_dst);
        for (std::uint32_t m = 1u; m < Llen; ++m) {
            std::memcpy(h_dst + std::size_t{m} * H, dflash2_cache.mask_embed.data(), H * sizeof(float));
        }
        s.valid = false;
        {
            const bool projected = use_ane_draft_context(C);
            if (!projected) materialize_draft_taps();
            const auto projected_rows = dp.pending_projected_rows;
            dp.pending_projected_rows = 0;
            if (projected && !projected_rows) project_draft_context(s.dflash2_pending_taps, C);
            const auto pitch = projected ? (projected_rows ? projected_rows : C) : 0u;
            const auto dt = rt.wait(submit_dflash2_draft(rt, model_cache, dflash2_cache, s, dp,
                                                         C, pitch, Llen, ctx_start_pos, !do_sample));
            if (dt.gpu_ms) draft_gpu_ms += *dt.gpu_ms;
#ifdef QWEN4_HOST_TIMING
            host_timing::request.finish(0, Clock::now());
#endif
        }
        s.dflash2_kv_pos = pos;
        s.dflash2_pending_count = 0u;
        s.valid = true;
        const float* topk_vals = mapped<const float>(rt, dp.topk_out_vals);
        const std::uint32_t* topk_ids = mapped<const std::uint32_t>(rt, dp.topk_out_ids);
        const float* proj_h = mapped<const float>(rt, dp.proj_h);
        for (std::uint32_t i = 0; i < K * dflash2_selector_top_k; ++i) {
            if (!std::isfinite(topk_vals[i]) && topk_ids[i] < V)
                throw std::runtime_error("nonfinite DFlash2 draft logits");
        }
        drafts.resize(K);
        const float cutoff = spec.parallel_verify && !logits_out ? spec.min_draft_confidence : 0.0f;
        if (sample_drafts) {
            // Sample all rows to preserve RNG draws and sampling history.
            std::array<float, max_spec_m * dflash2_selector_top_k> scores;
            dflash2_cpu_candidate_select_sampled(dflash2_cache.pred_cb_cpu, dflash2_cache.succ_cb_cpu,
                                                 proj_h, topk_vals, topk_ids, current_token, K,
                                                 sampling.opts, sampling.seen_ptr(rt), sampling,
                                                 drafts.data(), proposals.data(), cutoff > 0.0f ? scores.data() : nullptr);
            if (cutoff > 0.0f) drafts.resize(dflash2_prefix_length(scores.data(), K, cutoff));
        } else {
            drafts.resize(dflash2_cpu_candidate_select(dflash2_cache.pred_cb_cpu, dflash2_cache.succ_cb_cpu,
                                                       proj_h, topk_vals, topk_ids, current_token, K,
                                                       drafts.data(), nullptr, cutoff));
        }
        for (const TokenId d : drafts) {
            if (d >= V) throw std::runtime_error("DFlash2 CandidateSelector returned invalid token ID");
        }
    }
    const double draft_ms = ms_since(draft_start);
#ifdef QWEN4_HOST_TIMING
    const auto selector_end = Clock::now();
    host_timing::request.selector += host_timing::ms(host_timing::request.mark, selector_end);
    host_timing::request.start(selector_end);
#endif
    if (first_draft_out && !drafts.empty()) *first_draft_out = drafts[0];

    // Only the canonical one-token target has the same reduction order as greedy
    // decode. A correct batched argmax for a numerically different hidden state
    // is not proof of greedy parity. Commit through the regular state path.
    if (drafts.empty() || !spec.parallel_verify || logits_out) {
        if (model_cache.all_q4 && (!fused_plan || !fused_plan->valid)) build_fused_plan();
        SpeculativeStepResult res{};
        res.draft_count = static_cast<std::uint32_t>(drafts.size());
        res.draft_ms = draft_ms;
        res.gpu_ms = draft_gpu_ms;
        res.tokens.reserve(drafts.size() + 1);
        const auto verify_start = Clock::now();
        TokenId input = current_token;
        for (;;) {
            auto r = (model_cache.all_q4 && fused_plan && fused_plan->valid)
                ? forward_fused_q4_m1(input, logits_out == nullptr, nullptr)
                : forward(std::span(&input, 1), true);
            res.tokens.push_back(r.greedy_token);
            res.gpu_ms += r.gpu_ms.value_or(0.0);
            res.engram_stall_ms += r.stats.engram_stall_ms;
            if (res.accepted_count == drafts.size() || drafts[res.accepted_count] != r.greedy_token) {
                if (logits_out) *logits_out = std::move(r.logits);
                break;
            }
            ++res.accepted_count;
            input = r.greedy_token;
        }
        res.verify_ms = ms_since(verify_start);
        res.wall_ms = ms_since(step_start);
        return res;
    }

    // Optional parallel target evaluation: faster but not bit-equivalent to M=1.
    const auto verify_start = Clock::now();
    const auto M = static_cast<std::uint32_t>(1 + drafts.size());
    const auto end_pos = pos + M;
    if (end_pos > s.tokens.capacity()) s.tokens.reserve(std::min<std::size_t>(options.max_context_tokens,
        std::max<std::size_t>(end_pos, s.tokens.capacity() * 2)));

    const auto t_spec0 = Clock::now();
    ensure_spec_state();
    const double spec_state_ms = ms_since(t_spec0);
    // A different proposer (e.g. prompt lookup) may skip draft consumption.
    materialize_draft_taps();
    auto& sp = *spec_plan;
    std::array<TokenId, max_spec_m> cand{};
    cand[0] = current_token;
    for (std::uint32_t i = 0; i < drafts.size(); ++i) cand[i + 1] = drafts[i];

    // Hash all M candidate tokens sequentially against the rolling Engram n-gram window.
    std::array<TokenId, ngram_size - 1> prior{};
    prior.fill(eos_token_id);
    std::copy(s.tokens.end() - std::min(s.tokens.size(), prior.size()), s.tokens.end(),
              prior.end() - std::min(s.tokens.size(), prior.size()));
    std::array<engram::HeadRows, max_spec_m> head_rows{};
    for (std::uint32_t m = 0; m < M; ++m) {
        head_rows[m] = engram::ngram_rows(engram::shift_ignore_eos(cand[m], prior),
                                          model_cache.primes, model_cache.multipliers);
        std::move(prior.begin() + 1, prior.end(), prior.begin());
        prior.back() = cand[m];
    }

    // Prepare M-token embeddings, DecodeStepState, and lazily cached reusable verify ICBs.
    write_embed_streams(model_cache, std::span(cand.data(), M), mapped<float>(rt, sp.streams));
    const auto step_st = make_decode_step_state(pos, options.max_context_tokens, M);
    *mapped<DecodeStepState>(rt, sp.step_state) = step_st;
    *mapped<QSAParams>(rt, sp.dense_qsa_params) =
        QSAParams{1, M, end_pos, options.max_context_tokens, H, num_attention_heads, num_key_value_heads,
                  head_dim, rotary_dim, 0, rms_norm_eps, step_st.softmax_scale};
    const bool need_qsa_topk = step_st.use_identity_mask == 0;
    const auto bank = s.state_bank;
    const auto t_slot0 = Clock::now();
    static_assert(max_spec_m <= 8u);
    std::optional<VerifySeenMask> projected_mask;
    std::uint32_t verify_eff_k = 1u;
    if (do_sample) {
        sampling.ensure_buffers(rt);
        sp.ensure_topk_buffers();
        const bool use_penalties = sampling.opts.presence_penalty != 0.0f || sampling.opts.repeat_penalty != 1.0f;
        if (use_penalties) projected_mask.emplace(sampling, rt, drafts);
        verify_eff_k = effective_top_k(sampling.opts);
        *mapped<LmHeadTopKParams>(rt, sp.topk_params) = LmHeadTopKParams{
            M, H, V, 0u, verify_eff_k, SpecVerifyPlan::topk_groups,
            sampling.opts.presence_penalty, sampling.opts.repeat_penalty, 0u, use_penalties ? 1u : 0u, 0u, 0u};
    }
    const bool early_context = !do_sample && spec.mode == SpeculativeMode::dflash2 && options.runtime.max_in_flight >= 3u &&
        dflash2_plan && s.dflash2_pending_count == 0u && s.dflash2_kv_pos == pos && use_ane_draft_context(1u);
    auto& slot = ensure_spec_batch_slot(M, bank, need_qsa_topk, do_sample, early_context);
    const double slot_ms = ms_since(t_slot0);
    const auto active_batch_b = early_context ? slot.early_context[need_qsa_topk] : do_sample
        ? (need_qsa_topk ? slot.batch_b_long_sample : slot.batch_b_sample)
        : (need_qsa_topk ? slot.batch_b_long : slot.batch_b);

    TicketLease lease{streamer.get()};
    double eng_wait_ms = 0.0;
    bool use_event_overlap = false;
    std::uint64_t wait_val = 0;
    if (streamer) {
        wait_val = ++engram_event_value;
        const auto start_prefetch = Clock::now();
        lease.ticket = streamer->prefetch(std::span(head_rows.data(), M),
            [rt_ptr = &rt, ev = engram_event, val = wait_val]() {
                rt_ptr->signal_shared_event(ev, val);
            });
        eng_wait_ms = ms_since(start_prefetch);
        const auto active_slice = streamer->staged(lease.ticket).slice;
        if (active_slice.buffer.id == slot.bound_engram.buffer.id &&
            active_slice.offset_bytes == slot.bound_engram.offset_bytes &&
            active_slice.size_bytes == slot.bound_engram.size_bytes) {
            use_event_overlap = true;
        } else {
            const auto wait_start = Clock::now();
            const auto ready_slice = streamer->wait(lease.ticket).slice;
            eng_wait_ms += ms_since(wait_start);
            const auto src = rt.map_shared(ready_slice);
            std::memcpy(rt.map_shared(slot.bound_engram).data(), src.data(), src.size());
        }
    } else {
        fill_engram(rt, slot.bound_engram, std::span(head_rows.data(), M), seed);
    }

    s.valid = false;
#ifdef QWEN4_HOST_TIMING
    Clock::time_point ane_start{}, ane_end{};
#endif
    Submission sub_a{}, sub_b{}, sub_tail{};
    Timing timing_a{}, timing_b{}, timing_tail{};
    try {
        sub_a = rt.submit_reusable(sp.batch_a[M - 2][bank]);
        if (model_cache.use_ane_ple(M)) {
            const auto source = streamer ? streamer->wait(lease.ticket).slice : slot.bound_engram;
            const auto format = streamer ? streamer->header().row_format : DType::Q4_BLOCK32;
            project_ane_ple(rt, *model_cache.ane_ple, source, format, M, sp.ple_keys, sp.ple_values);
        }
        sub_b = use_event_overlap
            ? rt.submit_reusable(active_batch_b, std::pair{engram_event, wait_val})
            : rt.submit_reusable(active_batch_b);
        if (early_context) sub_tail = rt.submit_reusable(slot.after_context[need_qsa_topk]);
        timing_b = rt.wait(sub_b);
        sub_b = {};
        if (early_context) {
            // The last target layers and LM head can finish while the ANE projects the taps.
#ifdef QWEN4_HOST_TIMING
            ane_start = Clock::now();
#endif
            project_draft_context(sp.dflash2_taps, M);
#ifdef QWEN4_HOST_TIMING
            ane_end = Clock::now();
#endif
            timing_tail = rt.wait(sub_tail);
            sub_tail = {};
        }
        timing_a = rt.wait(sub_a);
        sub_a = {};
    } catch (...) {
        if (sub_tail.id) { try { (void)rt.wait(sub_tail); } catch (...) {} }
        if (sub_b.id) { try { (void)rt.wait(sub_b); } catch (...) {} }
        if (sub_a.id) { try { (void)rt.wait(sub_a); } catch (...) {} }
        throw;
    }
    if (streamer && lease.ticket.id) {
        const auto wait_start = Clock::now();
        (void)streamer->wait(lease.ticket);
        eng_wait_ms += ms_since(wait_start);
    }

#ifdef QWEN4_HOST_TIMING
    if (early_context) host_timing::request.record_ane(ane_start, ane_end);
    host_timing::request.slots += slot_ms;
    host_timing::request.finish(1, Clock::now());
#endif
    double verify_gpu_ms = 0.0;
    if (timing_a.gpu_ms && timing_b.gpu_ms && (!early_context || timing_tail.gpu_ms))
        verify_gpu_ms = *timing_a.gpu_ms + *timing_b.gpu_ms + timing_tail.gpu_ms.value_or(0.0);

    projected_mask.reset();

    // 3. Accept against the full-vocabulary batched target (exact rejection sampling when sampling.active()).
    std::uint32_t accepted = 0;
    TokenId bonus_token = 0;
    if (do_sample) {
        const auto* out_vals = mapped<const float>(rt, sp.topk_out_vals);
        const auto* out_ids = mapped<const std::uint32_t>(rt, sp.topk_out_ids);
        const auto* out_nan = mapped<const std::uint32_t>(rt, sp.topk_out_has_nan);
        for (std::uint32_t m = 0; m < M; ++m) {
            if (out_nan[m] != 0u) throw std::runtime_error("nonfinite target verification logits");
        }
        bool rejected = false;
        for (std::uint32_t m = 0; m < drafts.size(); ++m) {
            const TopKDist p_m = build_target_probs(
                out_vals + std::size_t{m} * verify_eff_k,
                out_ids + std::size_t{m} * verify_eff_k,
                verify_eff_k, sampling.opts);
            const TokenId d = drafts[m];
            if (sampling.opts.temperature <= 0.0f) {
                if (p_m.ids[0] == d) {
                    ++accepted;
                } else {
                    bonus_token = p_m.ids[0];
                    rejected = true;
                    break;
                }
            } else {
                const double p_d = p_m.prob_of(d);
                const double q_d = proposals[m].q.prob_of(d);
                const double u = sampling.next_uniform();
                if ((q_d <= 0.0 && p_d > 0.0) || (q_d > 0.0 && u * q_d < p_d)) {
                    ++accepted;
                } else {
                    TopKDist residual{};
                    double total = 0.0;
                    for (std::uint32_t i = 0; i < p_m.count; ++i) {
                        const TokenId v = p_m.ids[i];
                        const double rv = std::max(0.0, p_m.probs[i] - proposals[m].q.prob_of(v));
                        if (rv > 0.0) {
                            residual.ids[residual.count] = v;
                            residual.probs[residual.count] = rv;
                            total += rv;
                            ++residual.count;
                        }
                    }
                    if (total > 1e-12 && residual.count > 0u) {
                        for (std::uint32_t i = 0; i < residual.count; ++i) residual.probs[i] /= total;
                        bonus_token = sample_from_dist(residual, sampling.next_uniform());
                    } else {
                        bonus_token = sample_from_dist(p_m, sampling.next_uniform());
                    }
                    rejected = true;
                    break;
                }
            }
        }
        if (!rejected) {
            const TopKDist p_last = build_target_probs(
                out_vals + std::size_t{drafts.size()} * verify_eff_k,
                out_ids + std::size_t{drafts.size()} * verify_eff_k,
                verify_eff_k, sampling.opts);
            bonus_token = (sampling.opts.temperature <= 0.0f)
                ? p_last.ids[0] : sample_from_dist(p_last, sampling.next_uniform());
        }
    } else {
        std::array<TokenId, max_spec_m> pred{};
        const auto* argmax_out = mapped<const std::uint32_t>(rt, sp.argmax_out);
        for (std::uint32_t m = 0; m < M; ++m) {
            if (argmax_out[2 * m + 1] != 0u) throw std::runtime_error("nonfinite target verification logits");
            if (argmax_out[2 * m] >= V) throw std::runtime_error("GPU verify argmax returned no valid token");
            pred[m] = argmax_out[2 * m];
        }
        while (accepted < drafts.size() && pred[accepted] == drafts[accepted]) ++accepted;
        bonus_token = pred[accepted];
    }
    const std::uint32_t committed = accepted + 1; // 1..M
#ifdef QWEN4_DRAFT_COLLECTOR
    if (draft_distill::tape && !do_sample && spec.mode == SpeculativeMode::dflash2 && prompt_drafts.empty()) {
        static_assert(H == 2048 && max_spec_m == 8 && dflash2_intermediate_size == 6144 &&
                      dflash2_conv_group_size == 16 && dflash2_selector_rank == 256 && dflash2_selector_top_k == 16);
        const auto& dp = *dflash2_plan;
        draft_distill::record(pos, current_token, K, M, committed, mapped<const std::uint32_t>(rt, sp.argmax_out),
            mapped<const float>(rt, sp.mixed), mapped<const float>(rt, dp.h_buf),
            mapped<const float>(rt, dp.mlp_inter), mapped<const float>(rt, dp.dyn_buf),
            mapped<const float>(rt, dp.proj_h), mapped<const float>(rt, dp.topk_out_vals),
            mapped<const std::uint32_t>(rt, dp.topk_out_ids));
    }
#endif

    // 4. Base rollback (only if committed < M) and MTP KV catchup (only if needed).
    // In unified single-residency mode, fuse both into ONE command buffer (disjoint buffers,
    // zero extra host sync!). In dual-residency fallback, keep base and MTP sets separate.
    const bool need_rollback = committed < M;
    const bool mtp_mode_sync = (spec.mode == SpeculativeMode::mtp) && mtp_cache.loaded && (accepted > 0);
    const bool mixed_ngram_mtp_sync = (spec.mode != SpeculativeMode::mtp) && mtp_cache.loaded &&
                                      s.has_last_trunk_h && pos >= 1 && (s.mtp_pos == pos - 1);
    const bool need_sync = mtp_mode_sync || mixed_ngram_mtp_sync;
    const auto prepare_mtp_sync = [&]() {
        ensure_mtp_plan();
        auto& mp = *mtp_plan;
        if (mtp_mode_sync) {
            write_embed_rows(model_cache, std::span(cand.data() + 1, accepted), mapped<float>(rt, mp.embed_in));
            std::memcpy(mapped<float>(rt, mp.h_batch_in), mapped<const float>(rt, sp.streams),
                        std::uint64_t{accepted} * SH * sizeof(float));
        } else {
            write_embed_rows(model_cache, std::span(cand.data(), committed), mapped<float>(rt, mp.embed_in));
            if (accepted > 0) {
                std::memcpy(mapped<float>(rt, mp.h_batch_in), mapped<const float>(rt, sp.streams),
                            std::uint64_t{accepted} * SH * sizeof(float));
            }
        }
    };
    const auto encode_mtp_sync = [&]() {
        auto& mp = *mtp_plan;
        if (mtp_mode_sync) {
            const auto h_bytes = std::uint64_t{accepted} * SH * sizeof(float);
            encode_mtp_kv_sync_chunk(rt, model_cache.pipes, mtp_cache, s, mp,
                                     mp.embed_in, sub_slice(mp.h_batch_in, 0, h_bytes),
                                     accepted, pos, options.max_context_tokens, options.q4_kv_cache, false);
        } else {
            encode_mtp_kv_sync_chunk(rt, model_cache.pipes, mtp_cache, s, mp,
                                     sub_slice(mp.embed_in, 0, H * sizeof(float)), s.last_trunk_h,
                                     1u, pos - 1, options.max_context_tokens, options.q4_kv_cache, accepted > 0);
            if (accepted > 0) {
                const auto h_bytes = std::uint64_t{accepted} * SH * sizeof(float);
                encode_mtp_kv_sync_chunk(rt, model_cache.pipes, mtp_cache, s, mp,
                                         sub_slice(mp.embed_in, H * sizeof(float), std::uint64_t{accepted} * H * sizeof(float)),
                                         sub_slice(mp.h_batch_in, 0, h_bytes),
                                         accepted, pos, options.max_context_tokens, options.q4_kv_cache, false);
            }
        }
    };
    // Rollback can overlap the ANE projection of the committed taps when the
    // projection has not already run alongside the tail of target verification.
    const bool overlap_context = !early_context && need_rollback && spec.mode == SpeculativeMode::dflash2 &&
                                 dflash2_plan && s.dflash2_pending_count == 0 && s.dflash2_kv_pos == pos &&
                                 use_ane_draft_context(committed);
    const auto finish_rollback = [&](Batch& batch) {
        if (!overlap_context) return batch.finish();
        const auto submission = rt.submit();
        try {
            project_draft_context(sp.dflash2_taps, committed);
        } catch (...) {
            try { (void)rt.wait(submission); } catch (...) {}
            throw;
        }
        return rt.wait(submission);
    };
    double rb_wall_ms = 0.0, sync_wall_ms = 0.0;
    if (need_rollback && need_sync && rt.unified_residency()) {
        const auto t_rb = Clock::now();
        prepare_mtp_sync();
        Batch combined(rt, "Speculative rollback + MTP KV sync", ResidencyGroup::base);
        encode_spec_rollback(rt, model_cache, s, pos, M, committed, options.max_context_tokens, bank);
        encode_mtp_sync();
        const auto comb_timing = finish_rollback(combined);
        rb_wall_ms = ms_since(t_rb);
        if (comb_timing.gpu_ms) verify_gpu_ms += *comb_timing.gpu_ms;
    } else {
        if (need_rollback) {
            const auto t_rb = Clock::now();
            Batch rb(rt, "Speculative rollback", ResidencyGroup::base);
            encode_spec_rollback(rt, model_cache, s, pos, M, committed, options.max_context_tokens, bank);
            const auto rb_timing = finish_rollback(rb);
            rb_wall_ms = ms_since(t_rb);
            if (rb_timing.gpu_ms) verify_gpu_ms += *rb_timing.gpu_ms;
        }
        if (need_sync) {
            const auto t_sy = Clock::now();
            prepare_mtp_sync();
            Batch sync(rt, "MTP KV sync", ResidencyGroup::mtp);
            encode_mtp_sync();
            const auto sync_timing = sync.finish();
            sync_wall_ms = ms_since(t_sy);
            if (sync_timing.gpu_ms) verify_gpu_ms += *sync_timing.gpu_ms;
        }
    }
    if (std::getenv("QWEN4_SPEC_TRACE")) {
        std::cerr << "  [spec pos=" << pos << " M=" << M << " acc=" << accepted
                  << "] draft_w=" << draft_ms << " draft_g=" << draft_gpu_ms
                  << " state=" << spec_state_ms << " icb=" << slot_ms
                  << " ver_sub_w=" << (timing_a.host_encode_ms + timing_b.host_encode_ms + timing_tail.host_encode_ms +
                      (early_context ? timing_tail.host_submit_to_feedback_ms : timing_b.host_submit_to_feedback_ms))
                  << " ver_g=" << (timing_a.gpu_ms.value_or(0.0) + timing_b.gpu_ms.value_or(0.0) +
                                      timing_tail.gpu_ms.value_or(0.0))
                  << " rb_w=" << rb_wall_ms << " sync_w=" << sync_wall_ms
                  << " tot_w=" << ms_since(step_start) << '\n';
    }

    // Commit ping-pong DeltaNet bank swap, trunk hidden state, MTP position, DFlash2 taps, and token history.
    s.state_bank = bank ^ 1u;
    if (mtp_cache.loaded) {
        std::memcpy(mapped<float>(rt, s.last_trunk_h),
                    mapped<const float>(rt, sp.streams) + std::size_t{accepted} * SH, SH * sizeof(float));
        s.has_last_trunk_h = true;
        if (spec.mode == SpeculativeMode::mtp || mixed_ngram_mtp_sync) s.mtp_pos = pos + accepted;
    }
    if (early_context || overlap_context) {
        // Both paths require an empty pending prefix. Retain the full projection
        // stride, but expose only the accepted prefix to the next draft.
        s.dflash2_pending_count = committed;
        dflash2_plan->pending_projected_rows = early_context ? M : committed;
    } else if (dflash2_cache.loaded) {
        const auto df2_gpu = append_dflash2_pending_taps(sp.dflash2_taps, committed);
        if (df2_gpu) verify_gpu_ms += *df2_gpu;
    }
    s.tokens.insert(s.tokens.end(), cand.begin(), cand.begin() + committed);
    s.valid = true;

    const double verify_ms = ms_since(verify_start);
    SpeculativeStepResult res{};
    res.tokens.reserve(committed);
    for (std::uint32_t i = 0; i < accepted; ++i) res.tokens.push_back(drafts[i]);
    res.tokens.push_back(bonus_token);
    if (do_sample) {
        for (const TokenId tok : res.tokens) sampling.record_token(rt, tok);
    }
    res.draft_count = static_cast<std::uint32_t>(drafts.size());
    res.accepted_count = accepted;
    res.draft_ms = draft_ms;
    res.verify_ms = verify_ms;
    res.wall_ms = ms_since(step_start);
#ifdef QWEN4_HOST_TIMING
    host_timing::request.finish(2, Clock::now());
    ++host_timing::request.cycles;
#endif
    res.gpu_ms = draft_gpu_ms + verify_gpu_ms;
    res.engram_stall_ms = eng_wait_ms;
    return res;
}

VerifyReport Qwen4Engine::verify_all(const VerifyOptions& options) { return impl_->verify(options); }

namespace engine_detail {

std::uint64_t bytes_for_weights(SyntheticMode mode) {
    std::map<std::string, std::uint64_t> sizes;
    for (const auto& w : weight_specs())
        sizes.try_emplace(synthetic_key(w, mode), encoded_bytes(w.shape, w.expert ? DType::Q4_BLOCK32 : DType::FP16));
    std::uint64_t total = 0;
    for (const auto& [key, size] : sizes) total += size;
    return total;
}

void memory_stats(const Metal4Runtime& rt, std::ostream& out, std::string_view separator = " ") {
    @autoreleasepool {
        const id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        rusage usage{};
        if (getrusage(RUSAGE_SELF, &usage) != 0) throw std::runtime_error("getrusage failed");
        out << " ru_maxrss_bytes=" << usage.ru_maxrss << separator << "metal_allocated_bytes=" << device.currentAllocatedSize;
        const auto base = rt.residency_bytes(ResidencyGroup::base);
        const auto mtp = rt.residency_bytes(ResidencyGroup::mtp);
        if (base || mtp) {
            out << separator << "unified_residency=" << (rt.unified_residency() ? 1 : 0)
                << separator << "residency_base_bytes=" << base
                << separator << "residency_mtp_bytes=" << mtp
                << separator << "residency_shared_bytes=" << rt.residency_bytes(ResidencyGroup::shared);
        }
    }
}

void bench_q4_bandwidth(Metal4Runtime& rt) {
    constexpr auto stride = format::q4_g128_row_bytes(H);
    constexpr auto n = static_cast<std::uint32_t>((256ull << 20) / stride);
    Arena mem(rt);
    const auto w = mem.take(n * stride, "Q4_G128 bandwidth sweep"), x = mem.elements(H), y = mem.elements(n);
    // Every payload page is backed and both FP16 affine parameters are finite.
    std::ranges::fill(rt.map_shared(w), std::byte{0x23});
    auto* hidden = mapped<float>(rt, x);
    for (std::uint32_t j = 0; j < H; ++j) hidden[j] = float(j % 13) / 13.0f - 0.5f;
    constexpr unsigned repeats = 6;
    double gpu_ms = 0, wall_ms = 0;
    unsigned timed = 0;
    for (unsigned i = 0; i < repeats + 2; ++i) {
        const auto start = Clock::now();
        Batch batch(rt, q4_bw);
        linear(rt, q4_bw, {1, H, n, 0}, x, w, y, false);
        const auto timing = batch.finish();
        if (i < 2) continue;
        wall_ms += ms_since(start);
        if (timing.gpu_ms && *timing.gpu_ms > 0) { gpu_ms += *timing.gpu_ms; ++timed; }
    }
    const bool gpu_timed = timed == repeats;
    const double ms = (gpu_timed ? gpu_ms : wall_ms) / repeats;
    std::cout << "Q4_G128 scan bytes=" << w.size_bytes << " ms=" << ms << (gpu_timed ? " (GPU)" : " (wall)")
              << " effective_GB/s=" << w.size_bytes / ms / 1e6 << '\n';
}

void bench_moe(Metal4Runtime& rt) {
    Arena work(rt);
    Random rng{123};
    auto weight = [&](std::initializer_list<std::uint64_t> shape, bool expert = false) {
        const WeightSpec w{"moe microbench", shape, expert, -1};
        const auto out = work.take(encoded_bytes(w.shape, expert ? DType::Q4_BLOCK32 : DType::FP16));
        fill_weight(rt.map_shared(out), w, rng);
        return out;
    };
    const std::array w{weight({E, 2 * I, H}, true), weight({E, H, I}, true), weight({SI, H}),
                       weight({SI, H}), weight({H, SI}), weight({1, H})};
    const auto router = weight({E, H});
    const auto x = work.elements(4 * H), y = work.elements(4 * H);
    const auto ids = work.elements<std::int32_t>(4 * TopK), probs = work.elements(4 * TopK);
    for (auto& v : std::span(mapped<float>(rt, x), 4 * H)) v = rng.symmetric();
    struct Case {
        std::uint32_t m, splits;
        double wall = 0, gpu = 0;
        unsigned timed = 0;
    };
    std::vector<Case> cases{{1, moe_output_splits(1)}, {4, moe_output_splits(4)}};
    for (const auto splits : {1u, 4u, 16u, 32u, 64u}) {
        if (splits != moe_output_splits(1)) cases.push_back({1, splits});
    }
    constexpr unsigned warmups = 2, repeats = 6;
    const auto router_pipe = rt.pipeline(router_kernel), moe_pipe = rt.pipeline(moe_decode);
    // Interleave cases so clock ramp-up and temperature don't favor one split count.
    for (unsigned i = 0; i < warmups + repeats; ++i) {
        for (std::size_t j = 0; j < cases.size(); ++j) {
            auto& c = cases[(i + j) % cases.size()];
            const MoEParams p{c.m, H, E, TopK, I, SI, 1, 0};
            const auto start = Clock::now();
            Batch batch(rt, "fused Top-8 MoE");
            route(rt, router_pipe, p, x, router, ids, probs);
            apply_moe(rt, moe_pipe, p, x, ids, probs, w, y, c.splits);
            const auto t = batch.finish();
            if (i < warmups) continue;
            c.wall += ms_since(start);
            if (t.gpu_ms) { c.gpu += *t.gpu_ms; ++c.timed; }
        }
    }
    for (std::size_t i = 0; i < cases.size(); ++i) {
        const auto& c = cases[i];
        std::cout << (i < 2 ? "Fused Top-8 MoE M=" : "MoE split sweep M=") << c.m << " wall_ms=" << c.wall / repeats;
        if (c.timed) std::cout << " gpu_ms=" << c.gpu / c.timed;
        std::cout << " splits=" << c.splits << '\n';
    }
}

} // namespace engine_detail

VerifyReport Qwen4Engine::Impl::verify(const VerifyOptions& opts) {
    if (opts.abs_tolerance < 0 || opts.rel_tolerance < 0 ||
        !std::isfinite(opts.abs_tolerance) || !std::isfinite(opts.rel_tolerance))
        throw std::invalid_argument("verification tolerances must be finite and nonnegative");
    VerifyRun vr{{}, opts};
    Random rng{opts.seed};
    PipelineCache pipes;
    pipes.resolve(rt);
    verify_common(rt, pipes, vr, rng);
    verify_moe(rt, vr, rng);
    verify_detail::verify_lm_q4(rt, vr, rng);
    verify_delta(rt, pipes, vr, rng);
    verify_qsa(rt, pipes, vr, rng);
    verify_detail::verify_idx_ranking(rt, vr, rng);
    verify_ple(rt, vr, rng);
    verify_linears_q3(rt, vr, rng);
    verify_moe_q3(rt, vr, rng);
    verify_ple_affine(rt, pipes, vr, rng, DType::Q3_G64);
    verify_qsa_quant(rt, pipes, vr, rng, DType::Q3_G64);
    verify_ple(rt, vr, rng, true);
    verify_q4_common(rt, pipes, vr, rng);
    verify_moe_q4(rt, pipes, vr, rng);
    verify_delta(rt, pipes, vr, rng, true);
    verify_ple_affine(rt, pipes, vr, rng, DType::Q4_G64);
    verify_qsa_quant(rt, pipes, vr, rng, DType::Q4_G64);
    verify_wave2c_fused(rt, pipes, vr, rng);
    verify_part_c(rt, pipes, vr, rng, options.shaders);
    verify_part_d(rt, pipes, vr, rng);
    verify_part_e(rt, pipes, vr, rng);
    // Use a separate transient runtime so verify_all() can be called twice and
    // does not change the model's loaded pipelines or live sequence state.
    Metal4Runtime mpp({options.runtime.device_registry_id});
    verify_detail::verify_matmul(mpp, vr, options.shaders);
    return std::move(vr.report);
}

// Read the requesting engine's live residency instead of a cached process snapshot.
struct bench_detail::EngineDiagnostics {
    static const Metal4Runtime& runtime(const Qwen4Engine& engine) { return engine.impl_->rt; }
};
void print_run_memory_stats(const Qwen4Engine& engine, std::ostream& out) {
    memory_stats(bench_detail::EngineDiagnostics::runtime(engine), out, ", ");
}
double current_metal_allocated_mb() {
    @autoreleasepool {
        const id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        return static_cast<double>(device.currentAllocatedSize) / (1024.0 * 1024.0);
    }
}
DecodeResult decode_greedy(Qwen4Engine& engine, TokenId token) {
    const DecodeScope scope(nullptr);
    return engine.decode_step(token);
}

void run_profile(Qwen4Engine& engine, TokenId token, const DecodeResult& single_batch, std::ostream& out) {
    const auto& baseline_reusable = single_batch.stats;
    StageProfile stats;
    const DecodeScope scope(&stats);
    const auto replay = engine.decode_step(token);
    out << "Profile (one decode replay; isolated stage submissions, times are not additive to the baseline):\n";
    for (std::size_t i = 0; i < stats.stages.size(); ++i) {
        const auto& s = stats.stages[i];
        out << "  " << stage_names[i] << " (" << s.count << "x) gpu_ms=";
        if (s.count && s.count == s.timed) out << s.gpu_ms;
        else out << "n/a";
        if (stats.combined_moe && i == static_cast<unsigned>(Stage::moe_down)) out << " (includes fused legacy MoE)";
        out << '\n';
    }
    if (baseline_reusable.used_reusable_batches) {
        out << "  Batch A (Layer 0, reusable) gpu_ms=";
        if (baseline_reusable.batch_a_gpu_ms) out << *baseline_reusable.batch_a_gpu_ms;
        else out << "n/a";
        out << "\n  Batch B (Layers 1..39 + PLE + LM, reusable) gpu_ms=";
        if (baseline_reusable.batch_b_gpu_ms) out << *baseline_reusable.batch_b_gpu_ms;
        else out << "n/a";
        out << "\n  Full 40-layer reusable Batch A + Batch B gpu_ms=";
        if (single_batch.gpu_ms) out << *single_batch.gpu_ms;
        else out << "n/a";
        out << " wall_ms=" << single_batch.wall_ms << '\n';
    } else {
        out << "  Full 40-layer single-batch gpu_ms=";
        if (single_batch.gpu_ms) out << *single_batch.gpu_ms;
        else out << "n/a";
        out << " wall_ms=" << single_batch.wall_ms << '\n';
    }
    if (replay.context_tokens != single_batch.context_tokens || replay.greedy_token != single_batch.greedy_token)
        throw std::runtime_error("profile replay disagreed with single-batch decode");
}

std::uint64_t bench_detail::weight_bytes(SyntheticMode mode) { return bytes_for_weights(mode); }
void bench_detail::print_memory(std::string_view label, const Metal4Runtime& rt) {
    std::cout << label;
    memory_stats(rt, std::cout);
    std::cout << '\n';
}
void bench_detail::print_memory(std::string_view label, const Qwen4Engine& engine) {
    print_memory(label, EngineDiagnostics::runtime(engine));
}
void bench_detail::prepare_micro(metal4::Metal4Runtime& rt, const EngineOptions& opts, std::uint64_t weight_bytes) {
    check_weight_budget(rt, weight_bytes, opts, format::engram_page_bytes);
    const std::array entries{mm_half, router_kernel, moe_decode, q4_bw, mm_int4};
    rt.compile_shaders(std::span(entries).first(rt.device_info().supports_int4_tensor_views ? 5 : 4), opts.shaders);
}
void bench_detail::bench_bandwidth(metal4::Metal4Runtime& rt) { bench_q4_bandwidth(rt); }
void bench_detail::bench_expert_splits(metal4::Metal4Runtime& rt) { bench_moe(rt); }

} // namespace qwen4

#ifdef QWEN4_COLLECT_HESSIAN
#include "precision/collect_main.hpp"
#endif
