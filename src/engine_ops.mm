#include "engine_ops.hpp"

namespace qwen4::engine_detail {
BufferSlice sub_slice(BufferSlice b, std::uint64_t offset, std::uint64_t size) {
    if (offset > b.size_bytes || size > b.size_bytes - offset) throw std::logic_error("invalid scratch slice");
    return {b.buffer, b.offset_bytes + offset, size};
}

Grid simd_group(const PipelineInfo& p, std::uint32_t count) {
    return {p.thread_execution_width * std::min(count, p.max_threads_per_threadgroup / p.thread_execution_width)};
}

void cast(Metal4Runtime& rt, const PipelineCache& pipes, bool half, BufferSlice x, BufferSlice y,
          std::uint32_t n, bool barrier_after) {
    const auto& pipe = half ? pipes.get<to_half>() : pipes.get<to_float>();
    launch(rt, pipe, n, {n}, simd_group(pipe, 4), DispatchMode::threads, {x, y}, barrier_after);
}
void linear(Metal4Runtime& rt, const LinearPipeline& kernel, const LmHeadParams& p,
            BufferSlice x, BufferSlice w, BufferSlice y, bool barrier_after) {
    launch(rt, kernel.pipe, p, {ceil_div(p.vocab_size, kernel.simds), p.rows}, kernel.group, groups,
           {x, w, y}, barrier_after);
}

void linear(Metal4Runtime& rt, std::string_view entry, const LmHeadParams& p,
            BufferSlice x, BufferSlice w, BufferSlice y, bool barrier_after) {
    const auto simds = entry == lm_kernel || entry == linear_q4 || entry == lm_q4_g64 || entry == q4_bw ? 8u : 4u;
    linear(rt, {rt.pipeline(entry), simds}, p, x, w, y, barrier_after);
}

LinearPipeline linear_pipeline(const PipelineCache& pipes, DType type) {
    switch (type) {
    case DType::FP16: return {pipes.get<lm_kernel>(), 8};
    case DType::Q3_G64: return {pipes.get<linear_q3>(), 4};
    case DType::Q4_G64: return {pipes.get<linear_q4>(), 8};
    case DType::Q4_BLOCK32: return {pipes.get<lm_q4>(), 4};
    default: throw std::logic_error("unsupported linear dtype");
    }
}

void linear(Metal4Runtime& rt, const LmHeadParams& p, BufferSlice x, const LinearWeight& w,
            BufferSlice y, bool barrier_after) {
    if (w.type == DType::Q4_G64 && p.rows > 1 && p.hidden_size % 64u == 0 && w.batch_q4.handle.id) {
        launch(rt, w.batch_q4, p, {ceil_div(p.vocab_size, 8u)}, tg128, groups, {x, w.slice, y}, barrier_after);
        return;
    }
    linear(rt, w.kernel, p, x, w.slice, y, barrier_after);
}

void linear_inject(Metal4Runtime& rt, const PipelineCache& pipes, const LmHeadParams& p, BufferSlice x, BufferSlice w,
                   BufferSlice inject, BufferSlice streams) {
    const auto& pipe = pipes.get<linear_q4_inject>();
    const auto tg = simd_group(pipe);
    launch(rt, pipe, p, {ceil_div(p.vocab_size, simds_per_group(pipe, tg)), p.rows}, tg, groups,
           {x, w, inject, streams});
}

BufferSlice cast_to_half_mpp(Metal4Runtime& rt, const PipelineCache& pipes, const MppPrefillScratch& mpp,
                             std::uint32_t m, std::uint32_t k, BufferSlice x_f32, std::uint32_t first_row,
                             bool barrier_after) {
    const auto dst = sub_slice(mpp.x_half, 0, std::uint64_t{m} * k * sizeof(Half));
    const LmHeadParams p{m, k, 0, first_row};
    launch(rt, pipes.get<cast_f32_to_f16>(), p, {ceil_div(m * k, 1024u)}, tg256, groups, {x_f32, dst}, barrier_after);
    return dst;
}

void linear_prefill_mpp(Metal4Runtime& rt, const PipelineCache& pipes, const MppPrefillScratch& mpp,
                        const LmHeadParams& p, BufferSlice x_f32, const LinearWeight& w, BufferSlice y_f32,
                        bool barrier_after, BufferSlice x_half_precast) {
    const std::uint32_t m = p.rows, k = p.hidden_size, n = p.vocab_size;
    const bool fits_x = (x_half_precast.buffer.id && p.first_row == 0) ||
                        (std::uint64_t{m} * k * sizeof(Half) <= mpp.x_half.size_bytes);
    const bool can_mpp = mpp.enabled && pipes.has_mpp && w.type == DType::Q4_G64 &&
                         m >= 32u && n >= 256u && k >= 256u && (k % 64u == 0u) &&
                         (std::uint64_t{n} * k <= MppPrefillScratch::max_w_elems) && fits_x;
    if (can_mpp && m >= 128u) {
        BufferSlice a_half{};
        if (x_half_precast.buffer.id && p.first_row == 0) {
            a_half = x_half_precast;
        } else {
            a_half = cast_to_half_mpp(rt, pipes, mpp, m, k, x_f32, p.first_row, false);
        }
        const auto b_half = sub_slice(mpp.w_half, 0, std::uint64_t{n} * k * sizeof(Half));
        launch(rt, pipes.get<q4_dequant_half>(), p, {ceil_div(n, 8u)}, tg256, groups, {w.slice, b_half}, true);
        const MatMul2dParams mp{m, n, k, matmul_transpose_b, k, k, n, 0};
        launch(rt, pipes.get_mpp<mm_half_64>(), mp, {ceil_div(n, 64u), ceil_div(m, 64u)}, tg128, groups,
               {a_half, b_half, y_f32}, true);
        return;
    }
    if (can_mpp && n >= 8192u) {
        launch(rt, pipes.get_mpp<linear_q4_mpp>(), p, {ceil_div(n, 64u), ceil_div(m, 64u)}, tg128, groups,
               {x_f32, w.slice, y_f32}, barrier_after);
        return;
    }
    if (can_mpp) {
        BufferSlice a_half{};
        if (x_half_precast.buffer.id && p.first_row == 0) {
            a_half = x_half_precast;
        } else {
            a_half = cast_to_half_mpp(rt, pipes, mpp, m, k, x_f32, p.first_row, false);
        }
        const auto b_half = sub_slice(mpp.w_half, 0, std::uint64_t{n} * k * sizeof(Half));
        launch(rt, pipes.get<q4_dequant_half>(), p, {ceil_div(n, 8u)}, tg256, groups, {w.slice, b_half}, true);
        const MatMul2dParams mp{m, n, k, matmul_transpose_b, k, k, n, 0};
        launch(rt, pipes.get_mpp<mm_half>(), mp, {ceil_div(n, 32u), ceil_div(m, 32u)}, tg128, groups,
               {a_half, b_half, y_f32}, true);
        return;
    }
    linear(rt, p, x_f32, w, y_f32, barrier_after);
}

bool linear_prefill_mpp_half_in(Metal4Runtime& rt, const PipelineCache& pipes, const MppPrefillScratch& mpp,
                                const LmHeadParams& p, BufferSlice x_half, const LinearWeight& w,
                                BufferSlice y_f32) {
    const std::uint32_t m = p.rows, k = p.hidden_size, n = p.vocab_size;
    if (!mpp.enabled || !pipes.has_mpp || w.type != DType::Q4_G64 ||
        m < 32u || n < 256u || k < 256u || (k % 64u != 0u) ||
        (std::uint64_t{n} * k > MppPrefillScratch::max_w_elems)) {
        return false;
    }
    const auto b_half = sub_slice(mpp.w_half, 0, std::uint64_t{n} * k * sizeof(Half));
    launch(rt, pipes.get<q4_dequant_half>(), p, {ceil_div(n, 8u)}, tg256, groups, {w.slice, b_half}, true);
    const MatMul2dParams mp{m, n, k, matmul_transpose_b, k, k, n, 0};
    if (m >= 128u) {
        launch(rt, pipes.get_mpp<mm_half_64>(), mp, {ceil_div(n, 64u), ceil_div(m, 64u)}, tg128, groups,
               {x_half, b_half, y_f32}, true);
    } else {
        launch(rt, pipes.get_mpp<mm_half>(), mp, {ceil_div(n, 32u), ceil_div(m, 32u)}, tg128, groups,
               {x_half, b_half, y_f32}, true);
    }
    return true;
}

void mix_streams(Metal4Runtime& rt, const PipelineCache& pipes, const HyperConnParams& p, BufferSlice streams,
                 BufferSlice norm, BufferSlice down, BufferSlice up, BufferSlice inject_w,
                 BufferSlice mixed, BufferSlice inject, BufferSlice normed, BufferSlice low,
                 bool affine_q4) {
    const auto h = p.hidden_size, s = p.hc_count;
    const RMSNormParams rms{p.rows, s * h, h, RMSNormMode::one_plus_weight, p.eps, {}};
    const auto& rms_pipe = pipes.get<rms_kernel>();
    launch(rt, rms_pipe, rms, {p.rows * s}, simd_group(rms_pipe), groups, {streams, norm, normed, normed});
    const auto& d = affine_q4 ? pipes.get<hc_q4_down>() : pipes.get<hc_down>();
    const auto& u = affine_q4 ? pipes.get<hc_q4_up>() : pipes.get<hc_up>();
    const auto down_tg = simd_group(d, 4), up_tg = simd_group(u, affine_q4 ? 8 : 4);
    const auto projections = p.hc_lowrank + (p.compute_injection ? s : 0);
    const auto params = constant(rt, p);
    launch(rt, d, params, {ceil_div(projections, simds_per_group(d, down_tg)), p.rows}, down_tg, groups,
           {normed, down, inject_w, low, inject});
    launch(rt, u, params, {ceil_div(h, simds_per_group(u, up_tg)), p.rows}, up_tg, groups,
           {normed, low, up, mixed});
}

std::uint32_t moe_output_splits(std::uint32_t rows) { return rows == 1 ? 32 : rows <= 4 ? 4 : 1; }

void route(Metal4Runtime& rt, const PipelineInfo& pipe, const MoEParams& p,
           BufferSlice x, BufferSlice w, BufferSlice ids, BufferSlice probs) {
    // Sorting is local to the token; widen the grouped expert projections at M=1.
    launch(rt, pipe, p, {p.rows}, simd_group(pipe, p.rows == 1 ? 16 : 8), groups, {x, w, ids, probs});
}

void route_logits_only(Metal4Runtime& rt, const PipelineCache& pipes, const MoEParams& p, BufferSlice x,
                       const LinearWeight& w, BufferSlice logits) {
    const auto& proj = pipes.get<router_proj>();
    constexpr Grid projection_group{128}; // 4 SIMDs x 2 experts/SIMD = 8 experts/TG -> 32 TGs
    if (w.type == DType::FP16 && p.rows == 1 && p.hidden_size == 2048 && p.num_experts == 256 &&
        proj.thread_execution_width == 32 && proj.max_threads_per_threadgroup >= projection_group.x) {
        const std::array bindings{BufferBinding{0, x}, BufferBinding{1, w.slice}, BufferBinding{2, logits}};
        rt.dispatch({proj.handle, {256 / (2 * (projection_group.x / 32))}, projection_group, groups, bindings});
        rt.barrier();
    } else {
        linear(rt, {p.rows, p.hidden_size, p.num_experts, 0}, x, w, logits);
    }
}

void route_projected(Metal4Runtime& rt, const PipelineCache& pipes, const MoEParams& p, BufferSlice x,
                     const LinearWeight& w, BufferSlice logits, BufferSlice ids, BufferSlice probs) {
    route_logits_only(rt, pipes, p, x, w, logits);
    launch(rt, pipes.get<router_topk>(), p, {p.rows}, tg256, groups, {logits, ids, probs});
}

void apply_moe(Metal4Runtime& rt, const PipelineInfo& pipe, const MoEParams& p, BufferSlice x, BufferSlice ids, BufferSlice probs,
               const std::array<BufferSlice, 6>& w, BufferSlice out, std::uint32_t splits) {
    launch(rt, pipe, p, {p.rows, splits}, simd_group(pipe), groups,
        {x, ids, probs, w[0], w[1], w[2], w[3], w[4], w[5], out});
}

void moe_gate_up_q4(Metal4Runtime& rt, const PipelineCache& pipes, const MoEParams& p, BufferSlice x, BufferSlice ids,
                    const std::array<BufferSlice, 6>& w, BufferSlice inter, BufferSlice shared) {
    const auto& pipe = pipes.get<moe_q4_gu>();
    const auto tg = simd_group(pipe);
    const auto width = std::max(p.intermediate_size, p.shared_intermediate_size);
    launch(rt, pipe, p, {ceil_div(width, simds_per_group(pipe, tg)), p.top_k + 1, p.rows},
           tg, groups, {x, ids, w[0], w[2], w[3], w[5], inter, shared});
}

void moe_down_q4(Metal4Runtime& rt, const PipelineCache& pipes, const MoEParams& p, BufferSlice inter, BufferSlice ids, BufferSlice probs,
                 BufferSlice shared, const std::array<BufferSlice, 6>& w, BufferSlice out, BufferSlice inject) {
    const auto& pipe = pipes.get<moe_q4_dr>();
    const auto tg = simd_group(pipe);
    launch(rt, pipe, p, {ceil_div(p.hidden_size, simds_per_group(pipe, tg)), p.rows},
           tg, groups, {inter, ids, probs, shared, w[1], w[4], out, inject});
}

void moe_gate_up_q4_v2(Metal4Runtime& rt, const PipelineCache& pipes, const MoEParams& p, BufferSlice x,
                       BufferSlice router_logits, BufferSlice ids, BufferSlice probs,
                       const std::array<BufferSlice, 6>& w, BufferSlice inter, BufferSlice shared) {
    const auto& pipe = pipes.get<moe_q4_gu_v2>();
    const auto tg = tg256; // 8 SIMDs/TG (16 cols/TG, 1 thread/expert for inline Top-K)
    const auto width = std::max(p.intermediate_size, p.shared_intermediate_size);
    launch(rt, pipe, p, {ceil_div(width, 2 * simds_per_group(pipe, tg)), p.top_k + 1, p.rows},
           tg, groups, {x, router_logits, ids, probs, w[0], w[2], w[3], w[5], inter, shared});
}

void moe_down_q4_v2(Metal4Runtime& rt, const PipelineCache& pipes, const MoEParams& p, BufferSlice inter,
                    BufferSlice ids, BufferSlice probs, BufferSlice shared, const std::array<BufferSlice, 6>& w,
                    BufferSlice out, BufferSlice inject, BufferSlice stream_sq, bool barrier_after) {
    const auto& pipe = pipes.get<moe_q4_dr_v2>();
    const Grid tg = simd_group(pipe, 4); // 4 SIMDs/TG = {128} -> 8 cols/TG -> 256 TGs, zero dead TGs (C9)
    launch(rt, pipe, p, {ceil_div(p.hidden_size, 2 * simds_per_group(pipe, tg)), p.rows},
           tg, groups, {inter, ids, probs, shared, w[1], w[4], out, inject, stream_sq}, barrier_after);
}

void moe_gate_up_q2_v2(Metal4Runtime& rt, const PipelineCache& pipes, const MoEParams& p, BufferSlice x,
                       BufferSlice router_logits, BufferSlice ids, BufferSlice probs,
                       const std::array<BufferSlice, 6>& w, BufferSlice inter, BufferSlice shared) {
    const auto& pipe = pipes.get<moe_q2_gu_v2>();
    const auto tg = tg256; // 8 SIMDs/TG (16 cols/TG, 1 thread/expert for inline Top-K)
    const auto width = std::max(p.intermediate_size, p.shared_intermediate_size);
    launch(rt, pipe, p, {ceil_div(width, 2 * simds_per_group(pipe, tg)), p.top_k + 1, p.rows},
           tg, groups, {x, router_logits, ids, probs, w[0], w[2], w[3], w[5], inter, shared});
}

void moe_down_q2_v2(Metal4Runtime& rt, const PipelineCache& pipes, const MoEParams& p, BufferSlice inter,
                    BufferSlice ids, BufferSlice probs, BufferSlice shared, const std::array<BufferSlice, 6>& w,
                    BufferSlice out, BufferSlice inject, BufferSlice stream_sq, bool barrier_after) {
    const auto& pipe = pipes.get<moe_q2_dr_v2>();
    const Grid tg = simd_group(pipe, 4); // 4 SIMDs/TG = {128} -> 8 cols/TG -> 256 TGs, zero dead TGs
    launch(rt, pipe, p, {ceil_div(p.hidden_size, 2 * simds_per_group(pipe, tg)), p.rows},
           tg, groups, {inter, ids, probs, shared, w[1], w[4], out, inject, stream_sq}, barrier_after);
}

void moe_gate_up_q3_v2(Metal4Runtime& rt, const PipelineCache& pipes, const MoEParams& p, BufferSlice x,
                       BufferSlice router_logits, BufferSlice ids, BufferSlice probs,
                       const std::array<BufferSlice, 6>& w, BufferSlice inter, BufferSlice shared) {
    const auto& pipe = pipes.get<moe_q3_gu_v2>();
    const auto tg = tg256; // 8 SIMDs/TG (16 cols/TG, 1 thread/expert for inline Top-K)
    const auto width = std::max(p.intermediate_size, p.shared_intermediate_size);
    launch(rt, pipe, p, {ceil_div(width, 2 * simds_per_group(pipe, tg)), p.top_k + 1, p.rows},
           tg, groups, {x, router_logits, ids, probs, w[0], w[2], w[3], w[5], inter, shared});
}

void moe_down_q3_v2(Metal4Runtime& rt, const PipelineCache& pipes, const MoEParams& p, BufferSlice inter,
                    BufferSlice ids, BufferSlice probs, BufferSlice shared, const std::array<BufferSlice, 6>& w,
                    BufferSlice out, BufferSlice inject, BufferSlice stream_sq, bool barrier_after) {
    const auto& pipe = pipes.get<moe_q3_dr_v2>();
    const Grid tg = simd_group(pipe, 2); // 2 SIMDs/TG = {64} -> 4 cols/TG -> 512 TGs (Agent H1 recommended)
    launch(rt, pipe, p, {ceil_div(p.hidden_size, 2 * simds_per_group(pipe, tg)), p.rows},
           tg, groups, {inter, ids, probs, shared, w[1], w[4], out, inject, stream_sq}, barrier_after);
}

DeltaNetParams delta_params(std::uint32_t t) {
    return {1, t, H, C, linear_num_key_heads, DKD, DH, DVD, delta_chunk_size, C, 1, 0,
            rms_norm_eps, delta_l2_eps, 1.0f / std::sqrt(static_cast<float>(DKD)), 0};
}

void delta_fast_scan(Metal4Runtime& rt, const PipelineCache& pipes, const DeltaNetParams& p, BufferSlice qkv, BufferSlice z,
                     BufferSlice a, BufferSlice b, BufferSlice conv, BufferSlice conv_w, BufferSlice log, BufferSlice dt,
                     BufferSlice norm, BufferSlice state, BufferSlice convolved, BufferSlice out) {
    const auto dim = 2 * p.num_key_heads * p.key_head_dim + p.num_value_heads * p.value_head_dim;
    const auto params = constant(rt, p);
    launch(rt, pipes.get<dn_conv>(), params, {ceil_div(dim, tg128.x), p.batch_size}, tg128, groups, {qkv, conv, conv_w, convolved});
    launch(rt, pipes.get<dn_fast>(), params, {p.num_value_heads, p.batch_size}, tg128, groups,
           {convolved, z, a, b, log, dt, norm, state, out});
}

PLEParams ple_params(std::uint32_t t, std::uint32_t staged_stride,
                    DType row_format) {
    return {1, t, H, S, ple_embed_dim, ngram_heads, ngram_head_dim, staged_stride,
            ple_conv_kernel_size, ple_conv_dilation, ple_conv_history, rms_norm_eps, ple_gate_floor,
            {row_format == DType::Q4_G64 ? 7u : 0u}};
}
LayerState qsa_state(Arena& mem, std::uint32_t cap, bool q4_kv) {
    LayerState s{};
    const auto kv_bytes = std::uint64_t{cap} * qsa_kv_bytes_per_token(q4_kv);
    s.keys = mem.take(kv_bytes, q4_kv ? "QSA Q4_0 keys" : "QSA FP16 keys");
    s.values = mem.take(kv_bytes, q4_kv ? "QSA Q4_0 values" : "QSA FP16 values");
    s.group_keys = mem.elements<Half>(std::uint64_t{ceil_div(cap, indexer_compress_ratio)} * indexer_head_dim);
    // C3: 4-slot ring buffer (4 * 256 FP16 = 2 KiB/layer = 20 KiB total across 10 layers).
    s.raw_keys = mem.elements<Half>(std::uint64_t{indexer_compress_ratio} * qsa_raw_slot_elems, true);
    return s;
}
} // namespace qwen4::engine_detail
