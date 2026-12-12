#pragma once
#include "engine_plans.hpp"

namespace qwen4::engine_detail {
enum class Stage { hc, delta_proj, delta_scan, delta_out, qsa, router, moe_gate, moe_down, ple, final_hc, lm, count };

template<class Plan, class StageFn>
void encode_fused_hc(Metal4Runtime& rt, const PipelineCache& pipes, const Plan& plan,
                     const MixerWeights& w, bool injection, std::uint32_t sq_in_idx, StageFn&& on_stage) {
    const HyperConnParams hp{1, H, S, R, rms_norm_eps, std::uint32_t(injection),
                             {hc_flag_stream_sq_norm | hc_flag_repacked_mix_up, 0}};
    const std::uint32_t projections = R + (injection ? S : 0u);
    // Injection kernels accumulate squared norms with unordered FP32 atomics.
    // Reduce the stored streams in a fixed order before the next HC consumes them.
    launch(rt, pipes.get<stream_sq_init>(), hp, {S, 1}, tg256, groups, {plan.streams, plan.stream_sq[sq_in_idx]});
    const auto& down_pipe = pipes.get<hc_q4_down_fused>();
    const auto& up_pipe = pipes.get<hc_q4_up_repacked>();
    // Down: TG={128} (4 SIMDs = 1 stream-split quad -> 2 output rows/TG).
    launch(rt, down_pipe, hp, {ceil_div(projections, 2u), 1}, tg128, groups,
           {plan.streams, w.norm.slice, plan.stream_sq[sq_in_idx], w.down.slice,
            injection ? w.inject.slice : plan.dummy, plan.low, injection ? plan.inject : plan.dummy});
    // Up: TG={256} (8 SIMDs -> 16 cols/TG -> 128 TGs); zeros stream_sq[sq_in_idx ^ 1] when injection != 0.
    launch(rt, up_pipe, hp, {ceil_div(H, 16u), 1}, tg256, groups,
           {plan.streams, w.norm.slice, plan.stream_sq[sq_in_idx], plan.low, w.up_repacked,
            plan.stream_sq[sq_in_idx ^ 1u], plan.mixed});
    on_stage(injection ? Stage::hc : Stage::final_hc);
}

template<class StageFn>
void encode_fused_deltanet(Metal4Runtime& rt, const PipelineCache& pipes, const FusedDecodePlan& plan,
                           const DeltaWeights& w, const LayerState& state, std::uint32_t state_bank,
                           std::uint32_t sq_out_idx, StageFn&& on_stage) {
    const auto dp = delta_params(1);
    constexpr std::uint32_t total_proj_rows = DQKV + DV + 2 * DH; // 12352
    // Unified QKV+Z+A+B projection + causal conv1d + SiLU (TG={128} = 4 SIMDs -> 8 rows/TG -> 1544 TGs).
    launch(rt, pipes.get<dn_in_proj_conv>(), dp, {ceil_div(total_proj_rows, 8u), 1}, tg128, groups,
           {plan.mixed, w.proj[0].slice, w.proj[1].slice, w.proj[2].slice, w.proj[3].slice,
            state.conv, w.conv.slice, plan.dn_convolved, plan.dn_z, plan.dn_a, plan.dn_b});
    on_stage(Stage::delta_proj);
    // Single-pass register-tiled FP32 scan (TG={512}, Grid={32, 1}); takes FP16 a_log & dt_bias!
    const auto active_rec = state_bank == 0 ? state.recurrent : state.recurrent_alt;
    launch(rt, pipes.get<dn_regtiled>(), dp, {DH, 1}, Grid{512}, groups,
           {plan.dn_convolved, plan.dn_z, plan.dn_a, plan.dn_b, w.a_log.slice, w.dt_bias.slice,
            w.norm.slice, active_rec, plan.dn_out_half});
    on_stage(Stage::delta_scan);
    // Half-input out_proj + HC inject + stream_sq atomic accumulate (TG={128} = 4 SIMDs -> 8 cols/TG -> 256 TGs).
    const LmHeadParams out_p{1, DV, H, 0};
    launch(rt, pipes.get<linear_q4_half_inject_sq>(), out_p, {ceil_div(H, 8u), 1}, tg128, groups,
           {plan.dn_out_half, w.out.slice, plan.inject, plan.streams, plan.stream_sq[sq_out_idx]});
    on_stage(Stage::delta_out);
}

template<class Plan, class StageFn>
void encode_fused_qsa(Metal4Runtime& rt, const PipelineCache& pipes, const Plan& plan,
                      const QsaWeights& w, const LayerState& state, std::uint32_t max_context,
                      std::uint32_t sq_out_idx, bool include_topk, bool q4_kv, StageFn&& on_stage) {
    const QSAParams qp{1, 1, 1, max_context, H, num_attention_heads, num_key_value_heads, head_dim, rotary_dim, 0,
                       rms_norm_eps, 1.0f / std::sqrt(static_cast<float>(head_dim))};
    constexpr std::uint32_t total_qsa_rows = 2 * Q + 2 * KV + indexer_qk_dim; // 9856
    // 1. Unified Q4_G64 QKV + Indexer QK projection (TG={128} = 4 SIMDs -> 8 rows/TG -> 1232 TGs).
    launch(rt, pipes.get<qsa_qkv_idx_proj>(), qp, {ceil_div(total_qsa_rows, 8u), 1}, tg128, groups,
           {plan.mixed, w.q.slice, w.k.slice, w.v.slice, w.index.slice,
            plan.qsa_qg, plan.qsa_k, plan.qsa_v, plan.qsa_iqk});
    // 2. Fused norm + on-GPU RoPE + KV cache + 4-slot raw_keys ring + inline compress (Grid={19, 1}, TG={256}).
    launch(rt, q4_kv ? pipes.get<qsa_norm_rope_fused_q4kv>() : pipes.get<qsa_norm_rope_fused>(),
           plan.step_state, {19, 1}, tg256, groups,
           {plan.qsa_qg, plan.qsa_k, plan.qsa_v, plan.qsa_iqk,
            w.q_norm.slice, w.k_norm.slice, w.index_q_norm.slice, w.index_k_norm.slice,
            plan.qsa_query, plan.qsa_gate, state.keys, state.values,
            plan.qsa_idx_q, state.raw_keys, state.group_keys});
    if (include_topk) {
        // 3. Indexer decode score (fixed Grid={64, 1}, TG={256}; only needed for kv_len > 2051).
        launch(rt, pipes.get<qsa_idx_score_decode>(), plan.step_state, {Plan::idx_score_tgs, 1}, tg256, groups,
               {plan.qsa_idx_q, state.group_keys, plan.qsa_idx_scores});
        // 4. Parallel 256-thread Top-512 radix+bitonic select (Grid={1}, TG={256}).
        launch(rt, pipes.get<qsa_idx_topk_fast>(), plan.step_state, {1}, tg256, groups,
               {plan.qsa_idx_scores, plan.qsa_selected});
    }
    // 5. Split-KV GQA-grouped FlashDecoding sparse attention (Grid={4, P, 1}, TG={256}).
    launch(rt, q4_kv ? pipes.get<qsa_sparse_flash_q4kv>() : pipes.get<qsa_sparse_flash>(),
           plan.step_state, {4, Plan::qsa_partitions, 1}, tg256, groups,
           {plan.qsa_query, state.keys, state.values, plan.qsa_selected, plan.qsa_partial_o, plan.qsa_partial_ml});
    // 6. FlashDecoding combine + output sigmoid gate -> FP16 [4096].
    const auto p_arg = constant(rt, Plan::qsa_partitions);
    launch(rt, pipes.get<qsa_sparse_combine>(), plan.step_state,
           {num_attention_heads, 1}, qsa_merge_group(Plan::qsa_partitions), groups,
           {plan.qsa_partial_o, plan.qsa_partial_ml, plan.qsa_gate, plan.qsa_out_half, p_arg});
    // 7. Half-input o_proj + HC inject + stream_sq atomic accumulate (Grid={256, 1}, TG={128}).
    const LmHeadParams out_p{1, Q, H, 0};
    launch(rt, pipes.get<linear_q4_half_inject_sq>(), out_p, {ceil_div(H, 8u), 1}, tg128, groups,
           {plan.qsa_out_half, w.out.slice, plan.inject, plan.streams, plan.stream_sq[sq_out_idx]});
    on_stage(Stage::qsa);
}

template<class Plan, class StageFn>
void encode_fused_moe(Metal4Runtime& rt, const PipelineCache& pipes, const Plan& plan,
                      const MoeWeights& w, bool norm_topk, bool interleaved_gate_up,
                      std::uint32_t sq_out_idx, bool barrier_after_down,
                      StageFn&& on_stage) {
    MoEParams moe_gu{1, H, E, TopK, I, SI, std::uint32_t(norm_topk),
                     moe_flag_fuse_router_topk | (interleaved_gate_up ? moe_flag_interleaved_gate_up : 0u)};
    route_logits_only(rt, pipes, moe_gu, plan.mixed, w.router, plan.router_logits);
    on_stage(Stage::router);
    // The following HC recomputes norms from the stored streams in a fixed order.
    MoEParams moe_dr{1, H, E, TopK, I, SI, std::uint32_t(norm_topk),
                     moe_flag_fuse_hc_inject};
    if (w.q2) {
        moe_gate_up_q2_v2(rt, pipes, moe_gu, plan.mixed, plan.router_logits, plan.ids, plan.probs,
                          w.fused, plan.moe_inter, plan.moe_shared);
        on_stage(Stage::moe_gate);
        moe_down_q2_v2(rt, pipes, moe_dr, plan.moe_inter, plan.ids, plan.probs, plan.moe_shared,
                       w.fused, plan.streams, plan.inject, plan.stream_sq[sq_out_idx], barrier_after_down);
    } else if (w.q3) {
        moe_gate_up_q3_v2(rt, pipes, moe_gu, plan.mixed, plan.router_logits, plan.ids, plan.probs,
                          w.fused, plan.moe_inter, plan.moe_shared);
        on_stage(Stage::moe_gate);
        moe_down_q3_v2(rt, pipes, moe_dr, plan.moe_inter, plan.ids, plan.probs, plan.moe_shared,
                       w.fused, plan.streams, plan.inject, plan.stream_sq[sq_out_idx], barrier_after_down);
    } else {
        moe_gate_up_q4_v2(rt, pipes, moe_gu, plan.mixed, plan.router_logits, plan.ids, plan.probs,
                          w.fused, plan.moe_inter, plan.moe_shared);
        on_stage(Stage::moe_gate);
        moe_down_q4_v2(rt, pipes, moe_dr, plan.moe_inter, plan.ids, plan.probs, plan.moe_shared,
                       w.fused, plan.streams, plan.inject, plan.stream_sq[sq_out_idx], barrier_after_down);
    }
    on_stage(Stage::moe_down);
}
} // namespace qwen4::engine_detail
