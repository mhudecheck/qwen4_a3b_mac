#include "mtp.hpp"
#include "fused_layers.hpp"

namespace qwen4::engine_detail {
// Part C: Encode reusable 1-layer Qwen4 MTP draft step (M=1, with lossless shortlist or full 248K LM head).
void encode_mtp_draft_step(Metal4Runtime& rt, const ModelCache& model_cache, const MtpCache& mtp,
                           const Sequence& seq, const MtpPlan& plan, std::uint32_t max_context,
                           std::uint32_t shortlist_len, bool include_topk, bool q4_kv,
                           BufferSlice token_seen) {
    const auto& pipes = model_cache.pipes;
    const auto no_stage = [](Stage) {};
    const HyperConnParams pre_p{1, H, S, R, rms_norm_eps, 0, {}};
    // 1. Pre-FC norms (RMSNorm_2048(embed) & RMSNorm_full_8192(h_trunk)) + zero stream_sq[0].
    launch(rt, pipes.get<mtp_pre_fc_norm>(), pre_p, {2, 1}, tg256, groups,
           {plan.embed_in, plan.h_in, mtp.pre_fc_norm_embedding.slice, mtp.pre_fc_norm_hidden.slice,
            plan.e_norm, plan.h_norm, plan.stream_sq[0]});
    // 2. Pre-FC projection + stream_sq[0] accumulate -> plan.streams [4, 2048].
    launch(rt, pipes.get<mtp_fc_proj_sq>(), pre_p, {ceil_div(H, 4u), 1}, tg128, groups,
           {plan.e_norm, plan.h_norm, mtp.fc_embedding.slice, mtp.fc_hidden.slice,
            plan.streams, plan.stream_sq[0]});
    // 3. MTP Layer 0 Attn HC + QSA (updates seq.mtp_qsa KV/ring/group_keys; accumulates sq[1]).
    encode_fused_hc(rt, pipes, plan, mtp.attn_mix, true, 0u, no_stage);
    encode_fused_qsa(rt, pipes, plan, mtp.qsa, seq.mtp_qsa, max_context, 1u, include_topk, q4_kv, no_stage);
    // 4. MTP layer 0 MLP HC and MoE leave the trunk state in plan.streams for the next draft.
    encode_fused_hc(rt, pipes, plan, mtp.mlp_mix, true, 1u, no_stage);
    encode_fused_moe(rt, pipes, plan, mtp.moe, mtp.norm_topk, mtp.interleaved_gate_up, 0u, true, no_stage);
    // 5. MTP Final HC (compute_injection=0, reads plan.streams without mutating it -> plan.mixed [2048]).
    encode_fused_hc(rt, pipes, plan, mtp.final_mix, false, 0u, no_stage);
    // 6. Shared LM Head: Penalized Top-K when sampling, or fast lossless shortlist/full argmax when greedy.
    if (token_seen.buffer.id) {
        const bool use_sl = (shortlist_len > 0 && shortlist_len < V);
        const std::uint32_t ntgs = use_sl ? MtpPlan::topk_groups_shortlist : MtpPlan::topk_groups_full;
        launch(rt, pipes.get<lm_topk_penalized_batch>(), plan.topk_params, {ntgs}, tg128, groups,
               {plan.mixed, model_cache.lm_head.slice, token_seen,
                use_sl ? plan.shortlist_ids : plan.dummy,
                plan.topk_partial_vals, plan.topk_partial_ids, plan.topk_partial_has_nan});
        launch(rt, pipes.get<lm_topk_merge_batch>(), plan.topk_params, {1}, tg256, groups,
               {plan.topk_partial_vals, plan.topk_partial_ids, plan.topk_partial_has_nan,
                plan.topk_out_vals, plan.topk_out_ids, plan.topk_out_has_nan}, false);
    } else if (shortlist_len > 0 && shortlist_len < V) {
        launch(rt, pipes.get<lm_q4_g64_shortlist_argmax>(), LmHeadParams{1, H, shortlist_len, 0},
               {MtpPlan::shortlist_groups, 1}, tg256, groups,
               {plan.mixed, model_cache.lm_head.slice, plan.shortlist_ids,
                plan.lm_partial_vals, plan.lm_partial_idxs, plan.lm_partial_has_nan});
        launch(rt, pipes.get<argmax2_safe>(), MtpPlan::shortlist_groups, {1}, tg256, groups,
               {plan.lm_partial_vals, plan.lm_partial_idxs, plan.lm_partial_has_nan, plan.argmax_out}, false);
    } else {
        launch(rt, pipes.get<lm_q4_g64_argmax>(), LmHeadParams{1, H, V, 0}, {MtpPlan::lm_groups, 1},
               tg256, groups,
               {plan.mixed, model_cache.lm_head.slice,
                plan.lm_partial_vals, plan.lm_partial_idxs, plan.lm_partial_has_nan});
        launch(rt, pipes.get<argmax2_safe>(), MtpPlan::lm_groups, {1}, tg256, groups,
               {plan.lm_partial_vals, plan.lm_partial_idxs, plan.lm_partial_has_nan, plan.argmax_out}, false);
    }
}

// Part C: Exact MTP KV-only catchup chunk (m in 1..5 tokens starting at start_pos).
// Populates seq.mtp_qsa keys/values/raw_keys/group_keys without running MoE or LM head.
void encode_mtp_kv_sync_chunk(Metal4Runtime& rt, const PipelineCache& pipes, const MtpCache& mtp,
                              const Sequence& seq, const MtpPlan& plan, BufferSlice embed_chunk,
                              BufferSlice h_chunk, std::uint32_t m, std::uint32_t start_pos,
                              std::uint32_t max_context, bool q4_kv, bool barrier_after) {
    const HyperConnParams pre_p{m, H, S, R, rms_norm_eps, 0, {}};
    launch(rt, pipes.get<mtp_pre_fc_norm>(), pre_p, {2, m}, tg256, groups,
           {embed_chunk, h_chunk, mtp.pre_fc_norm_embedding.slice, mtp.pre_fc_norm_hidden.slice,
            plan.e_norm, plan.h_norm, plan.stream_sq[0]});
    launch(rt, pipes.get<mtp_fc_proj_sq>(), pre_p, {ceil_div(H, 4u), m}, tg128, groups,
           {plan.e_norm, plan.h_norm, mtp.fc_embedding.slice, mtp.fc_hidden.slice,
            plan.streams, plan.stream_sq[0]});
    const HyperConnParams hc_p{m, H, S, R, rms_norm_eps, 0, {hc_flag_stream_sq_norm | hc_flag_repacked_mix_up, 0}};
    launch(rt, pipes.get<hc_q4_down_fused_batch>(), hc_p, {ceil_div(R, 2u)}, tg128, groups,
           {plan.streams, mtp.attn_mix.norm.slice, plan.stream_sq[0], mtp.attn_mix.down.slice,
            plan.dummy, plan.low, plan.dummy});
    launch(rt, pipes.get<hc_q4_up_repacked_batch>(), hc_p, {ceil_div(H, 16u)}, tg256, groups,
           {plan.streams, mtp.attn_mix.norm.slice, plan.stream_sq[0], plan.low, mtp.attn_mix.up_repacked,
            plan.stream_sq[1], plan.mixed});
    const QSAParams qp{1, m, 1, max_context, H, num_attention_heads, num_key_value_heads, head_dim, rotary_dim, 0,
                       rms_norm_eps, 1.0f / std::sqrt(static_cast<float>(head_dim))};
    constexpr std::uint32_t total_qsa_rows = 2 * Q + 2 * KV + indexer_qk_dim;
    launch(rt, pipes.get<qsa_qkv_idx_proj_batch>(), qp, {ceil_div(total_qsa_rows, 16u), 1}, tg128, groups,
           {plan.mixed, mtp.qsa.q.slice, mtp.qsa.k.slice, mtp.qsa.v.slice, mtp.qsa.index.slice,
            plan.qsa_qg, plan.qsa_k, plan.qsa_v, plan.qsa_iqk});
    const auto st = make_decode_step_state(start_pos, max_context, m);
    launch(rt, q4_kv ? pipes.get<qsa_norm_rope_batch_q4kv>() : pipes.get<qsa_norm_rope_batch>(),
           st, {19, 1}, tg256, groups,
           {plan.qsa_qg, plan.qsa_k, plan.qsa_v, plan.qsa_iqk,
            mtp.qsa.q_norm.slice, mtp.qsa.k_norm.slice, mtp.qsa.index_q_norm.slice, mtp.qsa.index_k_norm.slice,
            plan.qsa_query, plan.qsa_gate, seq.mtp_qsa.keys, seq.mtp_qsa.values,
            plan.qsa_idx_q, seq.mtp_qsa.raw_keys, seq.mtp_qsa.group_keys, plan.qsa_raw_backup}, barrier_after);
}
} // namespace qwen4::engine_detail
