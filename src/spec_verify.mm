#include "spec_verify.hpp"
#include <cstdlib>

namespace qwen4::engine_detail {
// The switch is fixed when this process records its first verification batch.
static bool direct_attention_input() {
    static const bool enabled = [] {
        const auto* option = std::getenv("QWEN4_HC_DIRECT");
        return option && std::string_view(option) == "1";
    }();
    return enabled;
}

enum class MixOutput { rows, delta, qsa };

// Batched target verification for two to eight rows using reusable Metal commands.
void encode_spec_hc(Metal4Runtime& rt, const PipelineCache& pipes, const SpecVerifyPlan& plan,
                    const MixerWeights& w, std::uint32_t M, bool injection, std::uint32_t sq_in_idx,
                    MixOutput output = MixOutput::rows, int tap = -1) {
    HyperConnParams hp{M, H, S, R, rms_norm_eps, std::uint32_t(injection),
                             {hc_flag_stream_sq_norm | hc_flag_repacked_mix_up, 0}};
    const std::uint32_t projections = R + (injection ? S : 0u);
    auto down_input = plan.streams;
    auto norm_input = plan.stream_sq[sq_in_idx];
    if (M >= 6u) {
        // The QSA attention partials are dead for the duration of this HC mix.
        static_assert(H == 2048u && S == 4u && max_spec_m == 8u);
        constexpr auto packed_bytes = std::uint64_t{max_spec_m} * SH * sizeof(float);
        constexpr auto inverse_bytes = std::uint64_t{max_spec_m} * S * sizeof(float);
        static_assert(std::uint64_t{max_spec_m} * num_attention_heads * SpecVerifyPlan::qsa_partitions *
                      head_dim * sizeof(float) >= packed_bytes + inverse_bytes);
        down_input = sub_slice(plan.qsa_partial_o, 0, packed_bytes);
        norm_input = sub_slice(plan.qsa_partial_o, packed_bytes, inverse_bytes);
        hp.reserved[0] |= hc_flag_packed_streams;
        launch(rt, pipes.get<hc_pack_streams>(), hp, {S, M}, tg256, groups,
               {plan.streams, norm_input, down_input, plan.stream_sq[sq_in_idx]});
    } else {
        launch(rt, pipes.get<stream_sq_init>(), hp, {S, M}, tg256, groups, {plan.streams, norm_input});
    }
    // Separate the two four-row tiles of a full verifier batch to shorten the live accumulator set.
    const bool coalesced = w.down_norm.buffer.id != 0;
    const auto& down = coalesced ? pipes.get<hc_q4_down_coalesced>() : pipes.get<hc_q4_down_fused_batch>();
    launch(rt, down, hp, {ceil_div(projections, 2u), M == 8u ? 2u : 1u}, tg128, groups,
           {down_input, coalesced ? w.down_norm : w.norm.slice, norm_input, w.down.slice,
            injection ? w.inject.slice : plan.dummy, plan.low, injection ? plan.inject : plan.dummy});
    if (output != MixOutput::rows) {
        static_assert(dflash2_tap_layers.size() == 5u && dflash2_fc_in_dim == H * 5u);
        // Reuse the dead down input. The inverse norms at packed_bytes remain live.
        const auto dst = sub_slice(plan.qsa_partial_o, 0, std::uint64_t{max_spec_m} * H * sizeof(float));
        if (output == MixOutput::qsa) hp.reserved[0] |= hc_flag_qsa_projection;
        hp.reserved[1] = static_cast<std::uint32_t>(tap + 1);
        launch(rt, pipes.get<hc_q4_up_attention>(), hp, {H / 16u}, tg256, groups,
               {plan.streams, w.norm.slice, norm_input, plan.low, w.up_repacked,
                plan.stream_sq[sq_in_idx ^ 1u], dst, tap >= 0 ? plan.dflash2_taps : plan.dummy});
        return;
    }
    launch(rt, pipes.get<hc_q4_up_repacked_batch>(), hp, {ceil_div(H, 16u)}, tg256, groups,
           {plan.streams, w.norm.slice, norm_input, plan.low, w.up_repacked,
            plan.stream_sq[sq_in_idx ^ 1u], plan.mixed});
    if (tap >= 0)
        encode_scatter_tap(rt, pipes, plan.mixed, plan.dflash2_taps, M, static_cast<std::uint32_t>(tap));
}

void encode_spec_attention_output(Metal4Runtime& rt, const PipelineCache& pipes, const SpecVerifyPlan& plan,
                                  BufferSlice input, BufferSlice weights, std::uint32_t M, std::uint32_t width,
                                  std::uint32_t sq_out_idx) {
    const LmHeadParams params{M, width, H, 0};
    // The original kernel is faster on two or three verifier rows. For wider batches
    // the next HC mix recomputes canonical stream squares, so omit the atomic reduction.
    if (M < 4) {
        launch(rt, pipes.get<linear_q4_half_inject_sq_batch>(), params, {ceil_div(H, 8u)}, tg128, groups,
               {input, weights, plan.inject, plan.streams, plan.stream_sq[sq_out_idx]});
    } else {
        launch(rt, pipes.get<linear_q4_half_inject_batch>(), params, {ceil_div(H, 16u)}, tg256, groups,
               {input, weights, plan.inject, plan.streams});
    }
}

void encode_spec_deltanet(Metal4Runtime& rt, const PipelineCache& pipes, const SpecVerifyPlan& plan,
                          const MixerWeights& mix, int tap, const DeltaWeights& w, const LayerState& state, std::uint32_t M,
                          std::uint32_t state_bank, std::uint32_t sq_out_idx) {
    auto dp = delta_params(M);
    constexpr std::uint32_t total_proj_rows = DQKV + DV + 2 * DH;
    const bool matrix = plan.consistent_verify || (plan.matrix_delta_verify && (M == 7 || M == 8));
    dp.reserved_tail = std::uint32_t(matrix);
    const bool packed = matrix && w.packed_proj[0].buffer.id;
    const bool direct = packed && direct_attention_input();
    encode_spec_hc(rt, pipes, plan, mix, M, true, 0u, direct ? MixOutput::delta : MixOutput::rows, tap);
    if (packed) {
        // HC and QSA no longer read this scratch. One fragment holds eight positions.
        const auto fragments = sub_slice(plan.qsa_partial_o, 0, std::uint64_t{max_spec_m} * H * sizeof(float));
        if (!direct) {
            launch(rt, pipes.get<dn_pack_verify_fragments>(), dp, {1, H / 8u}, {32}, groups, {plan.mixed, fragments});
        }
        launch(rt, pipes.get<dn_in_proj_conv_packed>(), dp, {ceil_div(total_proj_rows, 32u)}, tg128, groups,
               {fragments, w.packed_proj[0], w.packed_proj[1], w.packed_proj[2], w.packed_proj[3],
                state.conv, state.conv_backup, w.conv.slice,
                state.verify_convolved, plan.dn_z, state.verify_a, state.verify_b, state.verify_qkv_raw});
    } else {
        launch(rt, pipes.get<dn_in_proj_conv_batch>(), dp,
               {ceil_div(total_proj_rows, matrix ? 32u : 8u), 1}, tg128, groups,
               {plan.mixed, w.proj[0].slice, w.proj[1].slice, w.proj[2].slice, w.proj[3].slice,
                state.conv, state.conv_backup, w.conv.slice,
                state.verify_convolved, plan.dn_z, state.verify_a, state.verify_b, state.verify_qkv_raw});
    }
    const auto s_in = state_bank == 0 ? state.recurrent : state.recurrent_alt;
    const auto s_out = state_bank == 0 ? state.recurrent_alt : state.recurrent;
    const auto& recurrence = M >= 3u && M <= 8u ? pipes.get<dn_verify_rows>() : pipes.get<dn_regtiled_verify>();
    launch(rt, recurrence, dp, {DH, 1}, Grid{512}, groups,
           {state.verify_convolved, plan.dn_z, state.verify_a, state.verify_b,
            w.a_log.slice, w.dt_bias.slice, w.norm.slice, s_in, s_out, plan.dn_out_half});
    encode_spec_attention_output(rt, pipes, plan, plan.dn_out_half, w.out.slice, M, DV, sq_out_idx);
}

void encode_spec_qsa(Metal4Runtime& rt, const PipelineCache& pipes, const SpecVerifyPlan& plan,
                     const MixerWeights& mix, int tap, const QsaWeights& w, const LayerState& state, std::uint32_t M,
                     std::uint32_t max_context, std::uint32_t sq_out_idx, bool include_topk, bool q4_kv,
                     SpecQsaPath path) {
    const QSAParams qp{1, M, 1, max_context, H, num_attention_heads, num_key_value_heads, head_dim, rotary_dim, 0,
                       rms_norm_eps, 1.0f / std::sqrt(static_cast<float>(head_dim))};
    constexpr std::uint32_t total_qsa_rows = 2 * Q + 2 * KV + indexer_qk_dim;
    static_assert(H == 2048u && head_dim == 256u && max_spec_m == 8u);
    const bool packed = pipes.has_mpp && M >= 2u && M <= max_spec_m;
    const bool direct = packed && direct_attention_input();
    encode_spec_hc(rt, pipes, plan, mix, M, true, 0u, direct ? MixOutput::qsa : MixOutput::rows, tap);
    auto input = plan.mixed;
    if (packed) {
        // Reuse HC scratch after the mix and before attention writes its partials.
        input = sub_slice(plan.qsa_partial_o, 0, std::uint64_t{M} * H * sizeof(float));
        if (!direct) {
            launch(rt, pipes.get<lm_head_pack_input>(), LmHeadParams{M, H, 0, 0},
                   {H / 4u, M}, tg256, threads, {plan.mixed, input});
        }
    }
    launch(rt, packed ? pipes.get<qsa_qkv_idx_proj_packed>() : pipes.get<qsa_qkv_idx_proj_batch>(),
           qp, {ceil_div(total_qsa_rows, packed ? 8u : 16u), 1}, tg128, groups,
           {input, w.q.slice, w.k.slice, w.v.slice, w.index.slice,
            plan.qsa_qg, plan.qsa_k, plan.qsa_v, plan.qsa_iqk});
    static_assert(rotary_dim == 64u && indexer_compress_ratio == 4u && indexer_head_dim == 128u &&
                  indexer_n_heads == 4u && indexer_kv_heads == 1u && num_attention_heads == 16u &&
                  num_key_value_heads == 2u);
    const bool parallel = q4_kv && M >= 2u && M <= max_spec_m;
    const auto& norm = parallel ? pipes.get<qsa_norm_rope_parallel_q4kv>() :
                       q4_kv ? pipes.get<qsa_norm_rope_batch_q4kv>() : pipes.get<qsa_norm_rope_batch>();
    launch(rt, norm, plan.step_state, {parallel ? 1u + 20u * M : 19u, 1}, tg256, groups,
           {plan.qsa_qg, plan.qsa_k, plan.qsa_v, plan.qsa_iqk,
            w.q_norm.slice, w.k_norm.slice, w.index_q_norm.slice, w.index_k_norm.slice,
            plan.qsa_query, plan.qsa_gate, state.keys, state.values,
            plan.qsa_idx_q, state.raw_keys, state.group_keys, state.raw_keys_backup});
    if (include_topk) {
        launch(rt, pipes.get<qsa_idx_score_batch>(), plan.step_state,
               {SpecVerifyPlan::idx_score_tgs, M, 1}, tg256, groups,
               {plan.qsa_idx_q, state.group_keys, plan.qsa_idx_scores});
        launch(rt, pipes.get<qsa_idx_topk_batch>(), plan.step_state, {1, M}, tg256, groups,
               {plan.qsa_idx_scores, plan.qsa_selected});
    }
    if (!plan.consistent_verify && include_topk && q4_kv && pipes.has_mpp && M >= 7u) {
        const auto tiles = ceil_div(M, qsa_union_rows);
        launch(rt, pipes.get<qsa_verify_union>(), plan.step_state, {tiles}, tg256, groups,
               {plan.qsa_selected, plan.qsa_union_keys, plan.qsa_union_counts});
        // Each path writes a disjoint set of query rows. The combine runs after both.
        launch(rt, pipes.get<qsa_verify_sparse_fallback>(), plan.step_state,
               {4, SpecVerifyPlan::qsa_partitions, M}, tg256, groups,
               {plan.qsa_query, state.keys, state.values, plan.qsa_selected,
                plan.qsa_partial_o, plan.qsa_partial_ml, plan.qsa_union_counts}, false);
        launch(rt, pipes.get_mpp<qsa_verify_union_mpp>(), plan.dense_qsa_params,
               {num_key_value_heads, tiles, SpecVerifyPlan::qsa_partitions}, tg128, groups,
               {plan.qsa_query, plan.qsa_gate, state.keys, state.values, plan.qsa_partial_ml,
                plan.qsa_partial_o, plan.qsa_union_keys, plan.qsa_union_counts});
    } else if (path == SpecQsaPath::partitioned_mpp) {
        launch(rt, pipes.get_mpp<qsa_dense_prefill_q4kv_mpp>(), plan.dense_qsa_params,
               {num_key_value_heads, ceil_div(M, 4u), SpecVerifyPlan::qsa_partitions}, tg128, groups,
               {plan.qsa_query, plan.qsa_gate, state.keys, state.values, plan.qsa_partial_ml, plan.qsa_partial_o});
    } else if (path != SpecQsaPath::split) {
        const bool wide = path == SpecQsaPath::wide_paired_queries || path == SpecQsaPath::wide_shifted_queries;
        const bool extra_group = path == SpecQsaPath::shifted_queries || path == SpecQsaPath::wide_shifted_queries;
        const auto pipeline = wide ? pipes.get<qsa_query_pair_wide_q4kv>() : pipes.get<qsa_query_pair_q4kv>();
        launch(rt, pipeline, plan.step_state,
               {4, SpecVerifyPlan::qsa_partitions, ceil_div(M, 2u) + extra_group}, tg128, groups,
               {plan.qsa_query, state.keys, state.values, plan.qsa_partial_o, plan.qsa_partial_ml});
    } else {
        launch(rt, q4_kv ? pipes.get<qsa_sparse_flash_batch_q4kv>() : pipes.get<qsa_sparse_flash_batch>(),
               plan.step_state, {4, SpecVerifyPlan::qsa_partitions, M}, tg256, groups,
               {plan.qsa_query, state.keys, state.values, plan.qsa_selected, plan.qsa_partial_o, plan.qsa_partial_ml});
    }
    const auto p_arg = constant(rt, SpecVerifyPlan::qsa_partitions);
    launch(rt, pipes.get<qsa_sparse_combine_batch>(), plan.step_state,
           {num_attention_heads, M, 1}, qsa_merge_group(SpecVerifyPlan::qsa_partitions), groups,
           {plan.qsa_partial_o, plan.qsa_partial_ml, plan.qsa_gate, plan.qsa_out_half, p_arg});
    encode_spec_attention_output(rt, pipes, plan, plan.qsa_out_half, w.out.slice, M, Q, sq_out_idx);
}

void encode_spec_moe(Metal4Runtime& rt, const PipelineCache& pipes, const SpecVerifyPlan& plan,
                     const MoeWeights& w, std::uint32_t M, bool norm_topk, bool interleaved_gate_up,
                     std::uint32_t sq_out_idx, bool barrier_after_down) {
    const MoEParams mp{M, H, E, TopK, I, SI, std::uint32_t(norm_topk), 0u};
    const auto& router = plan.consistent_verify ? pipes.get<moe_router_proj_compact>()
                                                 : pipes.get<moe_router_proj_batch>();
    launch(rt, router, mp, {ceil_div(E, 8u)}, tg128, groups,
           {plan.mixed, w.router.slice, plan.moe_logits});
    launch(rt, pipes.get<moe_dedup_plan>(), mp, {1}, tg256, groups,
           {plan.moe_logits, plan.moe_topk_idx, plan.moe_topk_w, plan.moe_unique_count,
            plan.moe_unique_ids, plan.moe_unique_mask, plan.moe_unique_slot_map, plan.moe_indirect_args});
    auto mp_gu = mp;
    if (interleaved_gate_up) mp_gu.reserved |= moe_flag_interleaved_gate_up;
    static_assert(H == 2048u && I == 512u && SI == 512u && TopK == 8u);
    // Each native SIMD owns two adjacent columns of interleaved gate/up weights.
    static_assert(max_spec_m == 8u);
    const bool native = w.q3 && interleaved_gate_up && M >= 2u && M <= max_spec_m;
    const auto& gu_pipe = native && M <= 5u ? pipes.get<moe_q3_gu_narrow>()
                                 : native ? pipes.get<moe_q3_gu_native>()
                                 : w.q3 ? pipes.get<moe_q3_gu_dedup>() : pipes.get<moe_q4_gu_dedup>();
    launch(rt, gu_pipe, mp_gu,
           {ceil_div(std::max(I, SI), 16u), TopK * M + 1}, tg256, groups,
           {plan.mixed, plan.moe_unique_count, plan.moe_unique_ids, plan.moe_unique_mask,
            plan.moe_unique_slot_map, w.gate_up.slice, w.shared_gate.slice, w.shared_up.slice,
            w.shared_coeff.slice, plan.moe_inter, plan.moe_shared});
    auto mp_dr = mp;
    mp_dr.reserved = moe_flag_fuse_hc_inject;
    if (w.q3 && w.shared_down.type == DType::Q4_G64 && M >= 2u && M != 3u && M <= max_spec_m) {
        // Routing has finished. Reuse the logits scratch for 64 sums per row.
        static_assert(TopK * (I / 64u) == 64u && E >= 64u);
        const auto sums = plan.moe_logits;
        launch(rt, pipes.get<moe_q3_dr_sums>(), mp_dr, {M}, Grid{64}, groups, {plan.moe_inter, sums});
        launch(rt, pipes.get<moe_q3_dr_paired>(), mp_dr, {H / 16u, ceil_div(M, 2u)}, tg128, groups,
               {plan.moe_inter, plan.moe_unique_count, plan.moe_unique_ids, plan.moe_unique_mask,
                plan.moe_unique_slot_map, plan.moe_topk_w, plan.moe_shared, w.down.slice, w.shared_down.slice,
                plan.streams, plan.inject, sums}, barrier_after_down);
        return;
    }
    if (w.q3) {
        moe_down_q3_v2(rt, pipes, mp_dr, plan.moe_inter, plan.moe_topk_idx, plan.moe_topk_w,
                       plan.moe_shared, w.fused, plan.streams, plan.inject,
                       plan.stream_sq[sq_out_idx], barrier_after_down);
        return;
    }
    launch(rt, pipes.get<moe_q4_dr_dedup>(), mp_dr, {ceil_div(H, 4u)}, Grid{64}, groups,
           {plan.moe_inter, plan.moe_unique_count, plan.moe_unique_ids, plan.moe_unique_mask,
            plan.moe_unique_slot_map, plan.moe_topk_w, plan.moe_shared, w.down.slice, w.shared_down.slice,
            plan.streams, plan.inject, plan.stream_sq[sq_out_idx]}, barrier_after_down);
}

void encode_spec_batch_a(Metal4Runtime& rt, const ModelCache& model_cache, const Sequence& seq,
                         const SpecVerifyPlan& plan, std::uint32_t M, std::uint32_t state_bank,
                         bool norm_topk, bool interleaved_gate_up) {
    static_assert(layer_types[0] == LayerType::linear_attention && ple_layer_ids[0] == 2);
    const auto& pipes = model_cache.pipes;
    const auto& layer0 = model_cache.layers[0];
    const auto& state0 = seq.layers[0];
    encode_spec_deltanet(rt, pipes, plan, layer0.attn_mix, -1, layer0.delta, state0, M, state_bank, 1u);
    encode_spec_hc(rt, pipes, plan, layer0.mlp_mix, M, true, 1u);
    encode_spec_moe(rt, pipes, plan, layer0.moe, M, norm_topk, interleaved_gate_up, 0u, false);
}

// Reuse the draft catalog and score scratch. Two equal slices fit all eight
// target rows in the draft's seven-row allocation. The draft has completed.
static void encode_screened_head(Metal4Runtime& rt, const ModelCache& model,
                                 const SpecVerifyPlan& plan, std::uint32_t M) {
    using W = DraftScreenWeights;
    constexpr auto half_vocab = V / 2u;
    constexpr auto parts = 1024u;
    constexpr auto kept = 4u;
    constexpr auto picks = parts * kept;
    static_assert(V % 128u == 0u && half_vocab >= picks);
    static_assert(max_spec_m <= 2u * (dflash2_block_size - 1u));
    static_assert(2u * picks * max_spec_m <= max_spec_m * num_attention_heads *
                  SpecVerifyPlan::qsa_partitions * head_dim);
    struct ScreenParams { std::uint32_t rows, vocab, partitions, picks; };
    const ScreenParams params{M, half_vocab, parts, kept};
    const auto& pipes = model.pipes;
    const auto& screen = plan.head_screen;
    const auto projected = sub_slice(plan.dn_z, 0, M * W::rank * sizeof(float));
    const auto rms = sub_slice(plan.moe_logits, 0, M * sizeof(float));
    const auto list_bytes = M * picks * sizeof(TokenId);
    const auto candidates = sub_slice(plan.qsa_partial_o, 0, 2u * list_bytes);
    launch(rt, pipes.get<df2_sel_proj>(), DFlash2LinearParams{M, W::rank, H, 0u},
           {W::rank / 16u, 1u}, tg128, groups, {plan.mixed, screen.basis, projected}, false);
    launch(rt, pipes.get<df2_screen_rms>(), params, {M}, tg256, groups, {plan.mixed, rms});
    for (std::uint32_t i = 0; i < 2; ++i) {
        const auto part = [i](BufferSlice s) { return sub_slice(s, i * (s.size_bytes / 2u), s.size_bytes / 2u); };
        launch(rt, pipes.get_mpp<df2_screen_project>(), DFlash2LinearParams{M, half_vocab, W::rank, 0u},
               {half_vocab / 64u, 1u}, tg128, groups, {projected, part(screen.catalog), plan.head_scores});
        launch(rt, pipes.get<df2_screen_pick>(), params, {parts, M}, Grid{32}, groups,
               {plan.head_scores, part(screen.bias), rms, part(screen.tokens), part(candidates)});
    }
    constexpr auto n = SpecVerifyPlan::lm_groups;
    launch(rt, pipes.get<lm_screened_pairs>(), ScreenedHeadParams{M, H, V, picks}, {n, M}, tg256, groups,
           {plan.mixed, model.lm_head.slice, candidates, plan.lm_partial_vals, plan.lm_partial_idxs, plan.lm_partial_has_nan});
    launch(rt, pipes.get<argmax2_safe_batch>(), n, {M}, tg256, groups,
           {plan.lm_partial_vals, plan.lm_partial_idxs, plan.lm_partial_has_nan, plan.argmax_out}, false);
}

void encode_spec_batch_b(Metal4Runtime& rt, const ModelCache& model_cache, const Sequence& seq,
                         const SpecVerifyPlan& plan, BufferSlice engram_staged, DType engram_row_format,
                         std::uint32_t M, std::uint32_t state_bank, std::uint32_t max_context,
                         bool norm_topk, bool interleaved_gate_up, bool include_qsa_topk, bool q4_kv,
                         SpecQsaPath path, bool capture_dflash2, BufferSlice token_seen,
                         std::uint32_t first_layer, std::uint32_t end_layer) {
    const auto& pipes = model_cache.pipes;
    if (first_layer == 1u) {
        // Layer 1 PLE (1-based Layer 2): FP32-native batched Engram injection + history snapshot + stream_sq[0].
        const auto token_bytes = static_cast<std::uint32_t>(engram_staged.size_bytes / M);
        const auto pp = ple_params(M, token_bytes == page_bytes_per_token ? format::engram_page_bytes : token_bytes,
                                   engram_row_format);
        const auto& ple_w = model_cache.ple;
        if (!model_cache.use_ane_ple(M)) {
            launch(rt, pipes.get<ple_unpack>(), pp, {M * ple_embed_dim}, tg128, threads, {engram_staged, plan.ple_embed});
            launch(rt, pipes.get<linear_q4_batch>(), LmHeadParams{M, ple_embed_dim, SH, 0}, {ceil_div(SH, 8u)}, tg128, groups,
                   {plan.ple_embed, ple_w.key.slice, plan.ple_keys}, false);
            launch(rt, pipes.get<linear_q4_batch>(), LmHeadParams{M, ple_embed_dim, H, 0}, {ceil_div(H, 8u)}, tg128, groups,
                   {plan.ple_embed, ple_w.value.slice, plan.ple_values}, true);
        }
        launch(rt, pipes.get<ple_fp32_batch>(), pp, {S, 1}, tg256, groups,
               {plan.streams, plan.ple_keys, plan.ple_values, ple_w.norm_key.slice, ple_w.norm_query.slice,
                ple_w.norm_conv.slice, ple_w.conv.slice, seq.ple_history, seq.ple_history_backup, plan.stream_sq[0]});

    }

    for (std::uint32_t l = first_layer; l < end_layer; ++l) {
        const auto& layer = model_cache.layers[l];
        const auto& state = seq.layers[l];
        const int tap = capture_dflash2 ? dflash2_tap_index(l) : -1;
        if (layer_types[l] == LayerType::linear_attention) {
            encode_spec_deltanet(rt, pipes, plan, layer.attn_mix, tap, layer.delta, state, M, state_bank, 1u);
        } else {
            encode_spec_qsa(rt, pipes, plan, layer.attn_mix, tap, layer.qsa, state, M, max_context, 1u,
                            include_qsa_topk, q4_kv, path);
        }
        encode_spec_hc(rt, pipes, plan, layer.mlp_mix, M, true, 1u);
        encode_spec_moe(rt, pipes, plan, layer.moe, M, norm_topk, interleaved_gate_up, 0u, true);
    }

    if (end_layer < num_hidden_layers) return;

    // Final HC (reads plan.streams -> writes plan.mixed; plan.streams retains verify_trunk_h[0..M-1] intact!).
    encode_spec_hc(rt, pipes, plan, model_cache.final_mix, M, false, 0u);

    // Batched 1x-weight-read 248K LM Head: Penalized Top-K when sampling, or NaN-safe Argmax when greedy.
    if (token_seen.buffer.id) {
        launch(rt, pipes.get<lm_topk_penalized_batch>(), plan.topk_params, {SpecVerifyPlan::topk_groups},
               tg128, groups, {plan.mixed, model_cache.lm_head.slice, token_seen, plan.dummy,
                               plan.topk_partial_vals, plan.topk_partial_ids, plan.topk_partial_has_nan});
        launch(rt, pipes.get<lm_topk_merge_batch>(), plan.topk_params, {M}, tg256, groups,
               {plan.topk_partial_vals, plan.topk_partial_ids, plan.topk_partial_has_nan,
                plan.topk_out_vals, plan.topk_out_ids, plan.topk_out_has_nan}, false);
    } else if (plan.head_scores.buffer.id) {
        encode_screened_head(rt, model_cache, plan, M);
    } else {
        const LmHeadParams hp{M, H, V, 0};
        if (pipes.has_mpp) {
            // Attention and packed HC scratch are both dead after the final HC mix.
            const auto packed = sub_slice(plan.qsa_partial_o, 0, std::uint64_t{M} * H * sizeof(float));
            launch(rt, pipes.get<lm_head_pack_input>(), hp, {H / 4u, M}, tg256, threads, {plan.mixed, packed});
            launch(rt, pipes.get<lm_q4_g64_argmax_packed>(), hp, {SpecVerifyPlan::lm_groups}, tg256, groups,
                   {packed, model_cache.lm_head.slice, plan.lm_partial_vals, plan.lm_partial_idxs, plan.lm_partial_has_nan});
        } else {
            launch(rt, pipes.get<lm_q4_g64_argmax_batch>(), hp, {SpecVerifyPlan::lm_groups}, tg256, groups,
                   {plan.mixed, model_cache.lm_head.slice, plan.lm_partial_vals, plan.lm_partial_idxs, plan.lm_partial_has_nan});
        }
        launch(rt, pipes.get<argmax2_safe_batch>(), SpecVerifyPlan::lm_groups, {M}, tg256, groups,
               {plan.lm_partial_vals, plan.lm_partial_idxs, plan.lm_partial_has_nan, plan.argmax_out}, false);
    }
}

// Part C: Zero-barrier rollback across all 30 DeltaNet layers, 10 QSA layers, and PLE (called iff committed < M).
void encode_spec_rollback(Metal4Runtime& rt, const ModelCache& model_cache, const Sequence& seq,
                          std::uint32_t pre_pos, std::uint32_t M, std::uint32_t committed,
                          std::uint32_t max_context, std::uint32_t state_bank) {
    const auto& pipes = model_cache.pipes;
    auto dp = delta_params(committed);
    dp.reserved = M;
    const auto dp_buf = constant(rt, dp);
    const auto qsa_st_buf = constant(rt, make_decode_step_state(pre_pos, max_context, M));
    const auto committed_buf = constant(rt, committed);
    const auto& recurrence = committed >= 3u && committed <= 8u ? pipes.get<dn_commit_rows>() : pipes.get<dn_regtiled_commit>();
    for (std::uint32_t l = 0; l < num_hidden_layers; ++l) {
        const auto& layer = model_cache.layers[l];
        const auto& state = seq.layers[l];
        if (layer_types[l] == LayerType::linear_attention) {
            const auto s_in = state_bank == 0 ? state.recurrent : state.recurrent_alt;
            const auto s_out = state_bank == 0 ? state.recurrent_alt : state.recurrent;
            launch(rt, recurrence, dp_buf, {DH, 1}, Grid{512}, groups,
                   {state.verify_convolved, state.verify_a, state.verify_b,
                    layer.delta.a_log.slice, layer.delta.dt_bias.slice, s_in, s_out}, false);
            launch(rt, pipes.get<dn_conv_rollback>(), dp_buf, {ceil_div(DQKV, 256u), 1}, tg256, groups,
                   {state.conv_backup, state.verify_qkv_raw, state.conv}, false);
        } else {
            launch(rt, pipes.get<qsa_ring_rollback>(), qsa_st_buf, {1}, tg256, groups,
                   {state.raw_keys_backup, state.raw_keys, committed_buf}, false);
        }
    }
    launch(rt, pipes.get<ple_history_rollback>(), ple_params(M), {ceil_div(SH, 256u)}, tg256, groups,
           {seq.ple_history_backup, seq.ple_history, committed_buf}, false);
}
} // namespace qwen4::engine_detail
