#pragma once
#include "engine_dimensions.hpp"
#include "shared_kernels.hpp"
#include "dflash_shape.hpp"

namespace qwen4::engine_detail {
inline constexpr auto rms_kernel = "rmsnorm_kernel"sv;
inline constexpr auto hc_mix = "hyper_connection_mix_kernel"sv;
inline constexpr auto hc_inject = "hyper_connection_inject_kernel"sv;
inline constexpr auto rope_kernel = "partial_rope_kernel"sv;
inline constexpr auto lm_kernel = "lm_head_kernel"sv;
inline constexpr auto router_kernel = "moe_router_topk_kernel"sv;
inline constexpr auto moe_decode = "moe_decode_fused_kernel"sv, moe_q3 = "moe_decode_fused_q3_kernel"sv;
inline constexpr auto lm_q3 = "lm_head_q3_kernel"sv, linear_q3 = "linear_q3_kernel"sv;
inline constexpr auto moe_prefill = "moe_prefill_gemm_kernel"sv;
inline constexpr auto dn_decode = "deltanet_decode_step_kernel"sv;
inline constexpr auto dn_prefill = "deltanet_prefill_chunk_kernel"sv;
inline constexpr auto dn_out = "deltanet_out_proj_kernel"sv;
inline constexpr auto qkv_kernel = "qsa_qkv_proj_norm_rope_kernel"sv;
inline constexpr auto idx_proj = "qsa_indexer_qk_proj_kernel"sv;
inline constexpr auto idx_compress = "qsa_indexer_compress_kernel"sv;
inline constexpr auto sparse_kernel = "qsa_sparse_attn_kernel"sv;
inline constexpr auto qsa_out = "qsa_gate_o_proj_kernel"sv;
inline constexpr auto ple_kernel = "ple_engram_inject_kernel"sv;
inline constexpr auto linear_q4 = "linear_q4_g64_kernel"sv, linear_q4_inject = "linear_q4_g64_hc_inject_kernel"sv;
inline constexpr auto lm_q4_g64 = "lm_head_q4_g64_kernel"sv;
inline constexpr auto hc_q4_down = "hc_mix_down_q4_g64_kernel"sv, hc_q4_up = "hc_mix_up_q4_g64_kernel"sv;
inline constexpr auto argmax1 = "argmax_stage1_kernel"sv, argmax2 = "argmax_stage2_kernel"sv;
inline constexpr auto moe_q4_gu = "moe_q4_gate_up_swiglu_kernel"sv, moe_q4_dr = "moe_q4_down_reduce_kernel"sv;
inline constexpr auto q4_bw = "q4_bw_bench_kernel"sv;
inline constexpr auto dn_conv = "deltanet_conv1d_decode_kernel"sv, dn_fast = "deltanet_decode_fast_kernel"sv;
inline constexpr auto qsa_norm_cache = "qsa_norm_rope_cache_kernel"sv, idx_norm_cache = "qsa_indexer_norm_rope_cache_kernel"sv;
// Wave 2A + 2B fused Metal 4 kernels:
inline constexpr auto hc_pack_streams = "hc_pack_streams_kernel"sv;
inline constexpr auto stream_sq_init = "stream_sq_init_kernel"sv;
inline constexpr auto linear_q4_half_inject_sq = "linear_q4_g64_half_hc_inject_sq_kernel"sv;
inline constexpr auto linear_q4_inject_sq = "linear_q4_g64_hc_inject_sq_kernel"sv;
inline constexpr auto hc_q4_down_fused = "hc_mix_down_fused_q4_g64_kernel"sv;
inline constexpr auto hc_q4_up_repacked = "hc_mix_up_repacked_q4_g64_kernel"sv;
inline constexpr auto lm_q4_g64_argmax = "lm_head_q4_g64_argmax_kernel"sv;
inline constexpr auto argmax2_safe = "argmax_stage2_safe_kernel"sv;
inline constexpr auto moe_q4_gu_v2 = "moe_q4_gate_up_swiglu_v2_kernel"sv;
inline constexpr auto moe_q4_dr_v2 = "moe_q4_down_reduce_v2_kernel"sv;
inline constexpr auto moe_q2_gu_v2 = "moe_q2_gate_up_swiglu_v2_kernel"sv;
inline constexpr auto moe_q2_dr_v2 = "moe_q2_down_reduce_v2_kernel"sv;
inline constexpr auto dn_in_proj_conv = "deltanet_in_proj_conv1d_q4_g64_kernel"sv;
inline constexpr auto dn_regtiled = "deltanet_decode_regtiled_kernel"sv;
inline constexpr auto qsa_qkv_idx_proj = "qsa_qkv_idx_proj_q4_g64_kernel"sv;
inline constexpr auto qsa_norm_rope_fused = "qsa_norm_rope_cache_fused_kernel"sv;
inline constexpr auto qsa_idx_score_decode = "qsa_indexer_score_decode_kernel"sv;
inline constexpr auto qsa_idx_topk_fast = "qsa_indexer_topk_fast_kernel"sv;
inline constexpr auto qsa_sparse_flash = "qsa_sparse_attn_flash_kernel"sv;
inline constexpr auto qsa_sparse_combine = "qsa_sparse_attn_combine_kernel"sv;
inline constexpr auto ple_fp32 = "ple_engram_inject_fp32_kernel"sv;
// Part C: Batched M=2..5 speculative verify, rollback, shortlist, and 1-layer MTP kernels:
inline constexpr auto linear_q4_batch = "linear_q4_g64_batch_kernel"sv;
inline constexpr auto linear_q4_half_inject_batch = "linear_q4_g64_half_hc_inject_batch_kernel"sv;
inline constexpr auto linear_q4_half_inject_sq_batch = "linear_q4_g64_half_hc_inject_sq_batch_kernel"sv;
inline constexpr auto linear_q4_inject_sq_batch = "linear_q4_g64_hc_inject_sq_batch_kernel"sv;
inline constexpr auto hc_q4_down_fused_batch = "hc_mix_down_fused_q4_g64_batch_kernel"sv;
inline constexpr auto hc_q4_up_repacked_batch = "hc_mix_up_repacked_q4_g64_batch_kernel"sv;
inline constexpr auto lm_head_pack_input = "lm_head_pack_input_kernel"sv;
inline constexpr auto lm_q4_g64_argmax_packed = "lm_head_q4_g64_argmax_packed_kernel"sv;
inline constexpr auto lm_q4_g64_argmax_batch = "lm_head_q4_g64_argmax_batch_kernel"sv;
inline constexpr auto logits_argmax_stripes = "logits_argmax_stripes_kernel"sv;
inline constexpr auto argmax2_safe_batch = "argmax_stage2_safe_batch_kernel"sv;
inline constexpr auto lm_q4_g64_shortlist_argmax = "lm_head_q4_g64_shortlist_argmax_kernel"sv;
inline constexpr auto mtp_pre_fc_norm = "mtp_pre_fc_norm_kernel"sv;
inline constexpr auto mtp_fc_proj_sq = "mtp_fc_proj_sq_q4_g64_kernel"sv;
inline constexpr auto moe_router_proj_batch = "moe_router_proj_batch_kernel"sv;
inline constexpr auto moe_dedup_plan = "moe_dedup_plan_kernel"sv;
inline constexpr auto moe_q2_gu_native = "moe_q2_gate_up_native_kernel"sv;
inline constexpr auto moe_q2_gu_dedup = "moe_q2_gate_up_dedup_kernel"sv;
inline constexpr auto moe_q2_dr_paired = "moe_q2_down_paired_kernel"sv;
inline constexpr auto moe_q2_dr_dedup = "moe_q2_down_dedup_kernel"sv;
inline constexpr auto moe_fwht512_inter = "moe_fwht512_inter_kernel"sv;
inline constexpr auto moe_q4_gu_dedup = "moe_q4_gate_up_dedup_kernel"sv;
inline constexpr auto moe_q4_dr_dedup = "moe_q4_down_dedup_kernel"sv;
inline constexpr auto dn_pack_verify_fragments = "deltanet_pack_verify_fragments_kernel"sv;
inline constexpr auto dn_in_proj_conv_packed = "deltanet_in_proj_conv1d_q4_g64_packed_kernel"sv;
inline constexpr auto dn_in_proj_conv_batch = "deltanet_in_proj_conv1d_q4_g64_batch_kernel"sv;
inline constexpr auto dn_conv_rollback = "deltanet_conv1d_rollback_kernel"sv;
inline constexpr auto dn_regtiled_verify = "deltanet_decode_regtiled_verify_kernel"sv;
inline constexpr auto dn_regtiled_commit = "deltanet_decode_regtiled_commit_kernel"sv;
inline constexpr auto dn_verify_rows = "deltanet_regtiled_verify_rows_kernel"sv;
inline constexpr auto dn_verify_tail_fork = "deltanet_regtiled_verify_tail_fork_kernel"sv;
inline constexpr auto dn_commit_rows = "deltanet_regtiled_commit_rows_kernel"sv;
inline constexpr auto qsa_qkv_idx_proj_batch = "qsa_qkv_idx_proj_q4_g64_batch_kernel"sv;
inline constexpr auto qsa_qkv_idx_proj_packed = "qsa_qkv_idx_proj_q4_g64_packed_kernel"sv;
inline constexpr auto qsa_norm_rope_batch = "qsa_norm_rope_cache_batch_kernel"sv;
inline constexpr auto qsa_ring_rollback = "qsa_ring_rollback_kernel"sv;
inline constexpr auto qsa_idx_score_batch = "qsa_indexer_score_batch_kernel"sv;
inline constexpr auto qsa_idx_topk_batch = "qsa_indexer_topk_batch_kernel"sv;
inline constexpr auto qsa_sparse_flash_batch = "qsa_sparse_attn_flash_batch_kernel"sv;
inline constexpr auto qsa_sparse_combine_batch = "qsa_sparse_attn_combine_batch_kernel"sv;
inline constexpr auto ple_fp32_batch = "ple_engram_inject_fp32_batch_kernel"sv;
inline constexpr auto ple_history_rollback = "ple_history_rollback_kernel"sv;
// Wave 1 (Part D): Q4_0 QSA KV cache, Q3_G64 MoE v2/dedup, and M5 MPP neural prefill kernels:
inline constexpr auto qsa_norm_cache_q4kv = "qsa_norm_rope_cache_q4kv_prefill_kernel"sv;
inline constexpr auto qsa_norm_rope_fused_q4kv = "qsa_norm_rope_cache_fused_q4kv_kernel"sv;
inline constexpr auto qsa_norm_rope_batch_q4kv = "qsa_norm_rope_cache_batch_q4kv_kernel"sv;
inline constexpr auto qsa_sparse_prefill_q4kv = "qsa_sparse_attn_q4kv_prefill_kernel"sv;
inline constexpr auto qsa_sparse_flash_q4kv = "qsa_sparse_attn_flash_q4kv_kernel"sv;
inline constexpr auto qsa_sparse_flash_batch_q4kv = "qsa_sparse_attn_flash_batch_q4kv_kernel"sv;
inline constexpr auto qsa_query_pair_q4kv = "qsa_query_pair_q4kv_kernel"sv;
inline constexpr auto qsa_query_pair_wide_q4kv = "qsa_query_pair_wide_q4kv_kernel"sv;
inline constexpr auto qsa_verify_union = "qsa_verify_union_kernel"sv;
inline constexpr auto qsa_verify_sparse_fallback = "qsa_verify_sparse_fallback_kernel"sv;
inline constexpr auto moe_q3_gu_v2 = "moe_q3_gate_up_swiglu_v2_kernel"sv;
inline constexpr auto moe_q3_dr_v2 = "moe_q3_down_reduce_v2_kernel"sv;
inline constexpr auto moe_q3_gu_native = "moe_q3_gate_up_native_kernel"sv;
inline constexpr auto moe_q3_gu_dedup = "moe_q3_gate_up_dedup_kernel"sv;
inline constexpr auto moe_q3_dr_sums = "moe_q3_down_sums_kernel"sv;
inline constexpr auto moe_q3_dr_paired = "moe_q3_down_paired_kernel"sv;
inline constexpr auto moe_q3_dr_dedup = "moe_q3_down_dedup_kernel"sv;
inline constexpr auto q4_dequant_half = "q4_g64_dequant_to_half_kernel"sv;
inline constexpr auto cast_f32_to_f16 = "cast_float_to_half_kernel"sv;
inline constexpr auto mm_half_64 = "mpp_matmul2d_half_64x64_kernel"sv;
inline constexpr auto linear_q4_mpp = "linear_q4_g64_mpp_prefill_kernel"sv;
inline constexpr auto moe_prefill_plan = "moe_prefill_group_plan_kernel"sv;
inline constexpr auto moe_prefill_gather = "moe_prefill_gather_half_kernel"sv;
inline constexpr auto moe_prefill_q2_gu = "moe_prefill_q2_gate_up_grouped_kernel"sv;
inline constexpr auto moe_prefill_q3_gu = "moe_prefill_q3_gate_up_grouped_kernel"sv;
inline constexpr auto moe_prefill_q4_gu = "moe_prefill_q4_gate_up_grouped_kernel"sv;
inline constexpr auto moe_prefill_q2_dn = "moe_prefill_q2_down_grouped_kernel"sv;
inline constexpr auto moe_prefill_q3_dn = "moe_prefill_q3_down_grouped_kernel"sv;
inline constexpr auto moe_prefill_q4_dn = "moe_prefill_q4_down_grouped_kernel"sv;
inline constexpr auto moe_prefill_scatter = "moe_prefill_scatter_add_kernel"sv;
// Wave 1A/1B (Part E): Chunkwise WY DeltaNet, GQA8/MPP32 QSA FlashPrefill, Fast Indexer, and DFlash2 draft kernels:
inline constexpr auto dn_prefill_conv_prep = "deltanet_prefill_conv_prep_kernel"sv;
inline constexpr auto dn_prefill_wy_factor = "deltanet_prefill_wy_factor_kernel"sv;
inline constexpr auto dn_prefill_wy_rec = "deltanet_prefill_wy_recurrence_kernel"sv;
inline constexpr auto dn_prefill_out_norm = "deltanet_prefill_out_norm_gate_kernel"sv;
inline constexpr auto qsa_sparse_prefill_q4kv_gqa = "qsa_sparse_attn_q4kv_prefill_gqa_kernel"sv;
inline constexpr auto qsa_dense_prefill_q4kv_mpp = "qsa_dense_attn_q4kv_prefill_mpp_kernel"sv;
inline constexpr auto qsa_verify_union_mpp = "qsa_verify_union_mpp_kernel"sv;
inline constexpr auto qsa_idx_score_fast = "qsa_indexer_score_fast_kernel"sv;
inline constexpr auto df2_rmsnorm = "dflash2_rmsnorm_kernel"sv;
inline constexpr auto df2_lin_q4 = "dflash2_linear_q4_g64_kernel"sv;
inline constexpr auto df2_prefill_q4 = "dflash2_prefill_linear_q4_g64_kernel"sv;
inline constexpr auto df2_lin_f16 = "dflash2_linear_f16_kernel"sv;
inline constexpr auto df2_prefill_f16 = "dflash2_prefill_linear_f16_kernel"sv;
inline constexpr auto df2_mlp_q4 = "dflash2_mlp_gate_up_swiglu_q4_g64_kernel"sv;
inline constexpr auto df2_mlp_f16 = "dflash2_mlp_gate_up_swiglu_f16_kernel"sv;
inline constexpr auto df2_dynconv = "dflash2_dynconv_apply_kernel"sv;
inline constexpr auto df2_q_rope = "dflash2_q_norm_rope_kernel"sv;
inline constexpr auto df2_kv_rope = "dflash2_kv_norm_rope_cache_kernel"sv;
inline constexpr auto df2_attn = "dflash2_sliding_gqa_attn_kernel"sv;
inline constexpr auto df2_attn_splitkv = "dflash2_sliding_gqa_splitkv_kernel"sv;
inline constexpr auto df2_attn_combine = "dflash2_sliding_gqa_combine_kernel"sv;
inline constexpr auto df2_sel_proj = "dflash2_selector_hidden_proj_kernel"sv;
inline constexpr auto df2_topk16_s1 = "dflash2_lm_head_topk16_q4_g64_kernel"sv;
inline constexpr auto df2_topk16_s2 = "dflash2_topk16_merge_kernel"sv;
inline constexpr auto lm_topk_penalized_batch = "lm_head_topk_penalized_q4_g64_batch_kernel"sv;
inline constexpr auto lm_topk_merge_batch = "lm_head_topk_merge_batch_kernel"sv;
inline constexpr auto moe_router_proj_compact = "moe_router_proj_compact_kernel"sv;
inline constexpr auto df2_screen_project = "screen_project_vocab"sv;
inline constexpr auto df2_screen_rms = "screen_rms"sv;
inline constexpr auto df2_screen_pick = "screen_pick_buckets"sv;
inline constexpr auto df2_screen_exact = "screen_exact_shortlists"sv;
inline constexpr auto df2_screen_trans = "screen_transpose_partials"sv;
inline constexpr std::array kernels{moe_router_proj_compact, df2_screen_rms, df2_screen_pick,
    df2_screen_exact, df2_screen_trans, rms_kernel, hc_mix, hc_inject, rope_kernel, lm_kernel, lm_q4,
    linear_q4, linear_q4_inject, lm_q4_g64, hc_q4_down, hc_q4_up, argmax1, argmax2, moe_q4_gu, moe_q4_dr,
    dn_conv, dn_fast, qsa_norm_cache, idx_norm_cache,
    stream_sq_init, linear_q4_half_inject_sq, linear_q4_inject_sq, hc_q4_down_fused, hc_q4_up_repacked,
    lm_q4_g64_argmax, argmax2_safe, moe_q4_gu_v2, moe_q4_dr_v2, moe_q2_gu_v2, moe_q2_dr_v2, dn_in_proj_conv, dn_regtiled,
    qsa_qkv_idx_proj, qsa_norm_rope_fused, qsa_idx_score_decode, qsa_idx_topk_fast,
    qsa_sparse_flash, qsa_sparse_combine, ple_fp32,
    linear_q4_batch, linear_q4_half_inject_batch, linear_q4_half_inject_sq_batch, linear_q4_inject_sq_batch,
    hc_pack_streams, hc_q4_down_fused_batch, hc_q4_up_repacked_batch, lm_q4_g64_argmax_batch, lm_head_pack_input, lm_q4_g64_argmax_packed, argmax2_safe_batch, logits_argmax_stripes,
    lm_q4_g64_shortlist_argmax, mtp_pre_fc_norm, mtp_fc_proj_sq,
    moe_router_proj_batch, moe_dedup_plan, moe_q4_gu_dedup, moe_q4_dr_dedup,
    moe_q2_gu_native, moe_q2_gu_dedup, moe_q2_dr_dedup, moe_q2_dr_paired, moe_fwht512_inter,
    dn_in_proj_conv_batch, dn_pack_verify_fragments, dn_in_proj_conv_packed, dn_conv_rollback, dn_regtiled_verify, dn_regtiled_commit, dn_verify_rows, dn_commit_rows,
    qsa_qkv_idx_proj_batch, qsa_qkv_idx_proj_packed, qsa_norm_rope_batch, qsa_ring_rollback,
    qsa_idx_score_batch, qsa_idx_topk_batch, qsa_sparse_flash_batch, qsa_sparse_combine_batch,
    ple_fp32_batch, ple_history_rollback,
    qsa_norm_cache_q4kv, qsa_norm_rope_fused_q4kv, qsa_norm_rope_batch_q4kv,
    qsa_sparse_prefill_q4kv, qsa_sparse_flash_q4kv, qsa_sparse_flash_batch_q4kv, qsa_query_pair_q4kv,
    qsa_query_pair_wide_q4kv,
    qsa_verify_union, qsa_verify_sparse_fallback,
    moe_q3_gu_v2, moe_q3_dr_v2, moe_q3_gu_native, moe_q3_gu_dedup, moe_q3_dr_dedup, moe_q3_dr_sums, moe_q3_dr_paired,
    q4_dequant_half, cast_f32_to_f16, moe_prefill_plan, moe_prefill_gather, moe_prefill_scatter,
    dn_prefill_conv_prep, dn_prefill_out_norm, qsa_sparse_prefill_q4kv_gqa,
    df2_rmsnorm, df2_lin_f16, df2_mlp_f16, df2_dynconv, df2_q_rope, df2_kv_rope,
    df2_attn, df2_attn_splitkv, df2_attn_combine, df2_sel_proj, df2_topk16_s1, df2_topk16_s2,
    lm_topk_penalized_batch, lm_topk_merge_batch,
    lm_q3, linear_q3, router_kernel, moe_decode, moe_q3, moe_prefill, dn_decode, dn_prefill, dn_out,
    qkv_kernel, idx_proj, idx_compress, idx_bounds, idx_score, index_kernel, sparse_kernel, qsa_out, ple_kernel};
inline constexpr std::array mpp_prefill_kernels{df2_screen_project,
    mm_half, mm_half_64, linear_q4_mpp,
    moe_prefill_q2_gu, moe_prefill_q3_gu, moe_prefill_q4_gu,
    moe_prefill_q2_dn, moe_prefill_q3_dn, moe_prefill_q4_dn,
    dn_prefill_wy_factor, dn_prefill_wy_rec, qsa_dense_prefill_q4kv_mpp, qsa_verify_union_mpp, qsa_idx_score_fast,
    df2_lin_q4, df2_prefill_q4, df2_prefill_f16, df2_mlp_q4};

// DFlash2 architecture constants & POD constant-buffer mirrors (shaders/dflash2_kernels.metal).
using namespace dflash_shape;
// Official DFlash2 target_layer_ids = [19, 23, 27, 31, 35] (HF hidden_states[l + 1] = output of layer l).
// In Qwen4's 4-stream Hyper-Connection architecture, layer l's output streams [M, 4, 2048] are collapsed to
// [M, 2048] by layer[l + 1].attn_mix (layers 20, 24, 28, 32, 36).
inline constexpr std::array<std::uint32_t, 5> dflash2_tap_layers{20, 24, 28, 32, 36};
inline constexpr int dflash2_tap_index(std::uint32_t layer) noexcept {
    for (std::size_t k = 0; k < dflash2_tap_layers.size(); ++k) {
        if (dflash2_tap_layers[k] == layer) return static_cast<int>(k);
    }
    return -1;
}
inline constexpr std::uint32_t df2_conv_stage1 = 1u << 0;
inline constexpr std::uint32_t df2_conv_add_residual = 1u << 1;

struct alignas(16) DFlash2NormParams {
    std::uint32_t rows, width, first_row;
    float eps;
};
struct alignas(16) DFlash2LinearParams {
    std::uint32_t m, n, k, first_row;
};
struct alignas(16) DFlash2DynConvParams {
    std::uint32_t length, hidden_size, group_size, flags;
};
struct alignas(16) DFlash2RopeCacheParams {
    std::uint32_t count, num_heads, head_dim, start_pos;
    std::uint32_t cache_capacity, write_to_ring;
    float rms_eps, rope_theta;
};
struct alignas(16) DFlash2AttnParams {
    std::uint32_t query_len, num_q_heads, num_kv_heads, head_dim;
    std::uint32_t noise_start_pos, sliding_window, cache_capacity, is_causal;
};
struct alignas(16) DFlash2TopKParams {
    std::uint32_t m, hidden_size, vocab_size, first_row;
    std::uint32_t shortlist_size, num_tgs, reserved0, reserved1;
};
struct alignas(16) LmHeadTopKParams {
    std::uint32_t rows, hidden_size, vocab_size, first_row;
    std::uint32_t top_k, num_tgs;
    float presence_penalty, repeat_penalty;
    std::uint32_t shortlist_size, seen_row_bits, reserved1, reserved2;
};
static_assert(std::is_trivial_v<LmHeadTopKParams> && std::is_standard_layout_v<LmHeadTopKParams> &&
              alignof(LmHeadTopKParams) == 16 && sizeof(LmHeadTopKParams) == 48);

inline constexpr std::uint32_t max_gpu_top_k = 64u;

inline constexpr auto to_half = "q4e_to_half"sv, to_float = "q4e_to_float"sv, delta_proj = "q4e_delta_proj"sv;
inline constexpr auto hc_down = "q4e_hc_down"sv, hc_up = "q4e_hc_up"sv, idx_raw_key = "q4e_qsa_raw_key"sv;
inline constexpr auto hc_activate = "q4e_hc_activate"sv, hc_reduce = "q4e_hc_reduce"sv;
inline constexpr auto hc_reduce_repacked = "q4e_hc_reduce_repacked"sv, sigmoid_inplace = "q4e_sigmoid_inplace"sv;
inline constexpr auto qsa_cache = "q4e_qsa_cache"sv, index_cache = "q4e_index_cache"sv;
inline constexpr auto router_proj = "q4e_router_proj"sv, router_topk = "q4e_router_topk"sv;
inline constexpr auto swiglu_kernel = "q4e_swiglu"sv, shared_add = "q4e_shared_add"sv;
inline constexpr auto ple_unpack = "q4e_ple_unpack"sv, ple_apply = "q4e_ple_apply"sv, scatter_tap = "q4e_scatter_tap"sv;
inline constexpr std::array bridge_entries{to_half, to_float, delta_proj, hc_down, hc_up, idx_raw_key,
    hc_activate, hc_reduce, hc_reduce_repacked, sigmoid_inplace,
    qsa_cache, index_cache, router_proj, router_topk, swiglu_kernel, shared_add, ple_unpack, ple_apply, scatter_tap};

struct PipelineCache {
    std::array<PipelineInfo, kernels.size() + bridge_entries.size()> entries;
    std::array<PipelineInfo, mpp_prefill_kernels.size()> mpp_entries{};
    bool has_mpp = false;

    void resolve(Metal4Runtime& rt) {
        auto next = entries.begin();
        for (auto name : kernels) *next++ = rt.pipeline(name);
        for (auto name : bridge_entries) *next++ = rt.pipeline(name);
        has_mpp = rt.device_info().supports_mpp_matmul;
        if (has_mpp) {
            auto mnext = mpp_entries.begin();
            for (auto name : mpp_prefill_kernels) *mnext++ = rt.pipeline(name);
        }
    }

    template<const std::string_view& Name> static consteval std::size_t index() {
        for (std::size_t i = 0; i < kernels.size(); ++i) if (kernels[i] == Name) return i;
        for (std::size_t i = 0; i < bridge_entries.size(); ++i) if (bridge_entries[i] == Name) return kernels.size() + i;
        throw "kernel not in the model pipeline cache";
    }
    template<const std::string_view& Name> static consteval std::size_t mpp_index() {
        for (std::size_t i = 0; i < mpp_prefill_kernels.size(); ++i) if (mpp_prefill_kernels[i] == Name) return i;
        throw "kernel not in the MPP prefill pipeline cache";
    }
    template<const std::string_view& Name> const PipelineInfo& get() const { return entries[index<Name>()]; }
    template<const std::string_view& Name> const PipelineInfo& get_mpp() const { return mpp_entries[mpp_index<Name>()]; }
};
} // namespace qwen4::engine_detail
