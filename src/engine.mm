#include "qwen4/engine.hpp"
#include "qwen4/cpu_ref.hpp"
#include "qwen4/shader_types.h"

#include <Metal/Metal.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <system_error>
#include <thread>
#include <unordered_map>
#include <unistd.h>

namespace qwen4 {
namespace {
using namespace config;
using namespace metal4;
using namespace shader;
using namespace std::string_view_literals;
using format::DType;
using Half = _Float16;
using Clock = std::chrono::steady_clock;
static_assert(sizeof(Half) == 2 && std::endian::native == std::endian::little);

constexpr auto H = hidden_size, S = hc_count, R = hc_lowrank, SH = hc_hidden_size;
constexpr auto E = num_experts, I = moe_intermediate_size, SI = shared_expert_intermediate_size;
constexpr auto Q = qsa_query_dim, KV = qsa_kv_dim, V = vocab_size;
constexpr auto DQKV = linear_qkv_dim, DV = linear_value_dim, DH = linear_num_value_heads;
constexpr auto DKD = linear_key_head_dim, DVD = linear_value_head_dim;
constexpr auto C = linear_conv_kernel_dim;
constexpr auto page_bytes_per_token = ngram_heads * format::engram_page_bytes;
constexpr auto mixer = hf_keys::mixer_prefix;
constexpr auto rms_kernel = "rmsnorm_kernel"sv;
constexpr auto hc_mix = "hyper_connection_mix_kernel"sv;
constexpr auto hc_inject = "hyper_connection_inject_kernel"sv;
constexpr auto rope_kernel = "partial_rope_kernel"sv;
constexpr auto lm_kernel = "lm_head_kernel"sv, lm_q4 = "lm_head_q4_kernel"sv;
constexpr auto router_kernel = "moe_router_topk_kernel"sv;
constexpr auto moe_decode = "moe_decode_fused_kernel"sv, moe_q3 = "moe_decode_fused_q3_kernel"sv;
constexpr auto lm_q3 = "lm_head_q3_kernel"sv, linear_q3 = "linear_q3_kernel"sv;
constexpr auto moe_prefill = "moe_prefill_gemm_kernel"sv;
constexpr auto mm_half = "mpp_matmul2d_half_kernel"sv;
constexpr auto mm_int4 = "mpp_matmul2d_int4_kernel"sv;
constexpr auto dn_decode = "deltanet_decode_step_kernel"sv;
constexpr auto dn_prefill = "deltanet_prefill_chunk_kernel"sv;
constexpr auto dn_out = "deltanet_out_proj_kernel"sv;
constexpr auto qkv_kernel = "qsa_qkv_proj_norm_rope_kernel"sv;
constexpr auto index_kernel = "qsa_indexer_topk_kernel"sv;
constexpr auto idx_proj = "qsa_indexer_qk_proj_kernel"sv;
constexpr auto idx_compress = "qsa_indexer_compress_kernel"sv;
constexpr auto idx_bounds = "qsa_indexer_query_bounds_kernel"sv;
constexpr auto idx_score = "qsa_indexer_score_kernel"sv;
constexpr auto sparse_kernel = "qsa_sparse_attn_kernel"sv;
constexpr auto qsa_out = "qsa_gate_o_proj_kernel"sv;
constexpr auto ple_kernel = "ple_engram_inject_kernel"sv;
constexpr auto linear_q4 = "linear_q4_g64_kernel"sv, linear_q4_inject = "linear_q4_g64_hc_inject_kernel"sv;
constexpr auto lm_q4_g64 = "lm_head_q4_g64_kernel"sv;
constexpr auto hc_q4_down = "hc_mix_down_q4_g64_kernel"sv, hc_q4_up = "hc_mix_up_q4_g64_kernel"sv;
constexpr auto argmax1 = "argmax_stage1_kernel"sv, argmax2 = "argmax_stage2_kernel"sv;
constexpr auto moe_q4_gu = "moe_q4_gate_up_swiglu_kernel"sv, moe_q4_dr = "moe_q4_down_reduce_kernel"sv;
constexpr auto q4_bw = "q4_bw_bench_kernel"sv;
constexpr auto dn_conv = "deltanet_conv1d_decode_kernel"sv, dn_fast = "deltanet_decode_fast_kernel"sv;
constexpr auto qsa_norm_cache = "qsa_norm_rope_cache_kernel"sv, idx_norm_cache = "qsa_indexer_norm_rope_cache_kernel"sv;
// Wave 2A + 2B fused Metal 4 kernels:
constexpr auto stream_sq_init = "stream_sq_init_kernel"sv;
constexpr auto linear_q4_half_inject_sq = "linear_q4_g64_half_hc_inject_sq_kernel"sv;
constexpr auto linear_q4_inject_sq = "linear_q4_g64_hc_inject_sq_kernel"sv;
constexpr auto hc_q4_down_fused = "hc_mix_down_fused_q4_g64_kernel"sv;
constexpr auto hc_q4_up_repacked = "hc_mix_up_repacked_q4_g64_kernel"sv;
constexpr auto lm_q4_g64_argmax = "lm_head_q4_g64_argmax_kernel"sv;
constexpr auto argmax2_safe = "argmax_stage2_safe_kernel"sv;
constexpr auto moe_q4_gu_v2 = "moe_q4_gate_up_swiglu_v2_kernel"sv;
constexpr auto moe_q4_dr_v2 = "moe_q4_down_reduce_v2_kernel"sv;
constexpr auto moe_q2_gu_v2 = "moe_q2_gate_up_swiglu_v2_kernel"sv;
constexpr auto moe_q2_dr_v2 = "moe_q2_down_reduce_v2_kernel"sv;
constexpr auto dn_in_proj_conv = "deltanet_in_proj_conv1d_q4_g64_kernel"sv;
constexpr auto dn_regtiled = "deltanet_decode_regtiled_kernel"sv;
constexpr auto qsa_qkv_idx_proj = "qsa_qkv_idx_proj_q4_g64_kernel"sv;
constexpr auto qsa_norm_rope_fused = "qsa_norm_rope_cache_fused_kernel"sv;
constexpr auto qsa_idx_score_decode = "qsa_indexer_score_decode_kernel"sv;
constexpr auto qsa_idx_topk_fast = "qsa_indexer_topk_fast_kernel"sv;
constexpr auto qsa_sparse_flash = "qsa_sparse_attn_flash_kernel"sv;
constexpr auto qsa_sparse_combine = "qsa_sparse_attn_combine_kernel"sv;
constexpr auto ple_fp32 = "ple_engram_inject_fp32_kernel"sv;
// Part C: Batched M=2..5 speculative verify, rollback, shortlist, and 1-layer MTP kernels:
constexpr auto linear_q4_batch = "linear_q4_g64_batch_kernel"sv;
constexpr auto linear_q4_half_inject_sq_batch = "linear_q4_g64_half_hc_inject_sq_batch_kernel"sv;
constexpr auto linear_q4_inject_sq_batch = "linear_q4_g64_hc_inject_sq_batch_kernel"sv;
constexpr auto hc_q4_down_fused_batch = "hc_mix_down_fused_q4_g64_batch_kernel"sv;
constexpr auto hc_q4_up_repacked_batch = "hc_mix_up_repacked_q4_g64_batch_kernel"sv;
constexpr auto lm_q4_g64_argmax_batch = "lm_head_q4_g64_argmax_batch_kernel"sv;
constexpr auto argmax2_safe_batch = "argmax_stage2_safe_batch_kernel"sv;
constexpr auto lm_q4_g64_shortlist_argmax = "lm_head_q4_g64_shortlist_argmax_kernel"sv;
constexpr auto mtp_pre_fc_norm = "mtp_pre_fc_norm_kernel"sv;
constexpr auto mtp_fc_proj_sq = "mtp_fc_proj_sq_q4_g64_kernel"sv;
constexpr auto moe_router_proj_batch = "moe_router_proj_batch_kernel"sv;
constexpr auto moe_dedup_plan = "moe_dedup_plan_kernel"sv;
constexpr auto moe_q4_gu_dedup = "moe_q4_gate_up_dedup_kernel"sv;
constexpr auto moe_q4_dr_dedup = "moe_q4_down_dedup_kernel"sv;
constexpr auto dn_in_proj_conv_batch = "deltanet_in_proj_conv1d_q4_g64_batch_kernel"sv;
constexpr auto dn_conv_rollback = "deltanet_conv1d_rollback_kernel"sv;
constexpr auto dn_regtiled_verify = "deltanet_decode_regtiled_verify_kernel"sv;
constexpr auto dn_regtiled_commit = "deltanet_decode_regtiled_commit_kernel"sv;
constexpr auto qsa_qkv_idx_proj_batch = "qsa_qkv_idx_proj_q4_g64_batch_kernel"sv;
constexpr auto qsa_norm_rope_batch = "qsa_norm_rope_cache_batch_kernel"sv;
constexpr auto qsa_ring_rollback = "qsa_ring_rollback_kernel"sv;
constexpr auto qsa_idx_score_batch = "qsa_indexer_score_batch_kernel"sv;
constexpr auto qsa_idx_topk_batch = "qsa_indexer_topk_batch_kernel"sv;
constexpr auto qsa_sparse_flash_batch = "qsa_sparse_attn_flash_batch_kernel"sv;
constexpr auto qsa_sparse_combine_batch = "qsa_sparse_attn_combine_batch_kernel"sv;
constexpr auto ple_fp32_batch = "ple_engram_inject_fp32_batch_kernel"sv;
constexpr auto ple_history_rollback = "ple_history_rollback_kernel"sv;
// Wave 1 (Part D): Q4_0 QSA KV cache, Q3_G64 MoE v2/dedup, and M5 MPP neural prefill kernels:
constexpr auto qsa_norm_cache_q4kv = "qsa_norm_rope_cache_q4kv_prefill_kernel"sv;
constexpr auto qsa_norm_rope_fused_q4kv = "qsa_norm_rope_cache_fused_q4kv_kernel"sv;
constexpr auto qsa_norm_rope_batch_q4kv = "qsa_norm_rope_cache_batch_q4kv_kernel"sv;
constexpr auto qsa_sparse_prefill_q4kv = "qsa_sparse_attn_q4kv_prefill_kernel"sv;
constexpr auto qsa_sparse_flash_q4kv = "qsa_sparse_attn_flash_q4kv_kernel"sv;
constexpr auto qsa_sparse_flash_batch_q4kv = "qsa_sparse_attn_flash_batch_q4kv_kernel"sv;
constexpr auto moe_q3_gu_v2 = "moe_q3_gate_up_swiglu_v2_kernel"sv;
constexpr auto moe_q3_dr_v2 = "moe_q3_down_reduce_v2_kernel"sv;
constexpr auto moe_q3_gu_dedup = "moe_q3_gate_up_dedup_kernel"sv;
constexpr auto moe_q3_dr_dedup = "moe_q3_down_dedup_kernel"sv;
constexpr auto q4_dequant_half = "q4_g64_dequant_to_half_kernel"sv;
constexpr auto cast_f32_to_f16 = "cast_float_to_half_kernel"sv;
constexpr auto mm_half_64 = "mpp_matmul2d_half_64x64_kernel"sv;
constexpr auto linear_q4_mpp = "linear_q4_g64_mpp_prefill_kernel"sv;
constexpr auto moe_prefill_plan = "moe_prefill_group_plan_kernel"sv;
constexpr auto moe_prefill_gather = "moe_prefill_gather_half_kernel"sv;
constexpr auto moe_prefill_q3_gu = "moe_prefill_q3_gate_up_grouped_kernel"sv;
constexpr auto moe_prefill_q4_gu = "moe_prefill_q4_gate_up_grouped_kernel"sv;
constexpr auto moe_prefill_q3_dn = "moe_prefill_q3_down_grouped_kernel"sv;
constexpr auto moe_prefill_q4_dn = "moe_prefill_q4_down_grouped_kernel"sv;
constexpr auto moe_prefill_scatter = "moe_prefill_scatter_add_kernel"sv;
// Wave 1A/1B (Part E): Chunkwise WY DeltaNet, GQA8/MPP32 QSA FlashPrefill, Fast Indexer, and DFlash2 draft kernels:
constexpr auto dn_prefill_conv_prep = "deltanet_prefill_conv_prep_kernel"sv;
constexpr auto dn_prefill_wy_factor = "deltanet_prefill_wy_factor_kernel"sv;
constexpr auto dn_prefill_wy_rec = "deltanet_prefill_wy_recurrence_kernel"sv;
constexpr auto dn_prefill_out_norm = "deltanet_prefill_out_norm_gate_kernel"sv;
constexpr auto qsa_sparse_prefill_q4kv_gqa = "qsa_sparse_attn_q4kv_prefill_gqa_kernel"sv;
constexpr auto qsa_dense_prefill_q4kv_mpp = "qsa_dense_attn_q4kv_prefill_mpp_kernel"sv;
constexpr auto qsa_idx_score_fast = "qsa_indexer_score_fast_kernel"sv;
constexpr auto df2_rmsnorm = "dflash2_rmsnorm_kernel"sv;
constexpr auto df2_lin_q4 = "dflash2_linear_q4_g64_kernel"sv;
constexpr auto df2_prefill_q4 = "dflash2_prefill_linear_q4_g64_kernel"sv;
constexpr auto df2_lin_f16 = "dflash2_linear_f16_kernel"sv;
constexpr auto df2_prefill_f16 = "dflash2_prefill_linear_f16_kernel"sv;
constexpr auto df2_mlp_q4 = "dflash2_mlp_gate_up_swiglu_q4_g64_kernel"sv;
constexpr auto df2_mlp_f16 = "dflash2_mlp_gate_up_swiglu_f16_kernel"sv;
constexpr auto df2_dynconv = "dflash2_dynconv_apply_kernel"sv;
constexpr auto df2_q_rope = "dflash2_q_norm_rope_kernel"sv;
constexpr auto df2_kv_rope = "dflash2_kv_norm_rope_cache_kernel"sv;
constexpr auto df2_attn = "dflash2_sliding_gqa_attn_kernel"sv;
constexpr auto df2_attn_splitkv = "dflash2_sliding_gqa_splitkv_kernel"sv;
constexpr auto df2_attn_combine = "dflash2_sliding_gqa_combine_kernel"sv;
constexpr auto df2_sel_proj = "dflash2_selector_hidden_proj_kernel"sv;
constexpr auto df2_topk16_s1 = "dflash2_lm_head_topk16_q4_g64_kernel"sv;
constexpr auto df2_topk16_s2 = "dflash2_topk16_merge_kernel"sv;
constexpr std::array kernels{rms_kernel, hc_mix, hc_inject, rope_kernel, lm_kernel, lm_q4,
    linear_q4, linear_q4_inject, lm_q4_g64, hc_q4_down, hc_q4_up, argmax1, argmax2, moe_q4_gu, moe_q4_dr,
    dn_conv, dn_fast, qsa_norm_cache, idx_norm_cache,
    stream_sq_init, linear_q4_half_inject_sq, linear_q4_inject_sq, hc_q4_down_fused, hc_q4_up_repacked,
    lm_q4_g64_argmax, argmax2_safe, moe_q4_gu_v2, moe_q4_dr_v2, moe_q2_gu_v2, moe_q2_dr_v2, dn_in_proj_conv, dn_regtiled,
    qsa_qkv_idx_proj, qsa_norm_rope_fused, qsa_idx_score_decode, qsa_idx_topk_fast,
    qsa_sparse_flash, qsa_sparse_combine, ple_fp32,
    linear_q4_batch, linear_q4_half_inject_sq_batch, linear_q4_inject_sq_batch,
    hc_q4_down_fused_batch, hc_q4_up_repacked_batch, lm_q4_g64_argmax_batch, argmax2_safe_batch,
    lm_q4_g64_shortlist_argmax, mtp_pre_fc_norm, mtp_fc_proj_sq,
    moe_router_proj_batch, moe_dedup_plan, moe_q4_gu_dedup, moe_q4_dr_dedup,
    dn_in_proj_conv_batch, dn_conv_rollback, dn_regtiled_verify, dn_regtiled_commit,
    qsa_qkv_idx_proj_batch, qsa_norm_rope_batch, qsa_ring_rollback,
    qsa_idx_score_batch, qsa_idx_topk_batch, qsa_sparse_flash_batch, qsa_sparse_combine_batch,
    ple_fp32_batch, ple_history_rollback,
    qsa_norm_cache_q4kv, qsa_norm_rope_fused_q4kv, qsa_norm_rope_batch_q4kv,
    qsa_sparse_prefill_q4kv, qsa_sparse_flash_q4kv, qsa_sparse_flash_batch_q4kv,
    moe_q3_gu_v2, moe_q3_dr_v2, moe_q3_gu_dedup, moe_q3_dr_dedup,
    q4_dequant_half, cast_f32_to_f16, moe_prefill_plan, moe_prefill_gather, moe_prefill_scatter,
    dn_prefill_conv_prep, dn_prefill_out_norm, qsa_sparse_prefill_q4kv_gqa,
    df2_rmsnorm, df2_lin_f16, df2_mlp_f16, df2_dynconv, df2_q_rope, df2_kv_rope,
    df2_attn, df2_attn_splitkv, df2_attn_combine, df2_sel_proj, df2_topk16_s1, df2_topk16_s2,
    lm_q3, linear_q3, router_kernel, moe_decode, moe_q3, moe_prefill, dn_decode, dn_prefill, dn_out,
    qkv_kernel, idx_proj, idx_compress, idx_bounds, idx_score, index_kernel, sparse_kernel, qsa_out, ple_kernel};
constexpr std::array mpp_prefill_kernels{
    mm_half, mm_half_64, linear_q4_mpp,
    moe_prefill_q3_gu, moe_prefill_q4_gu, moe_prefill_q3_dn, moe_prefill_q4_dn,
    dn_prefill_wy_factor, dn_prefill_wy_rec, qsa_dense_prefill_q4kv_mpp, qsa_idx_score_fast,
    df2_lin_q4, df2_prefill_q4, df2_prefill_f16, df2_mlp_q4};
constexpr std::array mpp_kernels{mm_half, mm_int4};

// DFlash2 architecture constants & POD constant-buffer mirrors (shaders/dflash2_kernels.metal).
constexpr std::uint32_t dflash2_num_layers = 5;
constexpr std::uint32_t dflash2_intermediate_size = 6144;
constexpr std::uint32_t dflash2_num_q_heads = 16;
constexpr std::uint32_t dflash2_num_kv_heads = 2;
constexpr std::uint32_t dflash2_head_dim = 128;
constexpr std::uint32_t dflash2_sliding_window = 2048;
constexpr std::uint32_t dflash2_block_size = 8;
constexpr std::uint32_t dflash2_mask_token_id = 248077;
constexpr std::uint32_t dflash2_selector_rank = 256;
constexpr std::uint32_t dflash2_selector_top_k = 16;
constexpr std::uint32_t dflash2_conv_group_size = 16;
constexpr std::uint32_t dflash2_conv_proj_out = 512;
constexpr std::uint32_t dflash2_fc_in_dim = 5 * H;
// Official DFlash2 target_layer_ids = [19, 23, 27, 31, 35] (HF hidden_states[l + 1] = output of layer l).
// In Qwen4's 4-stream Hyper-Connection architecture, layer l's output streams [M, 4, 2048] are collapsed to
// [M, 2048] by layer[l + 1].attn_mix (layers 20, 24, 28, 32, 36).
constexpr std::array<std::uint32_t, 5> dflash2_tap_layers{20, 24, 28, 32, 36};
constexpr int dflash2_tap_index(std::uint32_t layer) noexcept {
    for (std::size_t k = 0; k < dflash2_tap_layers.size(); ++k) {
        if (dflash2_tap_layers[k] == layer) return static_cast<int>(k);
    }
    return -1;
}
constexpr std::uint32_t df2_conv_stage1 = 1u << 0;
constexpr std::uint32_t df2_conv_add_residual = 1u << 1;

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

void dflash2_cpu_candidate_select(const Half* pred_cb, const Half* succ_cb,
                                  const float* proj_h, const float* unary,
                                  const std::uint32_t* cand_ids, std::uint32_t anchor_id,
                                  std::uint32_t k_drafts, TokenId* out_path,
                                  float* out_scores = nullptr) {
    constexpr std::uint32_t R = dflash2_selector_rank, Top = dflash2_selector_top_k;
    std::uint32_t pred = anchor_id;
    float query[R];
    for (std::uint32_t pos = 0; pos < k_drafts; ++pos) {
        const Half* p_row = pred_cb + std::uint64_t{pred} * R;
        const float* h_row = proj_h + std::uint64_t{pos} * R;
        for (std::uint32_t r = 0; r < R; ++r) query[r] = static_cast<float>(p_row[r]) * h_row[r];
        float best_sc = -std::numeric_limits<float>::infinity();
        std::uint32_t best_k = 0;
        for (std::uint32_t k = 0; k < Top; ++k) {
            const std::uint32_t cid = cand_ids[pos * Top + k];
            float sc = -std::numeric_limits<float>::infinity();
            if (cid < V) {
                const Half* s_row = succ_cb + std::uint64_t{cid} * R;
                float dot = 0.0f;
                for (std::uint32_t r = 0; r < R; ++r) dot += query[r] * static_cast<float>(s_row[r]);
                sc = unary[pos * Top + k] + dot;
            }
            if (out_scores) out_scores[pos * Top + k] = sc;
            if (sc > best_sc) {
                best_sc = sc;
                best_k = k;
            }
        }
        pred = cand_ids[pos * Top + best_k];
        out_path[pos] = pred;
    }
}

constexpr std::uint32_t ceil_div(std::uint32_t n, std::uint32_t d) { return n / d + (n % d != 0); }
double ms_since(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
std::uint64_t mul(std::uint64_t a, std::uint64_t b) {
    if (b && a > std::numeric_limits<std::uint64_t>::max() / b)
        throw std::runtime_error("tensor size overflow");
    return a * b;
}
std::uint64_t blocks(std::uint64_t n) { return n / 32 + (n % 32 != 0); }
constexpr std::uint64_t q3_blocks(std::uint64_t n) {
    return n / format::q3_block_elements + (n % format::q3_block_elements != 0);
}

std::uint64_t product(std::span<const std::uint64_t> dims) {
    return std::accumulate(dims.begin(), dims.end(), std::uint64_t{1}, mul);
}
std::uint64_t encoded_bytes(std::span<const std::uint64_t> dims, DType type) {
    const auto k = dims.back();
    switch (type) {
    case DType::FP16:
    case DType::BF16: return mul(product(dims), 2);
    case DType::FP32: return mul(product(dims), 4);
    case DType::Q4_BLOCK32:
        return mul(mul(product(dims.first(dims.size() - 1)), blocks(k)), sizeof(format::Q4Block32));
    case DType::Q3_G64:
        return mul(mul(product(dims.first(dims.size() - 1)), q3_blocks(k)), sizeof(format::Q3Block64));
    case DType::Q4_G64:
    case DType::Q4_G128: {
        const bool g64 = type == DType::Q4_G64;
        if (k % (g64 ? format::q4_g64_elements : format::q4_g128_elements)) break;
        return mul(product(dims.first(dims.size() - 1)),
                   g64 ? format::q4_g64_row_bytes(k) : format::q4_g128_row_bytes(k));
    }
    case DType::Q2_G64:
        if (k % format::q2_g64_elements) break;
        return mul(product(dims.first(dims.size() - 1)), format::q2_g64_row_bytes(k));
    case DType::INT4_TILE:
        if (dims.size() >= 2)
            return mul(mul(mul(product(dims.first(dims.size() - 2)), blocks(dims[dims.size() - 2])),
                           blocks(k)), sizeof(format::Int4Tile));
        break;
    }
    throw std::runtime_error("invalid tensor dtype or rank");
}

struct WeightSpec {
    std::string name;
    std::vector<std::uint64_t> shape;
    bool expert;
    int layer;
};

std::vector<WeightSpec> weight_specs() {
    std::vector<WeightSpec> specs;
    auto add = [&](std::string_view prefix, std::string_view suffix,
                   std::initializer_list<std::uint64_t> dims, bool expert = false, int layer = -1) {
        specs.push_back({std::string(prefix) + std::string(suffix), dims, expert, layer});
    };
    auto hc = [&](std::string prefix, int layer) {
        add(prefix, hf_keys::hc_mix_suffixes[0], {SH}, false, layer);
        add(prefix, hf_keys::hc_mix_suffixes[1], {R, SH}, false, layer);
        add(prefix, hf_keys::hc_mix_suffixes[2], {SH, R}, false, layer);
        if (layer >= 0) add(prefix, hf_keys::hc_inject_suffix, {S, SH}, false, layer);
    };
    add({}, hf_keys::embed_tokens, {V, H});
    add({}, hf_keys::lm_head, {V, H});
    hc(std::string(mixer), -1);
    for (std::uint32_t l = 0; l < num_hidden_layers; ++l) {
        const auto p = std::string(hf_keys::layer_prefix) + std::to_string(l) + ".";
        auto w = [&](std::string_view name, std::initializer_list<std::uint64_t> dims, bool expert = false) {
            add(p, name, dims, expert, l);
        };
        hc(p + std::string(hf_keys::attn_hc_prefix), l);
        hc(p + std::string(hf_keys::mlp_hc_prefix), l);
        if (layer_types[l] == LayerType::linear_attention) {
            w("linear_attn.A_log", {DH}); w("linear_attn.conv1d.weight", {DQKV, 1, C});
            w("linear_attn.dt_bias", {DH}); w("linear_attn.in_proj_a.weight", {DH, H});
            w("linear_attn.in_proj_b.weight", {DH, H}); w("linear_attn.in_proj_qkv.weight", {DQKV, H});
            w("linear_attn.in_proj_z.weight", {DV, H}); w("linear_attn.norm.weight", {DVD});
            w("linear_attn.out_proj.weight", {H, DV});
        } else {
            w("self_attn.indexer.index_qk_proj.weight", {indexer_qk_dim, H});
            w("self_attn.indexer.k_layernorm.weight", {indexer_head_dim});
            w("self_attn.indexer.q_layernorm.weight", {indexer_head_dim});
            w("self_attn.k_norm.weight", {head_dim}); w("self_attn.k_proj.weight", {KV, H});
            w("self_attn.o_proj.weight", {H, Q}); w("self_attn.q_norm.weight", {head_dim});
            w("self_attn.q_proj.weight", {2 * Q, H}); w("self_attn.v_proj.weight", {KV, H});
        }
        w("mlp.experts.down_proj", {E, H, I}, true);
        w("mlp.experts.gate_up_proj", {E, 2 * I, H}, true);
        w("mlp.gate.weight", {E, H}); w("mlp.shared_expert.down_proj.weight", {H, SI});
        w("mlp.shared_expert.gate_proj.weight", {SI, H}); w("mlp.shared_expert.up_proj.weight", {SI, H});
        w("mlp.shared_expert_gate.weight", {1, H});
        if (l + 1 == ple_layer_ids[0]) {
            w("ple.conv1d.weight", {SH, 1, ple_conv_kernel_size}); w("ple.key_proj.weight", {SH, ple_embed_dim});
            w("ple.norm_conv.weight", {SH}); w("ple.norm_key.weight", {SH}); w("ple.norm_query.weight", {SH});
            w("ple.value_proj.weight", {H, ple_embed_dim});
        }
    }
    return specs;
}

std::vector<WeightSpec> mtp_weight_specs() {
    std::vector<WeightSpec> specs;
    specs.reserve(31);
    auto add = [&](std::string_view prefix, std::string_view suffix,
                   std::initializer_list<std::uint64_t> dims, bool expert = false, int layer = -1) {
        specs.push_back({std::string(prefix) + std::string(suffix), dims, expert, layer});
    };
    auto hc = [&](std::string prefix, int layer) {
        add(prefix, hf_keys::hc_mix_suffixes[0], {SH}, false, layer);
        add(prefix, hf_keys::hc_mix_suffixes[1], {R, SH}, false, layer);
        add(prefix, hf_keys::hc_mix_suffixes[2], {SH, R}, false, layer);
        if (layer >= 0) add(prefix, hf_keys::hc_inject_suffix, {S, SH}, false, layer);
    };
    // MTP pre-FC norms & projections (4 tensors)
    add({}, "mtp.pre_fc_norm_embedding.weight", {H});
    add({}, "mtp.pre_fc_norm_hidden.weight", {SH});
    add({}, "mtp.fc_embedding.weight", {H, H});
    add({}, "mtp.fc_hidden.weight", {H, H});
    // MTP final hyper-connection mixer (3 tensors)
    hc(std::string(hf_keys::mtp_mixer_prefix), -1);
    // MTP layer 0 (24 tensors: attn_hc 4 + mlp_hc 4 + qsa 9 + moe 7)
    const auto p = std::string(hf_keys::mtp_layer_prefix) + "0.";
    auto w = [&](std::string_view name, std::initializer_list<std::uint64_t> dims, bool expert = false) {
        add(p, name, dims, expert, 0);
    };
    hc(p + std::string(hf_keys::attn_hc_prefix), 0);
    hc(p + std::string(hf_keys::mlp_hc_prefix), 0);
    w("self_attn.q_proj.weight", {2 * Q, H});
    w("self_attn.k_proj.weight", {KV, H});
    w("self_attn.v_proj.weight", {KV, H});
    w("self_attn.o_proj.weight", {H, Q});
    w("self_attn.q_norm.weight", {head_dim});
    w("self_attn.k_norm.weight", {head_dim});
    w("self_attn.indexer.index_qk_proj.weight", {indexer_qk_dim, H});
    w("self_attn.indexer.q_layernorm.weight", {indexer_head_dim});
    w("self_attn.indexer.k_layernorm.weight", {indexer_head_dim});
    w("mlp.gate.weight", {E, H});
    w("mlp.experts.gate_up_proj", {E, 2 * I, H}, true);
    w("mlp.experts.down_proj", {E, H, I}, true);
    w("mlp.shared_expert.gate_proj.weight", {SI, H});
    w("mlp.shared_expert.up_proj.weight", {SI, H});
    w("mlp.shared_expert.down_proj.weight", {H, SI});
    w("mlp.shared_expert_gate.weight", {1, H});
    return specs;
}

class CheckpointMapping {
public:
    explicit CheckpointMapping(const std::filesystem::path& path) {
        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
        if (fd == -1) throw std::system_error(errno, std::generic_category(), "open " + path.string());
        const struct Close { int fd; ~Close() { ::close(fd); } } close_on_exit{fd};
        struct stat st{};
        if (::fstat(fd, &st) != 0) throw std::system_error(errno, std::generic_category(), "stat " + path.string());
        if (!S_ISREG(st.st_mode) || st.st_size < static_cast<off_t>(sizeof(format::Q4M5Header)) ||
            static_cast<std::uint64_t>(st.st_size) > std::numeric_limits<std::size_t>::max())
            throw std::runtime_error("not a valid-size regular .q4m5: " + path.string());
        len = static_cast<std::size_t>(st.st_size);
        void* p = ::mmap(nullptr, len, PROT_READ, MAP_SHARED, fd, 0);
        if (p == MAP_FAILED) throw std::system_error(errno, std::generic_category(), "mmap " + path.string());
        addr = static_cast<std::byte*>(p);
    }
    void advise(std::size_t offset, std::size_t bytes, int advice) const noexcept {
        if (!bytes || offset >= len) return;
        const std::size_t clamped = std::min(bytes, len - offset);
        (void)::madvise(addr + offset, clamped, advice); // Advisory only; mapping remains usable if not honored.
    }
    ~CheckpointMapping() { ::munmap(addr, len); }
    CheckpointMapping(const CheckpointMapping&) = delete;
    CheckpointMapping& operator=(const CheckpointMapping&) = delete;
    std::byte* addr;
    std::size_t len;
};

class Q4M5File {
public:
    explicit Q4M5File(const std::filesystem::path& path) : mapping_(path) {
        const auto size = mapping_.len;
        get(0, std::as_writable_bytes(std::span(&header_, 1)));
        const auto& h = header_;
        const auto dir_bytes = mul(h.tensor_count, sizeof(format::TensorDirectoryEntry));
        if (h.magic != format::q4m5_magic || h.version != format::q4m5_version ||
            h.header_bytes != sizeof(h) || h.directory_entry_bytes != sizeof(format::TensorDirectoryEntry) ||
            !h.tensor_count || h.tensor_count > 100'000 || h.file_bytes != size ||
            h.directory_offset < sizeof(h) || h.directory_offset % 8 ||
            h.data_offset > size || h.data_offset % format::q4m5_tensor_alignment ||
            h.directory_offset > h.data_offset || dir_bytes > h.data_offset - h.directory_offset ||
            (h.flags & ~format::q4m5_valid_flags_mask) || !zero(h.reserved))
            throw std::runtime_error("invalid .q4m5 v1 header");
        std::vector<format::TensorDirectoryEntry> records(h.tensor_count);
        get(h.directory_offset, std::as_writable_bytes(std::span(records)));
        std::vector<std::pair<std::uint64_t, std::uint64_t>> extents;
        for (const auto& e : records) {
            const auto end = std::find(e.name.begin(), e.name.end(), '\0');
            if (end == e.name.begin() || end == e.name.end() || !zero(std::span(end, e.name.end())) ||
                !e.rank || e.rank > e.shape.size() || !zero(std::span(e.shape).subspan(e.rank)) ||
                !zero(e.reserved) || e.offset < h.data_offset || e.offset % format::q4m5_tensor_alignment ||
                e.offset > size || e.byte_size > size - e.offset)
                throw std::runtime_error("invalid .q4m5 tensor directory entry");
            const auto shape = std::span(e.shape).first(e.rank);
            if (std::ranges::find(shape, 0) != shape.end() || e.byte_size != encoded_bytes(shape, e.dtype) ||
                !entries_.emplace(std::string(e.name.begin(), end), e).second)
                throw std::runtime_error("invalid .q4m5 tensor shape, size or duplicate name");
            extents.emplace_back(e.offset, e.offset + e.byte_size);
        }
        std::ranges::sort(extents);
        auto last = h.data_offset;
        for (const auto& [start, end] : extents) {
            if (start < last) throw std::runtime_error("overlapping .q4m5 tensors");
            last = end;
        }
        // C8(c): Advise MADV_RANDOM on CPU-only embed_tokens so host token lookups never prefetch 286 MB.
        // GPU weight chunks are advised MADV_WILLNEED individually in load_checkpoint() so skipped
        // tensors (e.g. input_mix_weight_up.weight repacked directly from mmap) don't bloat RSS.
        const auto page = static_cast<std::size_t>(::getpagesize());
        const auto floor_page = [page](std::size_t n) { return n / page * page; };
        const auto ceil_page = [page](std::size_t n) { return (n + page - 1) / page * page; };
        if (const auto it = entries_.find(hf_keys::embed_tokens); it != entries_.end()) {
            const auto embed_off = static_cast<std::size_t>(it->second.offset);
            const auto embed_end = embed_off + static_cast<std::size_t>(it->second.byte_size);
            const auto rand_start = ceil_page(embed_off);
            const auto rand_end = embed_end == size ? size : floor_page(embed_end);
            if (rand_end > rand_start) mapping_.advise(rand_start, rand_end - rand_start, MADV_RANDOM);
        }
    }
    bool normalize_topk() const { return (header_.flags & format::q4m5_flag_norm_topk_prob) != 0; }
    bool interleaved_gate_up() const { return (header_.flags & format::q4m5_flag_interleaved_gate_up) != 0; }
    const format::TensorDirectoryEntry& lookup(const WeightSpec& w) const {
        auto it = entries_.find(w.name);
        if (it == entries_.end()) throw std::runtime_error("missing tensor: " + w.name);
        const auto& e = it->second;
        if (!std::ranges::equal(w.shape, std::span(e.shape).first(e.rank)))
            throw std::runtime_error("tensor has wrong shape: " + w.name);
        const bool supported = w.expert ? (e.dtype == DType::Q4_G128 || e.dtype == DType::Q3_G64 ||
                e.dtype == DType::Q4_BLOCK32 || e.dtype == DType::INT4_TILE ||
                (e.dtype == DType::Q2_G64 && w.name.starts_with(hf_keys::mtp_layer_prefix))) :
            (e.dtype == DType::FP16 || e.dtype == DType::BF16 || e.dtype == DType::FP32 ||
             (w.shape.size() == 2 && (e.dtype == DType::Q3_G64 || e.dtype == DType::Q4_G64 || e.dtype == DType::Q4_BLOCK32)));
        if (!supported)
            throw std::runtime_error("tensor has unsupported dtype: " + w.name);
        return e;
    }
    DType storage_dtype(const WeightSpec& w) const {
        const auto wire = lookup(w).dtype;
        if (w.name == hf_keys::embed_tokens) return wire;
        if (wire == DType::INT4_TILE) return DType::Q4_BLOCK32;
        if (wire == DType::BF16 || wire == DType::FP32) return DType::FP16;
        return wire;
    }
    std::byte* address(std::uint64_t offset) const { return mapping_.addr + offset; }
    std::uint64_t file_bytes() const noexcept { return header_.file_bytes; }
    const std::map<std::string, format::TensorDirectoryEntry, std::less<>>& entries() const noexcept { return entries_; }
    const format::TensorDirectoryEntry& entry(std::string_view name) const {
        const auto it = entries_.find(name);
        if (it == entries_.end()) throw std::runtime_error("missing tensor: " + std::string(name));
        return it->second;
    }
    void advise(std::uint64_t offset, std::uint64_t bytes, int advice) const noexcept {
        mapping_.advise(static_cast<std::size_t>(offset), static_cast<std::size_t>(bytes), advice);
    }
    void read(const WeightSpec& w, std::span<std::byte> dest) const {
        const auto& e = lookup(w);
        if (e.dtype == storage_dtype(w)) {
            get(e.offset, dest);
        } else if (e.dtype == DType::INT4_TILE) {
            const auto n = w.shape[1], k_blocks = blocks(w.shape[2]);
            std::vector<format::Int4Tile> strip(k_blocks);
            auto offset = e.offset;
            for (std::uint64_t layer = 0; layer < w.shape[0]; ++layer) {
                for (std::uint64_t row = 0; row < n; row += 32) {
                    get(offset, std::as_writable_bytes(std::span(strip)));
                    offset += k_blocks * sizeof(format::Int4Tile);
                    for (std::uint64_t i = 0; i < std::min<std::uint64_t>(n - row, 32); ++i)
                        for (std::uint64_t j = 0; j < k_blocks; ++j) {
                            format::Q4Block32 b{strip[j].scale_fp16[i], {}};
                            std::copy_n(strip[j].packed.begin() + i * 16, 16, b.packed.begin());
                            const auto bidx = ((layer * n + row + i) * k_blocks + j) * sizeof(b);
                            std::memcpy(dest.data() + bidx, &b, sizeof(b));
                        }
                }
            }
        } else {
            const std::size_t width = e.dtype == DType::BF16 ? 2 : 4;
            for (std::size_t i = 0; i < dest.size() / 2; ++i) {
                const auto value = to_fp16(address(e.offset + i * width), width);
                if (!std::isfinite(static_cast<float>(value))) throw std::runtime_error("nonfinite: " + w.name);
                std::memcpy(dest.data() + i * 2, &value, 2);
            }
        }
    }
    static Half to_fp16(const std::byte* src, std::size_t width) {
        std::uint32_t bits = 0;
        std::memcpy(&bits, src, width);
        if (width == 2) bits <<= 16;
        return static_cast<Half>(std::bit_cast<float>(bits));
    }
private:
    template<class Range> static bool zero(const Range& r) {
        return std::ranges::all_of(r, [](auto v) { return v == 0; });
    }
    void get(std::uint64_t offset, std::span<std::byte> out) const {
        if (offset > mapping_.len || out.size() > mapping_.len - offset)
            throw std::runtime_error("short read from .q4m5");
        std::memcpy(out.data(), address(offset), out.size());
    }
    CheckpointMapping mapping_;
    format::Q4M5Header header_{};
    std::map<std::string, format::TensorDirectoryEntry, std::less<>> entries_;
};

struct MappedChunk {
    std::uint64_t first, end;
    std::vector<const WeightSpec*> tensors;
    bool is_shared = false;
};

bool is_hc_mix_up_tensor(std::string_view name) noexcept {
    return name.ends_with(hf_keys::hc_mix_suffixes[2]);
}

bool should_skip_gpu_hc_up(const Q4M5File& file, const WeightSpec& w, std::uint64_t page) {
    if (!is_hc_mix_up_tensor(w.name)) return false;
    const auto& e = file.lookup(w);
    return e.dtype == DType::Q4_G64 && file.storage_dtype(w) == DType::Q4_G64 &&
           (e.offset % page == 0) && (e.byte_size % page == 0) &&
           e.byte_size == std::uint64_t{SH} * format::q4_g64_row_bytes(R);
}

std::vector<MappedChunk> plan_mapped_chunks(const Q4M5File& file, const std::vector<WeightSpec>& specs,
                                           std::uint64_t max_buffer_bytes, bool skip_q4_hc_up = false) {
    // On Apple Silicon this is 16 KiB. Use the VM page size rather than
    // confusing it with the checkpoint's minimum tensor alignment (256 B).
    const auto page = static_cast<std::uint64_t>(::getpagesize());
    const auto floor_page = [page](std::uint64_t n) { return n / page * page; };
    const auto ceil_page = [page, floor_page](std::uint64_t n) { return floor_page(n + page - 1); };
    const auto limit = floor_page(std::min<std::uint64_t>(4ull << 30, max_buffer_bytes));
    std::vector<const WeightSpec*> ordered;
    const format::TensorDirectoryEntry* embed = nullptr;
    const format::TensorDirectoryEntry* lm_head = nullptr;
    for (const auto& w : specs) {
        const auto& e = file.lookup(w);
        if (w.name == hf_keys::embed_tokens) {
            embed = &e;
        } else if (skip_q4_hc_up && should_skip_gpu_hc_up(file, w, page)) {
            // Repacked directly from CPU mmap into up_repacked (~99 MB GPU residency saved!).
            continue;
        } else if (e.dtype == file.storage_dtype(w)) {
            if (w.name == hf_keys::lm_head) lm_head = &e;
            ordered.push_back(&w);
        }
    }
    bool lm_head_wrapped = false;
    std::uint64_t lm_first = 0, lm_end = 0;
    if (lm_head) {
        lm_first = floor_page(lm_head->offset);
        lm_end = ceil_page(lm_head->offset + lm_head->byte_size);
        lm_head_wrapped = (lm_end - lm_first <= limit) &&
                          !(embed && lm_first < embed->offset + embed->byte_size && lm_end > embed->offset);
    }
    std::ranges::sort(ordered, {}, [&](const WeightSpec* w) { return file.lookup(*w).offset; });
    std::vector<MappedChunk> chunks;
    for (const auto* w : ordered) {
        const auto& e = file.lookup(*w);
        const auto first = floor_page(e.offset), end = ceil_page(e.offset + e.byte_size);
        // On legacy files a GPU tensor may share a VM page with the CPU
        // embedding. Copy just those boundary tensors, not the embedding pages.
        if (end - first > limit || (embed && first < embed->offset + embed->byte_size && end > embed->offset)) continue;
        const bool is_lm_head = w->name == hf_keys::lm_head;
        // Isolate lm_head.weight into its own standalone shared chunk so MTP can bind it
        // without pulling any neighboring base transformer weights into residency_mtp.
        if (!is_lm_head && lm_head_wrapped && first < lm_end && end > lm_first) continue;
        if (is_lm_head) {
            chunks.push_back({first, end, {w}, true});
            continue;
        }
        if (chunks.empty() || chunks.back().is_shared || first > chunks.back().end || end - chunks.back().first > limit)
            chunks.push_back({first, end, {}, false});
        auto& chunk = chunks.back();
        chunk.end = std::max(chunk.end, end);
        chunk.tensors.push_back(w);
    }
    return chunks;
}

class Arena {
public:
    explicit Arena(Metal4Runtime& runtime, bool decode_scratch = false,
                   ResidencyGroup residency = ResidencyGroup::base)
        : rt(runtime), decode_scratch(decode_scratch), group(residency) {}
    Arena(const Arena&) = delete;
    Arena& operator=(const Arena&) = delete;
    ~Arena() { clear(); }
    void clear() noexcept {
        for (auto slot : slots) { try { rt.release_buffer(slot.buffer); } catch (...) {} }
        slots.clear();
        bytes = next = 0;
    }
    // For synchronous decode scratch only: all previous GPU uses are retired.
    void rewind() noexcept { next = 0; }
    BufferSlice take(std::uint64_t size, std::string_view label = {}, bool zero = false) {
        // 16-byte minimum for optional arguments and addressable scratch sentinels.
        size = std::max<std::uint64_t>(size, 16);
        // Decode's QSA mask and selected-index arrays grow a few bytes per
        // token. Keep spare backing capacity to avoid Metal allocation and
        // residency changes on virtually every step; bind only the live extent.
        const auto capacity = decode_scratch ? (size + 4095) / 4096 * 4096 : size;
        const BufferOptions opts{Storage::shared, false, group};
        if (next == slots.size()) {
            auto h = rt.allocate_buffer(capacity, opts, label);
            try { slots.push_back({h, 0, capacity}); } catch (...) { rt.release_buffer(h); throw; }
            bytes += capacity;
        } else if (slots[next].size_bytes < size) {
            auto h = rt.allocate_buffer(capacity, opts, label);
            try { rt.release_buffer(slots[next].buffer); } catch (...) { rt.release_buffer(h); throw; }
            bytes += capacity - slots[next].size_bytes;
            slots[next] = {h, 0, capacity};
        }
        BufferSlice s{slots[next++].buffer, 0, size};
        if (zero) std::ranges::fill(rt.map_shared(s), std::byte{});
        return s;
    }
    template<class T = float> BufferSlice elements(std::uint64_t count, bool zero = false) {
        return take(mul(count, sizeof(T)), {}, zero);
    }
    template<class T> BufferSlice put(std::span<const T> data) {
        auto s = elements<T>(data.size());
        std::memcpy(rt.map_shared(s).data(), data.data(), data.size_bytes());
        return s;
    }
    Metal4Runtime& rt;
    std::uint64_t bytes = 0;
private:
    std::vector<BufferSlice> slots;
    const bool decode_scratch;
    const ResidencyGroup group;
    std::size_t next = 0;
};

// Runtime owns staging until submission retirement. This guard must outlive the batch.
struct TicketLease {
    engram::EngramStreamer* streamer;
    engram::PrefetchTicket ticket{};
    ~TicketLease() { if (ticket.id) { try { streamer->release(ticket); } catch (...) {} } }
};
struct Batch {
    Metal4Runtime& rt;
    explicit Batch(Metal4Runtime& runtime, std::string_view label,
                   ResidencyGroup residency = ResidencyGroup::base) : rt(runtime) {
        rt.begin_batch(label, residency);
    }
    ~Batch() { rt.cancel_batch(); }
    Timing finish() { return rt.wait(rt.submit()); }
};

enum class Stage { hc, delta_proj, delta_scan, delta_out, qsa, router, moe_gate, moe_down, ple, final_hc, lm, count };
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

BufferSlice sub_slice(BufferSlice b, std::uint64_t offset, std::uint64_t size) {
    if (offset > b.size_bytes || size > b.size_bytes - offset) throw std::logic_error("invalid scratch slice");
    return {b.buffer, b.offset_bytes + offset, size};
}

template<class T> T* mapped(Metal4Runtime& rt, BufferSlice s) {
    return reinterpret_cast<T*>(rt.map_shared(s).data());
}

struct Random {
    std::uint64_t state;
    std::uint64_t next() {
        state += engram::splitmix_gamma;
        return engram::splitmix64(state);
    }
    float symmetric() { return static_cast<float>(next() >> 40) * 0x1p-23f - 1.0f; }
};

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

constexpr auto to_half = "q4e_to_half"sv, to_float = "q4e_to_float"sv, delta_proj = "q4e_delta_proj"sv;
constexpr auto hc_down = "q4e_hc_down"sv, hc_up = "q4e_hc_up"sv, idx_raw_key = "q4e_qsa_raw_key"sv;
constexpr auto hc_activate = "q4e_hc_activate"sv, hc_reduce = "q4e_hc_reduce"sv;
constexpr auto hc_reduce_repacked = "q4e_hc_reduce_repacked"sv, sigmoid_inplace = "q4e_sigmoid_inplace"sv;
constexpr auto qsa_cache = "q4e_qsa_cache"sv, index_cache = "q4e_index_cache"sv;
constexpr auto router_proj = "q4e_router_proj"sv, router_topk = "q4e_router_topk"sv;
constexpr auto swiglu_kernel = "q4e_swiglu"sv, shared_add = "q4e_shared_add"sv;
constexpr auto ple_unpack = "q4e_ple_unpack"sv, ple_apply = "q4e_ple_apply"sv, scatter_tap = "q4e_scatter_tap"sv;
constexpr std::array bridge_entries{to_half, to_float, delta_proj, hc_down, hc_up, idx_raw_key,
    hc_activate, hc_reduce, hc_reduce_repacked, sigmoid_inplace,
    qsa_cache, index_cache, router_proj, router_topk, swiglu_kernel, shared_add, ple_unpack, ple_apply, scatter_tap};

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

Grid simd_group(const PipelineInfo& p, std::uint32_t count = 8) {
    return {p.thread_execution_width * std::min(count, p.max_threads_per_threadgroup / p.thread_execution_width)};
}

template<class T> BufferSlice constant(Metal4Runtime& rt, const T& value) {
    return rt.upload_constants(std::as_bytes(std::span(&value, 1)));
}

void launch(Metal4Runtime& rt, const PipelineInfo& pipe, BufferSlice params, Grid grid, Grid tg, DispatchMode mode,
            std::initializer_list<BufferSlice> args, bool barrier_after = true) {
    std::array<BufferBinding, 31> slots;
    if (args.size() >= slots.size()) throw std::logic_error("too many kernel arguments");
    slots[0] = {0, params};
    std::uint32_t i = 1;
    for (const auto& s : args) { slots[i] = {i, s}; ++i; }
    rt.dispatch({pipe.handle, grid, tg, mode, std::span(slots).first(i)});
    if (barrier_after) rt.barrier();
}

template<class Params>
void launch(Metal4Runtime& rt, const PipelineInfo& pipe, const Params& p, Grid grid, Grid tg, DispatchMode mode,
            std::initializer_list<BufferSlice> args, bool barrier_after = true) {
    launch(rt, pipe, constant(rt, p), grid, tg, mode, args, barrier_after);
}

// Named dispatch is retained for standalone verification and microbenchmarks.
template<class Params>
void launch(Metal4Runtime& rt, std::string_view name, const Params& p, Grid grid, Grid tg, DispatchMode mode,
            std::initializer_list<BufferSlice> args, bool barrier_after = true) {
    launch(rt, rt.pipeline(name), p, grid, tg, mode, args, barrier_after);
}

void cast(Metal4Runtime& rt, const PipelineCache& pipes, bool half, BufferSlice x, BufferSlice y,
          std::uint32_t n, bool barrier_after = true) {
    const auto& pipe = half ? pipes.get<to_half>() : pipes.get<to_float>();
    launch(rt, pipe, n, {n}, simd_group(pipe, 4), DispatchMode::threads, {x, y}, barrier_after);
}

constexpr auto groups = DispatchMode::threadgroups, threads = DispatchMode::threads;
constexpr Grid tg256{256}, tg128{128};
constexpr std::uint32_t TopK = num_experts_per_tok;

std::uint32_t simds_per_group(const PipelineInfo& pipe, Grid tg) { return tg.x / pipe.thread_execution_width; }

struct LinearPipeline {
    PipelineInfo pipe;
    Grid group;
    std::uint32_t simds;

    LinearPipeline() = default;
    LinearPipeline(const PipelineInfo& p, std::uint32_t count)
        : pipe(p), group(simd_group(p, count)), simds(simds_per_group(p, group)) {}
};

void linear(Metal4Runtime& rt, const LinearPipeline& kernel, const LmHeadParams& p,
            BufferSlice x, BufferSlice w, BufferSlice y, bool barrier_after = true) {
    launch(rt, kernel.pipe, p, {ceil_div(p.vocab_size, kernel.simds), p.rows}, kernel.group, groups,
           {x, w, y}, barrier_after);
}

void linear(Metal4Runtime& rt, std::string_view entry, const LmHeadParams& p,
            BufferSlice x, BufferSlice w, BufferSlice y, bool barrier_after = true) {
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

struct WeightSlice {
    BufferSlice slice{};
    DType type = DType::FP16;
};
struct LinearWeight : WeightSlice {
    LinearPipeline kernel{};
    PipelineInfo batch_q4{};

    LinearWeight() = default;
    LinearWeight(const PipelineCache& pipes, WeightSlice w)
        : WeightSlice(w), kernel(linear_pipeline(pipes, w.type)),
          batch_q4(w.type == DType::Q4_G64 ? pipes.get<linear_q4_batch>() : PipelineInfo{}) {}
};

void linear(Metal4Runtime& rt, const LmHeadParams& p, BufferSlice x, const LinearWeight& w,
            BufferSlice y, bool barrier_after = true) {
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

// Wave 2 (Part D): Reusable scratch & dispatch helpers for M5 GPU Neural Accelerator (MPP) prefill.
struct MppPrefillScratch {
    static constexpr std::uint64_t max_w_elems = std::uint64_t{8192} * 2048; // 32 MiB FP16
    BufferSlice w_half{};
    BufferSlice x_half{};
    bool enabled = false;
};

BufferSlice cast_to_half_mpp(Metal4Runtime& rt, const PipelineCache& pipes, const MppPrefillScratch& mpp,
                             std::uint32_t m, std::uint32_t k, BufferSlice x_f32, std::uint32_t first_row = 0,
                             bool barrier_after = true) {
    const auto dst = sub_slice(mpp.x_half, 0, std::uint64_t{m} * k * sizeof(Half));
    const LmHeadParams p{m, k, 0, first_row};
    launch(rt, pipes.get<cast_f32_to_f16>(), p, {ceil_div(m * k, 1024u)}, tg256, groups, {x_f32, dst}, barrier_after);
    return dst;
}

void linear_prefill_mpp(Metal4Runtime& rt, const PipelineCache& pipes, const MppPrefillScratch& mpp,
                        const LmHeadParams& p, BufferSlice x_f32, const LinearWeight& w, BufferSlice y_f32,
                        bool barrier_after = true, BufferSlice x_half_precast = {}) {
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

struct ArgmaxWork {
    static constexpr std::uint32_t partitions = 256;
    BufferSlice vals, ids, token;
    explicit ArgmaxWork(Arena& mem)
        : vals(mem.elements(partitions)), ids(mem.elements<std::uint32_t>(partitions)), token(mem.elements<TokenId>(1)) {}
    void run(Metal4Runtime& rt, const PipelineCache& pipes, std::uint32_t n, BufferSlice logits) const {
        launch(rt, pipes.get<argmax1>(), n, {partitions}, tg256, groups, {logits, vals, ids});
        launch(rt, pipes.get<argmax2>(), partitions, {1}, tg256, groups, {vals, ids, token}, false);
    }
};

void mix_streams(Metal4Runtime& rt, const PipelineCache& pipes, const HyperConnParams& p, BufferSlice streams,
                 BufferSlice norm, BufferSlice down, BufferSlice up, BufferSlice inject_w,
                 BufferSlice mixed, BufferSlice inject, BufferSlice normed, BufferSlice low,
                 bool affine_q4 = false) {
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

// Fused splits partition the output only: each group repeats gate/up work.
// Use enough groups for M=1, but don't multiply that work on longer chunks.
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
                    BufferSlice out, BufferSlice inject, BufferSlice stream_sq, bool barrier_after = true) {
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
                    BufferSlice out, BufferSlice inject, BufferSlice stream_sq, bool barrier_after = true) {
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
                    BufferSlice out, BufferSlice inject, BufferSlice stream_sq, bool barrier_after = true) {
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

PLEParams ple_params(std::uint32_t t, std::uint32_t staged_stride = format::engram_page_bytes,
                    DType row_format = DType::Q4_BLOCK32) {
    return {1, t, H, S, ple_embed_dim, ngram_heads, ngram_head_dim, staged_stride,
            ple_conv_kernel_size, ple_conv_dilation, ple_conv_history, rms_norm_eps, ple_gate_floor,
            {row_format == DType::Q4_G64 ? 7u : 0u}};
}

thread_local double eng_wait_ms = 0;
thread_local bool last_unified_residency = true;
thread_local std::uint64_t last_residency_base_bytes = 0;
thread_local std::uint64_t last_residency_mtp_bytes = 0;
thread_local std::uint64_t last_residency_shared_bytes = 0;
struct LastReusableTiming {
    bool used = false;
    std::optional<double> batch_a_gpu_ms;
    std::optional<double> batch_b_gpu_ms;
};
thread_local LastReusableTiming last_reusable_timing{};

constexpr std::uint32_t max_spec_m = 8;
constexpr std::uint32_t max_spec_unique_experts = TopK * max_spec_m; // 64

struct LayerState {
    // Delta: convolution and recurrent matrices. QSA: KV and indexer cache.
    BufferSlice conv{}, recurrent{}, keys{}, values{}, group_keys{}, raw_keys{};
    // Part C: Lazy ping-pong DeltaNet bank 1 & speculative verify/rollback buffers.
    BufferSlice recurrent_alt{}, conv_backup{};
    BufferSlice verify_convolved{}, verify_a{}, verify_b{}, verify_qkv_raw{};
    BufferSlice raw_keys_backup{};
};

constexpr std::uint64_t qsa_raw_slot_elems = indexer_head_dim + 2 * rotary_dim;
constexpr std::uint64_t qsa_raw_slot_bytes = qsa_raw_slot_elems * sizeof(Half);
constexpr std::uint64_t qsa_q4_head_bytes(std::uint32_t d = head_dim) noexcept {
    return (std::uint64_t{d} / 32u) * 18u; // 144 B/head at D=256 (128 B nibbles + 16 B scales)
}
constexpr std::uint64_t qsa_kv_bytes_per_token(bool q4_kv) noexcept {
    return q4_kv ? (std::uint64_t{num_key_value_heads} * qsa_q4_head_bytes(head_dim))
                 : (std::uint64_t{KV} * sizeof(Half));
}
static_assert(qsa_q4_head_bytes(head_dim) == 144 && qsa_kv_bytes_per_token(true) == 288 &&
              qsa_kv_bytes_per_token(false) == 1024);

LayerState qsa_state(Arena& mem, std::uint32_t cap, bool q4_kv = false) {
    LayerState s{};
    const auto kv_bytes = std::uint64_t{cap} * qsa_kv_bytes_per_token(q4_kv);
    s.keys = mem.take(kv_bytes, q4_kv ? "QSA Q4_0 keys" : "QSA FP16 keys");
    s.values = mem.take(kv_bytes, q4_kv ? "QSA Q4_0 values" : "QSA FP16 values");
    s.group_keys = mem.elements<Half>(std::uint64_t{ceil_div(cap, indexer_compress_ratio)} * indexer_head_dim);
    // C3: 4-slot ring buffer (4 * 256 FP16 = 2 KiB/layer = 20 KiB total across 10 layers).
    s.raw_keys = mem.elements<Half>(std::uint64_t{indexer_compress_ratio} * qsa_raw_slot_elems, true);
    return s;
}

struct QsaWeights {
    LinearWeight q, k, v, index, out;
    WeightSlice q_norm, k_norm, index_q_norm, index_k_norm;
    BufferSlice index_key;
};

template<class Lookup>
QsaWeights resolve_qsa(const PipelineCache& pipes, Lookup get) {
    QsaWeights w{{pipes, get("self_attn.q_proj.weight")},
                 {pipes, get("self_attn.k_proj.weight")},
                 {pipes, get("self_attn.v_proj.weight")},
                 {pipes, get("self_attn.indexer.index_qk_proj.weight")},
                 {pipes, get("self_attn.o_proj.weight")},
                 get("self_attn.q_norm.weight"), get("self_attn.k_norm.weight"),
                 get("self_attn.indexer.q_layernorm.weight"), get("self_attn.indexer.k_layernorm.weight"), {}};
    if (w.index.type != DType::FP16) {
        const std::array<std::uint64_t, 1> row_shape{H};
        const auto skip = indexer_n_heads * indexer_head_dim * encoded_bytes(row_shape, w.index.type);
        w.index_key = sub_slice(w.index.slice, skip, w.index.slice.size_bytes - skip);
    }
    return w;
}

struct QsaWork {
    static constexpr std::uint32_t window_size = 64;
    const std::uint32_t pos, t, cap, end, complete, budget, width;
    const std::uint32_t previous, tail_before, raw_span, new_groups, tail_after;
    const bool all_decode_tokens_fit;
    const bool dense_prefill_skip_idx;
    const bool skip_idx_ranking;
    const bool q4_kv;
    const QSAParams p;
    const QSAIndexerParams index;
    BufferSlice counts, cos, sin, hidden, query, gate, idx_q, bounds, scores, selected, attended, projected, chunk_raw;
    BufferSlice qg_float{}, k_float{}, v_float{}, qk_float{}, attended_float{};
    QsaWork(Arena& mem, std::uint32_t position, std::uint32_t count, std::uint32_t capacity,
            bool q4_kv_cache = false, bool dense_skip_selected = false)
        : pos(position), t(count), cap(capacity), end(pos + t), complete(end / indexer_compress_ratio),
          budget(std::min(complete * indexer_compress_ratio, indexer_budget)),
          width(budget + indexer_compress_ratio - 1),
          previous(pos / indexer_compress_ratio),
          tail_before(pos % indexer_compress_ratio),
          raw_span(tail_before + t),
          new_groups(complete - previous),
          tail_after(end % indexer_compress_ratio),
          all_decode_tokens_fit(t == 1 && complete <= indexer_group_budget),
          dense_prefill_skip_idx(dense_skip_selected && q4_kv_cache && t >= 4u && complete <= indexer_group_budget),
          skip_idx_ranking(all_decode_tokens_fit || dense_prefill_skip_idx),
          q4_kv(q4_kv_cache),
          p{1, t, end, cap, H, num_attention_heads, num_key_value_heads, head_dim, rotary_dim, width,
            rms_norm_eps, 1.0f / std::sqrt(static_cast<float>(head_dim))},
          index{1, t, end, H, indexer_n_heads, indexer_kv_heads, indexer_head_dim, rotary_dim,
                indexer_compress_ratio, budget, complete, ceil_div(cap, indexer_compress_ratio), 1, 1,
                rms_norm_eps, 1.0f / std::sqrt(static_cast<float>(indexer_head_dim))} {
        counts = mem.elements<std::int32_t>(end + 1);
        auto* masks = mapped<std::int32_t>(mem.rt, counts);
        std::iota(masks, masks + end + 1, 0);
        cos = mem.elements<Half>(t * rotary_dim);
        sin = mem.elements<Half>(t * rotary_dim);
        const auto make_rope = [&](std::span<const std::int32_t> positions, std::span<float> cf, std::span<float> sf) {
            cpu_ref::rope_frequencies(positions, {1, t}, 1, cf, sf);
            std::copy(cf.begin(), cf.end(), mapped<Half>(mem.rt, cos));
            std::copy(sf.begin(), sf.end(), mapped<Half>(mem.rt, sin));
        };
        if (t == 1) {
            const auto position = static_cast<std::int32_t>(pos);
            std::array<float, rotary_dim> cf, sf;
            make_rope({&position, 1}, cf, sf);
        } else {
            std::vector<std::int32_t> positions(t);
            std::iota(positions.begin(), positions.end(), static_cast<std::int32_t>(pos));
            std::vector<float> cf(t * rotary_dim), sf(t * rotary_dim);
            make_rope(positions, cf, sf);
        }
        hidden = mem.elements<Half>(t * H);
        query = mem.elements<Half>(t * Q);
        gate = mem.elements<Half>(t * Q);
        if (dense_prefill_skip_idx) {
            selected = mem.take(16, "QSA dense dummy selected", true);
        } else {
            selected = mem.elements<std::int32_t>(t * width);
        }
        if (all_decode_tokens_fit) {
            // The engine's identity mask has no padding, rank gaps or packed
            // sequence boundaries. All complete groups and the tail fit, in order.
            auto* slots = mapped<std::int32_t>(mem.rt, selected);
            std::iota(slots, slots + end, 0);
            std::fill(slots + end, slots + width, -1);
        } else if (!dense_prefill_skip_idx) {
            idx_q = mem.elements<Half>(t * indexer_n_heads * indexer_head_dim);
            bounds = mem.elements<std::uint32_t>(t * 4);
            scores = mem.elements(complete > indexer_group_budget ? std::min(t, window_size) * complete : 1);
        }
        attended = mem.elements<Half>(t * Q);
        projected = mem.elements<Half>(t * H);
        chunk_raw = mem.take(std::uint64_t{raw_span} * qsa_raw_slot_bytes, "QSA chunk raw keys");
    }
    bool run(Arena& mem, const PipelineCache& pipes, BufferSlice input, BufferSlice out, const LayerState& s,
             const QsaWeights& w, BufferSlice streams = {}, BufferSlice injection = {},
             const MppPrefillScratch* mpp = nullptr) {
        auto& rt = mem.rt;
        const auto qt = w.q.type, kt = w.k.type, vt = w.v.type, it = w.index.type, ot = w.out.type;
        const bool split_qkv = q4_kv || qt != DType::FP16 || kt != DType::FP16 || vt != DType::FP16;
        const bool q4_qkv = q4_kv || qt == DType::Q4_G64 || kt == DType::Q4_G64 || vt == DType::Q4_G64;
        const bool split_idx = it != DType::FP16;
        const bool use_mpp = mpp && mpp->enabled && pipes.has_mpp && t >= 32u;
        const bool use_dense_q4kv_mpp = q4_kv && t >= 4u && pipes.has_mpp && (complete <= indexer_group_budget);
        const bool skip_idx_proj = all_decode_tokens_fit || (dense_prefill_skip_idx && split_idx && use_dense_q4kv_mpp);
        const auto fp16 = !split_qkv || !split_idx || ot == DType::FP16 ? constant(rt, 0u) : BufferSlice{};
        const auto local_cap_arg = it == DType::Q4_G64 || new_groups > 0 || !skip_idx_proj
            ? constant(rt, raw_span) : BufferSlice{};
        const auto count_arg = !skip_idx_ranking ? constant(rt, end + 1) : BufferSlice{};
        // Stage the unfinished 0..3 tail slots from the persistent 4-slot ring into chunk_raw[0..tail_before-1].
        if (tail_before > 0) {
            rt.copy_buffer(sub_slice(s.raw_keys, 0, tail_before * qsa_raw_slot_bytes),
                           sub_slice(chunk_raw, 0, tail_before * qsa_raw_slot_bytes));
        }
        if (!split_qkv || !split_idx) cast(rt, pipes, true, input, hidden, t * H);
        BufferSlice x_half_in{};
        if (use_mpp && (qt == DType::Q4_G64 || kt == DType::Q4_G64 || vt == DType::Q4_G64 || it == DType::Q4_G64)) {
            x_half_in = cast_to_half_mpp(rt, pipes, *mpp, t, H, input, 0, true);
        }
        // Q/K/V/indexer projections only share read-only inputs. Join once
        // before normalizing/rotating either set of split projections.
        if (split_qkv) {
            if (!qg_float.buffer.id) {
                qg_float = mem.elements(t * 2 * Q);
                k_float = mem.elements(t * KV);
                v_float = mem.elements(t * KV);
            }
            if (use_mpp) {
                linear_prefill_mpp(rt, pipes, *mpp, {t, H, 2 * Q, 0}, input, w.q, qg_float, false, x_half_in);
                linear_prefill_mpp(rt, pipes, *mpp, {t, H, KV, 0}, input, w.k, k_float, false, x_half_in);
                linear_prefill_mpp(rt, pipes, *mpp, {t, H, KV, 0}, input, w.v, v_float, false, x_half_in);
            } else {
                linear(rt, {t, H, 2 * Q, 0}, input, w.q, qg_float, false);
                linear(rt, {t, H, KV, 0}, input, w.k, k_float, false);
                linear(rt, {t, H, KV, 0}, input, w.v, v_float, false);
            }
        } else {
            launch(rt, pipes.get<qkv_kernel>(), p, {num_attention_heads + num_key_value_heads, t, 1}, tg256, groups,
                {hidden, w.q.slice, w.k.slice, w.v.slice, w.q_norm.slice, w.k_norm.slice,
                 cos, sin, query, gate, s.keys, s.values, fp16}, false);
        }
        auto local_index = index;
        local_index.kv_len = raw_span;
        local_index.group_count = new_groups;
        local_index.group_capacity = index.group_capacity - previous;
        auto params = local_index;
        if (split_idx) {
            const auto proj_width = skip_idx_proj ? indexer_head_dim : indexer_qk_dim;
            if (!qk_float.buffer.id) qk_float = mem.elements(t * proj_width);
            // Below the indexer budget, only the key is needed (no ranking).
            if (skip_idx_proj) {
                params.query_heads = 0;
                const LinearWeight idx_key_w{pipes, {w.index_key, it}};
                linear(rt, {t, H, proj_width, 0}, input, idx_key_w, qk_float, false);
            } else if (use_mpp) {
                linear_prefill_mpp(rt, pipes, *mpp, {t, H, proj_width, 0}, input, w.index, qk_float, false, x_half_in);
            } else {
                linear(rt, {t, H, proj_width, 0}, input, w.index, qk_float, false);
            }
        }
        if (split_qkv || split_idx) rt.barrier();
        if (split_qkv) {
            const auto& pipe = q4_kv ? pipes.get<qsa_norm_cache_q4kv>()
                                     : (q4_qkv ? pipes.get<qsa_norm_cache>() : pipes.get<qsa_cache>());
            launch(rt, pipe, p, {num_attention_heads + num_key_value_heads, t}, q4_qkv ? tg256 : simd_group(pipe, 1), groups,
                {qg_float, k_float, v_float, w.q_norm.slice, w.k_norm.slice,
                 cos, sin, query, gate, s.keys, s.values}, false);
        }
        if (split_idx) {
            const auto query_out = skip_idx_proj ? qk_float : idx_q; // Unused when query_heads==0.
            if (it == DType::Q4_G64) {
                launch(rt, pipes.get<idx_norm_cache>(), params, {params.query_heads + 1, t}, tg128, groups,
                    {qk_float, w.index_q_norm.slice, cos, sin, query_out, chunk_raw, local_cap_arg});
            } else {
                const auto& pipe = pipes.get<index_cache>();
                launch(rt, pipe, params, {params.query_heads + 1, t}, simd_group(pipe, 1), groups,
                    {qk_float, w.index_q_norm.slice, cos, sin, query_out, chunk_raw});
            }
        } else if (all_decode_tokens_fit) {
            const auto& pipe = pipes.get<idx_raw_key>();
            const auto tg = simd_group(pipe, 4);
            launch(rt, pipe, local_index, {ceil_div(indexer_head_dim + 2 * rotary_dim, simds_per_group(pipe, tg))}, tg, groups,
                   {hidden, w.index.slice, cos, sin, chunk_raw});
        } else {
            launch(rt, pipes.get<idx_proj>(), local_index, {indexer_n_heads + 1, t, 1}, tg256, groups,
                   {hidden, w.index.slice, w.index_q_norm.slice, cos, sin, idx_q, chunk_raw, local_cap_arg, fp16});
        }
        if (new_groups > 0) {
            // Compress newly completed groups directly into s.group_keys[previous..complete-1].
            const auto local_counts = sub_slice(counts, 0, std::uint64_t{raw_span + 1} * sizeof(std::int32_t));
            const auto dst_groups = sub_slice(s.group_keys,
                std::uint64_t{previous} * indexer_head_dim * sizeof(Half),
                std::uint64_t{index.group_capacity - previous} * indexer_head_dim * sizeof(Half));
            launch(rt, pipes.get<idx_compress>(), local_index, {new_groups, 1}, tg256, groups,
                {chunk_raw, w.index_k_norm.slice, local_counts, constant(rt, raw_span + 1), local_cap_arg,
                 constant(rt, 0u), dst_groups}, false);
        }
        if (tail_after > 0) {
            // Persist the unfinished tail (0..3 slots) into the 4-slot ring buffer at indices 0..tail_after-1.
            rt.copy_buffer(sub_slice(chunk_raw, std::uint64_t{new_groups} * indexer_compress_ratio * qsa_raw_slot_bytes,
                                     tail_after * qsa_raw_slot_bytes),
                           sub_slice(s.raw_keys, 0, tail_after * qsa_raw_slot_bytes));
        }
        if (!skip_idx_ranking) {
            launch(rt, pipes.get<idx_bounds>(), index, {1}, {1}, threads, {counts, count_arg, bounds});
            const auto g_limit = std::min(index.group_count, index.group_capacity);
            for (std::uint32_t first = 0; first < t;) {
                const auto window = std::min(t - first, window_size);
                const auto win_arg = constant(rt, std::array{first, window});
                if (complete > indexer_group_budget) {
                    if (pipes.has_mpp) {
                        launch(rt, pipes.get_mpp<qsa_idx_score_fast>(), index,
                               {ceil_div(g_limit, 64u), ceil_div(window, 32u), 1}, tg128, groups,
                               {idx_q, s.group_keys, bounds, scores, win_arg});
                    } else {
                        launch(rt, pipes.get<idx_score>(), index, {ceil_div(complete, 8), window, 1}, tg256, groups,
                               {idx_q, s.group_keys, bounds, scores, win_arg});
                    }
                }
                launch(rt, pipes.get<index_kernel>(), index, {window, 1}, tg256, groups,
                    {scores, bounds, counts, count_arg, selected, win_arg});
                first += window;
            }
        }
        if (use_dense_q4kv_mpp) {
            launch(rt, pipes.get_mpp<qsa_dense_prefill_q4kv_mpp>(), p,
                   {num_key_value_heads, ceil_div(t, 4u), 1}, tg128, groups,
                   {query, gate, s.keys, s.values, selected, attended});
        } else if (q4_kv && t >= 4u) {
            launch(rt, pipes.get<qsa_sparse_prefill_q4kv_gqa>(), p,
                   {num_key_value_heads, t, 1}, tg128, groups,
                   {query, gate, s.keys, s.values, selected, attended});
        } else {
            launch(rt, q4_kv ? pipes.get<qsa_sparse_prefill_q4kv>() : pipes.get<sparse_kernel>(),
                   p, {num_attention_heads, t, 1}, tg256, groups,
                   {query, gate, s.keys, s.values, selected, attended});
        }
        if (ot != DType::FP16) {
            if (mpp && linear_prefill_mpp_half_in(rt, pipes, *mpp, {t, Q, H, 0}, attended, w.out, out)) {
                return false;
            }
            if (!attended_float.buffer.id) attended_float = mem.elements(t * Q);
            cast(rt, pipes, false, attended, attended_float, t * Q);
            if (ot == DType::Q4_G64 && streams.buffer.id) {
                linear_inject(rt, pipes, {t, Q, H, 0}, attended_float, w.out.slice, injection, streams);
                return true;
            }
            linear(rt, {t, Q, H, 0}, attended_float, w.out, out);
        } else {
            launch(rt, pipes.get<qsa_out>(), p, {ceil_div(H, 8), t, 1}, tg256, groups,
                   {attended, w.out.slice, projected, fp16});
            cast(rt, pipes, false, projected, out, t * H);
        }
        return false;
    }
};

struct MixerWeights {
    WeightSlice norm;
    LinearWeight down, up, inject;
    BufferSlice up_repacked{};
    bool affine_q4 = false, fp16 = false;
};

constexpr std::uint64_t hc_repacked_up_bytes = std::uint64_t{SH} * format::q4_g64_row_bytes(R);
static_assert(hc_repacked_up_bytes == 1'179'648 && hc_repacked_up_bytes % 256 == 0);

void repack_hc_mix_up(const std::byte* src, std::byte* dst) {
    constexpr std::size_t row_bytes = format::q4_g64_row_bytes(R);
    for (std::uint32_t col = 0; col < H; ++col) {
        for (std::uint32_t s = 0; s < S; ++s) {
            std::memcpy(dst + (std::size_t{col} * S + s) * row_bytes,
                        src + (std::size_t{s} * H + col) * row_bytes, row_bytes);
        }
    }
}

struct DeltaWeights {
    // QKV, Z, A, B, in dispatch order.
    std::array<LinearWeight, 4> proj;
    LinearWeight out;
    WeightSlice conv, norm, a_log, dt_bias;
    BufferSlice log_float, bias_float;
    bool q4_proj = false;
};

struct MoeWeights {
    LinearWeight router, shared_gate, shared_up, shared_down, shared_coeff;
    WeightSlice gate_up, down;
    std::array<BufferSlice, 6> fused;
    bool q4 = false, q3 = false, q2 = false, split_shared = false;
};

struct LayerCache {
    MixerWeights attn_mix, mlp_mix;
    DeltaWeights delta;
    QsaWeights qsa;
    MoeWeights moe;
};

struct PleWeights {
    LinearWeight key, value;
    WeightSlice norm_key, norm_query, norm_conv, conv;
};

struct ModelCache {
    PipelineCache pipes;
    std::array<LayerCache, num_hidden_layers> layers;
    WeightSlice embed;
    const std::byte* embed_data = nullptr;
    LinearWeight lm_head;
    MixerWeights final_mix;
    PleWeights ple;
    engram::HeadTable primes;
    engram::Multipliers multipliers;
    bool all_q4 = false;
    bool routed_q3 = false;

    template<class Lookup, class HostHcUp = std::nullptr_t>
    void resolve(Arena& weights, Lookup lookup, const std::byte* mapped_embed,
                 const engram::EngramStreamer* streamer, std::uint64_t seed,
                 HostHcUp host_hc_up = nullptr) {
        auto& rt = weights.rt;
        pipes.resolve(rt);
        embed = lookup(hf_keys::embed_tokens, "");
        embed_data = mapped_embed ? mapped_embed : rt.map_shared(embed.slice).data();
        const auto lm = lookup(hf_keys::lm_head, "");
        lm_head = {pipes, lm};
        if (lm.type == DType::Q4_G64) lm_head.kernel = {pipes.get<lm_q4_g64>(), 8};
        if (lm.type == DType::Q3_G64) lm_head.kernel = {pipes.get<lm_q3>(), 4};
        const auto resolve_mix = [&](std::string_view prefix, bool injection) {
            MixerWeights w{lookup(prefix, hf_keys::hc_mix_suffixes[0]),
                           {pipes, lookup(prefix, hf_keys::hc_mix_suffixes[1])},
                           {pipes, lookup(prefix, hf_keys::hc_mix_suffixes[2])}, {}, {}};
            if (injection) w.inject = {pipes, lookup(prefix, hf_keys::hc_inject_suffix)};
            w.affine_q4 = w.down.type == DType::Q4_G64 && w.up.type == w.down.type &&
                          (!injection || w.inject.type == w.down.type);
            w.fp16 = w.down.type == DType::FP16 && w.up.type == w.down.type && w.inject.type == w.down.type;
            return w;
        };
        final_mix = resolve_mix(mixer, false);
        // Both DeltaNet scans take FP32 A_log and dt_bias. Expand these tiny,
        // immutable vectors once rather than launching two casts per layer/token.
        constexpr std::uint64_t stat_stride = 256;
        static_assert(DH * sizeof(float) <= stat_stride);
        const auto stat = weights.take(2 * num_hidden_layers * stat_stride, "DeltaNet FP32 parameters");
        bool is_all_q4 = lm.type == DType::Q4_G64 && final_mix.affine_q4;
        bool all_routed_q3 = true;
        std::vector<std::pair<MixerWeights*, std::string>> q4_mixers;
        q4_mixers.reserve(2 * num_hidden_layers + 1);
        if (final_mix.affine_q4)
            q4_mixers.emplace_back(&final_mix, std::string(mixer) + std::string(hf_keys::hc_mix_suffixes[2]));
        for (std::uint32_t l = 0; l < num_hidden_layers; ++l) {
            const auto prefix = std::string(hf_keys::layer_prefix) + std::to_string(l) + ".";
            const auto get = [&](std::string_view name) { return lookup(prefix, name); };
            const auto lin = [&](std::string_view name) { return LinearWeight(pipes, get(name)); };
            auto& layer = layers[l];
            const auto attn_pre = prefix + std::string(hf_keys::attn_hc_prefix);
            const auto mlp_pre = prefix + std::string(hf_keys::mlp_hc_prefix);
            layer.attn_mix = resolve_mix(attn_pre, true);
            layer.mlp_mix = resolve_mix(mlp_pre, true);
            if (layer.attn_mix.affine_q4)
                q4_mixers.emplace_back(&layer.attn_mix, attn_pre + std::string(hf_keys::hc_mix_suffixes[2]));
            if (layer.mlp_mix.affine_q4)
                q4_mixers.emplace_back(&layer.mlp_mix, mlp_pre + std::string(hf_keys::hc_mix_suffixes[2]));
            is_all_q4 = is_all_q4 && layer.attn_mix.affine_q4 && layer.mlp_mix.affine_q4;
            if (layer_types[l] == LayerType::linear_attention) {
                auto& d = layer.delta;
                d.proj = {lin("linear_attn.in_proj_qkv.weight"), lin("linear_attn.in_proj_z.weight"),
                          lin("linear_attn.in_proj_a.weight"), lin("linear_attn.in_proj_b.weight")};
                d.out = lin("linear_attn.out_proj.weight");
                d.conv = get("linear_attn.conv1d.weight"); d.norm = get("linear_attn.norm.weight");
                d.a_log = get("linear_attn.A_log"); d.dt_bias = get("linear_attn.dt_bias");
                d.q4_proj = std::ranges::all_of(d.proj, [](const auto& w) { return w.type == DType::Q4_G64; });
                d.log_float = sub_slice(stat, 2 * l * stat_stride, DH * sizeof(float));
                d.bias_float = sub_slice(stat, (2 * l + 1) * stat_stride, DH * sizeof(float));
                std::copy_n(mapped<const Half>(rt, d.a_log.slice), DH, mapped<float>(rt, d.log_float));
                std::copy_n(mapped<const Half>(rt, d.dt_bias.slice), DH, mapped<float>(rt, d.bias_float));
                is_all_q4 = is_all_q4 && d.q4_proj && d.out.type == DType::Q4_G64;
            } else {
                layer.qsa = resolve_qsa(pipes, get);
                const auto& q = layer.qsa;
                is_all_q4 = is_all_q4 && q.q.type == DType::Q4_G64 && q.k.type == DType::Q4_G64 &&
                            q.v.type == DType::Q4_G64 && q.index.type == DType::Q4_G64 && q.out.type == DType::Q4_G64;
            }
            auto& m = layer.moe;
            m.router = lin("mlp.gate.weight");
            m.gate_up = get("mlp.experts.gate_up_proj"); m.down = get("mlp.experts.down_proj");
            m.shared_gate = lin("mlp.shared_expert.gate_proj.weight"); m.shared_up = lin("mlp.shared_expert.up_proj.weight");
            m.shared_down = lin("mlp.shared_expert.down_proj.weight"); m.shared_coeff = lin("mlp.shared_expert_gate.weight");
            m.fused = {m.gate_up.slice, m.down.slice, m.shared_gate.slice, m.shared_up.slice, m.shared_down.slice, m.shared_coeff.slice};
            m.q4 = m.gate_up.type == DType::Q4_G128 && m.down.type == DType::Q4_G128;
            m.q3 = m.gate_up.type == DType::Q3_G64 && m.down.type == DType::Q3_G64;
            const bool shared_q4 = m.shared_gate.type == DType::Q4_G64 && m.shared_up.type == DType::Q4_G64 &&
                                   m.shared_down.type == DType::Q4_G64 && m.shared_coeff.type == DType::Q4_G64;
            const bool shared_fp16 = m.shared_gate.type == DType::FP16 && m.shared_up.type == DType::FP16 &&
                                     m.shared_down.type == DType::FP16 && m.shared_coeff.type == DType::FP16;
            const bool fused_q3_hybrid = m.q3 && shared_q4;
            m.split_shared = (m.q4 || fused_q3_hybrid) ? !shared_q4 : !shared_fp16;
            is_all_q4 = is_all_q4 && (m.q4 || fused_q3_hybrid) && !m.split_shared;
            all_routed_q3 = all_routed_q3 && m.q3;
            if (l + 1 == ple_layer_ids[0]) {
                ple = {lin("ple.key_proj.weight"), lin("ple.value_proj.weight"), get("ple.norm_key.weight"),
                       get("ple.norm_query.weight"), get("ple.norm_conv.weight"), get("ple.conv1d.weight")};
                is_all_q4 = is_all_q4 && ple.key.type == DType::Q4_G64 && ple.value.type == DType::Q4_G64;
            }
        }
        // P2.1 load-time repack (< 5 ms, 95.5 MB): transpose [4, 2048, 256] -> [2048, 4, 256]
        // for all Q4_G64 HyperConnection input_mix_weight_up tensors into one contiguous Metal buffer.
        if (!q4_mixers.empty()) {
            const auto repacked_all = weights.take(q4_mixers.size() * hc_repacked_up_bytes, "HC repacked mix_up");
            auto* dst_base = rt.map_shared(repacked_all).data();
            for (std::size_t idx = 0; idx < q4_mixers.size(); ++idx) {
                auto* mw = q4_mixers[idx].first;
                const auto off = idx * hc_repacked_up_bytes;
                mw->up_repacked = sub_slice(repacked_all, off, hc_repacked_up_bytes);
                const std::byte* src = nullptr;
                if (mw->up.slice.buffer.id) {
                    src = rt.map_shared(mw->up.slice).data();
                } else if constexpr (!std::is_same_v<HostHcUp, std::nullptr_t>) {
                    src = host_hc_up(q4_mixers[idx].second);
                }
                if (!src) throw std::logic_error("missing HC input_mix_weight_up source");
                repack_hc_mix_up(src, dst_base + off);
            }
        }
        all_q4 = is_all_q4;
        routed_q3 = is_all_q4 && all_routed_q3;
        primes = streamer ? streamer->header().prime_vocab_sizes : engram::build_prime_vocab_table().prime_sizes;
        multipliers = streamer ? streamer->header().layer_multipliers : engram::build_layer_multipliers(seed);
    }
};

struct MtpCache {
    WeightSlice pre_fc_norm_embedding{}, pre_fc_norm_hidden{};
    LinearWeight fc_embedding{}, fc_hidden{};
    MixerWeights attn_mix{}, mlp_mix{}, final_mix{};
    QsaWeights qsa{};
    MoeWeights moe{};
    bool norm_topk = true;
    bool interleaved_gate_up = false;
    bool loaded = false;

    template<class Lookup, class HostHcUp = std::nullptr_t>
    void resolve(Arena& weights, const PipelineCache& pipes, Lookup lookup,
                 bool norm_topk_flag, bool interleaved_flag, HostHcUp host_hc_up = nullptr) {
        auto& rt = weights.rt;
        pre_fc_norm_embedding = lookup("", "mtp.pre_fc_norm_embedding.weight");
        pre_fc_norm_hidden = lookup("", "mtp.pre_fc_norm_hidden.weight");
        fc_embedding = {pipes, lookup("", "mtp.fc_embedding.weight")};
        fc_hidden = {pipes, lookup("", "mtp.fc_hidden.weight")};
        const auto resolve_mix = [&](std::string_view prefix, bool injection) {
            MixerWeights w{lookup(prefix, hf_keys::hc_mix_suffixes[0]),
                           {pipes, lookup(prefix, hf_keys::hc_mix_suffixes[1])},
                           {pipes, lookup(prefix, hf_keys::hc_mix_suffixes[2])}, {}, {}};
            if (injection) w.inject = {pipes, lookup(prefix, hf_keys::hc_inject_suffix)};
            w.affine_q4 = w.down.type == DType::Q4_G64 && w.up.type == DType::Q4_G64 &&
                          (!injection || w.inject.type == DType::Q4_G64);
            w.fp16 = w.down.type == DType::FP16 && w.up.type == DType::FP16 &&
                     (!injection || w.inject.type == DType::FP16);
            return w;
        };
        const std::string p = std::string(hf_keys::mtp_layer_prefix) + "0.";
        final_mix = resolve_mix(hf_keys::mtp_mixer_prefix, false);
        attn_mix = resolve_mix(p + std::string(hf_keys::attn_hc_prefix), true);
        mlp_mix = resolve_mix(p + std::string(hf_keys::mlp_hc_prefix), true);
        const auto get = [&](std::string_view name) { return lookup(p, name); };
        const auto lin = [&](std::string_view name) { return LinearWeight(pipes, get(name)); };
        qsa = resolve_qsa(pipes, get);
        moe.router = lin("mlp.gate.weight");
        moe.gate_up = get("mlp.experts.gate_up_proj");
        moe.down = get("mlp.experts.down_proj");
        moe.shared_gate = lin("mlp.shared_expert.gate_proj.weight");
        moe.shared_up = lin("mlp.shared_expert.up_proj.weight");
        moe.shared_down = lin("mlp.shared_expert.down_proj.weight");
        moe.shared_coeff = lin("mlp.shared_expert_gate.weight");
        moe.fused = {moe.gate_up.slice, moe.down.slice, moe.shared_gate.slice,
                     moe.shared_up.slice, moe.shared_down.slice, moe.shared_coeff.slice};
        moe.q4 = moe.gate_up.type == DType::Q4_G128 && moe.down.type == DType::Q4_G128;
        moe.q3 = moe.gate_up.type == DType::Q3_G64 && moe.down.type == DType::Q3_G64;
        moe.q2 = moe.gate_up.type == DType::Q2_G64 && moe.down.type == DType::Q2_G64;
        moe.split_shared = moe.shared_gate.type != DType::Q4_G64 || moe.shared_up.type != DType::Q4_G64 ||
                           moe.shared_down.type != DType::Q4_G64 || moe.shared_coeff.type != DType::Q4_G64;
        const bool all_q4_mtp = fc_embedding.type == DType::Q4_G64 && fc_hidden.type == DType::Q4_G64 &&
                                final_mix.affine_q4 && attn_mix.affine_q4 && mlp_mix.affine_q4 &&
                                qsa.q.type == DType::Q4_G64 && qsa.k.type == DType::Q4_G64 &&
                                qsa.v.type == DType::Q4_G64 && qsa.index.type == DType::Q4_G64 &&
                                qsa.out.type == DType::Q4_G64 && (moe.q4 || moe.q3 || moe.q2) && !moe.split_shared &&
                                moe.router.type == DType::FP16;
        if (!all_q4_mtp) throw std::runtime_error("MTP checkpoint must use Q4_G64 dense, Q4_G128/Q3_G64/Q2_G64 experts, and FP16 norms/router");
        // Repack the 3 MTP HC mix_up weights ([4, 2048, 256] -> [2048, 4, 256], ~3.5 MB total).
        const std::array<std::pair<MixerWeights*, std::string>, 3> mixers{{
            {&attn_mix, p + std::string(hf_keys::attn_hc_prefix) + std::string(hf_keys::hc_mix_suffixes[2])},
            {&mlp_mix, p + std::string(hf_keys::mlp_hc_prefix) + std::string(hf_keys::hc_mix_suffixes[2])},
            {&final_mix, std::string(hf_keys::mtp_mixer_prefix) + std::string(hf_keys::hc_mix_suffixes[2])},
        }};
        const auto repacked = weights.take(mixers.size() * hc_repacked_up_bytes, "MTP HC repacked mix_up");
        auto* dst_base = rt.map_shared(repacked).data();
        for (std::size_t idx = 0; idx < mixers.size(); ++idx) {
            auto* mw = mixers[idx].first;
            const auto off = idx * hc_repacked_up_bytes;
            mw->up_repacked = sub_slice(repacked, off, hc_repacked_up_bytes);
            const std::byte* src = nullptr;
            if (mw->up.slice.buffer.id) {
                src = rt.map_shared(mw->up.slice).data();
            } else if constexpr (!std::is_same_v<HostHcUp, std::nullptr_t>) {
                src = host_hc_up(mixers[idx].second);
            }
            if (!src) throw std::logic_error("missing MTP HC input_mix_weight_up source");
            repack_hc_mix_up(src, dst_base + off);
        }
        norm_topk = norm_topk_flag;
        interleaved_gate_up = interleaved_flag;
        loaded = true;
    }
};

struct DFlash2FileLayout {
    std::uint64_t gpu_prefix_bytes = 0;
    bool is_q4 = false;
};

DFlash2FileLayout validate_dflash2_file(const Q4M5File& df, std::uint64_t page) {
    constexpr std::string_view pred_name = "candidate_selector.predecessor_codebook";
    constexpr std::string_view succ_name = "candidate_selector.successor_codebook";
    const auto& pred_e = df.entry(pred_name);
    const auto& succ_e = df.entry(succ_name);
    const auto check_entry = [&](std::string_view name, std::initializer_list<std::uint64_t> shape,
                                 bool allow_q4, DType expected_lin_dtype, bool cpu_only) {
        const auto& e = df.entry(name);
        if (!std::ranges::equal(shape, std::span(e.shape).first(e.rank)))
            throw std::runtime_error("DFlash2 tensor has wrong shape: " + std::string(name));
        if (allow_q4) {
            if (e.dtype != expected_lin_dtype)
                throw std::runtime_error("DFlash2 linear tensor dtype mismatch: " + std::string(name));
        } else if (e.dtype != DType::FP16) {
            throw std::runtime_error("DFlash2 non-linear tensor must be FP16: " + std::string(name));
        }
        const std::uint64_t prefix = std::min(pred_e.offset, succ_e.offset);
        if (cpu_only) {
            if (e.offset < prefix)
                throw std::runtime_error("DFlash2 CPU codebook must be placed after GPU prefix: " + std::string(name));
        } else {
            if (e.offset + e.byte_size > prefix)
                throw std::runtime_error("DFlash2 GPU tensor lies after CPU codebooks: " + std::string(name));
        }
    };
    const std::uint64_t gpu_prefix = std::min(pred_e.offset, succ_e.offset);
    if (!gpu_prefix || (gpu_prefix % page) != 0)
        throw std::runtime_error("DFlash2 GPU prefix is not page-aligned");
    const auto& fc_e = df.entry("fc.weight");
    if (fc_e.dtype != DType::Q4_G64 && fc_e.dtype != DType::FP16)
        throw std::runtime_error("DFlash2 fc.weight must be Q4_G64 or FP16");
    const DType lin_dt = fc_e.dtype;
    check_entry(pred_name, {V, dflash2_selector_rank}, false, lin_dt, true);
    check_entry(succ_name, {V, dflash2_selector_rank}, false, lin_dt, true);
    check_entry("fc.weight", {H, dflash2_fc_in_dim}, true, lin_dt, false);
    check_entry("hidden_norm.weight", {H}, false, lin_dt, false);
    check_entry("norm.weight", {H}, false, lin_dt, false);
    check_entry("candidate_selector.hidden_projection.weight", {dflash2_selector_rank, H}, false, lin_dt, false);
    constexpr std::uint64_t kv_out = dflash2_num_kv_heads * dflash2_head_dim;
    for (std::uint32_t l = 0; l < dflash2_num_layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        check_entry(p + "input_layernorm.weight", {H}, false, lin_dt, false);
        check_entry(p + "post_attention_layernorm.weight", {H}, false, lin_dt, false);
        check_entry(p + "attention_conv.base_kernel", {2, 2, H}, false, lin_dt, false);
        check_entry(p + "attention_conv.kernel_projection.weight", {dflash2_conv_proj_out, H}, true, lin_dt, false);
        check_entry(p + "self_attn.q_proj.weight", {H, H}, true, lin_dt, false);
        check_entry(p + "self_attn.k_proj.weight", {kv_out, H}, true, lin_dt, false);
        check_entry(p + "self_attn.v_proj.weight", {kv_out, H}, true, lin_dt, false);
        check_entry(p + "self_attn.o_proj.weight", {H, H}, true, lin_dt, false);
        check_entry(p + "self_attn.q_norm.weight", {dflash2_head_dim}, false, lin_dt, false);
        check_entry(p + "self_attn.k_norm.weight", {dflash2_head_dim}, false, lin_dt, false);
        check_entry(p + "mlp_conv.base_kernel", {2, 2, H}, false, lin_dt, false);
        check_entry(p + "mlp_conv.kernel_projection.weight", {dflash2_conv_proj_out, H}, true, lin_dt, false);
        check_entry(p + "mlp.gate_proj.weight", {dflash2_intermediate_size, H}, true, lin_dt, false);
        check_entry(p + "mlp.up_proj.weight", {dflash2_intermediate_size, H}, true, lin_dt, false);
        check_entry(p + "mlp.down_proj.weight", {H, dflash2_intermediate_size}, true, lin_dt, false);
    }
    return {gpu_prefix, lin_dt == DType::Q4_G64};
}

struct DFlash2Cache {
    struct Layer {
        WeightSlice in_norm{}, post_norm{};
        WeightSlice attn_base{}, attn_kproj{};
        WeightSlice q_proj{}, k_proj{}, v_proj{}, o_proj{}, q_norm{}, k_norm{};
        WeightSlice mlp_base{}, mlp_kproj{};
        WeightSlice gate_proj{}, up_proj{}, down_proj{};
    };
    WeightSlice fc{}, hidden_norm{}, norm{}, hidden_proj{};
    std::array<Layer, dflash2_num_layers> layers{};
    const Half* pred_cb_cpu = nullptr;
    const Half* succ_cb_cpu = nullptr;
    std::array<float, H> mask_embed{};
    std::uint64_t gpu_prefix_bytes = 0;
    bool is_q4 = false;
    bool loaded = false;

    void resolve(const Q4M5File& df, BufferHandle gpu_buf, std::uint64_t gpu_prefix, bool q4_flag) {
        const auto get = [&](std::string_view name) -> WeightSlice {
            const auto& e = df.entry(name);
            return {{gpu_buf, e.offset, e.byte_size}, e.dtype};
        };
        fc = get("fc.weight");
        hidden_norm = get("hidden_norm.weight");
        norm = get("norm.weight");
        hidden_proj = get("candidate_selector.hidden_projection.weight");
        for (std::uint32_t l = 0; l < dflash2_num_layers; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            auto& L = layers[l];
            L.in_norm = get(p + "input_layernorm.weight");
            L.post_norm = get(p + "post_attention_layernorm.weight");
            L.attn_base = get(p + "attention_conv.base_kernel");
            L.attn_kproj = get(p + "attention_conv.kernel_projection.weight");
            L.q_proj = get(p + "self_attn.q_proj.weight");
            L.k_proj = get(p + "self_attn.k_proj.weight");
            L.v_proj = get(p + "self_attn.v_proj.weight");
            L.o_proj = get(p + "self_attn.o_proj.weight");
            L.q_norm = get(p + "self_attn.q_norm.weight");
            L.k_norm = get(p + "self_attn.k_norm.weight");
            L.mlp_base = get(p + "mlp_conv.base_kernel");
            L.mlp_kproj = get(p + "mlp_conv.kernel_projection.weight");
            L.gate_proj = get(p + "mlp.gate_proj.weight");
            L.up_proj = get(p + "mlp.up_proj.weight");
            L.down_proj = get(p + "mlp.down_proj.weight");
        }
        pred_cb_cpu = reinterpret_cast<const Half*>(df.address(df.entry("candidate_selector.predecessor_codebook").offset));
        succ_cb_cpu = reinterpret_cast<const Half*>(df.address(df.entry("candidate_selector.successor_codebook").offset));
        gpu_prefix_bytes = gpu_prefix;
        is_q4 = q4_flag;
        loaded = true;
    }
};

struct Sequence {
    explicit Sequence(Metal4Runtime& rt) : arena(rt), mtp_arena(rt, false, ResidencyGroup::mtp) {}
    Arena arena;
    Arena mtp_arena;
    std::array<LayerState, num_hidden_layers> layers{};
    BufferSlice ple_history{};
    BufferSlice ple_history_backup{};
    std::uint32_t state_bank = 0;
    bool spec_allocated = false;
    // Optional MTP 1-layer QSA KV cache + most recent committed trunk hidden state [4, 2048].
    LayerState mtp_qsa{};
    BufferSlice last_trunk_h{};
    std::uint32_t mtp_pos = 0;
    bool has_last_trunk_h = false;
    // Optional DFlash2 5-layer fixed 2048-slot sliding-window FP32 KV cache (20 MiB total regardless of 128K!)
    // + pending target hidden taps [<=max_spec_m, 5*H]. Invariant: dflash2_kv_pos + dflash2_pending_count == tokens.size().
    std::array<BufferSlice, dflash2_num_layers> dflash2_k_cache{};
    std::array<BufferSlice, dflash2_num_layers> dflash2_v_cache{};
    BufferSlice dflash2_pending_taps{};
    std::uint32_t dflash2_kv_pos = 0;
    std::uint32_t dflash2_pending_count = 0;
    std::vector<TokenId> tokens;
    bool valid = true;
};

struct PrefixCheckpoint {
    std::vector<TokenId> tokens;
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
    const auto prefill_mpp_est = (opts.prefill_chunk_tokens >= 32u && rt.device_info().supports_mpp_matmul)
        ? (40ull << 20) : 0ull;
    const auto prefill_work_est = std::uint64_t{opts.prefill_chunk_tokens} * (450ull << 10) + (8ull << 20) + prefill_mpp_est;
    const auto constant_arenas = std::uint64_t{std::max<std::uint32_t>(opts.runtime.max_in_flight, 1u)} * (512ull << 10)
                                 + (1ull << 20);
    // prefill() always resets sequence/spec_plan before allocating prefill_work, so prefill and
    // speculative verify buffers do not coexist in residency_base.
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
    // Accurate spec_state + SpecVerifyPlan + ICB footprint (~84 MB at M=8; does not coexist with prefill_work).
    const auto spec_state_est = std::uint64_t{num_hidden_layers - full_layers} *
        (DH * DKD * DVD * sizeof(float) + (512ull << 10)) + (8ull << 20);
    const auto prefill_mpp_est = (opts.prefill_chunk_tokens >= 32u && rt.device_info().supports_mpp_matmul)
        ? (40ull << 20) : 0ull;
    const auto prefill_work_est = std::uint64_t{opts.prefill_chunk_tokens} * (450ull << 10) + (8ull << 20) + prefill_mpp_est;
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

// Persistent fused M=1 decode scratch & Metal 4 reusable batches (P1.1 + P1.2 + Wave 2A/2B).
struct FusedDecodePlan {
    static constexpr std::uint32_t qsa_partitions = 8;
    static constexpr std::uint32_t lm_groups = 1024;
    static constexpr std::uint32_t idx_score_tgs = 64;

    Arena arena;
    BufferSlice step_state{};
    BufferSlice streams{}, mixed{}, inject{}, low{}, dummy{};
    BufferSlice stream_sq_backing{};
    std::array<BufferSlice, 2> stream_sq{};
    // DeltaNet scratch:
    BufferSlice dn_convolved{}, dn_z{}, dn_a{}, dn_b{}, dn_out_half{};
    // QSA scratch:
    BufferSlice qsa_qg{}, qsa_k{}, qsa_v{}, qsa_iqk{};
    BufferSlice qsa_query{}, qsa_gate{}, qsa_idx_q{};
    BufferSlice qsa_idx_scores{}, qsa_selected{};
    BufferSlice qsa_partial_o{}, qsa_partial_ml{}, qsa_out_half{};
    // Router + MoE scratch:
    BufferSlice router_logits{}, ids{}, probs{}, moe_inter{}, moe_shared{};
    // PLE scratch:
    BufferSlice engram_slice{}; // Bound in Batch B (streamer slot 0 or local fallback)
    BufferSlice engram_local{};
    BufferSlice ple_embed{}, ple_keys{}, ple_values{};
    // Persistent LM Head + Safe Argmax scratch:
    BufferSlice lm_partial_vals{}, lm_partial_idxs{}, lm_partial_has_nan{}, argmax_out{};
    BufferSlice full_logits{};
    BufferSlice dflash2_taps{};

    // Indexed by DeltaNet ping-pong bank (0 = eager baseline, 1 = lazy after speculative verify).
    std::array<ReusableBatchHandle, 2> batch_a{};
    std::array<ReusableBatchHandle, 2> batch_b{};
    std::array<ReusableBatchHandle, 2> batch_b_long{};
    bool valid = false;

    explicit FusedDecodePlan(Metal4Runtime& rt) : arena(rt) {}
    ~FusedDecodePlan() { release_batches(); }

    void release_batches() noexcept {
        for (std::uint32_t bank = 0; bank < 2; ++bank) {
            if (batch_b_long[bank].id) { try { arena.rt.release_reusable_batch(batch_b_long[bank]); } catch (...) {} batch_b_long[bank] = {}; }
            if (batch_b[bank].id) { try { arena.rt.release_reusable_batch(batch_b[bank]); } catch (...) {} batch_b[bank] = {}; }
            if (batch_a[bank].id) { try { arena.rt.release_reusable_batch(batch_a[bank]); } catch (...) {} batch_a[bank] = {}; }
        }
        valid = false;
    }
};

// Persistent 1-layer MTP draft & batched KV-sync plan (Part C).
struct MtpPlan {
    static constexpr std::uint32_t qsa_partitions = 8;
    static constexpr std::uint32_t lm_groups = 1024;
    static constexpr std::uint32_t shortlist_groups = 128;
    static constexpr std::uint32_t idx_score_tgs = 64;

    Arena arena;
    BufferSlice step_state{};
    BufferSlice embed_in{}, h_in{}, h_batch_in{}, e_norm{}, h_norm{};
    BufferSlice streams{}, mixed{}, inject{}, low{}, dummy{};
    BufferSlice stream_sq_backing{};
    std::array<BufferSlice, 2> stream_sq{};
    // QSA scratch (sized for M=1..5 batched KV sync & M=1 draft):
    BufferSlice qsa_qg{}, qsa_k{}, qsa_v{}, qsa_iqk{};
    BufferSlice qsa_query{}, qsa_gate{}, qsa_idx_q{}, qsa_raw_backup{};
    BufferSlice qsa_idx_scores{}, qsa_selected{};
    BufferSlice qsa_partial_o{}, qsa_partial_ml{}, qsa_out_half{};
    // MoE scratch (M=1 draft):
    BufferSlice router_logits{}, ids{}, probs{}, moe_inter{}, moe_shared{};
    // Shortlist & LM Head Argmax scratch:
    BufferSlice shortlist_ids{};
    std::uint32_t shortlist_capacity = 0;
    std::uint32_t shortlist_len = 0;
    bool shortlist_valid = false;
    BufferSlice lm_partial_vals{}, lm_partial_idxs{}, lm_partial_has_nan{}, argmax_out{};

    ReusableBatchHandle draft_batch{};
    std::uint32_t cached_shortlist_len = ~0u;
    bool cached_include_topk = false;

    explicit MtpPlan(Metal4Runtime& rt) : arena(rt, false, ResidencyGroup::mtp) {}
    ~MtpPlan() { release_batches(); }

    void release_batches() noexcept {
        if (draft_batch.id) { try { arena.rt.release_reusable_batch(draft_batch); } catch (...) {} draft_batch = {}; }
        cached_shortlist_len = ~0u;
        cached_include_topk = false;
    }
};

// Compact persistent DFlash2 5-layer parallel block-drafting scratch (MAX_C=8, MAX_L=8 -> ~1.7 MiB GPU!).
struct DFlash2Plan {
    static constexpr std::uint32_t splitkv_parts = 8;
    static constexpr std::uint32_t topk_groups_full = 512;
    static constexpr std::uint32_t topk_groups_shortlist = 128;

    Arena arena;
    BufferSlice target_proj{};
    BufferSlice h_buf{}, h_norm{}, h_conv{}, dyn_buf{};
    BufferSlice q_buf{}, k_ctx{}, v_ctx{}, k_noise_f32{}, v_noise_f32{}, k_noise{}, v_noise{};
    BufferSlice attn_out{}, attn_partial_o{}, attn_partial_ml{};
    BufferSlice o_out{}, mlp_inter{}, mlp_down{}, out_norm{}, proj_h{};
    BufferSlice topk_partial_vals{}, topk_partial_ids{}, topk_out_vals{}, topk_out_ids{};
    BufferSlice dummy{};
    BufferSlice shortlist_ids{};
    std::uint32_t shortlist_capacity = 0;
    std::uint32_t shortlist_len = 0;
    bool shortlist_valid = false;

    explicit DFlash2Plan(Metal4Runtime& rt) : arena(rt, false, ResidencyGroup::mtp) {}
};

// Persistent batched M=2..8 speculative verify scratch & lazily cached reusable ICBs (Parts C & E).
struct SpecVerifyPlan {
    static constexpr std::uint32_t qsa_partitions = 8;
    static constexpr std::uint32_t lm_groups = 512;
    static constexpr std::uint32_t idx_score_tgs = 64;

    struct BatchSlot {
        ReusableBatchHandle batch_a{};
        ReusableBatchHandle batch_b{};
        ReusableBatchHandle batch_b_long{};
        BufferSlice bound_engram{};
    };

    Arena arena;
    BufferSlice step_state{};
    BufferSlice streams{}, mixed{}, inject{}, low{}, dummy{};
    BufferSlice stream_sq_backing{};
    std::array<BufferSlice, 2> stream_sq{};
    // DeltaNet shared scratch (per-layer convolved/a/b/qkv_raw live in Sequence::layers):
    BufferSlice dn_z{}, dn_out_half{};
    // QSA scratch:
    BufferSlice qsa_qg{}, qsa_k{}, qsa_v{}, qsa_iqk{};
    BufferSlice qsa_query{}, qsa_gate{}, qsa_idx_q{};
    BufferSlice qsa_idx_scores{}, qsa_selected{};
    BufferSlice qsa_partial_o{}, qsa_partial_ml{}, qsa_out_half{};
    // Deduplicated MoE scratch:
    BufferSlice moe_logits{}, moe_topk_idx{}, moe_topk_w{};
    BufferSlice moe_unique_count{}, moe_unique_ids{}, moe_unique_mask{};
    BufferSlice moe_unique_slot_map{}, moe_indirect_args{};
    BufferSlice moe_inter{}, moe_shared{};
    // PLE scratch:
    BufferSlice engram_local{}, ple_embed{}, ple_keys{}, ple_values{};
    // Batched LM Head + NaN-safe Argmax scratch:
    BufferSlice lm_partial_vals{}, lm_partial_idxs{}, lm_partial_has_nan{}, argmax_out{};
    BufferSlice full_logits{};
    BufferSlice dflash2_taps{};

    // Indexed by [M - 2][state_bank] for M in 2..8 and state_bank in 0..1.
    std::array<std::array<BatchSlot, 2>, max_spec_m - 1> slots{};

    explicit SpecVerifyPlan(Metal4Runtime& rt) : arena(rt) {}
    ~SpecVerifyPlan() { release_batches(); }

    void release_batches() noexcept {
        for (auto& m_slots : slots) {
            for (auto& s : m_slots) {
                if (s.batch_b_long.id) { try { arena.rt.release_reusable_batch(s.batch_b_long); } catch (...) {} s.batch_b_long = {}; }
                if (s.batch_b.id) { try { arena.rt.release_reusable_batch(s.batch_b); } catch (...) {} s.batch_b = {}; }
                if (s.batch_a.id) { try { arena.rt.release_reusable_batch(s.batch_a); } catch (...) {} s.batch_a = {}; }
                s.bound_engram = {};
            }
        }
    }
};

DecodeStepState make_decode_step_state(std::uint32_t pos, std::uint32_t max_context, std::uint32_t query_tokens = 1) {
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

template<class Plan, class StageFn>
void encode_fused_hc(Metal4Runtime& rt, const PipelineCache& pipes, const Plan& plan,
                     const MixerWeights& w, bool injection, std::uint32_t sq_in_idx, StageFn&& on_stage) {
    const HyperConnParams hp{1, H, S, R, rms_norm_eps, std::uint32_t(injection),
                             {hc_flag_stream_sq_norm | hc_flag_repacked_mix_up, 0}};
    const std::uint32_t projections = R + (injection ? S : 0u);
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
    // 6. FlashDecoding combine + output sigmoid gate -> FP16 [4096] (Grid={16, 1}, TG={256}).
    const auto p_arg = constant(rt, Plan::qsa_partitions);
    launch(rt, pipes.get<qsa_sparse_combine>(), plan.step_state, {num_attention_heads, 1}, tg256, groups,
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
                      bool accum_stream_sq, std::uint32_t sq_out_idx, bool barrier_after_down,
                      StageFn&& on_stage) {
    MoEParams moe_gu{1, H, E, TopK, I, SI, std::uint32_t(norm_topk),
                     moe_flag_fuse_router_topk | (interleaved_gate_up ? moe_flag_interleaved_gate_up : 0u)};
    route_logits_only(rt, pipes, moe_gu, plan.mixed, w.router, plan.router_logits);
    on_stage(Stage::router);
    MoEParams moe_dr{1, H, E, TopK, I, SI, std::uint32_t(norm_topk),
                     moe_flag_fuse_hc_inject | (accum_stream_sq ? moe_flag_accum_stream_sq : 0u)};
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

template<class StageFn>
void encode_fused_batch_a(Metal4Runtime& rt, const ModelCache& model_cache, const Sequence& seq,
                          const FusedDecodePlan& plan, std::uint32_t state_bank, bool norm_topk,
                          bool interleaved_gate_up, bool end_barrier, StageFn&& on_stage) {
    static_assert(layer_types[0] == LayerType::linear_attention && ple_layer_ids[0] == 2);
    const auto& pipes = model_cache.pipes;
    const auto& layer0 = model_cache.layers[0];
    const auto& state0 = seq.layers[0];
    // Initialize stream_sq[0] from embedded streams.
    const HyperConnParams hp0{1, H, S, R, rms_norm_eps, 1, {hc_flag_stream_sq_norm | hc_flag_repacked_mix_up, 0}};
    launch(rt, pipes.get<stream_sq_init>(), hp0, {S, 1}, tg256, groups, {plan.streams, plan.stream_sq[0]});
    // Layer 0 Attn HC (reads sq[0], zeros sq[1]).
    encode_fused_hc(rt, pipes, plan, layer0.attn_mix, true, 0u, on_stage);
    // Layer 0 DeltaNet (accumulates sq[1]).
    encode_fused_deltanet(rt, pipes, plan, layer0.delta, state0, state_bank, 1u, on_stage);
    // Layer 0 MLP HC (reads sq[1], zeros sq[0]).
    encode_fused_hc(rt, pipes, plan, layer0.mlp_mix, true, 1u, on_stage);
    // Layer 0 Router + MoE (Layer 1 PLE overwrites sq[0] directly, so accum_stream_sq=false).
    encode_fused_moe(rt, pipes, plan, layer0.moe, norm_topk, interleaved_gate_up, false, 0u, end_barrier, on_stage);
}

void encode_scatter_tap(Metal4Runtime& rt, const PipelineCache& pipes, BufferSlice mixed, BufferSlice taps,
                        std::uint32_t rows, std::uint32_t tap_idx) {
    const std::array<std::uint32_t, 4> p{rows, H, static_cast<std::uint32_t>(dflash2_tap_layers.size()), tap_idx};
    launch(rt, pipes.get<scatter_tap>(), p, {rows * (H / 4u)}, tg256, threads, {mixed, taps}, false);
}

template<class StageFn>
void encode_fused_batch_b(Metal4Runtime& rt, const ModelCache& model_cache, const Sequence& seq,
                          const FusedDecodePlan& plan, BufferSlice engram_staged, DType engram_row_format,
                          std::uint32_t state_bank, std::uint32_t max_context, bool norm_topk,
                          bool interleaved_gate_up, bool include_qsa_topk, bool q4_kv, bool want_full_logits,
                          bool capture_dflash2, StageFn&& on_stage) {
    const auto& pipes = model_cache.pipes;
    // Layer 1 PLE (C6(a)): FP32-native Engram injection, emits fresh stream_sq[0] directly.
    const auto token_bytes = static_cast<std::uint32_t>(engram_staged.size_bytes);
    const auto pp = ple_params(1, token_bytes == page_bytes_per_token ? format::engram_page_bytes : token_bytes,
                               engram_row_format);
    const auto& ple_w = model_cache.ple;
    launch(rt, pipes.get<ple_unpack>(), pp, {ple_embed_dim}, tg128, threads, {engram_staged, plan.ple_embed});
    linear(rt, {1, ple_embed_dim, SH, 0}, plan.ple_embed, ple_w.key, plan.ple_keys, false);
    linear(rt, {1, ple_embed_dim, H, 0}, plan.ple_embed, ple_w.value, plan.ple_values, true);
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
        encode_fused_moe(rt, pipes, plan, layer.moe, norm_topk, interleaved_gate_up, true, 0u, true, on_stage);
    }

    // Final HC (reads sq[0], compute_injection=0).
    encode_fused_hc(rt, pipes, plan, model_cache.final_mix, false, 0u, on_stage);

    // Final LM Head (+ NaN-safe fused Argmax for greedy path, or full FP32 logits for public API).
    if (!want_full_logits) {
        launch(rt, pipes.get<lm_q4_g64_argmax>(), LmHeadParams{1, H, V, 0}, {FusedDecodePlan::lm_groups, 1},
               tg256, groups, {plan.mixed, model_cache.lm_head.slice, plan.lm_partial_vals,
                               plan.lm_partial_idxs, plan.lm_partial_has_nan});
        launch(rt, pipes.get<argmax2_safe>(), FusedDecodePlan::lm_groups, {1}, tg256, groups,
               {plan.lm_partial_vals, plan.lm_partial_idxs, plan.lm_partial_has_nan, plan.argmax_out}, false);
    } else {
        linear(rt, {1, H, V, 0}, plan.mixed, model_cache.lm_head, plan.full_logits, false);
    }
}

// Part C: Encode reusable 1-layer Qwen4 MTP draft step (M=1, with lossless shortlist or full 248K LM head).
void encode_mtp_draft_step(Metal4Runtime& rt, const ModelCache& model_cache, const MtpCache& mtp,
                           const Sequence& seq, const MtpPlan& plan, std::uint32_t max_context,
                           std::uint32_t shortlist_len, bool include_topk, bool q4_kv) {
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
    // 4. MTP Layer 0 MLP HC + MoE v2 (leaves mtp_hidden_out in plan.streams for MTP-2/3; accumulates sq[0]).
    encode_fused_hc(rt, pipes, plan, mtp.mlp_mix, true, 1u, no_stage);
    encode_fused_moe(rt, pipes, plan, mtp.moe, mtp.norm_topk, mtp.interleaved_gate_up, true, 0u, true, no_stage);
    // 5. MTP Final HC (compute_injection=0, reads plan.streams without mutating it -> plan.mixed [2048]).
    encode_fused_hc(rt, pipes, plan, mtp.final_mix, false, 0u, no_stage);
    // 6. Shared LM Head: fast lossless shortlist argmax (~0.14 ms @ 32K) or full 248K argmax (~0.97 ms).
    if (shortlist_len > 0 && shortlist_len < V) {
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

// Part C: Batched M=2..5 1x-weight-read target verification helpers (reusable ICB-compatible).
void encode_spec_hc(Metal4Runtime& rt, const PipelineCache& pipes, const SpecVerifyPlan& plan,
                    const MixerWeights& w, std::uint32_t M, bool injection, std::uint32_t sq_in_idx) {
    const HyperConnParams hp{M, H, S, R, rms_norm_eps, std::uint32_t(injection),
                             {hc_flag_stream_sq_norm | hc_flag_repacked_mix_up, 0}};
    const std::uint32_t projections = R + (injection ? S : 0u);
    launch(rt, pipes.get<hc_q4_down_fused_batch>(), hp, {ceil_div(projections, 2u)}, tg128, groups,
           {plan.streams, w.norm.slice, plan.stream_sq[sq_in_idx], w.down.slice,
            injection ? w.inject.slice : plan.dummy, plan.low, injection ? plan.inject : plan.dummy});
    launch(rt, pipes.get<hc_q4_up_repacked_batch>(), hp, {ceil_div(H, 16u)}, tg256, groups,
           {plan.streams, w.norm.slice, plan.stream_sq[sq_in_idx], plan.low, w.up_repacked,
            plan.stream_sq[sq_in_idx ^ 1u], plan.mixed});
}

void encode_spec_deltanet(Metal4Runtime& rt, const PipelineCache& pipes, const SpecVerifyPlan& plan,
                          const DeltaWeights& w, const LayerState& state, std::uint32_t M,
                          std::uint32_t state_bank, std::uint32_t sq_out_idx) {
    const auto dp = delta_params(M);
    constexpr std::uint32_t total_proj_rows = DQKV + DV + 2 * DH;
    launch(rt, pipes.get<dn_in_proj_conv_batch>(), dp, {ceil_div(total_proj_rows, 8u), 1}, tg128, groups,
           {plan.mixed, w.proj[0].slice, w.proj[1].slice, w.proj[2].slice, w.proj[3].slice,
            state.conv, state.conv_backup, w.conv.slice,
            state.verify_convolved, plan.dn_z, state.verify_a, state.verify_b, state.verify_qkv_raw});
    const auto s_in = state_bank == 0 ? state.recurrent : state.recurrent_alt;
    const auto s_out = state_bank == 0 ? state.recurrent_alt : state.recurrent;
    launch(rt, pipes.get<dn_regtiled_verify>(), dp, {DH, 1}, Grid{512}, groups,
           {state.verify_convolved, plan.dn_z, state.verify_a, state.verify_b,
            w.a_log.slice, w.dt_bias.slice, w.norm.slice, s_in, s_out, plan.dn_out_half});
    launch(rt, pipes.get<linear_q4_half_inject_sq_batch>(), LmHeadParams{M, DV, H, 0}, {ceil_div(H, 8u)}, tg128, groups,
           {plan.dn_out_half, w.out.slice, plan.inject, plan.streams, plan.stream_sq[sq_out_idx]});
}

void encode_spec_qsa(Metal4Runtime& rt, const PipelineCache& pipes, const SpecVerifyPlan& plan,
                     const QsaWeights& w, const LayerState& state, std::uint32_t M,
                     std::uint32_t max_context, std::uint32_t sq_out_idx, bool include_topk, bool q4_kv) {
    const QSAParams qp{1, M, 1, max_context, H, num_attention_heads, num_key_value_heads, head_dim, rotary_dim, 0,
                       rms_norm_eps, 1.0f / std::sqrt(static_cast<float>(head_dim))};
    constexpr std::uint32_t total_qsa_rows = 2 * Q + 2 * KV + indexer_qk_dim;
    launch(rt, pipes.get<qsa_qkv_idx_proj_batch>(), qp, {ceil_div(total_qsa_rows, 16u), 1}, tg128, groups,
           {plan.mixed, w.q.slice, w.k.slice, w.v.slice, w.index.slice,
            plan.qsa_qg, plan.qsa_k, plan.qsa_v, plan.qsa_iqk});
    launch(rt, q4_kv ? pipes.get<qsa_norm_rope_batch_q4kv>() : pipes.get<qsa_norm_rope_batch>(),
           plan.step_state, {19, 1}, tg256, groups,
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
    launch(rt, q4_kv ? pipes.get<qsa_sparse_flash_batch_q4kv>() : pipes.get<qsa_sparse_flash_batch>(),
           plan.step_state, {4, SpecVerifyPlan::qsa_partitions, M}, tg256, groups,
           {plan.qsa_query, state.keys, state.values, plan.qsa_selected, plan.qsa_partial_o, plan.qsa_partial_ml});
    const auto p_arg = constant(rt, SpecVerifyPlan::qsa_partitions);
    launch(rt, pipes.get<qsa_sparse_combine_batch>(), plan.step_state,
           {num_attention_heads, M, 1}, tg256, groups,
           {plan.qsa_partial_o, plan.qsa_partial_ml, plan.qsa_gate, plan.qsa_out_half, p_arg});
    launch(rt, pipes.get<linear_q4_half_inject_sq_batch>(), LmHeadParams{M, Q, H, 0}, {ceil_div(H, 8u)}, tg128, groups,
           {plan.qsa_out_half, w.out.slice, plan.inject, plan.streams, plan.stream_sq[sq_out_idx]});
}

void encode_spec_moe(Metal4Runtime& rt, const PipelineCache& pipes, const SpecVerifyPlan& plan,
                     const MoeWeights& w, std::uint32_t M, bool norm_topk, bool interleaved_gate_up,
                     bool accum_stream_sq, std::uint32_t sq_out_idx, bool barrier_after_down) {
    const MoEParams mp{M, H, E, TopK, I, SI, std::uint32_t(norm_topk), 0u};
    launch(rt, pipes.get<moe_router_proj_batch>(), mp, {ceil_div(E, 8u)}, tg128, groups,
           {plan.mixed, w.router.slice, plan.moe_logits});
    launch(rt, pipes.get<moe_dedup_plan>(), mp, {1}, tg256, groups,
           {plan.moe_logits, plan.moe_topk_idx, plan.moe_topk_w, plan.moe_unique_count,
            plan.moe_unique_ids, plan.moe_unique_mask, plan.moe_unique_slot_map, plan.moe_indirect_args});
    auto mp_gu = mp;
    if (interleaved_gate_up) mp_gu.reserved |= moe_flag_interleaved_gate_up;
    const auto& gu_pipe = w.q3 ? pipes.get<moe_q3_gu_dedup>() : pipes.get<moe_q4_gu_dedup>();
    launch(rt, gu_pipe, mp_gu,
           {ceil_div(std::max(I, SI), 16u), TopK * M + 1}, tg256, groups,
           {plan.mixed, plan.moe_unique_count, plan.moe_unique_ids, plan.moe_unique_mask,
            plan.moe_unique_slot_map, w.gate_up.slice, w.shared_gate.slice, w.shared_up.slice,
            w.shared_coeff.slice, plan.moe_inter, plan.moe_shared});
    auto mp_dr = mp;
    mp_dr.reserved = moe_flag_fuse_hc_inject | (accum_stream_sq ? moe_flag_accum_stream_sq : 0u);
    const auto& dr_pipe = w.q3 ? pipes.get<moe_q3_dr_dedup>() : pipes.get<moe_q4_dr_dedup>();
    launch(rt, dr_pipe, mp_dr, {ceil_div(H, 4u)}, Grid{64}, groups,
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
    const HyperConnParams hp0{M, H, S, R, rms_norm_eps, 1, {hc_flag_stream_sq_norm | hc_flag_repacked_mix_up, 0}};
    launch(rt, pipes.get<stream_sq_init>(), hp0, {S, M}, tg256, groups, {plan.streams, plan.stream_sq[0]});
    encode_spec_hc(rt, pipes, plan, layer0.attn_mix, M, true, 0u);
    encode_spec_deltanet(rt, pipes, plan, layer0.delta, state0, M, state_bank, 1u);
    encode_spec_hc(rt, pipes, plan, layer0.mlp_mix, M, true, 1u);
    encode_spec_moe(rt, pipes, plan, layer0.moe, M, norm_topk, interleaved_gate_up, false, 0u, false);
}

void encode_spec_batch_b(Metal4Runtime& rt, const ModelCache& model_cache, const Sequence& seq,
                         const SpecVerifyPlan& plan, BufferSlice engram_staged, DType engram_row_format,
                         std::uint32_t M, std::uint32_t state_bank, std::uint32_t max_context,
                         bool norm_topk, bool interleaved_gate_up, bool include_qsa_topk, bool q4_kv,
                         bool capture_dflash2) {
    const auto& pipes = model_cache.pipes;
    // Layer 1 PLE (1-based Layer 2): FP32-native batched Engram injection + history snapshot + stream_sq[0].
    const auto token_bytes = static_cast<std::uint32_t>(engram_staged.size_bytes / M);
    const auto pp = ple_params(M, token_bytes == page_bytes_per_token ? format::engram_page_bytes : token_bytes,
                               engram_row_format);
    const auto& ple_w = model_cache.ple;
    launch(rt, pipes.get<ple_unpack>(), pp, {M * ple_embed_dim}, tg128, threads, {engram_staged, plan.ple_embed});
    launch(rt, pipes.get<linear_q4_batch>(), LmHeadParams{M, ple_embed_dim, SH, 0}, {ceil_div(SH, 8u)}, tg128, groups,
           {plan.ple_embed, ple_w.key.slice, plan.ple_keys}, false);
    launch(rt, pipes.get<linear_q4_batch>(), LmHeadParams{M, ple_embed_dim, H, 0}, {ceil_div(H, 8u)}, tg128, groups,
           {plan.ple_embed, ple_w.value.slice, plan.ple_values}, true);
    launch(rt, pipes.get<ple_fp32_batch>(), pp, {S, 1}, tg256, groups,
           {plan.streams, plan.ple_keys, plan.ple_values, ple_w.norm_key.slice, ple_w.norm_query.slice,
            ple_w.norm_conv.slice, ple_w.conv.slice, seq.ple_history, seq.ple_history_backup, plan.stream_sq[0]});

    // Layers 1..39
    for (std::uint32_t l = 1; l < num_hidden_layers; ++l) {
        const auto& layer = model_cache.layers[l];
        const auto& state = seq.layers[l];
        encode_spec_hc(rt, pipes, plan, layer.attn_mix, M, true, 0u);
        if (capture_dflash2) {
            if (const int tap = dflash2_tap_index(l); tap >= 0) {
                encode_scatter_tap(rt, pipes, plan.mixed, plan.dflash2_taps, M, static_cast<std::uint32_t>(tap));
            }
        }
        if (layer_types[l] == LayerType::linear_attention) {
            encode_spec_deltanet(rt, pipes, plan, layer.delta, state, M, state_bank, 1u);
        } else {
            encode_spec_qsa(rt, pipes, plan, layer.qsa, state, M, max_context, 1u, include_qsa_topk, q4_kv);
        }
        encode_spec_hc(rt, pipes, plan, layer.mlp_mix, M, true, 1u);
        encode_spec_moe(rt, pipes, plan, layer.moe, M, norm_topk, interleaved_gate_up, true, 0u, true);
    }

    // Final HC (reads plan.streams -> writes plan.mixed; plan.streams retains verify_trunk_h[0..M-1] intact!).
    encode_spec_hc(rt, pipes, plan, model_cache.final_mix, M, false, 0u);

    // Batched 1x-weight-read 248K LM Head + NaN-safe Stage-2 Argmax -> plan.argmax_out [M, 2].
    launch(rt, pipes.get<lm_q4_g64_argmax_batch>(), LmHeadParams{M, H, V, 0}, {SpecVerifyPlan::lm_groups},
           tg256, groups, {plan.mixed, model_cache.lm_head.slice, plan.lm_partial_vals,
                           plan.lm_partial_idxs, plan.lm_partial_has_nan});
    launch(rt, pipes.get<argmax2_safe_batch>(), SpecVerifyPlan::lm_groups, {M}, tg256, groups,
           {plan.lm_partial_vals, plan.lm_partial_idxs, plan.lm_partial_has_nan, plan.argmax_out}, false);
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
    for (std::uint32_t l = 0; l < num_hidden_layers; ++l) {
        const auto& layer = model_cache.layers[l];
        const auto& state = seq.layers[l];
        if (layer_types[l] == LayerType::linear_attention) {
            const auto s_in = state_bank == 0 ? state.recurrent : state.recurrent_alt;
            const auto s_out = state_bank == 0 ? state.recurrent_alt : state.recurrent;
            launch(rt, pipes.get<dn_regtiled_commit>(), dp_buf, {DH, 1}, Grid{512}, groups,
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

// Part E: DFlash2 5-layer parallel block-drafting & sliding-window KV fill encoders.
void encode_df2_linear(Metal4Runtime& rt, const PipelineCache& pipes, bool is_q4,
                       std::uint32_t m, std::uint32_t n, std::uint32_t k,
                       BufferSlice in_s, BufferSlice w_s, BufferSlice out_s, bool barrier = true) {
    if (m > 8u && (k % 64u) == 0u && pipes.has_mpp) {
        if (is_q4) {
            launch(rt, pipes.get_mpp<df2_prefill_q4>(), DFlash2LinearParams{m, n, k, 0},
                   {ceil_div(n, 64u), ceil_div(m, 32u)}, tg128, groups, {in_s, w_s, out_s}, barrier);
        } else {
            launch(rt, pipes.get_mpp<df2_prefill_f16>(), DFlash2LinearParams{m, n, k, 0},
                   {ceil_div(n, 32u), ceil_div(m, 32u)}, tg128, groups, {in_s, w_s, out_s}, barrier);
        }
        return;
    }
    if (is_q4) {
        launch(rt, pipes.get_mpp<df2_lin_q4>(), DFlash2LinearParams{m, n, k, 0},
               {ceil_div(n, 16u), ceil_div(m, 8u)}, tg128, groups, {in_s, w_s, out_s}, barrier);
    } else {
        launch(rt, pipes.get<df2_lin_f16>(), DFlash2LinearParams{m, n, k, 0},
               {ceil_div(n, 16u), ceil_div(m, 8u)}, tg128, groups, {in_s, w_s, out_s}, barrier);
    }
}

void encode_dflash2_prefill_kv_chunk(Metal4Runtime& rt, const PipelineCache& pipes, const DFlash2Cache& df2,
                                     const Sequence& seq, BufferSlice taps_in, BufferSlice target_proj,
                                     BufferSlice k_ctx, BufferSlice v_ctx, std::uint32_t C,
                                     std::uint32_t ctx_start_pos, bool barrier_after) {
    if (!C) return;
    encode_df2_linear(rt, pipes, df2.is_q4, C, H, dflash2_fc_in_dim, taps_in, df2.fc.slice, target_proj, true);
    launch(rt, pipes.get<df2_rmsnorm>(), DFlash2NormParams{C, H, 0, 1e-6f}, {C}, tg256, groups,
           {target_proj, df2.hidden_norm.slice, target_proj});
    constexpr std::uint32_t kv_dim = dflash2_num_kv_heads * dflash2_head_dim;
    for (std::uint32_t l = 0; l < dflash2_num_layers; ++l) {
        const auto& L = df2.layers[l];
        encode_df2_linear(rt, pipes, df2.is_q4, C, kv_dim, H, target_proj, L.k_proj.slice, k_ctx, false);
        encode_df2_linear(rt, pipes, df2.is_q4, C, kv_dim, H, target_proj, L.v_proj.slice, v_ctx, true);
        const bool need_b = (l + 1 < dflash2_num_layers) || barrier_after;
        launch(rt, pipes.get<df2_kv_rope>(),
               DFlash2RopeCacheParams{C, dflash2_num_kv_heads, dflash2_head_dim, ctx_start_pos,
                                      dflash2_sliding_window, 1u, 1e-6f, 1e7f},
               {ceil_div(C * dflash2_num_kv_heads, 4u)}, tg128, groups,
               {k_ctx, v_ctx, L.k_norm.slice, seq.dflash2_k_cache[l], seq.dflash2_v_cache[l]}, need_b);
    }
}

void encode_dflash2_draft_step(Metal4Runtime& rt, const ModelCache& model_cache, const DFlash2Cache& df2,
                               const Sequence& seq, const DFlash2Plan& plan, BufferSlice ctx_taps,
                               std::uint32_t C, std::uint32_t Llen, std::uint32_t ctx_start_pos,
                               std::uint32_t shortlist_len) {
    const auto& pipes = model_cache.pipes;
    const std::uint32_t noise_start_pos = ctx_start_pos + C;
    const std::uint32_t k_drafts = Llen - 1u;
    const bool use_splitkv = (DFlash2Plan::splitkv_parts > 1u && noise_start_pos >= 128u);
    constexpr std::uint32_t kv_dim = dflash2_num_kv_heads * dflash2_head_dim;

    if (C > 0u) {
        encode_df2_linear(rt, pipes, df2.is_q4, C, H, dflash2_fc_in_dim, ctx_taps, df2.fc.slice, plan.target_proj, true);
        launch(rt, pipes.get<df2_rmsnorm>(), DFlash2NormParams{C, H, 0, 1e-6f}, {C}, tg256, groups,
               {plan.target_proj, df2.hidden_norm.slice, plan.target_proj});
    }

    for (std::uint32_t l = 0; l < dflash2_num_layers; ++l) {
        const auto& L = df2.layers[l];
        // Attention pre-norm + dynconv prepare
        launch(rt, pipes.get<df2_rmsnorm>(), DFlash2NormParams{Llen, H, 0, 1e-6f}, {Llen}, tg256, groups,
               {plan.h_buf, L.in_norm.slice, plan.h_norm});
        encode_df2_linear(rt, pipes, df2.is_q4, Llen, dflash2_conv_proj_out, H,
                          plan.h_norm, L.attn_kproj.slice, plan.dyn_buf, true);
        launch(rt, pipes.get<df2_dynconv>(), DFlash2DynConvParams{Llen, H, dflash2_conv_group_size, 0u},
               {2u, Llen}, tg256, groups, {plan.h_norm, plan.dyn_buf, L.attn_base.slice, plan.h_buf, plan.h_conv});

        // Q/K/V projections (independent -> single barrier after all!)
        encode_df2_linear(rt, pipes, df2.is_q4, Llen, H, H, plan.h_conv, L.q_proj.slice, plan.q_buf, false);
        if (C > 0u) {
            encode_df2_linear(rt, pipes, df2.is_q4, C, kv_dim, H, plan.target_proj, L.k_proj.slice, plan.k_ctx, false);
            encode_df2_linear(rt, pipes, df2.is_q4, C, kv_dim, H, plan.target_proj, L.v_proj.slice, plan.v_ctx, false);
        }
        encode_df2_linear(rt, pipes, df2.is_q4, Llen, kv_dim, H, plan.h_conv, L.k_proj.slice, plan.k_noise_f32, false);
        encode_df2_linear(rt, pipes, df2.is_q4, Llen, kv_dim, H, plan.h_conv, L.v_proj.slice, plan.v_noise_f32, true);

        // Q/K norm + RoPE + KV cache/noise write (independent -> 1 barrier!)
        launch(rt, pipes.get<df2_q_rope>(),
               DFlash2RopeCacheParams{Llen, dflash2_num_q_heads, dflash2_head_dim, noise_start_pos, 0u, 0u, 1e-6f, 1e7f},
               {ceil_div(Llen * dflash2_num_q_heads, 4u)}, tg128, groups,
               {plan.q_buf, L.q_norm.slice, plan.q_buf}, false);
        if (C > 0u) {
            launch(rt, pipes.get<df2_kv_rope>(),
                   DFlash2RopeCacheParams{C, dflash2_num_kv_heads, dflash2_head_dim, ctx_start_pos,
                                          dflash2_sliding_window, 1u, 1e-6f, 1e7f},
                   {ceil_div(C * dflash2_num_kv_heads, 4u)}, tg128, groups,
                   {plan.k_ctx, plan.v_ctx, L.k_norm.slice, seq.dflash2_k_cache[l], seq.dflash2_v_cache[l]}, false);
        }
        launch(rt, pipes.get<df2_kv_rope>(),
               DFlash2RopeCacheParams{Llen, dflash2_num_kv_heads, dflash2_head_dim, noise_start_pos, 0u, 0u, 1e-6f, 1e7f},
               {ceil_div(Llen * dflash2_num_kv_heads, 4u)}, tg128, groups,
               {plan.k_noise_f32, plan.v_noise_f32, L.k_norm.slice, plan.k_noise, plan.v_noise}, true);

        // Sliding-window causal GQA attention (Split-KV for noise_start_pos >= 128, single-dispatch for short ctx!)
        const DFlash2AttnParams ap{Llen, dflash2_num_q_heads, dflash2_num_kv_heads, dflash2_head_dim,
                                   noise_start_pos, dflash2_sliding_window, dflash2_sliding_window, 1u};
        if (use_splitkv) {
            launch(rt, pipes.get<df2_attn_splitkv>(), ap, {dflash2_num_kv_heads, ceil_div(Llen, 4u), DFlash2Plan::splitkv_parts},
                   tg256, groups,
                   {plan.q_buf, seq.dflash2_k_cache[l], seq.dflash2_v_cache[l], plan.k_noise, plan.v_noise,
                    plan.attn_partial_o, plan.attn_partial_ml}, true);
            const auto p_const = constant(rt, DFlash2Plan::splitkv_parts);
            launch(rt, pipes.get<df2_attn_combine>(), ap, {4u, Llen}, tg128, groups,
                   {plan.attn_partial_o, plan.attn_partial_ml, p_const, plan.attn_out}, true);
        } else {
            launch(rt, pipes.get<df2_attn>(), ap, {dflash2_num_kv_heads, Llen}, tg256, groups,
                   {plan.q_buf, seq.dflash2_k_cache[l], seq.dflash2_v_cache[l], plan.k_noise, plan.v_noise, plan.attn_out}, true);
        }

        // o_proj + attn dynconv finish + residual add
        encode_df2_linear(rt, pipes, df2.is_q4, Llen, H, H, plan.attn_out, L.o_proj.slice, plan.o_out, true);
        launch(rt, pipes.get<df2_dynconv>(),
               DFlash2DynConvParams{Llen, H, dflash2_conv_group_size, df2_conv_stage1 | df2_conv_add_residual},
               {2u, Llen}, tg256, groups, {plan.o_out, plan.dyn_buf, L.attn_base.slice, plan.h_buf, plan.h_buf});

        // MLP pre-norm + dynconv prepare
        launch(rt, pipes.get<df2_rmsnorm>(), DFlash2NormParams{Llen, H, 0, 1e-6f}, {Llen}, tg256, groups,
               {plan.h_buf, L.post_norm.slice, plan.h_norm});
        encode_df2_linear(rt, pipes, df2.is_q4, Llen, dflash2_conv_proj_out, H,
                          plan.h_norm, L.mlp_kproj.slice, plan.dyn_buf, true);
        launch(rt, pipes.get<df2_dynconv>(), DFlash2DynConvParams{Llen, H, dflash2_conv_group_size, 0u},
               {2u, Llen}, tg256, groups, {plan.h_norm, plan.dyn_buf, L.mlp_base.slice, plan.h_buf, plan.h_conv});

        // Fused SwiGLU gate+up + down + mlp dynconv finish + residual add
        if (df2.is_q4) {
            launch(rt, pipes.get_mpp<df2_mlp_q4>(), DFlash2LinearParams{Llen, dflash2_intermediate_size, H, 0},
                   {ceil_div(dflash2_intermediate_size, 32u), ceil_div(Llen, 8u)}, tg128, groups,
                   {plan.h_conv, L.gate_proj.slice, L.up_proj.slice, plan.mlp_inter});
        } else {
            launch(rt, pipes.get<df2_mlp_f16>(), DFlash2LinearParams{Llen, dflash2_intermediate_size, H, 0},
                   {ceil_div(dflash2_intermediate_size, 8u), ceil_div(Llen, 8u)}, tg128, groups,
                   {plan.h_conv, L.gate_proj.slice, L.up_proj.slice, plan.mlp_inter});
        }
        encode_df2_linear(rt, pipes, df2.is_q4, Llen, H, dflash2_intermediate_size,
                          plan.mlp_inter, L.down_proj.slice, plan.mlp_down, true);
        launch(rt, pipes.get<df2_dynconv>(),
               DFlash2DynConvParams{Llen, H, dflash2_conv_group_size, df2_conv_stage1 | df2_conv_add_residual},
               {2u, Llen}, tg256, groups, {plan.mlp_down, plan.dyn_buf, L.mlp_base.slice, plan.h_buf, plan.h_buf});
    }

    // Final norm -> parallel CandidateSelector hidden_projection & shared LM Head Top-16 (disjoint outputs -> 0 barrier between them!)
    launch(rt, pipes.get<df2_rmsnorm>(), DFlash2NormParams{Llen, H, 0, 1e-6f}, {Llen}, tg256, groups,
           {plan.h_buf, df2.norm.slice, plan.out_norm});
    launch(rt, pipes.get<df2_sel_proj>(), DFlash2LinearParams{k_drafts, dflash2_selector_rank, H, 1u},
           {ceil_div(dflash2_selector_rank, 16u), 1u}, tg128, groups,
           {plan.out_norm, df2.hidden_proj.slice, plan.proj_h}, false);
    const bool use_sl = (shortlist_len > 0u && shortlist_len < V);
    const std::uint32_t num_tgs = use_sl ? DFlash2Plan::topk_groups_shortlist : DFlash2Plan::topk_groups_full;
    const DFlash2TopKParams tp{k_drafts, H, V, 1u, use_sl ? shortlist_len : 0u, num_tgs, 0u, 0u};
    launch(rt, pipes.get<df2_topk16_s1>(), tp, {num_tgs}, tg256, groups,
           {plan.out_norm, model_cache.lm_head.slice, use_sl ? plan.shortlist_ids : plan.dummy,
            plan.topk_partial_vals, plan.topk_partial_ids}, true);
    launch(rt, pipes.get<df2_topk16_s2>(), tp, {k_drafts}, tg256, groups,
           {plan.topk_partial_vals, plan.topk_partial_ids, plan.topk_out_vals, plan.topk_out_ids}, false);
}

} // namespace

struct Qwen4Engine::Impl {
    explicit Impl(EngineOptions opts)
        : options(validated(std::move(opts))), rt(options.runtime), weights(rt),
          mtp_weights(rt, false, ResidencyGroup::mtp), shared_weights(rt, false, ResidencyGroup::shared),
          decode_work(rt, true), decode_staging(rt) {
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
    std::vector<BufferHandle> wrapped_weights;
    ModelCache model_cache{};
    MtpCache mtp_cache{};
    DFlash2Cache dflash2_cache{};
    std::unique_ptr<engram::EngramStreamer> streamer;
    BufferSlice engram_slot0{};
    EventHandle engram_event{};
    std::uint64_t engram_event_value = 0;
    std::unique_ptr<Sequence> sequence;
    std::array<PrefixCheckpoint, 2> prefix_checkpoints{};
    std::unique_ptr<FusedDecodePlan> fused_plan;
    std::unique_ptr<MtpPlan> mtp_plan;
    std::unique_ptr<DFlash2Plan> dflash2_plan;
    std::unique_ptr<SpecVerifyPlan> spec_plan;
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
        sequence.reset(); streamer.reset(); dflash2_cache = {}; mtp_cache = {}; model_cache = {};
        decode_staging.clear(); decode_work.clear();
        shared_weights.clear(); mtp_weights.clear(); weights.clear();
        while (!wrapped_weights.empty()) {
            rt.release_buffer(wrapped_weights.back());
            wrapped_weights.pop_back();
        }
        rt.commit_residency(false); // Retire removed allocations before a replacement checkpoint is allocated.
        last_unified_residency = rt.unified_residency();
        last_residency_base_bytes = rt.residency_bytes(ResidencyGroup::base);
        last_residency_mtp_bytes = rt.residency_bytes(ResidencyGroup::mtp);
        last_residency_shared_bytes = rt.residency_bytes(ResidencyGroup::shared);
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

    void ensure_dflash2_plan() {
        if (dflash2_plan || !dflash2_cache.loaded || !sequence) return;
        auto plan = std::make_unique<DFlash2Plan>(rt);
        auto& mem = plan->arena;
        constexpr std::uint64_t max_c = max_spec_m;
        constexpr std::uint64_t max_l = dflash2_block_size;
        constexpr std::uint64_t kv_dim = dflash2_num_kv_heads * dflash2_head_dim;
        constexpr std::uint64_t max_k_drafts = dflash2_block_size - 1u;
        plan->target_proj = mem.elements(max_c * H);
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
            dp.shortlist_ids = dp.arena.elements<std::uint32_t>(target);
            dp.shortlist_capacity = target;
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
        add_id(eos_token_id);
        add_id(248046u);
        if (sequence) {
            for (const TokenId tok : sequence->tokens) add_id(tok);
        }
        for (std::uint32_t id = 0; id < V && ids.size() < target; ++id) add_id(id);
        std::memcpy(mapped<std::uint32_t>(rt, dp.shortlist_ids), ids.data(), ids.size() * sizeof(std::uint32_t));
        dp.shortlist_len = target;
        dp.shortlist_valid = true;
    }

    std::optional<double> fill_dflash2_kv(BufferSlice taps_src, std::uint32_t count, std::uint32_t start_pos,
                                          bool src_in_mtp_group = false) {
        if (!dflash2_cache.loaded || !sequence || count == 0u) return 0.0;
        ensure_dflash2_plan();
        auto& s = *sequence;
        auto& dp = *dflash2_plan;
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

    std::optional<double> append_dflash2_pending_taps(BufferSlice taps_src, std::uint32_t count) {
        if (!dflash2_cache.loaded || !sequence || count == 0u) return 0.0;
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
            auto& mem = plan->arena;
            plan->step_state = mem.take(sizeof(DecodeStepState), "Spec DecodeStepState", true);
            plan->streams = mem.elements(std::uint64_t{max_spec_m} * SH);
            plan->mixed = mem.elements(std::uint64_t{max_spec_m} * H);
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
            plan->qsa_idx_scores = mem.elements(std::uint64_t{max_spec_m} * group_cap);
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
            spec_plan = std::move(plan);
        }
        rt.commit_residency(false);
        last_unified_residency = rt.unified_residency();
        last_residency_base_bytes = rt.residency_bytes(ResidencyGroup::base);
        last_residency_mtp_bytes = rt.residency_bytes(ResidencyGroup::mtp);
        last_residency_shared_bytes = rt.residency_bytes(ResidencyGroup::shared);
    }

    SpecVerifyPlan::BatchSlot& ensure_spec_batch_slot(std::uint32_t M, std::uint32_t bank, bool need_qsa_topk) {
        auto& plan = *spec_plan;
        auto& slot = plan.slots[M - 2][bank];
        const auto row_format = streamer ? streamer->header().row_format : DType::Q4_BLOCK32;
        if (!slot.bound_engram.buffer.id) {
            const auto bytes_tok = streamer ? streamer->staged_bytes() : std::uint64_t{page_bytes_per_token};
            if (streamer && engram_slot0.buffer.id && M <= options.engram.tokens_per_slot) {
                slot.bound_engram = BufferSlice{engram_slot0.buffer, 0, std::uint64_t{M} * bytes_tok};
            } else {
                slot.bound_engram = sub_slice(plan.engram_local, 0, std::uint64_t{M} * bytes_tok);
            }
        }
        try {
            if (!slot.batch_a.id) {
                rt.begin_reusable_batch("Qwen4 Spec Batch A (Layer 0)");
                encode_spec_batch_a(rt, model_cache, *sequence, plan, M, bank, norm_topk, interleaved_gate_up);
                slot.batch_a = rt.finish_reusable_batch();
            }
            if (!need_qsa_topk && !slot.batch_b.id) {
                rt.begin_reusable_batch("Qwen4 Spec Batch B (Layers 1..39 + LM)");
                encode_spec_batch_b(rt, model_cache, *sequence, plan, slot.bound_engram, row_format,
                                    M, bank, options.max_context_tokens, norm_topk, interleaved_gate_up, false,
                                    options.q4_kv_cache, dflash2_cache.loaded);
                slot.batch_b = rt.finish_reusable_batch();
            }
            if (need_qsa_topk && !slot.batch_b_long.id) {
                rt.begin_reusable_batch("Qwen4 Spec Batch B Long-Ctx (Layers 1..39 + LM)");
                encode_spec_batch_b(rt, model_cache, *sequence, plan, slot.bound_engram, row_format,
                                    M, bank, options.max_context_tokens, norm_topk, interleaved_gate_up, true,
                                    options.q4_kv_cache, dflash2_cache.loaded);
                slot.batch_b_long = rt.finish_reusable_batch();
            }
        } catch (...) {
            rt.cancel_batch();
            throw;
        }
        return slot;
    }

    // Monotonic capacities avoid moving GPU-resident KV between submissions.
    void reset() {
        spec_plan.reset();
        dflash2_plan.reset();
        mtp_plan.reset();
        fused_plan.reset();
        if (!loaded) { sequence.reset(); return; }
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
        last_unified_residency = rt.unified_residency();
        last_residency_base_bytes = rt.residency_bytes(ResidencyGroup::base);
        last_residency_mtp_bytes = rt.residency_bytes(ResidencyGroup::mtp);
        last_residency_shared_bytes = rt.residency_bytes(ResidencyGroup::shared);
    }

    DecodeResult forward_fused_q4_m1(TokenId token, bool greedy_only, StageProfile* profile);
    DecodeResult forward(std::span<const TokenId> input, bool logits, std::span<const TokenId> mtp_next_tokens = {},
                         Arena* shared_prefill_work = nullptr, engram::PrefetchTicket* pipelined_ticket = nullptr,
                         std::span<const TokenId> next_chunk_tokens = {},
                         std::uint32_t dflash2_keep_from = ~0u);
    SpeculativeStepResult decode_speculative_internal(
        TokenId current_token, const SpeculativeOptions& spec,
        TokenId* first_draft_out = nullptr, std::uint32_t* accepted_idx_out = nullptr);
    VerifyReport verify(const VerifyOptions& opts);
};

Qwen4Engine::Qwen4Engine(const EngineOptions& options) : impl_(std::make_unique<Impl>(options)) {}
Qwen4Engine::~Qwen4Engine() = default;

void Qwen4Engine::load_checkpoint(const CheckpointFiles& files) {
    auto& p = *impl_;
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

    // Account for P2.1 load-time repacked HC mix_up weights (81 base + 3 MTP).
    const std::uint64_t base_extra =
        types.at(std::string(hf_keys::lm_head)) == DType::Q4_G64 ? (2 * num_hidden_layers + 1) * hc_repacked_up_bytes : 0;
    const std::uint64_t mtp_extra = has_mtp ? 3 * hc_repacked_up_bytes : 0;
    const auto engram_stride = peek_engram_row_stride(files.engram);
    check_weight_budget(p.rt, base_bytes, p.options, engram_stride,
                        base_extra, has_mtp, (has_mtp || has_dflash2) ? (mtp_bytes + lm_head_bytes) : 0, mtp_extra,
                        has_dflash2, dflash2_layout.gpu_prefix_bytes);
    const bool use_unified = can_use_unified_residency(
        p.rt, base_bytes, p.options, engram_stride, base_extra, has_mtp, mtp_bytes, mtp_extra,
        has_dflash2, dflash2_layout.gpu_prefix_bytes);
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
                              p.streamer.get(), 0, host_hc_up);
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
                          df.file_bytes() - dflash2_layout.gpu_prefix_bytes, MADV_WILLNEED);
            }
            const auto df_buf = p.rt.wrap_shared_nocopy(df.address(0), dflash2_layout.gpu_prefix_bytes,
                                                        "dflash2_gpu_prefix", ResidencyGroup::mtp);
            p.wrapped_weights.push_back(df_buf);
            p.dflash2_cache.resolve(df, df_buf, dflash2_layout.gpu_prefix_bytes, dflash2_layout.is_q4);
            write_embed_row(p.model_cache, dflash2_mask_token_id, p.dflash2_cache.mask_embed.data());
        }

        p.loaded = true;
        p.reset();
    } catch (...) { p.unload(); throw; }
}

void Qwen4Engine::load_synthetic(const SyntheticOptions& options) {
    auto& p = *impl_;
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

bool Qwen4Engine::mtp_available() const noexcept { return impl_->loaded && impl_->mtp_cache.loaded; }
bool Qwen4Engine::dflash2_available() const noexcept { return impl_->loaded && impl_->dflash2_cache.loaded; }
void Qwen4Engine::reset_sequence() { impl_->reset(); }

DecodeResult Qwen4Engine::decode_step(TokenId token) {
    return impl_->forward(std::span(&token, 1), true);
}

MtpStepResult Qwen4Engine::decode_mtp_step(TokenId token) {
    auto& p = *impl_;
    if (!p.loaded || !p.mtp_cache.loaded)
        throw std::logic_error("MTP unavailable: load an MTP checkpoint via CheckpointFiles::mtp_q4m5");
    TokenId draft_tok = 0;
    std::uint32_t accepted_idx = 0;
    const auto spec_res = p.decode_speculative_internal(
        token, SpeculativeOptions{SpeculativeMode::mtp, 1u, 0u}, &draft_tok, &accepted_idx);
    MtpStepResult out{};
    out.draft_token = draft_tok;
    out.draft_accepted = spec_res.accepted_count > 0;
    out.base.greedy_token = spec_res.tokens.back();
    out.base.context_tokens = static_cast<std::uint32_t>(p.sequence->tokens.size());
    out.base.wall_ms = spec_res.wall_ms;
    out.base.gpu_ms = spec_res.gpu_ms;
    // Populate full vocab_size logits for the final committed row to satisfy DecodeResult's public contract.
    if (p.spec_plan && spec_res.draft_count > 0) {
        auto& sp = *p.spec_plan;
        if (!sp.full_logits.buffer.id) sp.full_logits = sp.arena.elements(V);
        Batch batch(p.rt, "MTP step full logits");
        linear(p.rt, {1, H, V, accepted_idx}, sp.mixed, p.model_cache.lm_head, sp.full_logits, false);
        const auto lt = batch.finish();
        if (lt.gpu_ms && out.base.gpu_ms) *out.base.gpu_ms += *lt.gpu_ms;
        const auto* data = mapped<float>(p.rt, sp.full_logits);
        out.base.logits.assign(data, data + V);
    } else if (p.fused_plan && p.fused_plan->full_logits.buffer.id) {
        const auto* data = mapped<float>(p.rt, p.fused_plan->full_logits);
        out.base.logits.assign(data, data + V);
    }
    return out;
}

SpeculativeStepResult Qwen4Engine::decode_speculative_step(TokenId current_token, const SpeculativeOptions& spec) {
    return impl_->decode_speculative_internal(current_token, spec);
}

DecodeResult Qwen4Engine::prefill(std::span<const TokenId> tokens) {
    auto& p = *impl_;
    if (!p.loaded) throw std::logic_error("no weights loaded");
    if (tokens.empty() || tokens.size() > p.options.max_context_tokens ||
        std::ranges::any_of(tokens, [](TokenId t) { return t >= V; }))
        throw std::invalid_argument("prompt must contain 1..max_context_tokens valid text token IDs");
    const auto start = Clock::now();
    p.reset();
    DecodeResult result{};
    std::optional<double> total_gpu = 0.0;
    const std::uint32_t prompt_len = static_cast<std::uint32_t>(tokens.size());
    const std::uint32_t df2_keep_from = p.dflash2_cache.loaded
        ? (prompt_len > (dflash2_sliding_window - 1u) ? (prompt_len - (dflash2_sliding_window - 1u)) : 0u)
        : ~0u;
    {
        Arena prefill_work(p.rt);
        TicketLease next_lease{p.streamer.get()};
        std::size_t chunk_start = 0;
        while (chunk_start < tokens.size()) {
            const auto n = std::min<std::size_t>(tokens.size() - chunk_start, p.options.prefill_chunk_tokens);
            const auto sync_n = (p.mtp_cache.loaded && chunk_start + 1 < tokens.size())
                ? std::min<std::size_t>(n, tokens.size() - 1 - chunk_start) : 0;
            const auto mtp_next = sync_n > 0 ? tokens.subspan(chunk_start + 1, sync_n) : std::span<const TokenId>{};
            const auto next_start = chunk_start + n;
            const auto next_n = next_start < tokens.size()
                ? std::min<std::size_t>(tokens.size() - next_start, p.options.prefill_chunk_tokens) : 0;
            const auto next_chunk = next_n > 0 ? tokens.subspan(next_start, next_n) : std::span<const TokenId>{};
            result = p.forward(tokens.subspan(chunk_start, n), next_start == tokens.size(), mtp_next,
                               &prefill_work, &next_lease.ticket, next_chunk, df2_keep_from);
            if (total_gpu && result.gpu_ms) *total_gpu += *result.gpu_ms;
            else total_gpu.reset();
            chunk_start = next_start;
        }
    }
    if (p.mtp_plan) p.mtp_plan->shortlist_valid = false;
    if (p.dflash2_plan) p.dflash2_plan->shortlist_valid = false;
    // Retire transient prefill_work allocations from the residency set before decode/spec_state.
    p.rt.commit_residency(false);
    result.wall_ms = ms_since(start);
    result.gpu_ms = total_gpu;
    return result;
}

DecodeResult Qwen4Engine::prefill_continue(std::span<const TokenId> tokens) {
    auto& p = *impl_;
    if (!p.loaded || !p.sequence || !p.sequence->valid)
        throw std::logic_error("no active sequence for prefill_continue");
    if (tokens.empty() || p.sequence->tokens.size() + tokens.size() > p.options.max_context_tokens ||
        std::ranges::any_of(tokens, [](TokenId t) { return t >= V; }))
        throw std::invalid_argument("prefill_continue tokens invalid or exceed max_context_tokens");
    const auto start = Clock::now();
    DecodeResult result{};
    std::optional<double> total_gpu = 0.0;
    const std::uint32_t old_len = static_cast<std::uint32_t>(p.sequence->tokens.size());
    const std::uint32_t final_len = old_len + static_cast<std::uint32_t>(tokens.size());
    const std::uint32_t df2_keep_from = p.dflash2_cache.loaded
        ? (final_len > (dflash2_sliding_window - 1u) ? (final_len - (dflash2_sliding_window - 1u)) : 0u)
        : ~0u;
    // Flush any pending DFlash2 target taps from earlier decode steps into the sliding KV ring before appending.
    if (p.dflash2_cache.loaded && p.sequence->dflash2_pending_count > 0u) {
        auto& s = *p.sequence;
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
        std::size_t chunk_start = 0;
        while (chunk_start < tokens.size()) {
            const auto n = std::min<std::size_t>(tokens.size() - chunk_start, p.options.prefill_chunk_tokens);
            const auto sync_n = (p.mtp_cache.loaded && chunk_start + 1 < tokens.size())
                ? std::min<std::size_t>(n, tokens.size() - 1 - chunk_start) : 0;
            const auto mtp_next = sync_n > 0 ? tokens.subspan(chunk_start + 1, sync_n) : std::span<const TokenId>{};
            const auto next_start = chunk_start + n;
            const auto next_n = next_start < tokens.size()
                ? std::min<std::size_t>(tokens.size() - next_start, p.options.prefill_chunk_tokens) : 0;
            const auto next_chunk = next_n > 0 ? tokens.subspan(next_start, next_n) : std::span<const TokenId>{};
            result = p.forward(tokens.subspan(chunk_start, n), next_start == tokens.size(), mtp_next,
                               &prefill_work, &next_lease.ticket, next_chunk, df2_keep_from);
            if (total_gpu && result.gpu_ms) *total_gpu += *result.gpu_ms;
            else total_gpu.reset();
            chunk_start = next_start;
        }
    }
    if (p.mtp_plan) p.mtp_plan->shortlist_valid = false;
    if (p.dflash2_plan) p.dflash2_plan->shortlist_valid = false;
    p.rt.commit_residency(false);
    result.wall_ms = ms_since(start);
    result.gpu_ms = total_gpu;
    return result;
}

void Qwen4Engine::save_prefix_checkpoint(std::uint32_t slot) {
    auto& p = *impl_;
    if (slot >= p.prefix_checkpoints.size()) throw std::out_of_range("invalid prefix checkpoint slot");
    if (!p.loaded || !p.sequence || !p.sequence->valid || p.sequence->tokens.empty())
        throw std::logic_error("no active sequence to checkpoint");
    auto& s = *p.sequence;
    auto& cp = p.prefix_checkpoints[slot];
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
        copy_out(s.dflash2_pending_taps);
        cp.dflash2_kv_pos = s.dflash2_kv_pos;
        cp.dflash2_pending_count = s.dflash2_pending_count;
        cp.has_dflash2_state = true;
    } else {
        cp.dflash2_kv_pos = 0;
        cp.dflash2_pending_count = 0;
        cp.has_dflash2_state = false;
    }
    cp.tokens = s.tokens;
    cp.valid = true;
}

std::size_t Qwen4Engine::restore_prefix_checkpoint(std::span<const TokenId> tokens, std::uint32_t slot) {
    auto& p = *impl_;
    if (slot >= p.prefix_checkpoints.size()) return 0;
    const auto& cp = p.prefix_checkpoints[slot];
    if (!p.loaded || !p.sequence || !cp.valid || cp.tokens.empty() || tokens.size() <= cp.tokens.size())
        return 0;
    if (cp.has_mtp_state != p.mtp_cache.loaded) return 0;
    if (cp.has_dflash2_state != p.dflash2_cache.loaded) return 0;
    if (!std::equal(cp.tokens.begin(), cp.tokens.end(), tokens.begin())) return 0;
    auto& s = *p.sequence;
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
    if (p.dflash2_plan) p.dflash2_plan->shortlist_valid = false;
    s.tokens = cp.tokens;
    s.valid = true;
    return cp.tokens.size();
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
    eng_wait_ms = 0;
    DecodeResult result{};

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
        const auto active_batch_b = need_qsa_topk ? plan.batch_b_long[bank] : plan.batch_b[bank];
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
        // C6(b): NaN-safe GPU argmax check.
        const auto* out = mapped<const std::uint32_t>(rt, plan.argmax_out);
        if (out[1] != 0u) throw std::runtime_error("nonfinite model logits");
        if (out[0] >= V) throw std::runtime_error("GPU argmax returned no valid token");
        result.greedy_token = out[0];
        last_reusable_timing = {true, timing_a.gpu_ms, timing_b.gpu_ms};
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
        const auto row_format = streamer ? streamer->header().row_format : DType::Q4_BLOCK32;
        Batch batch(rt, profile ? "Qwen4 fused profile" : "Qwen4 fused decode");
        auto stage = [&](Stage id) {
            if (!profile) return;
            s.valid = false;
            profile->record(id, batch.finish());
            rt.begin_batch("Qwen4 profile stage");
        };
        encode_fused_batch_a(rt, model_cache, s, plan, bank, norm_topk, interleaved_gate_up, !profile, stage);
        encode_fused_batch_b(rt, model_cache, s, plan, engram_staged, row_format, bank,
                             options.max_context_tokens, norm_topk, interleaved_gate_up, need_qsa_topk,
                             options.q4_kv_cache, want_full_logits, dflash2_cache.loaded, stage);
        s.valid = false;
        const auto timing = batch.finish();
        if (profile) profile->record(Stage::lm, timing);
        if (want_full_logits) {
            const auto* data = mapped<float>(rt, plan.full_logits);
            result.logits.assign(data, data + V);
            if (!std::ranges::all_of(result.logits, [](float x) { return std::isfinite(x); }))
                throw std::runtime_error("nonfinite model logits");
            result.greedy_token = static_cast<TokenId>(std::ranges::max_element(result.logits) - result.logits.begin());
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
                                        std::uint32_t dflash2_keep_from) {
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
    eng_wait_ms = 0;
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
        } else if (!profile) {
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
    const auto logits = want_logits ? work.elements(V) : dummy;
    std::optional<ArgmaxWork> argmax;
    if (want_logits && lm_type == DType::Q4_G64) argmax.emplace(work);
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
                const auto embeddings = work.elements(t * ple_embed_dim);
                const auto keys = work.elements(t * SH), values = work.elements(t * H);
                const auto ple_sq = work.elements(t * S);
                launch(rt, pipes.get<ple_unpack>(), pp, {t * ple_embed_dim}, tg128, threads, {staged, embeddings});
                if (mpp.enabled && w.key.type == DType::Q4_G64 && w.value.type == DType::Q4_G64) {
                    const auto emb_half = cast_to_half_mpp(rt, pipes, mpp, t, ple_embed_dim, embeddings, 0, true);
                    linear_prefill_mpp(rt, pipes, mpp, {t, ple_embed_dim, SH, 0}, embeddings, w.key, keys, false, emb_half);
                    linear_prefill_mpp(rt, pipes, mpp, {t, ple_embed_dim, H, 0}, embeddings, w.value, values, true, emb_half);
                } else {
                    linear(rt, {t, ple_embed_dim, SH, 0}, embeddings, w.key, keys, false);
                    linear(rt, {t, ple_embed_dim, H, 0}, embeddings, w.value, values);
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
    }
    if (want_logits) {
        mix(model_cache.final_mix, false);
        stage(Stage::final_hc);
        linear(rt, {1, H, V, t - 1}, mixed, model_cache.lm_head, logits, argmax.has_value());
        if (argmax) argmax->run(rt, pipes, V, logits);
    }
    if (copy_staged) {
        const auto wait_start = Clock::now();
        const auto rows_ready = streamer->wait(lease.ticket).slice;
        eng_wait_ms += ms_since(wait_start);
        const auto bytes = rt.map_shared(rows_ready);
        std::memcpy(rt.map_shared(staged).data(), bytes.data(), bytes.size());
        streamer->release(lease.ticket);
        lease.ticket = {};
    }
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
    if (greedy_only && argmax) {
        result.greedy_token = *mapped<TokenId>(rt, argmax->token);
        if (result.greedy_token >= V) throw std::runtime_error("GPU argmax returned no valid token");
    } else if (want_logits) {
        const auto* data = mapped<float>(rt, logits);
        result.logits.assign(data, data + V);
        if (!std::ranges::all_of(result.logits, [](float x) { return std::isfinite(x); }))
            throw std::runtime_error("nonfinite model logits");
        result.greedy_token = argmax ? *mapped<TokenId>(rt, argmax->token) :
            static_cast<TokenId>(std::ranges::max_element(result.logits) - result.logits.begin());
    }
    s.tokens.insert(s.tokens.end(), input.begin(), input.end());
    s.valid = true;
    result.context_tokens = end;
    result.gpu_ms = timing.gpu_ms;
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

SpeculativeStepResult Qwen4Engine::Impl::decode_speculative_internal(
    TokenId current_token, const SpeculativeOptions& spec,
    TokenId* first_draft_out, std::uint32_t* accepted_idx_out) {
    if (!sequence || !sequence->valid) throw std::logic_error("no usable sequence; load weights or reset");
    auto& s = *sequence;
    if (current_token >= V || s.tokens.size() >= options.max_context_tokens)
        throw std::invalid_argument("invalid token ID or context limit exceeded");
    if (spec.mode == SpeculativeMode::mtp && !mtp_cache.loaded)
        throw std::logic_error("MTP unavailable: load an MTP checkpoint via CheckpointFiles::mtp_q4m5");
    if (spec.mode == SpeculativeMode::mtp && !model_cache.all_q4)
        throw std::logic_error("MTP speculative decode requires a Q4_G64 dense (Q4_G128 or Q3_G64 expert) base checkpoint");
    if (spec.mode == SpeculativeMode::dflash2 && !dflash2_cache.loaded)
        throw std::logic_error("DFlash2 unavailable: load a DFlash2 checkpoint via CheckpointFiles::dflash2_q4m5 or --dflash2");
    if (spec.mode == SpeculativeMode::dflash2 && !model_cache.all_q4)
        throw std::logic_error("DFlash2 speculative decode requires a Q4_G64 dense (Q4_G128 or Q3_G64 expert) base checkpoint");

    const auto step_start = Clock::now();
    const auto pos = static_cast<std::uint32_t>(s.tokens.size());
    const std::uint32_t max_extra = options.max_context_tokens - pos - 1;
    std::uint32_t K = 0;
    if (spec.mode != SpeculativeMode::none && model_cache.all_q4 && max_extra > 0) {
        K = std::min(std::clamp(spec.draft_tokens, 1u, max_spec_m - 1), max_extra);
    }

    // 1. Draft stage (CPU n-gram suffix match or GPU 1-layer MTP with lossless shortlist).
    const auto draft_start = Clock::now();
    double draft_gpu_ms = 0.0;
    std::vector<TokenId> drafts;
    drafts.reserve(K);

    if (K > 0 && spec.mode == SpeculativeMode::ngram) {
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
    } else if (K > 0 && spec.mode == SpeculativeMode::mtp) {
        if (pos == 0 || !s.has_last_trunk_h || s.mtp_pos != pos - 1)
            throw std::logic_error("prefill must populate sequence state before MTP speculative decode");
        ensure_mtp_shortlist(spec.shortlist_size);
        auto& mp = *mtp_plan;
        std::array<std::byte, indexer_compress_ratio * qsa_raw_slot_bytes> mtp_ring_saved{};
        s.valid = false;
        for (std::uint32_t k = 0; k < K; ++k) {
            const std::uint32_t mtp_p = pos - 1 + k;
            const auto mtp_st = make_decode_step_state(mtp_p, options.max_context_tokens, 1);
            *mapped<DecodeStepState>(rt, mp.step_state) = mtp_st;
            const bool need_topk = mtp_st.use_identity_mask == 0;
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
            const TokenId in_tok = (k == 0) ? current_token : drafts[k - 1];
            write_embed_row(model_cache, in_tok, mapped<float>(rt, mp.embed_in));
            const float* h_src = (k == 0) ? mapped<const float>(rt, s.last_trunk_h)
                                          : mapped<const float>(rt, mp.streams);
            std::memcpy(mapped<float>(rt, mp.h_in), h_src, SH * sizeof(float));

            const auto timing = rt.wait(rt.submit_reusable(mp.draft_batch));
            if (timing.gpu_ms) draft_gpu_ms += *timing.gpu_ms;

            const auto* out = mapped<const std::uint32_t>(rt, mp.argmax_out);
            if (out[1] != 0u) throw std::runtime_error("nonfinite MTP draft logits");
            if (out[0] >= V) throw std::runtime_error("MTP argmax returned no valid token");
            drafts.push_back(out[0]);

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
            Batch draft_batch(rt, "Qwen4 DFlash2 Draft (5-layer + Top-16)", ResidencyGroup::mtp);
            encode_dflash2_draft_step(rt, model_cache, dflash2_cache, s, dp,
                                      s.dflash2_pending_taps, C, Llen, ctx_start_pos, dp.shortlist_len);
            const auto dt = draft_batch.finish();
            if (dt.gpu_ms) draft_gpu_ms += *dt.gpu_ms;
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
        dflash2_cpu_candidate_select(dflash2_cache.pred_cb_cpu, dflash2_cache.succ_cb_cpu,
                                     proj_h, topk_vals, topk_ids, current_token, K, drafts.data());
        for (const TokenId d : drafts) {
            if (d >= V) throw std::runtime_error("DFlash2 CandidateSelector returned invalid token ID");
        }
    }
    const double draft_ms = ms_since(draft_start);
    if (first_draft_out && !drafts.empty()) *first_draft_out = drafts[0];

    // Zero-penalty M=1 fast-path fallback when no drafts are proposed (or mode==none / context limit).
    if (drafts.empty()) {
        if (model_cache.all_q4 && (!fused_plan || !fused_plan->valid)) build_fused_plan();
        const DecodeResult r = (model_cache.all_q4 && fused_plan && fused_plan->valid)
            ? forward_fused_q4_m1(current_token, true, nullptr)
            : forward(std::span(&current_token, 1), true);
        if (accepted_idx_out) *accepted_idx_out = 0;
        SpeculativeStepResult res{};
        res.tokens.push_back(r.greedy_token);
        res.draft_count = 0;
        res.accepted_count = 0;
        res.draft_ms = draft_ms;
        res.verify_ms = r.wall_ms;
        res.wall_ms = ms_since(step_start);
        res.gpu_ms = draft_gpu_ms + r.gpu_ms.value_or(0.0);
        res.engram_stall_ms = eng_wait_ms;
        return res;
    }

    // 2. Batched M = 1 + drafts.size() (2 <= M <= 5) 1x-weight-read exact target verification.
    const auto verify_start = Clock::now();
    const auto M = static_cast<std::uint32_t>(1 + drafts.size());
    const auto end_pos = pos + M;
    if (end_pos > s.tokens.capacity()) s.tokens.reserve(std::min<std::size_t>(options.max_context_tokens,
        std::max<std::size_t>(end_pos, s.tokens.capacity() * 2)));

    const auto t_spec0 = Clock::now();
    ensure_spec_state();
    const double spec_state_ms = ms_since(t_spec0);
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
    const bool need_qsa_topk = step_st.use_identity_mask == 0;
    const auto bank = s.state_bank;
    const auto t_slot0 = Clock::now();
    auto& slot = ensure_spec_batch_slot(M, bank, need_qsa_topk);
    const double slot_ms = ms_since(t_slot0);
    const auto active_batch_b = need_qsa_topk ? slot.batch_b_long : slot.batch_b;

    TicketLease lease{streamer.get()};
    eng_wait_ms = 0;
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
    Submission sub_a{}, sub_b{};
    Timing timing_a{}, timing_b{};
    try {
        sub_a = rt.submit_reusable(slot.batch_a);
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
        const auto wait_start = Clock::now();
        (void)streamer->wait(lease.ticket);
        eng_wait_ms += ms_since(wait_start);
    }

    double verify_gpu_ms = 0.0;
    if (timing_a.gpu_ms && timing_b.gpu_ms) verify_gpu_ms = *timing_a.gpu_ms + *timing_b.gpu_ms;

    // 3. Exact lossless greedy acceptance against full 248K target argmax.
    std::array<TokenId, max_spec_m> pred{};
    const auto* argmax_out = mapped<const std::uint32_t>(rt, sp.argmax_out);
    for (std::uint32_t m = 0; m < M; ++m) {
        if (argmax_out[2 * m + 1] != 0u) throw std::runtime_error("nonfinite target verification logits");
        if (argmax_out[2 * m] >= V) throw std::runtime_error("GPU verify argmax returned no valid token");
        pred[m] = argmax_out[2 * m];
    }

    std::uint32_t accepted = 0;
    while (accepted < drafts.size() && pred[accepted] == drafts[accepted]) ++accepted;
    const std::uint32_t committed = accepted + 1; // 1..M
    if (accepted_idx_out) *accepted_idx_out = accepted;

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
    double rb_wall_ms = 0.0, sync_wall_ms = 0.0;
    if (need_rollback && need_sync && rt.unified_residency()) {
        const auto t_rb = Clock::now();
        prepare_mtp_sync();
        Batch combined(rt, "Speculative rollback + MTP KV sync", ResidencyGroup::base);
        encode_spec_rollback(rt, model_cache, s, pos, M, committed, options.max_context_tokens, bank);
        encode_mtp_sync();
        const auto comb_timing = combined.finish();
        rb_wall_ms = ms_since(t_rb);
        if (comb_timing.gpu_ms) verify_gpu_ms += *comb_timing.gpu_ms;
    } else {
        if (need_rollback) {
            const auto t_rb = Clock::now();
            Batch rb(rt, "Speculative rollback", ResidencyGroup::base);
            encode_spec_rollback(rt, model_cache, s, pos, M, committed, options.max_context_tokens, bank);
            const auto rb_timing = rb.finish();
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
                  << " ver_sub_w=" << (timing_a.host_encode_ms + timing_b.host_encode_ms + timing_b.host_submit_to_feedback_ms)
                  << " ver_g=" << (timing_a.gpu_ms.value_or(0.0) + timing_b.gpu_ms.value_or(0.0))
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
    if (dflash2_cache.loaded) {
        const auto df2_gpu = append_dflash2_pending_taps(sp.dflash2_taps, committed);
        if (df2_gpu) verify_gpu_ms += *df2_gpu;
    }
    s.tokens.insert(s.tokens.end(), cand.begin(), cand.begin() + committed);
    s.valid = true;

    const double verify_ms = ms_since(verify_start);
    SpeculativeStepResult res{};
    res.tokens.reserve(committed);
    for (std::uint32_t i = 0; i < accepted; ++i) res.tokens.push_back(drafts[i]);
    res.tokens.push_back(pred[accepted]);
    res.draft_count = static_cast<std::uint32_t>(drafts.size());
    res.accepted_count = accepted;
    res.draft_ms = draft_ms;
    res.verify_ms = verify_ms;
    res.wall_ms = ms_since(step_start);
    res.gpu_ms = draft_gpu_ms + verify_gpu_ms;
    res.engram_stall_ms = eng_wait_ms;
    return res;
}

VerifyReport Qwen4Engine::verify_all(const VerifyOptions& options) { return impl_->verify(options); }

namespace {

struct TensorViews {
    Metal4Runtime& rt;
    TensorHandle a{}, b{};
    ~TensorViews() {
        for (auto h : {b, a}) if (h.id) { try { rt.release_tensor(h); } catch (...) {} }
    }
};

struct MatmulWork {
    Arena mem;
    TensorViews views;
    const std::uint32_t m, n, k, b_stride;
    const bool int4;
    BufferSlice a, b, scales{}, c;
    std::vector<float> reference_a, reference_b;

    MatmulWork(Metal4Runtime& rt, std::uint32_t m_, std::uint32_t n_, std::uint32_t k_,
               bool quantized, std::uint64_t seed, bool reference)
        : mem(rt), views{rt}, m(m_), n(n_), k(k_), b_stride(quantized ? 256 * ceil_div(k, 256) : k), int4(quantized) {
        if (k % 32 || !m || !n) throw std::invalid_argument("matmul benchmark requires positive dims and K % 32 == 0");
        Random rng{seed};
        a = mem.elements<Half>(std::uint64_t{m} * k);
        b = int4 ? mem.take(std::uint64_t{n} * b_stride / 2, "MPP int4 tensor data", true)
                 : mem.elements<Half>(std::uint64_t{n} * k);
        c = mem.elements(std::uint64_t{m} * n);
        auto* xa = mapped<Half>(rt, a);
        for (std::uint64_t i = 0; i < std::uint64_t{m} * k; ++i) xa[i] = static_cast<Half>(rng.symmetric() * 0.25f);
        if (reference) {
            reference_a.assign(xa, xa + std::uint64_t{m} * k);
            reference_b.resize(std::uint64_t{n} * k);
        }
        if (!int4) {
            auto* xb = mapped<Half>(rt, b);
            for (std::uint64_t i = 0; i < std::uint64_t{n} * k; ++i) xb[i] = static_cast<Half>(rng.symmetric() * 0.25f);
            if (reference) reference_b.assign(xb, xb + std::uint64_t{n} * k);
        } else {
            scales = mem.elements<Half>(std::uint64_t{n} * (k / 32));
            auto* qs = mapped<Half>(rt, scales);
            auto* packed = mapped<std::uint8_t>(rt, b);
            for (std::uint32_t j = 0; j < n; ++j) {
                for (std::uint32_t l = 0; l < k; l += 2) {
                    const std::uint64_t si = std::uint64_t{j} * (k / 32) + l / 32;
                    if (!(l % 32)) qs[si] = static_cast<Half>(0.015625f * (1 + rng.next() % 3));
                    const auto nibble = static_cast<std::uint8_t>(rng.next());
                    packed[(std::uint64_t{j} * b_stride + l) / 2] = nibble;
                    if (reference) {
                        const auto dequant = [&](int q) { return float((q ^ 8) - 8) * float(qs[si]); };
                        reference_b[std::uint64_t{j} * k + l] = dequant(nibble & 15);
                        reference_b[std::uint64_t{j} * k + l + 1] = dequant(nibble >> 4);
                    }
                }
            }
            views.a = rt.make_tensor_view(a, {TensorElement::fp16, {k, m}, {1, k}});
            views.b = rt.make_tensor_view(b, {TensorElement::int4, {k, n}, {1, b_stride}});
        }
    }
    void encode(bool accumulate = false) {
        auto& rt = mem.rt;
        const MatMul2dParams params{m, n, k, matmul_transpose_b | (accumulate ? matmul_accumulate : 0u),
                                    k, b_stride, n, 0};
        const Grid grid{ceil_div(n, 32), ceil_div(m, 32)};
        if (!int4) {
            launch(rt, mm_half, params, grid, tg128, groups, {a, b, c});
        } else {
            const std::array buffers{BufferBinding{0, constant(rt, params)}, BufferBinding{3, scales}, BufferBinding{4, c}};
            const std::array tensors{TensorBinding{1, views.a}, TensorBinding{2, views.b}};
            rt.dispatch({rt.pipeline(mm_int4).handle, grid, tg128, groups, buffers, tensors});
            rt.barrier();
        }
    }
};

std::uint64_t bytes_for_weights(SyntheticMode mode) {
    std::map<std::string, std::uint64_t> sizes;
    for (const auto& w : weight_specs())
        sizes.try_emplace(synthetic_key(w, mode), encoded_bytes(w.shape, w.expert ? DType::Q4_BLOCK32 : DType::FP16));
    std::uint64_t total = 0;
    for (const auto& [key, size] : sizes) total += size;
    return total;
}

void memory_stats(std::ostream& out, std::string_view separator = " ") {
    @autoreleasepool {
        const id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        rusage usage{};
        if (getrusage(RUSAGE_SELF, &usage) != 0) throw std::runtime_error("getrusage failed");
        out << " ru_maxrss_bytes=" << usage.ru_maxrss << separator << "metal_allocated_bytes=" << device.currentAllocatedSize;
        if (last_residency_base_bytes || last_residency_mtp_bytes) {
            out << separator << "unified_residency=" << (last_unified_residency ? 1 : 0)
                << separator << "residency_base_bytes=" << last_residency_base_bytes
                << separator << "residency_mtp_bytes=" << last_residency_mtp_bytes
                << separator << "residency_shared_bytes=" << last_residency_shared_bytes;
        }
    }
}

void memory_stats(std::string_view label) {
    std::cout << label;
    memory_stats(std::cout);
    std::cout << '\n';
}

struct TempEngram {
    std::filesystem::path dir, file;
    TempEngram() {
        auto s = (std::filesystem::temp_directory_path() / "qwen4-engram-XXXXXX").string();
        if (!mkdtemp(s.data())) throw std::runtime_error("cannot create Engram benchmark directory");
        dir = s;
        file = dir / "bench.engram";
    }
    ~TempEngram() { std::error_code ec; std::filesystem::remove_all(dir, ec); }
};

std::vector<engram::HeadRows> hash_tokens(std::span<const TokenId> ids, std::uint64_t seed) {
    const auto primes = engram::build_prime_vocab_table().prime_sizes;
    const auto multipliers = engram::build_layer_multipliers(seed);
    std::vector<engram::HeadRows> result;
    for (std::size_t i = 0; i < ids.size(); ++i)
        result.push_back(engram::ngram_rows(engram::shift_ignore_eos(ids[i], ids.first(i)), primes, multipliers));
    return result;
}

void bench_matmul(Metal4Runtime& rt, MatmulWork& w, std::string_view label) {
    constexpr unsigned warmups = 2, repeats = 4;
    double gpu = 0, wall = 0;
    unsigned gpu_samples = 0;
    for (unsigned i = 0; i < warmups + repeats; ++i) {
        const auto start = Clock::now();
        Batch batch(rt, label);
        w.encode();
        const auto timing = batch.finish();
        if (i < warmups) continue;
        wall += ms_since(start);
        if (timing.gpu_ms && *timing.gpu_ms > 0) { gpu += *timing.gpu_ms; ++gpu_samples; }
    }
    const auto dt = gpu_samples == repeats ? gpu / repeats : wall / repeats;
    const auto flops = 2.0 * w.m * w.n * w.k;
    const auto bytes = static_cast<double>(w.a.size_bytes + w.c.size_bytes +
        (w.int4 ? std::uint64_t{w.n} * w.k / 2 + w.scales.size_bytes : w.b.size_bytes));
    std::cout << label << ' ' << w.m << 'x' << w.n << 'x' << w.k << " ms=" << dt
              << (gpu_samples == repeats ? " (GPU)" : " (wall)") << " TFLOP/s=" << flops / dt / 1e9
              << " effective_GB/s=" << bytes / dt / 1e6 << " FLOP/byte=" << flops / bytes << '\n';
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

void bench_overlap(Metal4Runtime& rt, MatmulWork& w, const std::filesystem::path& file,
                   std::span<const engram::HeadRows> rows, const engram::StreamerOptions& opts) {
    engram::EngramStreamer streamer(rt, file, opts);
    auto prefetch = [&](std::span<const engram::HeadRows> request) {
        auto ticket = streamer.prefetch(request);
        if (!ticket) throw std::runtime_error("no Engram slot for benchmark");
        return *ticket;
    };
    constexpr std::size_t sample = 16;
    const auto start = Clock::now();
    {
        TicketLease serial{&streamer, prefetch(rows.first(sample))};
        (void)streamer.wait(serial.ticket);
    }
    const auto serial_ms = ms_since(start);
    Batch batch(rt, "overlap independent MPP workload");
    w.encode();
    const auto dual = Clock::now();
    TicketLease lease{&streamer, prefetch(rows.subspan(sample, sample))};
    const auto gpu = batch.finish();
    const auto before_wait = Clock::now();
    (void)streamer.wait(lease.ticket);
    const auto stall = ms_since(before_wait);
    std::cout << "Engram " << (opts.no_cache ? "F_NOCACHE" : "buffered")
              << " pread_bytes=" << sample * page_bytes_per_token << " serial_ms=" << serial_ms
              << " overlap_wall_ms=" << ms_since(dual) << " residual_wait_ms=" << stall;
    if (gpu.gpu_ms) std::cout << " independent_gpu_ms=" << *gpu.gpu_ms;
    std::cout << '\n';
}

struct Comparison {
    VerifyCase& result;
    const VerifyOptions& options;

    template<class T>
    void compare(std::span<const float> expected, const T* actual, float factor = 1) {
        for (std::size_t i = 0; i < expected.size(); ++i) {
            const auto got = static_cast<float>(actual[i]);
            if (!std::isfinite(got) || !std::isfinite(expected[i])) {
                result.status = VerifyStatus::failed;
                result.max_abs_error = result.max_rel_error = std::numeric_limits<float>::infinity();
                if (result.detail.empty()) result.detail = "non-finite at element " + std::to_string(i);
                continue;
            }
            const auto error = std::abs(got - expected[i]);
            const auto scale = std::max(std::abs(expected[i]), 1e-6f);
            result.max_abs_error = std::max(result.max_abs_error, error);
            result.max_rel_error = std::max(result.max_rel_error, error / scale);
            if (error > factor * (options.abs_tolerance + options.rel_tolerance * std::abs(expected[i]))) {
                result.status = VerifyStatus::failed;
                if (result.detail.empty())
                    result.detail = "element " + std::to_string(i) + " expected=" + std::to_string(expected[i]) +
                                    " actual=" + std::to_string(got);
            }
        }
    }
    void require(bool condition, std::string message) {
        if (!condition) {
            result.status = VerifyStatus::failed;
            if (result.detail.empty()) result.detail = std::move(message);
        }
    }
};

struct VerifyRun {
    VerifyReport report;
    const VerifyOptions& options;
    template<class F> void test(std::string_view name, F function) {
        VerifyCase result{std::string(name), VerifyStatus::passed, 0, 0, {}};
        Comparison cmp{result, options};
        try { function(cmp); }
        catch (const std::exception& e) { result.status = VerifyStatus::failed; result.detail = e.what(); }
        report.cases.push_back(std::move(result));
    }
    void skip(std::string_view name, std::string detail) {
        report.cases.push_back({std::string(name), VerifyStatus::skipped, 0, 0, std::move(detail)});
    }
};

std::vector<float> floats(Random& rng, std::size_t n, float amplitude) {
    std::vector<float> v(n);
    for (auto& x : v) x = amplitude * rng.symmetric();
    return v;
}

struct HalfData {
    BufferSlice buffer;
    std::vector<float> ref;
};

HalfData half_random(Arena& arena, Random& rng, std::size_t count, float amplitude, float mean = 0.0f) {
    HalfData r{arena.elements<Half>(count), std::vector<float>(count)};
    auto* data = mapped<Half>(arena.rt, r.buffer);
    for (std::size_t i = 0; i < count; ++i) {
        data[i] = static_cast<Half>(mean + amplitude * rng.symmetric());
        r.ref[i] = static_cast<float>(data[i]);
    }
    return r;
}

BufferSlice upload(Arena& mem, const std::vector<float>& v) { return mem.put(std::span(v)); }

void verify_common(Metal4Runtime& rt, const PipelineCache& pipes, VerifyRun& vr, Random& rng) {
    vr.test(rms_kernel, [&](Comparison& check) {
        Arena mem(rt);
        constexpr unsigned rows = 3, width = 160;
        const auto v = floats(rng, rows * width, 2), gate_ref = floats(rng, rows * width, 0.9f);
        const auto x = upload(mem, v), gate = upload(mem, gate_ref), out = mem.elements(rows * width);
        const auto w = half_random(mem, rng, width, 0.2f);
        std::vector<float> reference(rows * width);
        for (auto mode : {RMSNormMode::one_plus_weight, RMSNormMode::gated_sigmoid, RMSNormMode::gated_silu}) {
            RMSNormParams p{rows, width, mode == RMSNormMode::one_plus_weight ? 32u : width, mode, rms_norm_eps, {}};
            Batch batch(rt, rms_kernel);
            launch(rt, rms_kernel, p, {rows * width / p.group_size}, tg128, groups, {x, w.buffer, out, gate});
            (void)batch.finish();
            if (mode == RMSNormMode::one_plus_weight) cpu_ref::rms_norm(v, w.ref, reference, rows, width, 32);
            else cpu_ref::rms_norm_gated(v, w.ref, gate_ref, reference, rows, width,
                mode == RMSNormMode::gated_sigmoid ? cpu_ref::GateActivation::sigmoid : cpu_ref::GateActivation::silu);
            check.compare(reference, mapped<float>(rt, out));
        }
    });
    vr.test(rope_kernel, [&](Comparison& check) {
        Arena mem(rt);
        constexpr std::uint32_t t = 3, heads = 2;
        const std::vector<std::int32_t> pos{7, 8, 9, 11, 13, 15, 21, 22, 23};
        const auto ids = mem.put(std::span(pos));
        auto x = floats(rng, t * heads * head_dim, 1.0f);
        const auto data = upload(mem, x);
        std::vector<float> cos(t * rotary_dim), sin(t * rotary_dim);
        cpu_ref::rope_frequencies(pos, {1, t}, 3, cos, sin);
        cpu_ref::partial_rope(x, cos, sin, {1, t}, heads, head_dim);
        Batch batch(rt, rope_kernel);
        launch(rt, rope_kernel, RopeParams{1, t, heads, head_dim, rotary_dim, 0, 3, rope_theta, 11, 11, 10, 0},
               {t * heads * rotary_dim / 2}, tg128, threads, {data, ids});
        (void)batch.finish();
        check.compare(x, mapped<float>(rt, data));
    });
    // A residual/readout stack exercises dependencies within the same submission.
    // Check the individual intermediates as well as the final sliced logits.
    constexpr std::uint32_t rows = 2, vocab = 49;
    Arena mem(rt);
    const auto stream_ref = floats(rng, rows * SH, 0.2f);
    const auto sub_ref = floats(rng, rows * H, 0.03f);
    const auto hw = half_random(mem, rng, SH, 0.03f);
    const auto down = half_random(mem, rng, SH * R, 0.005f);
    const auto up = half_random(mem, rng, SH * R, 0.009f);
    const auto iw = half_random(mem, rng, SH * S, 0.005f);
    const auto readout = half_random(mem, rng, vocab * H, 0.04f);
    const auto input = upload(mem, stream_ref), sub = upload(mem, sub_ref);
    const auto mixed = mem.elements(rows * H), iw_out = mem.elements(rows * S);
    const auto streams = mem.elements(rows * SH), final = mem.elements(rows * H), out = mem.elements(vocab);
    const cpu_ref::HyperConnWeights hw_ref{hw.ref, down.ref, up.ref, iw.ref};
    std::vector<float> mr(rows * H), ir(rows * S), sr(stream_ref), fr(rows * H), yr(vocab);
    cpu_ref::hyper_connection_mix(stream_ref, hw_ref, mr, ir, rows);
    cpu_ref::hyper_connection_inject(sr, sub_ref, ir, rows);
    cpu_ref::hyper_connection_mix(sr, {hw.ref, down.ref, up.ref, {}}, fr, {}, rows);
    cpu_ref::matmul2d(std::span(fr).subspan(H), readout.ref, yr, 1, vocab, H, H, H, vocab, false, true);
    vr.test("HC → residual → final HC → LM head mini-stack", [&](Comparison& check) {
        Batch batch(rt, "mini stack");
        HyperConnParams p{rows, H, S, R, rms_norm_eps, 1, {}};
        launch(rt, hc_mix, p, {rows}, tg256, groups,
               {input, hw.buffer, down.buffer, up.buffer, iw.buffer, mixed, iw_out});
        launch(rt, hc_inject, p, {rows * SH}, tg256, threads, {input, sub, iw_out, streams});
        p.compute_injection = 0;
        launch(rt, hc_mix, p, {rows}, tg256, groups,
               {streams, hw.buffer, down.buffer, up.buffer, iw.buffer, final, iw_out});
        launch(rt, lm_kernel, LmHeadParams{1, H, vocab, 1}, {ceil_div(vocab, 8), 1}, tg256, groups,
               {final, readout.buffer, out});
        (void)batch.finish();
        check.compare(yr, mapped<float>(rt, out));
    });
    vr.test(hc_mix, [&](Comparison& c) { c.compare(mr, mapped<float>(rt, mixed)); c.compare(ir, mapped<float>(rt, iw_out)); });
    vr.test(hc_inject, [&](Comparison& c) { c.compare(sr, mapped<float>(rt, streams)); });
    vr.test(lm_kernel, [&](Comparison& c) { c.compare(yr, mapped<float>(rt, out)); });
    vr.test("parallel HC mix (decode and prefill)", [&](Comparison& check) {
        const auto normed = mem.elements(rows * SH), low = mem.elements(rows * R);
        for (const auto count : {1u, rows}) {
            Batch batch(rt, "parallel HC parity");
            HyperConnParams p{count, H, S, R, rms_norm_eps, 1, {}};
            mix_streams(rt, pipes, p, input, hw.buffer, down.buffer, up.buffer, iw.buffer, mixed, iw_out, normed, low);
            launch(rt, hc_inject, p, {count * SH}, tg256, threads, {input, sub, iw_out, streams});
            p.compute_injection = 0;
            mix_streams(rt, pipes, p, streams, hw.buffer, down.buffer, up.buffer, iw.buffer, final, iw_out, normed, low);
            (void)batch.finish();
            check.compare(std::span(mr).first(count * H), mapped<float>(rt, mixed));
            check.compare(std::span(ir).first(count * S), mapped<float>(rt, iw_out));
            check.compare(std::span(fr).first(count * H), mapped<float>(rt, final));
        }
    });
}

struct QuantData { BufferSlice buffer; std::vector<float> ref; };
QuantData small_q4(Arena& mem, Random& rng, std::uint32_t rows, std::uint32_t k) {
    QuantData data{mem.elements<format::Q4Block32>(rows * blocks(k)), std::vector<float>(rows * k)};
    auto* w = mapped<format::Q4Block32>(mem.rt, data.buffer);
    for (std::uint32_t r = 0; r < rows; ++r) {
        for (std::uint32_t j = 0; j < k; ++j) {
            const auto b = r * blocks(k) + j / 32;
            if (!(j % 32)) w[b] = {std::bit_cast<std::uint16_t>(static_cast<Half>(0.00390625f * (1 + rng.next() % 4))), {}};
            const int nibble = static_cast<int>(rng.next() & 15);
            w[b].packed[(j % 32) / 2] |= static_cast<std::uint8_t>(nibble << (4 * (j % 2)));
            data.ref[r * k + j] = float((nibble ^ 8) - 8) * float(std::bit_cast<Half>(w[b].scale_fp16));
        }
    }
    return data;
}

QuantData small_q3(Arena& mem, Random& rng, std::uint32_t rows, std::uint32_t k, float unit = 0x1p-9f) {
    const auto stride = q3_blocks(k);
    QuantData data{mem.elements<format::Q3Block64>(rows * stride), std::vector<float>(rows * k)};
    auto* dst = mapped<format::Q3Block64>(mem.rt, data.buffer);
    for (std::uint32_t r = 0; r < rows; ++r) {
        for (std::uint32_t j = 0; j < stride; ++j) {
            auto& b = dst[r * stride + j];
            const auto scale = static_cast<Half>(unit * (1 + rng.next() % 4));
            const auto bias = static_cast<Half>(unit * (static_cast<int>(rng.next() % 41) - 32));
            b = {std::bit_cast<std::uint16_t>(scale), std::bit_cast<std::uint16_t>(bias), {}};
            for (unsigned i = 0; i < 64; ++i) {
                const auto q = static_cast<unsigned>(rng.next() & 7u);
                const auto bit = 3 * i, word = bit / 32, shift = bit % 32;
                b.packed[word] |= q << shift;
                if (shift > 29) b.packed[word + 1] |= q >> (32 - shift);
                // Form the oracle from the unpacked code, independent of the row decoder.
                if (j * 64 + i < k) data.ref[r * k + j * 64 + i] = float(q) * float(scale) + float(bias);
            }
        }
    }
    return data;
}

QuantData affine_q4(Arena& mem, Random& rng, std::uint32_t rows, std::uint32_t k,
                    std::uint32_t group = 64, float unit = 0x1p-11f) {
    const auto stride = group == 64 ? format::q4_g64_row_bytes(k) : format::q4_g128_row_bytes(k);
    QuantData data{mem.take(rows * stride), std::vector<float>(std::size_t{rows} * k)};
    auto* bytes = mapped<std::uint8_t>(mem.rt, data.buffer);
    for (std::uint32_t r = 0; r < rows; ++r) {
        auto* row = bytes + r * stride;
        for (std::uint32_t j = 0; j < k / group; ++j) {
            const Half scale = unit * (1 + rng.next() % 4);
            const Half bias = unit * (static_cast<int>(rng.next() % 29) - 29);
            const Half affine[]{scale, bias};
            std::memcpy(row + k / 2 + j * sizeof(affine), affine, sizeof(affine));
            for (std::uint32_t i = j * group; i < (j + 1) * group; i += 2) {
                const auto q = static_cast<std::uint8_t>(rng.next());
                row[i / 2] = q;
                const auto offset = std::size_t{r} * k + i;
                data.ref[offset] = (q & 15) * float(scale) + float(bias);
                data.ref[offset + 1] = (q >> 4) * float(scale) + float(bias);
            }
        }
    }
    return data;
}

QuantData affine_q2(Arena& mem, Random& rng, std::uint32_t rows, std::uint32_t k,
                    float unit = 0x1p-11f) {
    const auto stride = format::q2_g64_row_bytes(k);
    QuantData data{mem.take(std::uint64_t{rows} * stride), std::vector<float>(std::size_t{rows} * k)};
    auto* bytes = mapped<std::uint8_t>(mem.rt, data.buffer);
    for (std::uint32_t r = 0; r < rows; ++r) {
        auto* row = bytes + std::size_t{r} * stride;
        for (std::uint32_t g = 0; g < k / format::q2_g64_elements; ++g) {
            const Half scale = unit * (1 + rng.next() % 4);
            const Half bias = unit * (static_cast<int>(rng.next() % 7) - 5);
            const Half affine[]{scale, bias};
            std::memcpy(row + k / 4 + g * sizeof(affine), affine, sizeof(affine));
            std::uint32_t words[4]{};
            for (std::uint32_t w = 0; w < 4; ++w) {
                std::uint32_t word = 0;
                for (std::uint32_t lane = 0; lane < 16; ++lane) {
                    const std::uint32_t q = static_cast<std::uint32_t>(rng.next() & 3u);
                    word |= q << (2 * lane);
                    const std::size_t idx = std::size_t{r} * k + g * format::q2_g64_elements + w * 16 + lane;
                    data.ref[idx] = static_cast<float>(q) * static_cast<float>(scale) + static_cast<float>(bias);
                }
                words[w] = word;
            }
            std::memcpy(row + g * 16, words, sizeof(words));
        }
    }
    return data;
}

float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

void verify_q4_common(Metal4Runtime& rt, const PipelineCache& pipes, VerifyRun& vr, Random& rng) {
    for (const auto entry : {linear_q4, lm_q4_g64}) vr.test(entry, [&](Comparison& check) {
        Arena mem(rt);
        constexpr std::uint32_t rows = 3, n = 33;
        for (const auto k : {192u, H}) { // Strided and vector-aligned weight rows.
            const auto x = floats(rng, rows * k, 0.55f);
            const auto w = affine_q4(mem, rng, n, k);
            const auto input = upload(mem, x), out = mem.elements(rows * n);
            const auto first = entry == lm_q4_g64 ? rows - 1 : 0u, count = rows - first;
            Batch batch(rt, entry);
            linear(rt, entry, {count, k, n, first}, input, w.buffer, out);
            (void)batch.finish();
            std::vector<float> expected(count * n);
            cpu_ref::matmul2d(std::span(x).subspan(first * k), w.ref, expected, count, n, k, k, k, n, false, true);
            check.compare(expected, mapped<float>(rt, out));
        }
    });
    vr.test("Q4_G64 HC down/up and fused linear injection", [&](Comparison& check) {
        Arena mem(rt);
        constexpr std::uint32_t rows = 2;
        const auto streams = floats(rng, rows * SH, 0.2f), x = floats(rng, rows * H, 0.5f);
        const auto norm = half_random(mem, rng, SH, 0.05f);
        const auto d = affine_q4(mem, rng, R, SH, 64, 0x1p-12f), u = affine_q4(mem, rng, SH, R);
        const auto iw = affine_q4(mem, rng, S, SH, 64, 0x1p-12f), w = affine_q4(mem, rng, H, H);
        const auto io = upload(mem, streams), input = upload(mem, x), mixed = mem.elements(rows * H);
        const auto inject = mem.elements(rows * S), normed = mem.elements(rows * SH), low = mem.elements(rows * R);
        std::vector<float> expected(rows * H), gates(rows * S), projected(rows * H);
        auto residual = streams;
        cpu_ref::hyper_connection_mix(streams, {norm.ref, d.ref, u.ref, iw.ref}, expected, gates, rows);
        cpu_ref::matmul2d(x, w.ref, projected, rows, H, H, H, H, H, false, true);
        cpu_ref::hyper_connection_inject(residual, projected, gates, rows);
        Batch batch(rt, "Q4 HC");
        mix_streams(rt, pipes, {rows, H, S, R, rms_norm_eps, 1, {}}, io, norm.buffer, d.buffer, u.buffer, iw.buffer,
                    mixed, inject, normed, low, true);
        linear_inject(rt, pipes, {rows, H, H, 0}, input, w.buffer, inject, io);
        (void)batch.finish();
        check.compare(expected, mapped<float>(rt, mixed));
        check.compare(gates, mapped<float>(rt, inject));
        check.compare(residual, mapped<float>(rt, io));
    });
    vr.test("argmax_stage1_kernel + argmax_stage2_kernel", [&](Comparison& check) {
        Arena mem(rt);
        const ArgmaxWork argmax(mem);
        for (const auto n : {7u, V}) {
            auto values = floats(rng, n, 0.65f);
            for (auto& v : values) v -= 2.0f;
            // Check the last element in a nonmultiple-of-256 vocabulary and
            // the earliest index when equal maxima are in different groups.
            for (const auto tie : {false, true}) {
                values.back() = -1.0f;
                if (tie) values[n / 7] = values.back();
                const auto logits = upload(mem, values);
                Batch batch(rt, "argmax parity");
                argmax.run(rt, pipes, n, logits);
                (void)batch.finish();
                const auto expected = std::ranges::max_element(values) - values.begin();
                check.require(*mapped<TokenId>(rt, argmax.token) == expected, "wrong argmax index");
            }
        }
    });
}

void verify_idx_ranking(Metal4Runtime& rt, VerifyRun& vr, Random& rng) {
    constexpr std::uint32_t t = 2, kv = 17, groups_count = 4, gs = 4, budget = 8;
    constexpr std::uint32_t heads = indexer_n_heads, d = indexer_head_dim, width = budget + gs - 1;
    Arena mem(rt);
    const auto q = half_random(mem, rng, t * heads * d, 0.5f), k = half_random(mem, rng, groups_count * d, 0.6f);
    const auto bounds = mem.elements<std::uint32_t>(t * 4);
    const auto scores = mem.elements(t * groups_count), selected = mem.elements<std::int32_t>(t * width);
    std::array<std::int32_t, kv + 1> counts{};
    std::iota(counts.begin(), counts.end(), 0);
    const auto mask = mem.put(std::span<const std::int32_t>(counts));
    const float scale = 1.0f / std::sqrt(float(d));
    const QSAIndexerParams p{1, t, kv, H, heads, 1, d, rotary_dim, gs, budget, groups_count,
                             groups_count, 1, 1, rms_norm_eps, scale};
    vr.test(idx_score, [&](Comparison& check) {
        Batch batch(rt, "QSA ranking with a reduced group budget");
        const auto count = constant(rt, kv + 1), win = constant(rt, std::array{0u, t});
        launch(rt, idx_bounds, p, {1}, {1}, threads, {mask, count, bounds});
        launch(rt, idx_score, p, {1, t, 1}, tg256, groups, {q.buffer, k.buffer, bounds, scores, win});
        launch(rt, index_kernel, p, {t, 1}, tg256, groups, {scores, bounds, mask, count, selected, win});
        (void)batch.finish();
        std::vector<float> dots(t * heads * groups_count), ref(t * groups_count);
        cpu_ref::matmul2d(q.ref, k.ref, dots, t * heads, groups_count, d, d, d, groups_count, false, true);
        for (std::uint32_t i = 0; i < t; ++i)
            for (std::uint32_t g = 0; g < groups_count; ++g)
                for (std::uint32_t h = 0; h < heads; ++h)
                    ref[i * groups_count + g] += scale * std::max(0.f, dots[(i * heads + h) * groups_count + g]);
        check.compare(ref, mapped<float>(rt, scores));
        const auto* out = mapped<std::int32_t>(rt, selected);
        for (std::uint32_t i = 0; i < t; ++i) {
            std::array<std::int32_t, groups_count> order{0, 1, 2, 3};
            std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) {
                return ref[i * groups_count + a] > ref[i * groups_count + b];
            });
            for (std::uint32_t j = 0; j < budget; ++j)
                check.require(out[i * width + j] == order[j / gs] * int(gs) + int(j % gs), "ranked groups differ");
            check.require(out[i * width + budget] == (i == 1 ? 16 : -1) &&
                out[i * width + budget + 1] == -1 && out[i * width + budget + 2] == -1, "ranked tail differs");
        }
    });
    vr.test(idx_bounds, [&](Comparison& check) {
        const std::array<unsigned, 8> ref{0, 4, 16, 0, 0, 4, 17, 0};
        check.require(std::equal(ref.begin(), ref.end(), mapped<std::uint32_t>(rt, bounds)), "incorrect causal group bounds");
    });
}

void verify_lm_q4(Metal4Runtime& rt, VerifyRun& vr, Random& rng) {
    vr.test(lm_q4, [&](Comparison& check) {
        Arena mem(rt);
        constexpr std::uint32_t w = 97, n = 23;
        const auto x = floats(rng, w, 0.4f);
        const auto weight = small_q4(mem, rng, n, w);
        const auto y = mem.elements(n);
        Batch batch(rt, lm_q4);
        launch(rt, lm_q4, LmHeadParams{1, w, n, 0}, {ceil_div(n, 8), 1}, tg256, groups,
               {upload(mem, x), weight.buffer, y});
        (void)batch.finish();
        std::vector<float> expected(n);
        cpu_ref::matmul2d(x, weight.ref, expected, 1, n, w, w, w, n, false, true);
        check.compare(expected, mapped<float>(rt, y));
    });
}

void verify_linears_q3(Metal4Runtime& rt, VerifyRun& vr, Random& rng) {
    constexpr std::uint32_t rows = 4, k = 192, n = 13;
    Arena mem(rt);
    const auto ref = floats(rng, rows * k, 0.65f);
    const auto input = upload(mem, ref), out = mem.elements(rows * n);
    const auto w = small_q3(mem, rng, n, k);
    for (const auto entry : {lm_q3, linear_q3}) vr.test(entry, [&](Comparison& check) {
        const auto first = entry == lm_q3 ? rows - 1 : 0u, count = rows - first;
        Batch batch(rt, entry);
        linear(rt, entry, {count, k, n, first}, input, w.buffer, out);
        (void)batch.finish();
        std::vector<float> expected(count * n);
        cpu_ref::matmul2d(std::span(ref).subspan(first * k), w.ref, expected, count, n, k, k, k, n, false, true);
        check.compare(expected, mapped<float>(rt, out));
    });
    vr.test("Q3 embedding row decode (including tail blocks)", [&](Comparison& check) {
        for (auto k : {97u, H}) {
            const auto w = small_q3(mem, rng, 3, k);
            const auto* packed = mapped<const format::Q3Block64>(rt, w.buffer) + 2 * q3_blocks(k);
            std::vector<float> actual(k);
            cpu_ref::dequantize_q3_g64_row({packed, q3_blocks(k)}, actual);
            check.require(std::ranges::equal(std::span(w.ref).last(k), actual), "FP32 Q3 embedding row differs");
        }
    });
}

void reference_routed_small(const MoEParams& p, cpu_ref::In input, cpu_ref::Indices chosen, cpu_ref::In probs,
                           const std::array<cpu_ref::In, 6>& w, cpu_ref::Out expected) {
    const auto h = p.hidden_size, mid = p.intermediate_size, shared = p.shared_intermediate_size;
    auto project = [](cpu_ref::In x, cpu_ref::In matrix, cpu_ref::Out y) {
        const auto k = static_cast<std::uint32_t>(x.size()), n = static_cast<std::uint32_t>(y.size());
        cpu_ref::matmul2d(x, matrix, y, 1, n, k, k, k, n, false, true);
    };
    for (std::uint32_t r = 0; r < p.rows; ++r) {
        const auto x = input.subspan(r * h, h);
        const auto y = expected.subspan(r * h, h);
        std::ranges::fill(y, 0.f);
        auto ids = chosen.subspan(r * p.top_k, p.top_k);
        std::vector<std::uint32_t> order(p.top_k);
        std::iota(order.begin(), order.end(), 0);
        std::ranges::sort(order, [&](auto a, auto b) { return ids[a] < ids[b]; });
        std::vector<float> gu(2 * mid), tmp(h), g(shared), u(shared);
        for (const auto i : order) {
            const auto e = ids[i];
            project(x, w[0].subspan(e * 2 * mid * h, 2 * mid * h), gu);
            for (std::uint32_t j = 0; j < mid; ++j) gu[j] = gu[j] * sigmoid(gu[j]) * gu[mid + j];
            project(std::span(gu).first(mid), w[1].subspan(e * h * mid, h * mid), tmp);
            const auto coeff = probs[r * p.top_k + i];
            for (std::uint32_t j = 0; j < h; ++j) y[j] += coeff * tmp[j];
        }
        float shared_coeff = 0;
        project(x, w[5], std::span(&shared_coeff, 1));
        project(x, w[2], g);
        project(x, w[3], u);
        for (std::uint32_t i = 0; i < shared; ++i) g[i] = g[i] * sigmoid(g[i]) * u[i];
        project(g, w[4], tmp);
        for (std::uint32_t i = 0; i < h; ++i) y[i] += sigmoid(shared_coeff) * tmp[i];
    }
}

void verify_moe(Metal4Runtime& rt, VerifyRun& vr, Random& rng) {
    vr.test(router_kernel, [&](Comparison& check) {
        constexpr std::uint32_t rows = 4;
        Arena mem(rt);
        const auto ref = floats(rng, rows * H, 0.3f);
        const auto w = half_random(mem, rng, E * H, 0.15f);
        const auto x = upload(mem, ref), ids = mem.elements<std::int32_t>(rows * TopK), probs = mem.elements(rows * TopK);
        std::vector<float> logs(rows * E), prob(rows * TopK);
        std::vector<std::int32_t> indices(rows * TopK);
        for (bool norm : {false, true}) {
            cpu_ref::moe_top8(ref, w.ref, rows, norm, logs, prob, indices);
            for (const auto count : {1u, rows}) {
                Batch batch(rt, router_kernel);
                route(rt, rt.pipeline(router_kernel), {count, H, E, TopK, I, SI, std::uint32_t(norm), 0}, x, w.buffer, ids, probs);
                (void)batch.finish();
                check.require(std::equal(indices.begin(), indices.begin() + count * TopK,
                                         mapped<std::int32_t>(rt, ids)), "wrong Top-8 expert IDs");
                check.compare(std::span(prob).first(count * TopK), mapped<float>(rt, probs));
            }
        }
    });
    const auto verify_fused = [&](Comparison& check, std::uint32_t rows, std::uint32_t h,
                                  std::uint32_t mid, std::uint32_t shared) {
        constexpr std::uint32_t ks = TopK, ne = ks;
        Arena mem(rt);
        const auto ref = floats(rng, rows * h, 0.45f);
        const auto gateup = small_q4(mem, rng, ne * 2 * mid, h), down = small_q4(mem, rng, ne * h, mid);
        const auto sg = half_random(mem, rng, shared * h, 0.13f), su = half_random(mem, rng, shared * h, 0.11f);
        const auto sd = half_random(mem, rng, h * shared, 0.09f), sw = half_random(mem, rng, h, 0.12f);
        const auto x = upload(mem, ref), out = mem.elements(rows * h);
        std::vector<std::int32_t> idx(rows * ks);
        auto probs = floats(rng, rows * ks, 0.16f);
        for (std::uint32_t r = 0; r < rows; ++r)
            for (std::uint32_t j = 0; j < ks; ++j) { idx[r * ks + j] = (j + r) % ne; probs[r * ks + j] = std::abs(probs[r * ks + j]); }
        const auto ids = mem.put(std::span<const std::int32_t>(idx)), p = upload(mem, probs);
        const std::array w{gateup.buffer, down.buffer, sg.buffer, su.buffer, sd.buffer, sw.buffer};
        std::vector<float> expected(rows * h);
        reference_routed_small({rows, h, ne, ks, mid, shared, 1, 0}, ref, idx, probs,
                              {gateup.ref, down.ref, sg.ref, su.ref, sd.ref, sw.ref}, expected);
        for (const auto splits : {3u, moe_output_splits(rows), 64u}) {
            Batch batch(rt, moe_decode);
            apply_moe(rt, rt.pipeline(moe_decode), {rows, h, ne, ks, mid, shared, 1, 0}, x, ids, p, w, out, splits);
            (void)batch.finish();
            check.compare(expected, mapped<float>(rt, out));
        }
    };
    vr.test(moe_decode, [&](Comparison& check) { verify_fused(check, 4, 65, 35, 41); });
    vr.test("fused Top-8 MoE (full widths, M=1)", [&](Comparison& check) { verify_fused(check, 1, H, I, SI); });
    vr.test(moe_prefill, [&](Comparison& check) {
        constexpr std::uint32_t h = 64, mid = 32, rows = 6, ne = 3;
        Arena mem(rt);
        const auto x = half_random(mem, rng, rows * h, 0.8f);
        const auto gu = half_random(mem, rng, ne * 2 * mid * h, 0.25f);
        const std::array<std::uint32_t, ne + 1> offsets{0, 2, 2, rows};
        const auto offsets_buf = mem.put(std::span<const std::uint32_t>(offsets));
        const auto gpu = mem.elements<Half>(rows * mid);
        Batch batch(rt, moe_prefill);
        launch(rt, moe_prefill, MoEParams{rows, h, ne, 1, mid, mid, 1, 0}, {1, 1, ne}, tg128, groups,
               {x.buffer, gu.buffer, offsets_buf, gpu});
        (void)batch.finish();
        std::vector<float> ref(rows * mid);
        for (std::uint32_t e = 0; e < ne; ++e) {
            const auto first = offsets[e], count = offsets[e + 1] - first;
            if (!count) continue;
            std::vector<float> z(count * 2 * mid);
            cpu_ref::matmul2d(std::span(x.ref).subspan(first * h), std::span(gu.ref).subspan(e * 2 * mid * h), z,
                              count, 2 * mid, h, h, h, 2 * mid, false, true);
            for (std::uint32_t r = 0; r < count; ++r)
                for (std::uint32_t j = 0; j < mid; ++j) {
                    const auto g = z[r * 2 * mid + j];
                    ref[(first + r) * mid + j] = g * sigmoid(g) * z[r * 2 * mid + mid + j];
                }
        }
        check.compare(ref, mapped<Half>(rt, gpu));
    });
}

void verify_moe_q3(Metal4Runtime& rt, VerifyRun& vr, Random& rng) {
    vr.test(moe_q3, [&](Comparison& check) {
        constexpr std::uint32_t max_rows = 5, h = 128, mid = 64, shared = 33, ne = 9;
        Arena mem(rt);
        const auto ref = floats(rng, max_rows * h, 0.48f);
        const auto gu = small_q3(mem, rng, ne * 2 * mid, h), down = small_q3(mem, rng, ne * h, mid);
        const auto sg = half_random(mem, rng, shared * h, 0.13f), su = half_random(mem, rng, shared * h, 0.11f);
        const auto sd = half_random(mem, rng, h * shared, 0.09f), sw = half_random(mem, rng, h, 0.12f);
        const auto x = upload(mem, ref), out = mem.elements(max_rows * h);
        std::vector<std::int32_t> idx(max_rows * TopK);
        auto coeffs = floats(rng, max_rows * TopK, 0.22f);
        for (std::uint32_t r = 0; r < max_rows; ++r) for (std::uint32_t j = 0; j < TopK; ++j) {
            idx[r * TopK + j] = (2 * j + r) % ne;
            coeffs[r * TopK + j] = std::abs(coeffs[r * TopK + j]);
        }
        const auto ids = mem.put(std::span<const std::int32_t>(idx)), probs = upload(mem, coeffs);
        for (const auto rows : {1u, 4u, max_rows}) {
            const MoEParams p{rows, h, ne, TopK, mid, shared, 1, 0};
            std::vector<float> expected(rows * h);
            reference_routed_small(p, ref, idx, coeffs, {gu.ref, down.ref, sg.ref, su.ref, sd.ref, sw.ref}, expected);
            Batch batch(rt, moe_q3);
            apply_moe(rt, rt.pipeline(moe_q3), p, x, ids, probs,
                      {gu.buffer, down.buffer, sg.buffer, su.buffer, sd.buffer, sw.buffer}, out, moe_output_splits(rows));
            (void)batch.finish();
            check.compare(expected, mapped<float>(rt, out));
        }
    });
}

void verify_moe_q4(Metal4Runtime& rt, const PipelineCache& pipes, VerifyRun& vr, Random& rng) {
    vr.test("distributed router projection + GPU Top-8 (decode, prefill and ties)", [&](Comparison& check) {
        Arena mem(rt);
        constexpr std::uint32_t rows = 2;
        auto input_ref = floats(rng, rows * H, 0.45f);
        const auto router = half_random(mem, rng, E * H, 0.025f);
        const LinearWeight router_w{pipes, {router.buffer, DType::FP16}};
        const auto input = upload(mem, input_ref), logits = mem.elements(rows * E), probs = mem.elements(rows * TopK);
        const auto ids = mem.elements<std::int32_t>(rows * TopK);
        std::array<float, rows * E> ref_logits{};
        std::array<float, rows * TopK> ref_probs{};
        std::array<std::int32_t, rows * TopK> ref_ids{};
        for (const bool ties : {false, true}) {
            if (ties) {
                std::ranges::fill(input_ref, 0.f);
                std::ranges::fill(std::span(mapped<float>(rt, input), input_ref.size()), 0.f);
            }
            for (const bool norm : {false, true}) {
                cpu_ref::moe_top8(input_ref, router.ref, rows, norm, ref_logits, ref_probs, ref_ids);
                for (const auto count : {1u, rows}) {
                    Batch batch(rt, "distributed router parity");
                    route_projected(rt, pipes, {count, H, E, TopK, I, SI, std::uint32_t(norm), 0},
                                    input, router_w, logits, ids, probs);
                    (void)batch.finish();
                    check.compare(std::span(ref_logits).first(count * E), mapped<float>(rt, logits));
                    check.compare(std::span(ref_probs).first(count * TopK), mapped<float>(rt, probs));
                    check.require(std::ranges::equal(std::span(ref_ids).first(count * TopK),
                                     std::span(mapped<std::int32_t>(rt, ids), count * TopK)), "wrong expert IDs");
                }
            }
        }
    });
    vr.test("Q4_G128 routed gate_up/down + Q4_G64 shared, with and without HC inject", [&](Comparison& check) {
        constexpr std::uint32_t rows = 2, h = 512, mid = 512, ks = 3, experts = 5;
        Arena mem(rt);
        const auto x = floats(rng, rows * h, 0.45f), before = floats(rng, rows * h * S, 0.16f);
        const auto gu = affine_q4(mem, rng, experts * 2 * mid, h, 128);
        const auto down = affine_q4(mem, rng, experts * h, mid, 128);
        const auto sg = affine_q4(mem, rng, mid, h), su = affine_q4(mem, rng, mid, h);
        const auto sd = affine_q4(mem, rng, h, mid), sw = affine_q4(mem, rng, 1, h);
        const std::array w{gu.buffer, down.buffer, sg.buffer, su.buffer, sd.buffer, sw.buffer};
        const std::array<std::int32_t, rows * ks> ids_ref{4, 0, 3, 2, 4, 1};
        const std::array<float, rows * ks> weights_ref{0.4f, 0.3f, 0.1f, 0.6f, 0.2f, 0.1f};
        const std::array<float, rows * S> inject_ref{0.8f, 1.1f, 0.3f, 0.2f, 1.3f, 0.4f, 0.9f, 0.6f};
        const auto ids = mem.put(std::span<const std::int32_t>(ids_ref));
        const auto probs = mem.put(std::span<const float>(weights_ref)), inject = mem.put(std::span<const float>(inject_ref));
        const auto input = upload(mem, x), streams = upload(mem, before), out = mem.elements(rows * h);
        const auto inter = mem.elements<Half>(rows * (ks + 1) * mid), shared = mem.elements(rows);
        MoEParams p{rows, h, experts, ks, mid, mid, 0, 0};
        std::vector<float> expected(rows * h), inter_ref(rows * (ks + 1) * mid), shared_ref(rows);
        for (std::uint32_t row = 0; row < rows; ++row) {
            const auto src = std::span(x).subspan(row * h, h);
            for (std::uint32_t slot = 0; slot <= ks; ++slot) {
                const bool is_shared = slot == ks;
                const auto g = is_shared ? std::span(sg.ref) : std::span(gu.ref).subspan(ids_ref[row * ks + slot] * 2 * mid * h, mid * h);
                const auto u = is_shared ? std::span(su.ref) : std::span(gu.ref).subspan((ids_ref[row * ks + slot] * 2 + 1) * mid * h, mid * h);
                auto dst = std::span(inter_ref).subspan((row * (ks + 1) + slot) * mid, mid);
                std::array<float, mid> ups{};
                cpu_ref::matmul2d(src, g, dst, 1, mid, h, h, h, mid, false, true);
                cpu_ref::matmul2d(src, u, ups, 1, mid, h, h, h, mid, false, true);
                // Only the SwiGLU output rounds to FP16 at the shader ABI boundary.
                for (std::uint32_t i = 0; i < mid; ++i) dst[i] = static_cast<Half>(dst[i] * sigmoid(dst[i]) * ups[i]);
            }
            shared_ref[row] = sigmoid(std::inner_product(src.begin(), src.end(), sw.ref.begin(), 0.0f));
            std::array<float, h> projected{};
            for (std::uint32_t slot = 0; slot <= ks; ++slot) {
                const auto activation = std::span(inter_ref).subspan((row * (ks + 1) + slot) * mid, mid);
                const bool is_shared = slot == ks;
                const auto wdown = is_shared ? std::span(sd.ref) : std::span(down.ref).subspan(ids_ref[row * ks + slot] * h * mid, h * mid);
                const auto coeff = is_shared ? shared_ref[row] : weights_ref[row * ks + slot];
                cpu_ref::matmul2d(activation, wdown, projected, 1, h, mid, mid, mid, h, false, true);
                for (std::uint32_t j = 0; j < h; ++j) expected[row * h + j] += coeff * projected[j];
            }
        }
        auto residual = before;
        for (std::uint32_t row = 0; row < rows; ++row)
            for (std::uint32_t stream = 0; stream < S; ++stream)
                for (std::uint32_t j = 0; j < h; ++j)
                    residual[(row * S + stream) * h + j] += expected[row * h + j] * inject_ref[row * S + stream];
        Batch batch(rt, "two-stage affine Q4 MoE");
        moe_gate_up_q4(rt, pipes, p, input, ids, w, inter, shared);
        moe_down_q4(rt, pipes, p, inter, ids, probs, shared, w, out, inject);
        p.reserved = 1;
        moe_down_q4(rt, pipes, p, inter, ids, probs, shared, w, streams, inject);
        (void)batch.finish();
        check.compare(inter_ref, mapped<Half>(rt, inter));
        check.compare(shared_ref, mapped<float>(rt, shared));
        check.compare(expected, mapped<float>(rt, out));
        check.compare(residual, mapped<float>(rt, streams));
    });
}

void verify_matmul(Metal4Runtime& rt, VerifyRun& vr, const ShaderCompileOptions& sh) {
    const bool int4 = rt.device_info().supports_int4_tensor_views;
    if (!int4) vr.skip(mm_int4, "device/runtime has no int4 tensor views");
    try { rt.compile_shaders(std::span(mpp_kernels).first(int4 ? 2 : 1), sh); }
    catch (const std::exception& err) {
        vr.test(mm_half, [&](Comparison&) { throw std::runtime_error(err.what()); });
        if (int4) vr.test(mm_int4, [&](Comparison&) { throw std::runtime_error(err.what()); });
        return;
    }
    for (const auto quant : {false, true}) {
        if (quant && !int4) continue;
        vr.test(quant ? mm_int4 : mm_half, [&](Comparison& check) {
            constexpr std::uint32_t m = 37, n = 43, k = 256;
            MatmulWork w(rt, m, n, k, quant, vr.options.seed, true);
            Batch batch(rt, "MPP parity");
            w.encode();
            w.encode(true);
            (void)batch.finish();
            std::vector<float> expected(m * n);
            cpu_ref::matmul2d(w.reference_a, w.reference_b, expected, m, n, k, k, k, n, false, true);
            for (auto& v : expected) v *= 2;
            check.compare(expected, mapped<float>(rt, w.c));
        });
    }
}

void verify_delta(Metal4Runtime& rt, const PipelineCache& pipes, VerifyRun& vr, Random& rng, bool fast_only = false) {
    for (const auto entry : {dn_decode, dn_prefill, dn_fast}) {
        if ((entry == dn_fast) != fast_only) continue;
        const auto t = entry == dn_prefill ? 5u : 1u;
        const bool fast = entry == dn_fast;
        vr.test(fast ? "deltanet_conv1d_decode_kernel + deltanet_decode_fast_kernel"sv : entry, [&](Comparison& check) {
            const std::uint32_t km = fast ? linear_num_key_heads : 2, kd = fast ? DKD : 16;
            const std::uint32_t vm = fast ? DH : 4, vd = fast ? DVD : 12, h = 24;
            const std::uint32_t k = km * kd, v = vm * vd, w = 2 * k + v, taps = 4;
            const DeltaNetParams p{1, t, h, taps, km, kd, vm, vd, 3, taps, 1, 0,
                                    rms_norm_eps, delta_l2_eps, 1.0f / std::sqrt(float(kd)), 0};
            Arena mem(rt);
            const auto qkv = half_random(mem, rng, t * w, 0.4f), z = half_random(mem, rng, t * v, 0.5f);
            const auto a = half_random(mem, rng, t * vm, 0.2f), b = half_random(mem, rng, t * vm, 0.4f);
            const auto conv = half_random(mem, rng, w * taps, 0.2f);
            auto history = half_random(mem, rng, w * taps, 0.1f);
            const auto norm = half_random(mem, rng, vd, 0.1f, 1.0f);
            const auto al = floats(rng, vm, 0.2f), dt = floats(rng, vm, 0.2f);
            const auto log = upload(mem, al), bias = upload(mem, dt);
            auto recurrent = floats(rng, vm * kd * vd, 0.05f);
            const auto state = upload(mem, recurrent), o = mem.elements<Half>(t * v);
            const auto wo = half_random(mem, rng, h * v, 0.06f), projected = HalfData{mem.elements<Half>(t * h), {}};
            const auto convolved = fast ? mem.elements(w) : BufferSlice{};
            const auto run = [&] {
                Batch batch(rt, entry);
                if (fast) delta_fast_scan(rt, pipes, p, qkv.buffer, z.buffer, a.buffer, b.buffer, history.buffer,
                                          conv.buffer, log, bias, norm.buffer, state, convolved, o);
                else launch(rt, entry, p, {km, 1}, tg256, groups,
                            {qkv.buffer, z.buffer, a.buffer, b.buffer, history.buffer, conv.buffer, log, bias, norm.buffer, state, o});
                if (t == 5) launch(rt, dn_out, p, {ceil_div(h, 8), t, 1}, tg256, groups,
                                   {o, wo.buffer, projected.buffer, constant(rt, 0u)});
                (void)batch.finish();
            };
            run();
            std::vector<float> q(t * k), keys(t * k), val(t * v), decay(t * vm), beta(t * vm);
            for (std::uint32_t row = 0; row < t; ++row) {
                for (std::uint32_t c = 0; c < w; ++c) {
                    auto* old = history.ref.data() + c * taps;
                    const float new_value = qkv.ref[row * w + c];
                    float x = 0;
                    for (std::uint32_t j = 0; j + 1 < taps; ++j) x += old[j + 1] * conv.ref[c * taps + j];
                    x += new_value * conv.ref[c * taps + taps - 1];
                    std::move(old + 1, old + taps, old);
                    old[taps - 1] = new_value;
                    x *= sigmoid(x);
                    if (c < k) q[row * k + c] = x;
                    else if (c < 2 * k) keys[row * k + c - k] = x;
                    else val[row * v + c - 2 * k] = x;
                }
                for (std::uint32_t head = 0; head < vm; ++head) {
                    const auto i = row * vm + head;
                    decay[i] = -std::exp(al[head]) * std::log1p(std::exp(a.ref[i] + dt[head]));
                    beta[i] = sigmoid(b.ref[i]);
                }
            }
            if (fast) {
                const auto* cv = mapped<float>(rt, convolved);
                check.compare(q, cv);
                check.compare(keys, cv + k);
                check.compare(val, cv + 2 * k);
            }
            const cpu_ref::DeltaInputs di{q, keys, val, decay, beta};
            const cpu_ref::DeltaShape ds{{1, t}, km, kd, vm, vd};
            std::vector<float> core(t * v), ref(t * v);
            if (t == 1) cpu_ref::gated_delta_recurrent(di, ds, recurrent, core);
            else cpu_ref::gated_delta_chunkwise(di, ds, recurrent, core, p.chunk_size);
            cpu_ref::rms_norm_gated(core, norm.ref, z.ref, ref, t * vm, vd);
            check.compare(ref, mapped<Half>(rt, o));
            check.compare(recurrent, mapped<float>(rt, state));
            check.compare(history.ref, mapped<Half>(rt, history.buffer));
            if (t == 5) vr.test(dn_out, [&](Comparison& readout) {
                // Compare against a matmul on the correctly rounded core activations.
                for (auto& x : ref) x = static_cast<Half>(x);
                std::vector<float> expected(t * h);
                cpu_ref::matmul2d(ref, wo.ref, expected, t, h, v, v, v, h, false, true);
                readout.compare(expected, mapped<Half>(rt, projected.buffer));
            });
        });
    }
}

void verify_ple(Metal4Runtime& rt, VerifyRun& vr, Random& rng, bool compact = false) {
    vr.test(compact ? "ple_engram_inject_kernel (compact Q4_BLOCK32)"sv : ple_kernel, [&](Comparison& check) {
        constexpr std::uint32_t t = 4;
        Arena mem(rt);
        const auto seed = rng.next();
        std::array<engram::HeadRows, t> rows{};
        for (auto& row : rows) for (auto& id : row) id = rng.next() % 32768;
        const auto pages = mem.take(t * page_bytes_per_token);
        fill_engram(rt, pages, rows, seed);
        const auto wire = std::span(mapped<const format::EngramRow>(rt, pages), t * ngram_heads);
        std::vector<float> embeds(t * ple_embed_dim);
        cpu_ref::engram_dequantize(wire, embeds);
        auto staged = pages;
        if (compact) {
            staged = mem.take(t * ngram_heads * format::engram_row_q4_bytes);
            auto packed = rt.map_shared(staged);
            for (std::size_t i = 0; i < wire.size(); ++i)
                std::memcpy(packed.data() + i * format::engram_row_q4_bytes, wire[i].blocks.data(), format::engram_row_q4_bytes);
        }
        const auto key = half_random(mem, rng, SH * ple_embed_dim, 0.012f);
        const auto val = half_random(mem, rng, H * ple_embed_dim, 0.013f);
        const auto kn = half_random(mem, rng, SH, 0.03f), qn = half_random(mem, rng, SH, 0.04f);
        const auto cn = half_random(mem, rng, SH, 0.05f), conv = half_random(mem, rng, SH * ple_conv_kernel_size, 0.3f);
        const auto x = half_random(mem, rng, t * SH, 0.1f);
        const std::array<std::uint8_t, t> mask{1, 0, 1, 1};
        const auto mask_arg = mem.put(std::span<const std::uint8_t>(mask));
        auto history_ref = floats(rng, SH * ple_conv_history, 0.015f);
        const auto history = upload(mem, history_ref);
        std::vector<float> expected(t * SH);
        const cpu_ref::PLEWeights w{key.ref, val.ref, kn.ref, qn.ref, cn.ref, conv.ref};
        cpu_ref::ple(x.ref, embeds, w, {1, t}, mask, history_ref, expected);
        for (std::size_t i = 0; i < expected.size(); ++i) expected[i] += x.ref[i];
        Batch batch(rt, ple_kernel);
        const auto stride = compact ? ngram_heads * format::engram_row_q4_bytes : format::engram_page_bytes;
        launch(rt, ple_kernel, ple_params(t, stride), {S, 1}, tg256, groups,
            {staged, x.buffer, key.buffer, val.buffer, kn.buffer, qn.buffer, cn.buffer, conv.buffer,
             history, constant(rt, 9u), mask_arg});
        (void)batch.finish();
        check.compare(expected, mapped<Half>(rt, x.buffer));
        check.compare(history_ref, mapped<float>(rt, history));
    });
}

void verify_ple_affine(Metal4Runtime& rt, const PipelineCache& pipes, VerifyRun& vr, Random& rng, DType type) {
    constexpr std::uint32_t t = 3;
    const bool q4 = type == DType::Q4_G64;
    const auto pp = ple_params(t, ngram_heads * (q4 ? format::engram_row_q4_g64_bytes : format::engram_row_q3_bytes), type);
    Arena mem(rt);
    const auto quantize = [&](Arena& arena, std::uint32_t rows, std::uint32_t width) {
        return q4 ? affine_q4(arena, rng, rows, width, 64, 0x1p-12f) : small_q3(arena, rng, rows, width, 0x1p-11f);
    };
    const auto embeds = quantize(mem, t * ngram_heads, ngram_head_dim);
    const auto kn = half_random(mem, rng, SH, 0.03f), qn = half_random(mem, rng, SH, 0.04f);
    const auto cn = half_random(mem, rng, SH, 0.05f), conv = half_random(mem, rng, SH * ple_conv_kernel_size, 0.3f);
    const auto stream = half_random(mem, rng, t * SH, 0.1f);
    const auto initial = floats(rng, SH * ple_conv_history, 0.015f);
    vr.test(q4 ? "ple_engram_inject_kernel (compact Q4_G64)" : "ple_engram_inject_kernel (compact Q3_G64)", [&](Comparison& check) {
        const auto key = half_random(mem, rng, SH * ple_embed_dim, 0.012f);
        const auto val = half_random(mem, rng, H * ple_embed_dim, 0.013f);
        const auto history = upload(mem, initial);
        const std::array<std::uint8_t, t> mask{1, 0, 1};
        auto expected_history = initial;
        std::vector<float> expected(t * SH);
        cpu_ref::ple(stream.ref, embeds.ref, {key.ref, val.ref, kn.ref, qn.ref, cn.ref, conv.ref},
                     {1, t}, mask, expected_history, expected);
        for (std::size_t i = 0; i < expected.size(); ++i) expected[i] += stream.ref[i];
        Batch batch(rt, ple_kernel);
        launch(rt, ple_kernel, pp, {S, 1}, tg256, groups,
            {embeds.buffer, stream.buffer, key.buffer, val.buffer, kn.buffer, qn.buffer, cn.buffer, conv.buffer,
             history, constant(rt, 8u), mem.put(std::span<const std::uint8_t>(mask))});
        (void)batch.finish();
        check.compare(expected, mapped<Half>(rt, stream.buffer));
        check.compare(expected_history, mapped<float>(rt, history));
    });
    vr.test(q4 ? "PLE compact Q4 with Q4 key/value projections" : "PLE compact Q3 with Q3 key/value projections", [&](Comparison& check) {
        Arena work(rt);
        const auto key_w = quantize(work, SH, ple_embed_dim), value_w = quantize(work, H, ple_embed_dim);
        const auto embeddings = work.elements(t * ple_embed_dim);
        const auto key = work.elements(t * SH), value = work.elements(t * H);
        const auto history = upload(work, initial);
        std::copy(stream.ref.begin(), stream.ref.end(), mapped<Half>(rt, stream.buffer));
        auto expected_history = initial;
        std::vector<float> expected(t * SH);
        cpu_ref::ple(stream.ref, embeds.ref, {key_w.ref, value_w.ref, kn.ref, qn.ref, cn.ref, conv.ref},
                     {1, t}, {}, expected_history, expected);
        for (std::size_t i = 0; i < expected.size(); ++i) expected[i] += stream.ref[i];
        Batch batch(rt, "PLE split projections");
        launch(rt, ple_unpack, pp, {t * ple_embed_dim}, tg128, threads, {embeds.buffer, embeddings});
        const auto projection = linear_pipeline(pipes, type);
        linear(rt, projection, {t, ple_embed_dim, SH, 0}, embeddings, key_w.buffer, key, false);
        linear(rt, projection, {t, ple_embed_dim, H, 0}, embeddings, value_w.buffer, value);
        launch(rt, ple_apply, pp, {S}, tg256, groups,
            {stream.buffer, key, value, kn.buffer, qn.buffer, cn.buffer, conv.buffer, history});
        (void)batch.finish();
        check.compare(embeds.ref, mapped<float>(rt, embeddings));
        check.compare(expected, mapped<Half>(rt, stream.buffer));
        check.compare(expected_history, mapped<float>(rt, history));
    });
}

void verify_decoder_block(Metal4Runtime& rt, const PipelineCache& pipes, VerifyRun& vr, Random& rng,
                          const cpu_ref::QSAWeights& qsa_weights, const QsaWeights& qsa_weight) {
    vr.test("one-block QSA/MoE decoder and sliced logits", [&](Comparison& check) {
        constexpr std::uint32_t t = 2, mid = 19, shared = 21, experts = 9, vocab = 37;
        Arena mem(rt);
        QsaWork qsa(mem, 0, t, t);
        const auto cache = qsa_state(mem, t);
        const auto norm = half_random(mem, rng, SH, 0.03f);
        const auto mix_down = half_random(mem, rng, SH * R, 0.008f), mix_up = half_random(mem, rng, SH * R, 0.01f);
        const auto injector = half_random(mem, rng, SH * S, 0.008f);
        const auto router = half_random(mem, rng, experts * H, 0.018f);
        const auto gu = small_q4(mem, rng, experts * 2 * mid, H), down = small_q4(mem, rng, experts * H, mid);
        const auto sg = half_random(mem, rng, shared * H, 0.027f), su = half_random(mem, rng, shared * H, 0.028f);
        const auto sd = half_random(mem, rng, H * shared, 0.035f), sw = half_random(mem, rng, H, 0.022f);
        const auto readout = half_random(mem, rng, vocab * H, 0.012f);
        const std::array routed{gu.buffer, down.buffer, sg.buffer, su.buffer, sd.buffer, sw.buffer};
        auto ref_streams = floats(rng, t * SH, 0.14f);
        const auto stream = upload(mem, ref_streams), mixed = mem.elements(t * H), inj = mem.elements(t * S);
        const auto block = mem.elements(t * H), logits = mem.elements(vocab);
        const auto ids = mem.elements<std::int32_t>(t * TopK), probs = mem.elements(t * TopK);
        const MoEParams mp{t, H, experts, TopK, mid, shared, 1, 0};
        {
            Batch batch(rt, "causal decoder block");
            const auto run_mix = [&](bool inject) {
                launch(rt, hc_mix, HyperConnParams{t, H, S, R, rms_norm_eps, std::uint32_t(inject), {}}, {t}, tg256, groups,
                    {stream, norm.buffer, mix_down.buffer, mix_up.buffer, injector.buffer, mixed, inj});
            };
            const auto add = [&] {
                launch(rt, hc_inject, HyperConnParams{t, H, S, R, rms_norm_eps, 1, {}}, {t * SH}, tg256, threads,
                       {stream, block, inj, stream});
            };
            run_mix(true);
            qsa.run(mem, pipes, mixed, block, cache, qsa_weight);
            add();
            run_mix(true);
            route(rt, pipes.get<router_kernel>(), mp, mixed, router.buffer, ids, probs);
            apply_moe(rt, pipes.get<moe_decode>(), mp, mixed, ids, probs, routed, block, 2);
            add();
            run_mix(false);
            launch(rt, lm_kernel, LmHeadParams{1, H, vocab, t - 1}, {ceil_div(vocab, 8), 1}, tg256, groups,
                   {mixed, readout.buffer, logits});
            (void)batch.finish();
        }
        const cpu_ref::HyperConnWeights hc{norm.ref, mix_down.ref, mix_up.ref, injector.ref};
        std::vector<float> xm(t * H), xb(t * H), injection(t * S), cos(t * rotary_dim), sin(t * rotary_dim);
        const std::array<std::int32_t, t> positions{0, 1};
        const std::array<std::int32_t, t + 1> counts{0, 1, 2};
        cpu_ref::rope_frequencies(positions, {1, t}, 1, cos, sin);
        cpu_ref::QSAState ref_cache;
        cpu_ref::hyper_connection_mix(ref_streams, hc, xm, injection, t);
        cpu_ref::qsa(xm, cos, sin, qsa_weights, {1, t}, {counts, t + 1, false}, ref_cache, xb);
        cpu_ref::hyper_connection_inject(ref_streams, xb, injection, t);
        cpu_ref::hyper_connection_mix(ref_streams, hc, xm, injection, t);
        std::vector<float> router_logits(t * experts), p(t * TopK), expected(vocab);
        std::vector<std::int32_t> route_ids(t * TopK);
        cpu_ref::matmul2d(xm, router.ref, router_logits, t, experts, H, H, H, experts, false, true);
        for (std::uint32_t r = 0; r < t; ++r) {
            std::array<std::int32_t, experts> order{};
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) {
                return router_logits[r * experts + a] > router_logits[r * experts + b];
            });
            float denom = 0;
            for (std::uint32_t i = 0; i < TopK; ++i) {
                route_ids[r * TopK + i] = order[i];
                denom += (p[r * TopK + i] = std::exp(router_logits[r * experts + order[i]] - router_logits[r * experts + order[0]]));
            }
            for (std::uint32_t i = 0; i < TopK; ++i) p[r * TopK + i] /= denom;
        }
        reference_routed_small(mp, xm, route_ids, p, {gu.ref, down.ref, sg.ref, su.ref, sd.ref, sw.ref}, xb);
        cpu_ref::hyper_connection_inject(ref_streams, xb, injection, t);
        cpu_ref::hyper_connection_mix(ref_streams, {norm.ref, mix_down.ref, mix_up.ref, {}}, xm, {}, t);
        cpu_ref::matmul2d(std::span(xm).subspan(H), readout.ref, expected, 1, vocab, H, H, H, vocab, false, true);
        check.compare(expected, mapped<float>(rt, logits), 3);
    });
}

void verify_qsa(Metal4Runtime& rt, const PipelineCache& pipes, VerifyRun& vr, Random& rng) {
    Arena persistent(rt);
    constexpr std::uint32_t cap = 9;
    const auto state = qsa_state(persistent, cap);
    std::map<std::string_view, HalfData, std::less<>> ws;
    auto add = [&](std::string_view name, std::uint32_t size, float amplitude) {
        ws.emplace(name, half_random(persistent, rng, size, amplitude));
    };
    add("self_attn.q_proj.weight", 2 * Q * H, 0.016f);
    add("self_attn.k_proj.weight", KV * H, 0.017f);
    add("self_attn.v_proj.weight", KV * H, 0.018f);
    add("self_attn.o_proj.weight", H * Q, 0.014f);
    add("self_attn.q_norm.weight", head_dim, 0.07f);
    add("self_attn.k_norm.weight", head_dim, 0.06f);
    add("self_attn.indexer.index_qk_proj.weight", indexer_qk_dim * H, 0.019f);
    add("self_attn.indexer.q_layernorm.weight", indexer_head_dim, 0.08f);
    add("self_attn.indexer.k_layernorm.weight", indexer_head_dim, 0.07f);
    const auto w = resolve_qsa(pipes, [&](std::string_view name) { return WeightSlice{ws.at(name).buffer}; });
    const auto ref = [&](std::string_view name) -> cpu_ref::In { return ws.at(name).ref; };
    const cpu_ref::QSAWeights weights{
        ref("self_attn.q_proj.weight"), ref("self_attn.k_proj.weight"), ref("self_attn.v_proj.weight"),
        ref("self_attn.o_proj.weight"), ref("self_attn.q_norm.weight"), ref("self_attn.k_norm.weight"),
        {ref("self_attn.indexer.index_qk_proj.weight"), ref("self_attn.indexer.q_layernorm.weight"),
         ref("self_attn.indexer.k_layernorm.weight")}};
    cpu_ref::QSAState oracle;
    cpu_ref::QSAIndexerState oracle_indexer;
    std::uint32_t pos = 0;
    for (const auto t : {5u, 2u, 1u, 1u}) {
        Arena mem(rt);
        const auto x = half_random(mem, rng, t * H, 0.32f);
        const auto out = mem.elements(t * H);
        QsaWork work(mem, pos, t, cap);
        const auto c = mapped<Half>(rt, work.cos), s = mapped<Half>(rt, work.sin);
        const std::vector<float> cos(c, c + t * rotary_dim), sin(s, s + t * rotary_dim);
        const auto counts = std::span(mapped<std::int32_t>(rt, work.counts), pos + t + 1);
        const cpu_ref::CompressionMask mask{counts, pos + t + 1, false};
        std::vector<float> expected(t * H);
        cpu_ref::qsa(x.ref, cos, sin, weights, {1, t}, mask, oracle, expected);
        std::vector<std::int32_t> ids(t * indexer_max_selected);
        cpu_ref::qsa_indexer(x.ref, cos, sin, weights.indexer, {1, t}, mask, oracle_indexer, ids);
        const auto name = pos == 0 ? qsa_out : t != 1 ? "QSA continuation across a partial group"sv :
            (pos + 1) % indexer_compress_ratio == 0 ? "QSA decode (completes a group)"sv : "QSA decode (partial group)"sv;
        vr.test(name, [&](Comparison& check) {
            Batch batch(rt, "QSA parity");
            work.run(mem, pipes, upload(mem, x.ref), out, state, w);
            (void)batch.finish();
            check.compare(expected, mapped<float>(rt, out), 2);
        });
        vr.test(qkv_kernel, [&](Comparison& check) {
            check.compare(oracle.keys, mapped<Half>(rt, state.keys), 2);
            check.compare(oracle.values, mapped<Half>(rt, state.values));
        });
        vr.test(work.all_decode_tokens_fit ? "QSA decode direct selection"sv : index_kernel, [&](Comparison& check) {
            const auto* actual = mapped<std::int32_t>(rt, work.selected);
            const auto tail = indexer_compress_ratio - 1;
            for (std::uint32_t r = 0; r < t; ++r) {
                const auto* want = ids.data() + r * indexer_max_selected;
                const auto* got = actual + r * work.width;
                // When all groups fit, the shader skips sorting the complete
                // groups. Sparse softmax is permutation-invariant; the tail
                // and unused slots must still match exactly.
                const auto complete = (pos + r + 1) / indexer_compress_ratio * indexer_compress_ratio;
                std::vector<std::int32_t> expected_groups(want, want + complete), actual_groups(got, got + complete);
                std::ranges::sort(expected_groups);
                std::ranges::sort(actual_groups);
                check.require(expected_groups == actual_groups &&
                      std::all_of(got + complete, got + work.budget, [](auto id) { return id == -1; }) &&
                      std::equal(want + indexer_budget, want + indexer_budget + tail, got + work.budget),
                      "KV selection mismatch at incoming row " + std::to_string(r));
            }
        });
        vr.test(work.all_decode_tokens_fit ? idx_raw_key : idx_proj, [&](Comparison& check) {
            std::vector<float> raw(t * indexer_qk_dim);
            cpu_ref::matmul2d(x.ref, weights.indexer.qk, raw, t, indexer_qk_dim, H, H, H,
                             indexer_qk_dim, false, true);
            const auto* chunk_cache = mapped<Half>(rt, work.chunk_raw);
            const auto* ring_cache = mapped<Half>(rt, state.raw_keys);
            for (std::uint32_t i = 0; i < t; ++i) {
                const auto expect_key = std::span(raw).subspan((i + 1) * indexer_qk_dim - indexer_head_dim, indexer_head_dim);
                check.compare(expect_key, chunk_cache + (work.tail_before + i) * qsa_raw_slot_elems);
                if (pos + i >= work.complete * indexer_compress_ratio) {
                    const auto ring_slot = (pos + i) % indexer_compress_ratio;
                    check.compare(expect_key, ring_cache + ring_slot * qsa_raw_slot_elems);
                }
            }
        });
        vr.test(idx_compress, [&](Comparison& check) {
            // Raw keys are rounded to FP16 before compressing and normalizing.
            check.compare(oracle_indexer.keys, mapped<Half>(rt, state.group_keys), 4);
        });
        vr.test(sparse_kernel, [&](Comparison& check) {
            std::vector<float> q(t * Q), gate(t * Q), qg(t * 2 * Q), attended(t * Q);
            cpu_ref::matmul2d(x.ref, weights.q, qg, t, 2 * Q, H, H, H, 2 * Q, false, true);
            for (std::uint32_t i = 0; i < t * num_attention_heads; ++i) {
                cpu_ref::rms_norm(std::span(qg).subspan(i * 2 * head_dim, head_dim), weights.q_norm,
                    std::span(q).subspan(i * head_dim, head_dim), 1, head_dim, head_dim);
                std::copy_n(qg.data() + (2 * i + 1) * head_dim, head_dim, gate.data() + i * head_dim);
            }
            cpu_ref::partial_rope(q, cos, sin, {1, t}, num_attention_heads, head_dim);
            cpu_ref::qsa_attention(q, oracle.keys, oracle.values, ids, {1, t}, oracle.kv_len,
                                   indexer_max_selected, attended);
            for (std::size_t i = 0; i < attended.size(); ++i) attended[i] *= sigmoid(gate[i]);
            check.compare(attended, mapped<Half>(rt, work.attended), 2);
        });
        pos += t;
    }
    verify_decoder_block(rt, pipes, vr, rng, weights, w);
}

void verify_qsa_quant(Metal4Runtime& rt, const PipelineCache& pipes, VerifyRun& vr, Random& rng, DType dtype) {
    const bool q4 = dtype == DType::Q4_G64;
    vr.test(q4 ? "QSA Q4_G64 projections (prefill and decode cache)" :
                 "QSA mixed Q3/FP16 projections (prefill and decode cache)", [&](Comparison& check) {
        Arena mem(rt);
        constexpr std::uint32_t cap = 5;
        const auto cache = qsa_state(mem, cap);
        constexpr auto q = "self_attn.q_proj.weight"sv, k = "self_attn.k_proj.weight"sv;
        constexpr auto v = "self_attn.v_proj.weight"sv, o = "self_attn.o_proj.weight"sv;
        constexpr auto iq = "self_attn.indexer.index_qk_proj.weight"sv;
        const auto quantize = [&](std::uint32_t rows, std::uint32_t width) {
            return q4 ? affine_q4(mem, rng, rows, width) : small_q3(mem, rng, rows, width);
        };
        std::map qw{std::pair{q, quantize(2 * Q, H)}, {v, quantize(KV, H)},
                    {o, quantize(H, Q)}, {iq, quantize(indexer_qk_dim, H)}};
        if (q4) qw.emplace(k, quantize(KV, H));
        const std::map hw{
            std::pair{k, half_random(mem, rng, KV * H, 0.016f)},
            {"self_attn.q_norm.weight"sv, half_random(mem, rng, head_dim, 0.07f)},
            {"self_attn.k_norm.weight"sv, half_random(mem, rng, head_dim, 0.06f)},
            {"self_attn.indexer.q_layernorm.weight"sv, half_random(mem, rng, indexer_head_dim, 0.08f)},
            {"self_attn.indexer.k_layernorm.weight"sv, half_random(mem, rng, indexer_head_dim, 0.09f)}};
        const auto w = resolve_qsa(pipes, [&](std::string_view name) {
            const auto it = qw.find(name);
            return it != qw.end() ? WeightSlice{it->second.buffer, dtype} : WeightSlice{hw.at(name).buffer};
        });
        const cpu_ref::QSAWeights weights{qw.at(q).ref, q4 ? qw.at(k).ref : hw.at(k).ref, qw.at(v).ref, qw.at(o).ref,
            hw.at("self_attn.q_norm.weight").ref, hw.at("self_attn.k_norm.weight").ref,
            {qw.at(iq).ref, hw.at("self_attn.indexer.q_layernorm.weight").ref,
             hw.at("self_attn.indexer.k_layernorm.weight").ref}};
        cpu_ref::QSAState oracle;
        std::uint32_t pos = 0;
        for (const auto t : {4u, 1u}) {
            Arena work(rt);
            QsaWork qsa(work, pos, t, cap);
            const auto x = floats(rng, t * H, 0.4f);
            const auto input = upload(work, x), output = work.elements(t * H);
            const auto* c = mapped<Half>(rt, qsa.cos);
            const auto* s = mapped<Half>(rt, qsa.sin);
            const std::vector<float> cos(c, c + t * rotary_dim), sin(s, s + t * rotary_dim);
            const auto counts = std::span(mapped<std::int32_t>(rt, qsa.counts), qsa.end + 1);
            std::vector<float> expected(t * H), raw(t * indexer_qk_dim);
            cpu_ref::qsa(x, cos, sin, weights, {1, t}, {counts, qsa.end + 1, false}, oracle, expected);
            cpu_ref::matmul2d(x, weights.indexer.qk, raw, t, indexer_qk_dim, H, H, H, indexer_qk_dim, false, true);
            Batch batch(rt, "QSA quantized");
            qsa.run(work, pipes, input, output, cache, w);
            (void)batch.finish();
            check.compare(expected, mapped<float>(rt, output), 4);
            check.compare(oracle.keys, mapped<Half>(rt, cache.keys), 2);
            check.compare(oracle.values, mapped<Half>(rt, cache.values));
            const auto* chunk_cache = mapped<Half>(rt, qsa.chunk_raw);
            const auto* ring_cache = mapped<Half>(rt, cache.raw_keys);
            for (std::uint32_t i = 0; i < t; ++i) {
                const auto expect_key = std::span(raw).subspan((i + 1) * indexer_qk_dim - indexer_head_dim, indexer_head_dim);
                check.compare(expect_key, chunk_cache + (qsa.tail_before + i) * qsa_raw_slot_elems);
                if (pos + i >= qsa.complete * indexer_compress_ratio) {
                    const auto ring_slot = (pos + i) % indexer_compress_ratio;
                    check.compare(expect_key, ring_cache + ring_slot * qsa_raw_slot_elems);
                }
            }
            pos += t;
        }
    });
}

void verify_wave2c_fused(Metal4Runtime& rt, const PipelineCache& pipes, VerifyRun& vr, Random& rng) {
    // 1. P2.1: stream_sq_init + hc_mix_down_fused + hc_mix_up_repacked + linear_q4_g64(_half)_hc_inject_sq ping-pong.
    vr.test("Wave 2C fused HC + repacked mix_up + stream_sq ping-pong", [&](Comparison& check) {
        Arena mem(rt);
        constexpr std::uint32_t rows = 1;
        const auto s0 = floats(rng, SH, 0.25f);
        const auto sub_f32 = floats(rng, H, 0.35f);
        const auto sub_f16 = half_random(mem, rng, Q, 0.25f);
        const auto norm0 = half_random(mem, rng, SH, 0.05f);
        const auto norm1 = half_random(mem, rng, SH, 0.05f);
        const auto d0 = affine_q4(mem, rng, R, SH, 64, 0x1p-12f);
        const auto u0 = affine_q4(mem, rng, SH, R);
        const auto iw0 = affine_q4(mem, rng, S, SH, 64, 0x1p-12f);
        const auto d1 = affine_q4(mem, rng, R, SH, 64, 0x1p-12f);
        const auto u1 = affine_q4(mem, rng, SH, R);
        const auto w_f32 = affine_q4(mem, rng, H, H);
        const auto w_f16 = affine_q4(mem, rng, H, Q);

        const auto u0_rep = mem.take(hc_repacked_up_bytes);
        const auto u1_rep = mem.take(hc_repacked_up_bytes);
        repack_hc_mix_up(rt.map_shared(u0.buffer).data(), rt.map_shared(u0_rep).data());
        repack_hc_mix_up(rt.map_shared(u1.buffer).data(), rt.map_shared(u1_rep).data());

        const auto streams = upload(mem, s0), sub_in = upload(mem, sub_f32);
        const auto sq_buf = mem.take(512, {}, true);
        const auto sq0 = sub_slice(sq_buf, 0, S * sizeof(float));
        const auto sq1 = sub_slice(sq_buf, 256, S * sizeof(float));
        const auto low = mem.elements(R), inject = mem.elements(S), mixed0 = mem.elements(H), mixed1 = mem.elements(H);
        const auto dummy = mem.take(16, {}, true);

        // Reference chain: HC0 -> f32 inject -> HC1 (inject) -> f16 inject -> HC2 (final).
        std::vector<float> mr0(H), ir0(S), proj0(H), mr1(H), ir1(S), proj1(H), mr2(H);
        auto res = s0;
        cpu_ref::hyper_connection_mix(res, {norm0.ref, d0.ref, u0.ref, iw0.ref}, mr0, ir0, rows);
        cpu_ref::matmul2d(sub_f32, w_f32.ref, proj0, 1, H, H, H, H, H, false, true);
        cpu_ref::hyper_connection_inject(res, proj0, ir0, rows);
        std::array<float, S> sq_ref1{};
        for (std::uint32_t s = 0; s < S; ++s)
            for (std::uint32_t j = 0; j < H; ++j) sq_ref1[s] += res[s * H + j] * res[s * H + j];
        cpu_ref::hyper_connection_mix(res, {norm0.ref, d0.ref, u0.ref, iw0.ref}, mr1, ir1, rows);
        cpu_ref::matmul2d(sub_f16.ref, w_f16.ref, proj1, 1, H, Q, Q, Q, H, false, true);
        cpu_ref::hyper_connection_inject(res, proj1, ir1, rows);
        std::array<float, S> sq_ref2{};
        for (std::uint32_t s = 0; s < S; ++s)
            for (std::uint32_t j = 0; j < H; ++j) sq_ref2[s] += res[s * H + j] * res[s * H + j];
        cpu_ref::hyper_connection_mix(res, {norm1.ref, d1.ref, u1.ref, {}}, mr2, {}, rows);

        const HyperConnParams hp_inj{1, H, S, R, rms_norm_eps, 1, {hc_flag_stream_sq_norm | hc_flag_repacked_mix_up, 0}};
        const HyperConnParams hp_fin{1, H, S, R, rms_norm_eps, 0, {hc_flag_stream_sq_norm | hc_flag_repacked_mix_up, 0}};
        {
            Batch batch(rt, "fused HC step 1");
            launch(rt, pipes.get<stream_sq_init>(), hp_inj, {S, 1}, tg256, groups, {streams, sq0});
            launch(rt, pipes.get<hc_q4_down_fused>(), hp_inj, {ceil_div(R + S, 2u), 1}, tg128, groups,
                   {streams, norm0.buffer, sq0, d0.buffer, iw0.buffer, low, inject});
            launch(rt, pipes.get<hc_q4_up_repacked>(), hp_inj, {ceil_div(H, 16u), 1}, tg256, groups,
                   {streams, norm0.buffer, sq0, low, u0_rep, sq1, mixed0});
            launch(rt, pipes.get<linear_q4_inject_sq>(), LmHeadParams{1, H, H, 0}, {ceil_div(H, 16u), 1}, tg256, groups,
                   {sub_in, w_f32.buffer, inject, streams, sq1});
            (void)batch.finish();
        }
        check.compare(mr0, mapped<float>(rt, mixed0));
        check.compare(ir0, mapped<float>(rt, inject));
        check.compare(sq_ref1, mapped<float>(rt, sq1), 2);
        {
            Batch batch(rt, "fused HC step 2");
            launch(rt, pipes.get<hc_q4_down_fused>(), hp_inj, {ceil_div(R + S, 2u), 1}, tg128, groups,
                   {streams, norm0.buffer, sq1, d0.buffer, iw0.buffer, low, inject});
            launch(rt, pipes.get<hc_q4_up_repacked>(), hp_inj, {ceil_div(H, 16u), 1}, tg256, groups,
                   {streams, norm0.buffer, sq1, low, u0_rep, sq0, mixed0});
            launch(rt, pipes.get<linear_q4_half_inject_sq>(), LmHeadParams{1, Q, H, 0}, {ceil_div(H, 16u), 1}, tg256, groups,
                   {sub_f16.buffer, w_f16.buffer, inject, streams, sq0});
            launch(rt, pipes.get<hc_q4_down_fused>(), hp_fin, {ceil_div(R, 2u), 1}, tg128, groups,
                   {streams, norm1.buffer, sq0, d1.buffer, dummy, low, dummy});
            launch(rt, pipes.get<hc_q4_up_repacked>(), hp_fin, {ceil_div(H, 16u), 1}, tg256, groups,
                   {streams, norm1.buffer, sq0, low, u1_rep, sq1, mixed1});
            (void)batch.finish();
        }
        check.compare(mr1, mapped<float>(rt, mixed0));
        check.compare(sq_ref2, mapped<float>(rt, sq0), 2);
        check.compare(res, mapped<float>(rt, streams), 2);
        check.compare(mr2, mapped<float>(rt, mixed1), 2);
    });

    // 2. P2.2 + P2.5 + C9: MoE v2 (interleaved + fused router Top-8 + 4-expert pipelined down + stream_sq).
    vr.test("Wave 2C MoE v2 (interleaved, fused router, 4-expert pipeline, stream_sq)", [&](Comparison& check) {
        Arena mem(rt);
        constexpr std::uint32_t ne = 16; // Full H=2048, I=512, SI=512, TopK=8 fast path!
        const auto x_ref = floats(rng, H, 0.35f);
        const auto streams_init = floats(rng, SH, 0.2f);
        const auto inject_ref = floats(rng, S, 0.8f);
        const auto rlogits_ref = floats(rng, ne, 1.5f);
        const auto gu = affine_q4(mem, rng, ne * 2 * I, H, 128, 0x1p-12f);
        const auto down = affine_q4(mem, rng, ne * H, I, 128, 0x1p-11f);
        const auto sg = affine_q4(mem, rng, SI, H, 64, 0x1p-12f);
        const auto su = affine_q4(mem, rng, SI, H, 64, 0x1p-12f);
        const auto sd = affine_q4(mem, rng, H, SI, 64, 0x1p-11f);
        const auto sw = affine_q4(mem, rng, 1, H, 64, 0x1p-12f);

        // Interleave [E, 2*I, H] -> [E, I, 2, H]
        constexpr std::size_t gu_row_bytes = format::q4_g128_row_bytes(H);
        const auto gu_inter = mem.take(std::uint64_t{ne} * 2 * I * gu_row_bytes);
        const auto* gu_src = rt.map_shared(gu.buffer).data();
        auto* gu_dst = rt.map_shared(gu_inter).data();
        for (std::uint32_t e = 0; e < ne; ++e) {
            const auto* e_src = gu_src + std::size_t{e} * 2 * I * gu_row_bytes;
            auto* e_dst = gu_dst + std::size_t{e} * 2 * I * gu_row_bytes;
            for (std::uint32_t j = 0; j < I; ++j) {
                std::memcpy(e_dst + (2 * j) * gu_row_bytes, e_src + j * gu_row_bytes, gu_row_bytes);
                std::memcpy(e_dst + (2 * j + 1) * gu_row_bytes, e_src + (I + j) * gu_row_bytes, gu_row_bytes);
            }
        }

        const auto input = upload(mem, x_ref);
        const auto rlogits = upload(mem, rlogits_ref);
        const auto inject = upload(mem, inject_ref);
        const auto ids = mem.elements<std::int32_t>(TopK);
        const auto probs = mem.elements(TopK);
        const auto inter = mem.elements<Half>((TopK + 1) * I);
        const auto shared_w = mem.elements(1);

        for (const bool interleaved : {false, true}) {
            for (const bool norm : {false, true}) {
                const auto streams = upload(mem, streams_init);
                const auto sq_out = mem.elements(S, true);
                const std::array w{interleaved ? gu_inter : gu.buffer, down.buffer,
                                   sg.buffer, su.buffer, sd.buffer, sw.buffer};
                MoEParams p_gu{1, H, ne, TopK, I, SI, std::uint32_t(norm),
                               moe_flag_fuse_router_topk | (interleaved ? moe_flag_interleaved_gate_up : 0u)};
                MoEParams p_dr{1, H, ne, TopK, I, SI, std::uint32_t(norm),
                               moe_flag_fuse_hc_inject | moe_flag_accum_stream_sq};
                Batch batch(rt, "MoE v2 parity");
                moe_gate_up_q4_v2(rt, pipes, p_gu, input, rlogits, ids, probs, w, inter, shared_w);
                moe_down_q4_v2(rt, pipes, p_dr, inter, ids, probs, shared_w, w, streams, inject, sq_out);
                (void)batch.finish();

                // CPU reference Top-8
                std::array<std::int32_t, ne> order{};
                std::iota(order.begin(), order.end(), 0);
                std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) { return rlogits_ref[a] > rlogits_ref[b]; });
                std::array<std::int32_t, TopK> ref_ids{};
                std::array<float, TopK> ref_probs{};
                float denom = 0.0f;
                const float max_l = rlogits_ref[order[0]];
                if (norm) {
                    for (std::uint32_t i = 0; i < TopK; ++i) denom += std::exp(rlogits_ref[order[i]] - max_l);
                } else {
                    for (std::uint32_t i = 0; i < ne; ++i) denom += std::exp(rlogits_ref[i] - max_l);
                }
                for (std::uint32_t i = 0; i < TopK; ++i) {
                    ref_ids[i] = order[i];
                    ref_probs[i] = std::exp(rlogits_ref[order[i]] - max_l) / denom;
                }
                check.require(std::ranges::equal(ref_ids, std::span(mapped<std::int32_t>(rt, ids), TopK)),
                              "MoE v2 fused router IDs mismatch");
                check.compare(ref_probs, mapped<float>(rt, probs));

                std::vector<float> expected_y(H, 0.0f);
                std::vector<float> inter_ref((TopK + 1) * I);
                for (std::uint32_t slot = 0; slot <= TopK; ++slot) {
                    const bool is_sh = slot == TopK;
                    const auto g_w = is_sh ? std::span(sg.ref) : std::span(gu.ref).subspan(ref_ids[slot] * 2 * I * H, I * H);
                    const auto u_w = is_sh ? std::span(su.ref) : std::span(gu.ref).subspan((ref_ids[slot] * 2 + 1) * I * H, I * H);
                    auto dst = std::span(inter_ref).subspan(slot * I, I);
                    std::vector<float> ups(I);
                    cpu_ref::matmul2d(x_ref, g_w, dst, 1, I, H, H, H, I, false, true);
                    cpu_ref::matmul2d(x_ref, u_w, ups, 1, I, H, H, H, I, false, true);
                    for (std::uint32_t j = 0; j < I; ++j) dst[j] = static_cast<Half>(dst[j] * sigmoid(dst[j]) * ups[j]);
                }
                const float sh_coeff = sigmoid(std::inner_product(x_ref.begin(), x_ref.end(), sw.ref.begin(), 0.0f));
                std::vector<float> tmp(H);
                for (std::uint32_t slot = 0; slot <= TopK; ++slot) {
                    const bool is_sh = slot == TopK;
                    const auto act = std::span(inter_ref).subspan(slot * I, I);
                    const auto dw = is_sh ? std::span(sd.ref) : std::span(down.ref).subspan(ref_ids[slot] * H * I, H * I);
                    const float c = is_sh ? sh_coeff : ref_probs[slot];
                    cpu_ref::matmul2d(act, dw, tmp, 1, H, I, I, I, H, false, true);
                    for (std::uint32_t j = 0; j < H; ++j) expected_y[j] += c * tmp[j];
                }
                auto res = streams_init;
                cpu_ref::hyper_connection_inject(res, expected_y, inject_ref, 1);
                std::array<float, S> sq_ref{};
                for (std::uint32_t s = 0; s < S; ++s)
                    for (std::uint32_t j = 0; j < H; ++j) sq_ref[s] += res[s * H + j] * res[s * H + j];
                check.compare(res, mapped<float>(rt, streams), 3);
                check.compare(sq_ref, mapped<float>(rt, sq_out), 3);
            }
        }
        // Also verify full 256-expert 8-chunk inline router merge in moe_q4_gate_up_swiglu_v2_kernel!
        {
            Arena small_mem(rt);
            constexpr std::uint32_t sh = 128, smid = 64;
            const auto rx = floats(rng, sh, 0.4f);
            const auto rw = half_random(small_mem, rng, E * H, 0.03f);
            const auto x2048 = floats(rng, H, 0.35f);
            const auto rlog = small_mem.elements(E);
            const auto gu256 = affine_q4(small_mem, rng, E * 2 * smid, sh, 128, 0x1p-12f);
            const auto sg256 = affine_q4(small_mem, rng, smid, sh, 64, 0x1p-12f);
            const auto su256 = affine_q4(small_mem, rng, smid, sh, 64, 0x1p-12f);
            const auto sw256 = affine_q4(small_mem, rng, 1, sh, 64, 0x1p-12f);
            const auto ids256 = small_mem.elements<std::int32_t>(TopK);
            const auto probs256 = small_mem.elements(TopK);
            const auto inter256 = small_mem.elements<Half>((TopK + 1) * smid);
            const auto shw256 = small_mem.elements(1);
            const LinearWeight router_w{pipes, {rw.buffer, DType::FP16}};
            const std::array w256{gu256.buffer, gu256.buffer, sg256.buffer, su256.buffer, sg256.buffer, sw256.buffer};
            std::vector<float> ref_l(E), ref_p(TopK);
            std::vector<std::int32_t> ref_i(TopK);
            cpu_ref::moe_top8(x2048, rw.ref, 1, true, ref_l, ref_p, ref_i);
            Batch batch(rt, "MoE v2 256-expert inline router");
            route_logits_only(rt, pipes, {1, H, E, TopK, I, SI, 1, 0}, upload(small_mem, x2048), router_w, rlog);
            moe_gate_up_q4_v2(rt, pipes, {1, sh, E, TopK, smid, smid, 1, moe_flag_fuse_router_topk},
                              upload(small_mem, rx), rlog, ids256, probs256, w256, inter256, shw256);
            (void)batch.finish();
            check.require(std::ranges::equal(ref_i, std::span(mapped<std::int32_t>(rt, ids256), TopK)),
                          "256-expert inline router IDs mismatch");
            check.compare(ref_p, mapped<float>(rt, probs256));
        }
    });

    // 3. P2.3: deltanet_in_proj_conv1d_q4_g64 + deltanet_decode_regtiled + linear_q4_g64_half_hc_inject_sq.
    vr.test("Wave 2C fused DeltaNet (in_proj+conv1d -> regtiled -> half out_proj+sq)", [&](Comparison& check) {
        Arena mem(rt);
        const auto dp = delta_params(1);
        const auto x_ref = floats(rng, H, 0.35f);
        const auto streams_init = floats(rng, SH, 0.2f);
        const auto inject_ref = floats(rng, S, 0.7f);
        const auto w_qkv = affine_q4(mem, rng, DQKV, H, 64, 0x1p-12f);
        const auto w_z = affine_q4(mem, rng, DV, H, 64, 0x1p-12f);
        const auto w_a = affine_q4(mem, rng, DH, H, 64, 0x1p-12f);
        const auto w_b = affine_q4(mem, rng, DH, H, 64, 0x1p-12f);
        const auto w_out = affine_q4(mem, rng, H, DV, 64, 0x1p-12f);
        const auto conv_w = half_random(mem, rng, DQKV * C, 0.2f);
        auto conv_hist = half_random(mem, rng, DQKV * C, 0.1f);
        const auto a_log = half_random(mem, rng, DH, 0.2f, -2.0f);
        const auto dt_bias = half_random(mem, rng, DH, 0.2f);
        const auto norm_w = half_random(mem, rng, DVD, 0.1f, 1.0f);
        auto rec_ref = floats(rng, DH * DKD * DVD, 0.05f);

        const auto input = upload(mem, x_ref);
        const auto rec_buf = upload(mem, rec_ref);
        const auto streams = upload(mem, streams_init);
        const auto inject = upload(mem, inject_ref);
        const auto sq_out = mem.elements(S, true);
        const auto convolved = mem.elements(DQKV), z_out = mem.elements(DV);
        const auto a_out = mem.elements(DH), b_out = mem.elements(DH), out_half = mem.elements<Half>(DV);

        constexpr std::uint32_t total_rows = DQKV + DV + 2 * DH;
        {
            Batch batch(rt, "fused DeltaNet parity");
            launch(rt, pipes.get<dn_in_proj_conv>(), dp, {ceil_div(total_rows, 8u), 1}, tg128, groups,
                   {input, w_qkv.buffer, w_z.buffer, w_a.buffer, w_b.buffer,
                    conv_hist.buffer, conv_w.buffer, convolved, z_out, a_out, b_out});
            launch(rt, pipes.get<dn_regtiled>(), dp, {DH, 1}, Grid{512}, groups,
                   {convolved, z_out, a_out, b_out, a_log.buffer, dt_bias.buffer, norm_w.buffer, rec_buf, out_half});
            launch(rt, pipes.get<linear_q4_half_inject_sq>(), LmHeadParams{1, DV, H, 0}, {ceil_div(H, 16u), 1}, tg256, groups,
                   {out_half, w_out.buffer, inject, streams, sq_out});
            (void)batch.finish();
        }

        // Exact FP32 reference
        std::vector<float> qkv_r(DQKV), z_r(DV), a_r(DH), b_r(DH);
        cpu_ref::matmul2d(x_ref, w_qkv.ref, qkv_r, 1, DQKV, H, H, H, DQKV, false, true);
        cpu_ref::matmul2d(x_ref, w_z.ref, z_r, 1, DV, H, H, H, DV, false, true);
        cpu_ref::matmul2d(x_ref, w_a.ref, a_r, 1, DH, H, H, H, DH, false, true);
        cpu_ref::matmul2d(x_ref, w_b.ref, b_r, 1, DH, H, H, H, DH, false, true);
        constexpr std::uint32_t kdim = linear_key_dim;
        std::vector<float> q_r(kdim), k_r(kdim), v_r(DV), decay_r(DH), beta_r(DH);
        for (std::uint32_t c = 0; c < DQKV; ++c) {
            auto* old = conv_hist.ref.data() + c * C;
            float acc = 0.0f;
            for (std::uint32_t j = 0; j + 1 < C; ++j) acc += old[j + 1] * conv_w.ref[c * C + j];
            acc += qkv_r[c] * conv_w.ref[c * C + C - 1];
            std::move(old + 1, old + C, old);
            old[C - 1] = static_cast<float>(static_cast<Half>(qkv_r[c]));
            acc *= sigmoid(acc);
            if (c < kdim) q_r[c] = acc;
            else if (c < 2 * kdim) k_r[c - kdim] = acc;
            else v_r[c - 2 * kdim] = acc;
        }
        for (std::uint32_t h = 0; h < DH; ++h) {
            decay_r[h] = -std::exp(a_log.ref[h]) * std::log1p(std::exp(a_r[h] + dt_bias.ref[h]));
            beta_r[h] = sigmoid(b_r[h]);
        }
        std::vector<float> core(DV), normed_out(DV), projected(H);
        cpu_ref::gated_delta_recurrent({q_r, k_r, v_r, decay_r, beta_r}, {{1, 1}, linear_num_key_heads, DKD, DH, DVD},
                                       rec_ref, core);
        cpu_ref::rms_norm_gated(core, norm_w.ref, z_r, normed_out, DH, DVD);
        check.compare(normed_out, mapped<Half>(rt, out_half), 2);
        check.compare(rec_ref, mapped<float>(rt, rec_buf), 2);
        check.compare(conv_hist.ref, mapped<Half>(rt, conv_hist.buffer), 2);
        for (auto& v : normed_out) v = static_cast<float>(static_cast<Half>(v));
        cpu_ref::matmul2d(normed_out, w_out.ref, projected, 1, H, DV, DV, DV, H, false, true);
        auto res = streams_init;
        cpu_ref::hyper_connection_inject(res, projected, inject_ref, 1);
        std::array<float, S> sq_ref{};
        for (std::uint32_t s = 0; s < S; ++s)
            for (std::uint32_t j = 0; j < H; ++j) sq_ref[s] += res[s * H + j] * res[s * H + j];
        check.compare(res, mapped<float>(rt, streams), 3);
        check.compare(sq_ref, mapped<float>(rt, sq_out), 3);
    });

    // 4. C6(a): ple_engram_inject_fp32_kernel (seq_len=1 and seq_len=3, direct FP32 streams + stream_sq_out).
    vr.test(ple_fp32, [&](Comparison& check) {
        Arena mem(rt);
        const auto kn = half_random(mem, rng, SH, 0.03f), qn = half_random(mem, rng, SH, 0.04f);
        const auto cn = half_random(mem, rng, SH, 0.05f), conv = half_random(mem, rng, SH * ple_conv_kernel_size, 0.3f);
        const auto kw = affine_q4(mem, rng, SH, ple_embed_dim, 64, 0x1p-12f);
        const auto vw = affine_q4(mem, rng, H, ple_embed_dim, 64, 0x1p-12f);
        for (const auto t : {1u, 3u}) {
            const auto emb_ref = floats(rng, t * ple_embed_dim, 0.25f);
            const auto s_init = floats(rng, t * SH, 0.2f);
            const auto hist_init = floats(rng, SH * ple_conv_history, 0.02f);
            auto hist_ref = hist_init;
            std::vector<float> key_ref(t * SH), val_ref(t * H), ple_delta(t * SH);
            cpu_ref::matmul2d(emb_ref, kw.ref, key_ref, t, SH, ple_embed_dim, ple_embed_dim, ple_embed_dim, SH, false, true);
            cpu_ref::matmul2d(emb_ref, vw.ref, val_ref, t, H, ple_embed_dim, ple_embed_dim, ple_embed_dim, H, false, true);
            cpu_ref::ple(s_init, emb_ref, {kw.ref, vw.ref, kn.ref, qn.ref, cn.ref, conv.ref}, {1, t}, {}, hist_ref, ple_delta);
            std::vector<float> expected = s_init;
            for (std::size_t i = 0; i < expected.size(); ++i) expected[i] += ple_delta[i];
            std::vector<float> sq_ref(t * S, 0.0f);
            for (std::uint32_t row = 0; row < t; ++row)
                for (std::uint32_t s = 0; s < S; ++s)
                    for (std::uint32_t j = 0; j < H; ++j) {
                        const float v = expected[(row * S + s) * H + j];
                        sq_ref[row * S + s] += v * v;
                    }
            const auto streams = upload(mem, s_init), keys = upload(mem, key_ref), vals = upload(mem, val_ref);
            const auto hist = upload(mem, hist_init);
            const auto sq_out = mem.elements(t * S);
            Batch batch(rt, ple_fp32);
            launch(rt, pipes.get<ple_fp32>(), ple_params(t, ngram_heads * format::engram_row_q4_g64_bytes, DType::Q4_G64),
                   {S, 1}, tg256, groups,
                   {streams, keys, vals, kn.buffer, qn.buffer, cn.buffer, conv.buffer, hist, sq_out});
            (void)batch.finish();
            check.compare(expected, mapped<float>(rt, streams), 2);
            check.compare(hist_ref, mapped<float>(rt, hist), 2);
            check.compare(sq_ref, mapped<float>(rt, sq_out), 2);
        }
    });

    // 5. P2.6 + C6(b): lm_head_q4_g64_argmax_kernel + argmax_stage2_safe_kernel (including NaN detection!).
    vr.test("Wave 2C persistent LM head + NaN-safe argmax", [&](Comparison& check) {
        Arena mem(rt);
        constexpr std::uint32_t vocab = 5003, num_groups = 1024;
        const auto x_ref = floats(rng, H, 0.45f);
        auto w = affine_q4(mem, rng, vocab, H, 64, 0x1p-11f);
        // Force a deterministic cross-partition tie (rows 17 and 4999 identical) so smaller index 17 must win!
        const std::size_t row_bytes = format::q4_g64_row_bytes(H);
        auto* wbytes = rt.map_shared(w.buffer).data();
        std::memcpy(wbytes + std::size_t{4999} * row_bytes, wbytes + std::size_t{17} * row_bytes, row_bytes);
        std::copy_n(w.ref.begin() + std::size_t{17} * H, H, w.ref.begin() + std::size_t{4999} * H);
        // Make rows 17 & 4999 strictly largest by giving them a positive bias bump.
        auto* meta17 = reinterpret_cast<Half*>(wbytes + std::size_t{17} * row_bytes + H / 2);
        auto* meta4999 = reinterpret_cast<Half*>(wbytes + std::size_t{4999} * row_bytes + H / 2);
        const Half bump = static_cast<Half>(2.0f);
        const float delta17 = static_cast<float>(bump) - static_cast<float>(meta17[1]);
        meta17[1] = meta4999[1] = bump;
        for (std::uint32_t j = 0; j < 64; ++j) {
            w.ref[std::size_t{17} * H + j] += delta17;
            w.ref[std::size_t{4999} * H + j] += delta17;
        }
        std::vector<float> ref_logits(vocab);
        cpu_ref::matmul2d(x_ref, w.ref, ref_logits, 1, vocab, H, H, H, vocab, false, true);
        const auto expected_best = static_cast<std::uint32_t>(std::ranges::max_element(ref_logits) - ref_logits.begin());

        const auto input = upload(mem, x_ref);
        const auto pvals = mem.elements(num_groups), pidxs = mem.elements<std::uint32_t>(num_groups);
        const auto pnan = mem.elements<std::uint32_t>(num_groups), out2 = mem.elements<std::uint32_t>(2);
        {
            Batch batch(rt, "persistent lm_head argmax");
            launch(rt, pipes.get<lm_q4_g64_argmax>(), LmHeadParams{1, H, vocab, 0}, {num_groups, 1}, tg256, groups,
                   {input, w.buffer, pvals, pidxs, pnan});
            launch(rt, pipes.get<argmax2_safe>(), num_groups, {1}, tg256, groups, {pvals, pidxs, pnan, out2}, false);
            (void)batch.finish();
        }
        const auto* res = mapped<const std::uint32_t>(rt, out2);
        check.require(res[1] == 0u, "unexpected NaN flag on finite logits");
        check.require(res[0] == expected_best, "wrong argmax index (expected " + std::to_string(expected_best) +
                                               ", got " + std::to_string(res[0]) + ")");

        // C6(b) Partial-NaN test: poison ONLY one vocab row (row 3123) with an FP16 NaN bias while all others are finite!
        std::uint16_t nan_fp16 = 0x7e00u;
        std::memcpy(wbytes + std::size_t{3123} * row_bytes + H / 2 + 2, &nan_fp16, sizeof(nan_fp16));
        {
            Batch batch(rt, "persistent lm_head NaN detection");
            launch(rt, pipes.get<lm_q4_g64_argmax>(), LmHeadParams{1, H, vocab, 0}, {num_groups, 1}, tg256, groups,
                   {input, w.buffer, pvals, pidxs, pnan});
            launch(rt, pipes.get<argmax2_safe>(), num_groups, {1}, tg256, groups, {pvals, pidxs, pnan, out2}, false);
            (void)batch.finish();
        }
        check.require(res[1] == 1u, "partial-NaN logit was masked instead of flagged (C6(b) regression)");
    });

    // 6. C2 + C3 + P2.4: End-to-end fused QSA decode parity at kv_len = 2100 & 2101 (> 2048!) + tie-break stress.
    vr.test("Wave 2C fused QSA long-context decode (kv_len=2100,2101 > 2048)", [&](Comparison& check) {
        Arena mem(rt);
        constexpr std::uint32_t cap = 2200, init_kv = 2099; // 524 complete groups + 3 tail tokens!
        constexpr std::uint32_t init_groups = init_kv / indexer_compress_ratio; // 524
        constexpr std::uint32_t group_cap = ceil_div(cap, indexer_compress_ratio);
        const auto state = qsa_state(mem, cap);

        const auto wq = affine_q4(mem, rng, 2 * Q, H, 64, 0x1p-12f);
        const auto wk = affine_q4(mem, rng, KV, H, 64, 0x1p-12f);
        const auto wv = affine_q4(mem, rng, KV, H, 64, 0x1p-12f);
        const auto wo = affine_q4(mem, rng, H, Q, 64, 0x1p-12f);
        const auto wiq = affine_q4(mem, rng, indexer_qk_dim, H, 64, 0x1p-12f);
        const auto qn = half_random(mem, rng, head_dim, 0.07f);
        const auto kn = half_random(mem, rng, head_dim, 0.06f);
        const auto iqn = half_random(mem, rng, indexer_head_dim, 0.08f);
        const auto ikn = half_random(mem, rng, indexer_head_dim, 0.09f);

        // Seed KV cache [0..2098], compressed group keys [0..523], and 4-slot raw ring [0..2] (tokens 2096..2098).
        cpu_ref::QSAState oracle;
        oracle.kv_len = init_kv;
        oracle.keys.resize(std::size_t{init_kv} * KV);
        oracle.values.resize(std::size_t{init_kv} * KV);
        auto* k_dst = mapped<Half>(rt, state.keys);
        auto* v_dst = mapped<Half>(rt, state.values);
        for (std::size_t i = 0; i < oracle.keys.size(); ++i) {
            const Half kh = static_cast<Half>(0.35f * rng.symmetric());
            const Half vh = static_cast<Half>(0.35f * rng.symmetric());
            k_dst[i] = kh; oracle.keys[i] = static_cast<float>(kh);
            v_dst[i] = vh; oracle.values[i] = static_cast<float>(vh);
        }
        oracle.indexer.group_slots = init_groups;
        oracle.indexer.keys.resize(std::size_t{init_groups} * indexer_head_dim);
        auto* gk_dst = mapped<Half>(rt, state.group_keys);
        for (std::size_t i = 0; i < oracle.indexer.keys.size(); ++i) {
            const Half gh = static_cast<Half>(0.45f * rng.symmetric());
            gk_dst[i] = gh; oracle.indexer.keys[i] = static_cast<float>(gh);
        }
        oracle.indexer.tail.assign(indexer_compress_ratio * qsa_raw_slot_elems, 0.0f);
        auto* ring_dst = mapped<Half>(rt, state.raw_keys);
        for (std::uint32_t slot = 0; slot < 3; ++slot) {
            const std::int32_t p_tok = static_cast<std::int32_t>(init_groups * indexer_compress_ratio + slot);
            std::array<float, rotary_dim> cf{}, sf{};
            cpu_ref::rope_frequencies({&p_tok, 1}, {1, 1}, 1, cf, sf);
            const std::size_t base = slot * qsa_raw_slot_elems;
            for (std::uint32_t i = 0; i < indexer_head_dim; ++i) {
                const Half rh = static_cast<Half>(0.4f * rng.symmetric());
                ring_dst[base + i] = rh;
                oracle.indexer.tail[base + i] = static_cast<float>(rh);
            }
            for (std::uint32_t i = 0; i < rotary_dim; ++i) {
                const Half ch = static_cast<Half>(cf[i]), sh = static_cast<Half>(sf[i]);
                ring_dst[base + indexer_head_dim + i] = ch;
                ring_dst[base + indexer_head_dim + rotary_dim + i] = sh;
                oracle.indexer.tail[base + indexer_head_dim + i] = static_cast<float>(ch);
                oracle.indexer.tail[base + indexer_head_dim + rotary_dim + i] = static_cast<float>(sh);
            }
        }

        const cpu_ref::QSAWeights ref_w{wq.ref, wk.ref, wv.ref, wo.ref, qn.ref, kn.ref,
                                        {wiq.ref, iqn.ref, ikn.ref}};
        const auto step_buf = mem.take(sizeof(DecodeStepState));
        const auto qg = mem.elements(2 * Q), kf = mem.elements(KV), vf = mem.elements(KV), iqk = mem.elements(indexer_qk_dim);
        const auto query = mem.elements<Half>(Q), gate = mem.elements<Half>(Q), idx_q = mem.elements<Half>(indexer_n_heads * indexer_head_dim);
        const auto scores = mem.elements(group_cap), selected = mem.elements<std::int32_t>(indexer_max_selected);
        const auto part_o = mem.elements(std::uint64_t{num_attention_heads} * FusedDecodePlan::qsa_partitions * head_dim);
        const auto part_ml = mem.elements(std::uint64_t{num_attention_heads} * FusedDecodePlan::qsa_partitions * 2);
        const auto out_half = mem.elements<Half>(Q);

        // Step A: pos = 2099 (kv_len = 2100 -> completes group 524 inline from 4-slot ring; 525 groups > 512!)
        // Step B: pos = 2100 (kv_len = 2101 -> 525 complete groups > 512 + 1 tail token = 2100!)
        for (const std::uint32_t pos : {2099u, 2100u}) {
            const auto x_ref = floats(rng, H, 0.35f);
            const auto streams_init = floats(rng, SH, 0.18f);
            const auto inject_ref = floats(rng, S, 0.75f);
            const auto input = upload(mem, x_ref);
            const auto streams = upload(mem, streams_init);
            const auto inject = upload(mem, inject_ref);
            const auto sq_out = mem.elements(S, true);
            *mapped<DecodeStepState>(rt, step_buf) = make_decode_step_state(pos, cap);

            const QSAParams qp{1, 1, pos + 1, cap, H, num_attention_heads, num_key_value_heads, head_dim, rotary_dim, 0,
                               rms_norm_eps, 1.0f / std::sqrt(static_cast<float>(head_dim))};
            constexpr std::uint32_t total_qsa_rows = 2 * Q + 2 * KV + indexer_qk_dim;
            {
                Batch batch(rt, "fused QSA long-ctx");
                launch(rt, pipes.get<qsa_qkv_idx_proj>(), qp, {ceil_div(total_qsa_rows, 8u), 1}, tg128, groups,
                       {input, wq.buffer, wk.buffer, wv.buffer, wiq.buffer, qg, kf, vf, iqk});
                launch(rt, pipes.get<qsa_norm_rope_fused>(), step_buf, {19, 1}, tg256, groups,
                       {qg, kf, vf, iqk, qn.buffer, kn.buffer, iqn.buffer, ikn.buffer,
                        query, gate, state.keys, state.values, idx_q, state.raw_keys, state.group_keys});
                launch(rt, pipes.get<qsa_idx_score_decode>(), step_buf, {FusedDecodePlan::idx_score_tgs, 1}, tg256, groups,
                       {idx_q, state.group_keys, scores});
                launch(rt, pipes.get<qsa_idx_topk_fast>(), step_buf, {1}, tg256, groups, {scores, selected});
                launch(rt, pipes.get<qsa_sparse_flash>(), step_buf, {4, FusedDecodePlan::qsa_partitions, 1}, tg256, groups,
                       {query, state.keys, state.values, selected, part_o, part_ml});
                launch(rt, pipes.get<qsa_sparse_combine>(), step_buf, {num_attention_heads, 1}, tg256, groups,
                       {part_o, part_ml, gate, out_half, constant(rt, FusedDecodePlan::qsa_partitions)});
                launch(rt, pipes.get<linear_q4_half_inject_sq>(), LmHeadParams{1, Q, H, 0}, {ceil_div(H, 16u), 1}, tg256, groups,
                       {out_half, wo.buffer, inject, streams, sq_out});
                (void)batch.finish();
            }

            // CPU oracle at kv_len = pos + 1
            const std::int32_t pos_i = static_cast<std::int32_t>(pos);
            std::array<float, rotary_dim> cos{}, sin{};
            cpu_ref::rope_frequencies({&pos_i, 1}, {1, 1}, 1, cos, sin);
            std::vector<std::int32_t> counts(pos + 2);
            std::iota(counts.begin(), counts.end(), 0);
            std::vector<float> expected_out(H);
            cpu_ref::qsa(x_ref, cos, sin, ref_w, {1, 1}, {counts, pos + 2, false}, oracle, expected_out);

            // Check newly compressed group 524 on pos == 2099
            if (pos == 2099u) {
                check.compare(std::span(oracle.indexer.keys).subspan(524 * indexer_head_dim, indexer_head_dim),
                              mapped<Half>(rt, state.group_keys) + 524 * indexer_head_dim, 4);
            }
            // Check tail inclusion on pos == 2100 (kv_len = 2101)
            const auto* sel_ptr = mapped<const std::int32_t>(rt, selected);
            if (pos == 2100u) {
                check.require(sel_ptr[indexer_budget] == 2100 && sel_ptr[indexer_budget + 1] == -1 &&
                              sel_ptr[indexer_budget + 2] == -1, "long-ctx tail selection mismatch at kv_len=2101");
            } else {
                check.require(sel_ptr[indexer_budget] == -1 && sel_ptr[indexer_budget + 1] == -1 &&
                              sel_ptr[indexer_budget + 2] == -1, "long-ctx empty tail mismatch at kv_len=2100");
            }
            auto res = streams_init;
            cpu_ref::hyper_connection_inject(res, expected_out, inject_ref, 1);
            std::array<float, S> sq_ref{};
            for (std::uint32_t s = 0; s < S; ++s)
                for (std::uint32_t j = 0; j < H; ++j) sq_ref[s] += res[s * H + j] * res[s * H + j];
            check.compare(res, mapped<float>(rt, streams), 4);
            check.compare(sq_ref, mapped<float>(rt, sq_out), 4);
        }

        // Excess-ties stress test on qsa_indexer_topk_fast_kernel (600 groups, many tied at threshold!).
        {
            constexpr std::uint32_t g_total = 600, kv_n = g_total * indexer_compress_ratio + 2;
            std::vector<float> tie_scores(g_total);
            for (std::uint32_t g = 0; g < g_total; ++g) {
                if (g % 3 == 0) tie_scores[g] = 5.0f;       // 200 strictly greater
                else if (g % 3 == 1) tie_scores[g] = 2.0f;  // 200 tied high
                else tie_scores[g] = 1.0f;                  // 200 tied AT the Top-512 threshold (need 112 smallest!)
            }
            auto st = make_decode_step_state(kv_n - 1, kv_n + 16);
            st.group_capacity = g_total;
            const auto st_buf = mem.put(std::span<const DecodeStepState>(&st, 1));
            const auto sc_buf = upload(mem, tie_scores);
            const auto sel_buf = mem.elements<std::int32_t>(indexer_max_selected);
            Batch batch(rt, "topk fast tie-break");
            launch(rt, pipes.get<qsa_idx_topk_fast>(), st_buf, {1}, tg256, groups, {sc_buf, sel_buf}, false);
            (void)batch.finish();

            std::vector<std::uint32_t> order(g_total);
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) { return tie_scores[a] > tie_scores[b]; });
            const auto* got = mapped<const std::int32_t>(rt, sel_buf);
            for (std::uint32_t i = 0; i < indexer_budget; ++i) {
                const int want = static_cast<int>(order[i / indexer_compress_ratio] * indexer_compress_ratio + (i % indexer_compress_ratio));
                if (got[i] != want) {
                    check.require(false, "topk_fast tie-break mismatch at slot " + std::to_string(i));
                    break;
                }
            }
            check.require(got[indexer_budget] == static_cast<int>(g_total * indexer_compress_ratio) &&
                          got[indexer_budget + 1] == static_cast<int>(g_total * indexer_compress_ratio + 1) &&
                          got[indexer_budget + 2] == -1, "topk_fast tail mismatch in tie test");
        }
    });

    // 7. P1.1 + P1.2: Reusable Metal 4 Indirect Batch + MTLSharedEvent cross-thread signaling.
    vr.test("Wave 2C Metal 4 reusable batch + MTLSharedEvent overlap", [&](Comparison& check) {
        Arena mem(rt);
        const auto norm = half_random(mem, rng, SH, 0.05f);
        const auto d = affine_q4(mem, rng, R, SH, 64, 0x1p-12f);
        const auto u = affine_q4(mem, rng, SH, R);
        const auto iw = affine_q4(mem, rng, S, SH, 64, 0x1p-12f);
        const auto u_rep = mem.take(hc_repacked_up_bytes);
        repack_hc_mix_up(rt.map_shared(u.buffer).data(), rt.map_shared(u_rep).data());

        const auto streams = mem.elements(SH);
        const auto sq_buf = mem.take(512, {}, true);
        const auto sq0 = sub_slice(sq_buf, 0, S * sizeof(float));
        const auto sq1 = sub_slice(sq_buf, 256, S * sizeof(float));
        const auto low = mem.elements(R), inject = mem.elements(S), mixed = mem.elements(H);

        const HyperConnParams hp{1, H, S, R, rms_norm_eps, 1, {hc_flag_stream_sq_norm | hc_flag_repacked_mix_up, 0}};
        EventHandle ev = rt.create_shared_event("verify reusable event");
        ReusableBatchHandle rb{};
        try {
            rt.begin_reusable_batch("verify reusable HC");
            launch(rt, pipes.get<stream_sq_init>(), hp, {S, 1}, tg256, groups, {streams, sq0});
            launch(rt, pipes.get<hc_q4_down_fused>(), hp, {ceil_div(R + S, 2u), 1}, tg128, groups,
                   {streams, norm.buffer, sq0, d.buffer, iw.buffer, low, inject});
            launch(rt, pipes.get<hc_q4_up_repacked>(), hp, {ceil_div(H, 16u), 1}, tg256, groups,
                   {streams, norm.buffer, sq0, low, u_rep, sq1, mixed}, false);
            rb = rt.finish_reusable_batch();

            for (std::uint64_t iter = 1; iter <= 3; ++iter) {
                const auto s_host = floats(rng, SH, 0.25f);
                std::memcpy(rt.map_shared(streams).data(), s_host.data(), s_host.size() * sizeof(float));
                std::vector<float> mr(H), ir(S);
                cpu_ref::hyper_connection_mix(s_host, {norm.ref, d.ref, u.ref, iw.ref}, mr, ir, 1);

                std::thread signaler;
                Submission sub{};
                if (iter >= 2) {
                    sub = rt.submit_reusable(rb, std::pair{ev, iter});
                    signaler = std::thread([&rt, ev, iter] { rt.signal_shared_event(ev, iter); });
                } else {
                    sub = rt.submit_reusable(rb);
                }
                (void)rt.wait(sub);
                if (signaler.joinable()) signaler.join();
                check.compare(mr, mapped<float>(rt, mixed));
                check.compare(ir, mapped<float>(rt, inject));
            }
            rt.release_reusable_batch(rb);
            rt.release_shared_event(ev);
        } catch (...) {
            if (rb.id) { try { rt.release_reusable_batch(rb); } catch (...) {} }
            if (ev.id) { try { rt.release_shared_event(ev); } catch (...) {} }
            throw;
        }
    });
}

// Part C comprehensive GPU-vs-FP32-CPU parity tests (0 skips!).
void verify_part_c(Metal4Runtime& rt, const PipelineCache& pipes, VerifyRun& vr, Random& rng) {
    // 1. MTP pre-FC + full 1-layer MTP forward parity vs cpu_ref::mtp_pre_fc_ref & cpu_ref::mtp_layer_ref.
    vr.test("Part C MTP pre-FC + full 1-layer MTP forward parity", [&](Comparison& check) {
        Arena mem(rt);
        // Sub-check A: mtp_pre_fc_norm_kernel + mtp_fc_proj_sq_q4_g64_kernel (rows=1 and rows=3).
        const auto pfn_e = half_random(mem, rng, H, 0.06f);
        const auto pfn_h = half_random(mem, rng, SH, 0.06f);
        const auto fc_e = affine_q4(mem, rng, H, H, 64, 0x1p-12f);
        const auto fc_h = affine_q4(mem, rng, H, H, 64, 0x1p-12f);
        for (const std::uint32_t rows : {1u, 3u}) {
            const auto emb_ref = floats(rng, rows * H, 0.35f);
            const auto hid_ref = floats(rng, rows * SH, 0.25f);
            const auto emb_buf = upload(mem, emb_ref), hid_buf = upload(mem, hid_ref);
            const auto e_norm = mem.elements(rows * H), h_norm = mem.elements(rows * SH);
            const auto out_streams = mem.elements(rows * SH), out_sq = mem.elements(rows * S);
            const HyperConnParams pre_p{rows, H, S, R, rms_norm_eps, 0, {}};
            {
                Batch batch(rt, "MTP pre-FC parity");
                launch(rt, pipes.get<mtp_pre_fc_norm>(), pre_p, {2, rows}, tg256, groups,
                       {emb_buf, hid_buf, pfn_e.buffer, pfn_h.buffer, e_norm, h_norm, out_sq});
                launch(rt, pipes.get<mtp_fc_proj_sq>(), pre_p, {ceil_div(H, 4u), rows}, tg128, groups,
                       {e_norm, h_norm, fc_e.buffer, fc_h.buffer, out_streams, out_sq}, false);
                (void)batch.finish();
            }
            std::vector<float> ref_streams(rows * SH);
            cpu_ref::mtp_pre_fc_ref(hid_ref, emb_ref, pfn_h.ref, pfn_e.ref,
                                    {fc_e.ref, H, H}, {fc_h.ref, H, H}, rows, ref_streams, rms_norm_eps);
            std::vector<float> ref_sq(rows * S, 0.0f);
            for (std::uint32_t r = 0; r < rows; ++r)
                for (std::uint32_t s = 0; s < S; ++s)
                    for (std::uint32_t j = 0; j < H; ++j) {
                        const float v = ref_streams[(r * S + s) * H + j];
                        ref_sq[r * S + s] += v * v;
                    }
            check.compare(ref_streams, mapped<float>(rt, out_streams), 2);
            check.compare(ref_sq, mapped<float>(rt, out_sq), 2);
        }

        // Sub-check B: Full 1-layer MTP forward chained across 2 steps (pos=0 -> pos=1) vs cpu_ref::mtp_layer_ref!
        constexpr std::uint32_t ne = 16, vocab = 2048, cap = 16;
        const auto attn_norm = half_random(mem, rng, SH, 0.05f);
        const auto attn_down = affine_q4(mem, rng, R, SH, 64, 0x1p-12f);
        const auto attn_up = affine_q4(mem, rng, SH, R);
        const auto attn_inj = affine_q4(mem, rng, S, SH, 64, 0x1p-12f);
        const auto mlp_norm = half_random(mem, rng, SH, 0.05f);
        const auto mlp_down = affine_q4(mem, rng, R, SH, 64, 0x1p-12f);
        const auto mlp_up = affine_q4(mem, rng, SH, R);
        const auto mlp_inj = affine_q4(mem, rng, S, SH, 64, 0x1p-12f);
        const auto fin_norm = half_random(mem, rng, SH, 0.05f);
        const auto fin_down = affine_q4(mem, rng, R, SH, 64, 0x1p-12f);
        const auto fin_up = affine_q4(mem, rng, SH, R);
        const auto attn_up_rep = mem.take(hc_repacked_up_bytes);
        const auto mlp_up_rep = mem.take(hc_repacked_up_bytes);
        const auto fin_up_rep = mem.take(hc_repacked_up_bytes);
        repack_hc_mix_up(rt.map_shared(attn_up.buffer).data(), rt.map_shared(attn_up_rep).data());
        repack_hc_mix_up(rt.map_shared(mlp_up.buffer).data(), rt.map_shared(mlp_up_rep).data());
        repack_hc_mix_up(rt.map_shared(fin_up.buffer).data(), rt.map_shared(fin_up_rep).data());

        const auto wq = affine_q4(mem, rng, 2 * Q, H, 64, 0x1p-12f);
        const auto wk = affine_q4(mem, rng, KV, H, 64, 0x1p-12f);
        const auto wv = affine_q4(mem, rng, KV, H, 64, 0x1p-12f);
        const auto wo = affine_q4(mem, rng, H, Q, 64, 0x1p-12f);
        const auto wiq = affine_q4(mem, rng, indexer_qk_dim, H, 64, 0x1p-12f);
        const auto qn = half_random(mem, rng, head_dim, 0.06f);
        const auto kn = half_random(mem, rng, head_dim, 0.06f);
        const auto iqn = half_random(mem, rng, indexer_head_dim, 0.06f);
        const auto ikn = half_random(mem, rng, indexer_head_dim, 0.06f);

        const auto router_w = half_random(mem, rng, ne * H, 0.03f);
        const auto gu = affine_q4(mem, rng, ne * 2 * I, H, 128, 0x1p-12f);
        const auto dn = affine_q4(mem, rng, ne * H, I, 128, 0x1p-12f);
        const auto sg = affine_q4(mem, rng, SI, H, 64, 0x1p-12f);
        const auto su = affine_q4(mem, rng, SI, H, 64, 0x1p-12f);
        const auto sd = affine_q4(mem, rng, H, SI, 64, 0x1p-12f);
        const auto sw = affine_q4(mem, rng, 1, H, 64, 0x1p-12f);
        const auto lm_w = affine_q4(mem, rng, vocab, H, 64, 0x1p-11f);

        // Interleave [ne, 2*I, H] -> [ne, I, 2, H]
        constexpr std::size_t gu_row_bytes = format::q4_g128_row_bytes(H);
        const auto gu_inter = mem.take(std::uint64_t{ne} * 2 * I * gu_row_bytes);
        for (std::uint32_t e = 0; e < ne; ++e) {
            const auto* src_e = rt.map_shared(gu.buffer).data() + std::size_t{e} * 2 * I * gu_row_bytes;
            auto* dst_e = rt.map_shared(gu_inter).data() + std::size_t{e} * 2 * I * gu_row_bytes;
            for (std::uint32_t j = 0; j < I; ++j) {
                std::memcpy(dst_e + (2 * j) * gu_row_bytes, src_e + j * gu_row_bytes, gu_row_bytes);
                std::memcpy(dst_e + (2 * j + 1) * gu_row_bytes, src_e + (I + j) * gu_row_bytes, gu_row_bytes);
            }
        }

        const auto qsa_st = qsa_state(mem, cap);
        const auto step_buf = mem.take(sizeof(DecodeStepState));
        const auto embed_in = mem.elements(H), h_in = mem.elements(SH);
        const auto e_norm = mem.elements(H), h_norm = mem.elements(SH);
        const auto streams = mem.elements(SH), mixed = mem.elements(H), inject = mem.elements(S), low = mem.elements(R);
        const auto dummy = mem.take(16, {}, true);
        const auto sq_buf = mem.take(512, {}, true);
        const auto sq0 = sub_slice(sq_buf, 0, S * sizeof(float));
        const auto sq1 = sub_slice(sq_buf, 256, S * sizeof(float));
        const auto qg = mem.elements(2 * Q), kf = mem.elements(KV), vf = mem.elements(KV), iqk = mem.elements(indexer_qk_dim);
        const auto query = mem.elements<Half>(Q), gate = mem.elements<Half>(Q), idx_q = mem.elements<Half>(indexer_n_heads * indexer_head_dim);
        const auto selected = mem.elements<std::int32_t>(indexer_max_selected);
        const auto part_o = mem.elements(std::uint64_t{num_attention_heads} * MtpPlan::qsa_partitions * head_dim);
        const auto part_ml = mem.elements(std::uint64_t{num_attention_heads} * MtpPlan::qsa_partitions * 2);
        const auto out_half = mem.elements<Half>(Q);
        const auto rlog = mem.elements(ne), ids = mem.elements<std::int32_t>(TopK), probs = mem.elements(TopK);
        const auto moe_inter = mem.elements<Half>((TopK + 1) * I), moe_sh = mem.elements(1);
        const auto pvals = mem.elements(256), pidxs = mem.elements<std::uint32_t>(256);
        const auto pnan = mem.elements<std::uint32_t>(256), argout = mem.elements<std::uint32_t>(2);
        const std::array moe_w_arr{gu_inter, dn.buffer, sg.buffer, su.buffer, sd.buffer, sw.buffer};
        const LinearWeight router_lw{pipes, {router_w.buffer, DType::FP16}};

        const cpu_ref::MTPWeights ref_mtp{
            pfn_e.ref, pfn_h.ref, {fc_e.ref, H, H}, {fc_h.ref, H, H},
            {attn_norm.ref, attn_down.ref, attn_up.ref, attn_inj.ref},
            {mlp_norm.ref, mlp_down.ref, mlp_up.ref, mlp_inj.ref},
            {fin_norm.ref, fin_down.ref, fin_up.ref, {}},
            {wq.ref, wk.ref, wv.ref, wo.ref, qn.ref, kn.ref, {wiq.ref, iqn.ref, ikn.ref}},
            {router_w.ref, gu.ref, dn.ref, {sg.ref, su.ref, sd.ref}, sw.ref}};
        cpu_ref::QSAState ref_cache;
        std::vector<float> cur_h = floats(rng, SH, 0.22f);

        for (std::uint32_t pos = 0; pos < 2; ++pos) {
            const auto cur_e = floats(rng, H, 0.30f);
            std::memcpy(mapped<float>(rt, embed_in), cur_e.data(), H * sizeof(float));
            std::memcpy(mapped<float>(rt, h_in), cur_h.data(), SH * sizeof(float));
            *mapped<DecodeStepState>(rt, step_buf) = make_decode_step_state(pos, cap, 1);

            const HyperConnParams pre_p{1, H, S, R, rms_norm_eps, 0, {}};
            const HyperConnParams hc_inj{1, H, S, R, rms_norm_eps, 1, {hc_flag_stream_sq_norm | hc_flag_repacked_mix_up, 0}};
            const HyperConnParams hc_fin{1, H, S, R, rms_norm_eps, 0, {hc_flag_stream_sq_norm | hc_flag_repacked_mix_up, 0}};
            const QSAParams qp{1, 1, pos + 1, cap, H, num_attention_heads, num_key_value_heads, head_dim, rotary_dim, 0,
                               rms_norm_eps, 1.0f / std::sqrt(static_cast<float>(head_dim))};
            constexpr std::uint32_t total_qsa_rows = 2 * Q + 2 * KV + indexer_qk_dim;
            {
                Batch batch(rt, "MTP 1-layer full parity");
                launch(rt, pipes.get<mtp_pre_fc_norm>(), pre_p, {2, 1}, tg256, groups,
                       {embed_in, h_in, pfn_e.buffer, pfn_h.buffer, e_norm, h_norm, sq0});
                launch(rt, pipes.get<mtp_fc_proj_sq>(), pre_p, {ceil_div(H, 4u), 1}, tg128, groups,
                       {e_norm, h_norm, fc_e.buffer, fc_h.buffer, streams, sq0});
                // Attn HC
                launch(rt, pipes.get<hc_q4_down_fused>(), hc_inj, {ceil_div(R + S, 2u), 1}, tg128, groups,
                       {streams, attn_norm.buffer, sq0, attn_down.buffer, attn_inj.buffer, low, inject});
                launch(rt, pipes.get<hc_q4_up_repacked>(), hc_inj, {ceil_div(H, 16u), 1}, tg256, groups,
                       {streams, attn_norm.buffer, sq0, low, attn_up_rep, sq1, mixed});
                // QSA
                launch(rt, pipes.get<qsa_qkv_idx_proj>(), qp, {ceil_div(total_qsa_rows, 8u), 1}, tg128, groups,
                       {mixed, wq.buffer, wk.buffer, wv.buffer, wiq.buffer, qg, kf, vf, iqk});
                launch(rt, pipes.get<qsa_norm_rope_fused>(), step_buf, {19, 1}, tg256, groups,
                       {qg, kf, vf, iqk, qn.buffer, kn.buffer, iqn.buffer, ikn.buffer,
                        query, gate, qsa_st.keys, qsa_st.values, idx_q, qsa_st.raw_keys, qsa_st.group_keys});
                launch(rt, pipes.get<qsa_sparse_flash>(), step_buf, {4, MtpPlan::qsa_partitions, 1}, tg256, groups,
                       {query, qsa_st.keys, qsa_st.values, selected, part_o, part_ml});
                launch(rt, pipes.get<qsa_sparse_combine>(), step_buf, {num_attention_heads, 1}, tg256, groups,
                       {part_o, part_ml, gate, out_half, constant(rt, MtpPlan::qsa_partitions)});
                launch(rt, pipes.get<linear_q4_half_inject_sq>(), LmHeadParams{1, Q, H, 0}, {ceil_div(H, 8u), 1}, tg128, groups,
                       {out_half, wo.buffer, inject, streams, sq1});
                // MLP HC + MoE v2
                launch(rt, pipes.get<hc_q4_down_fused>(), hc_inj, {ceil_div(R + S, 2u), 1}, tg128, groups,
                       {streams, mlp_norm.buffer, sq1, mlp_down.buffer, mlp_inj.buffer, low, inject});
                launch(rt, pipes.get<hc_q4_up_repacked>(), hc_inj, {ceil_div(H, 16u), 1}, tg256, groups,
                       {streams, mlp_norm.buffer, sq1, low, mlp_up_rep, sq0, mixed});
                MoEParams m_gu{1, H, ne, TopK, I, SI, 1u, moe_flag_fuse_router_topk | moe_flag_interleaved_gate_up};
                route_logits_only(rt, pipes, m_gu, mixed, router_lw, rlog);
                moe_gate_up_q4_v2(rt, pipes, m_gu, mixed, rlog, ids, probs, moe_w_arr, moe_inter, moe_sh);
                MoEParams m_dr{1, H, ne, TopK, I, SI, 1u, moe_flag_fuse_hc_inject | moe_flag_accum_stream_sq};
                moe_down_q4_v2(rt, pipes, m_dr, moe_inter, ids, probs, moe_sh, moe_w_arr, streams, inject, sq0, true);
                // Final HC + LM Head Argmax
                launch(rt, pipes.get<hc_q4_down_fused>(), hc_fin, {ceil_div(R, 2u), 1}, tg128, groups,
                       {streams, fin_norm.buffer, sq0, fin_down.buffer, dummy, low, dummy});
                launch(rt, pipes.get<hc_q4_up_repacked>(), hc_fin, {ceil_div(H, 16u), 1}, tg256, groups,
                       {streams, fin_norm.buffer, sq0, low, fin_up_rep, sq1, mixed});
                launch(rt, pipes.get<lm_q4_g64_argmax>(), LmHeadParams{1, H, vocab, 0}, {256, 1}, tg256, groups,
                       {mixed, lm_w.buffer, pvals, pidxs, pnan});
                launch(rt, pipes.get<argmax2_safe>(), 256u, {1}, tg256, groups, {pvals, pidxs, pnan, argout}, false);
                (void)batch.finish();
            }

            const std::int32_t pos_i = static_cast<std::int32_t>(pos);
            std::array<float, rotary_dim> cos{}, sin{};
            cpu_ref::rope_frequencies({&pos_i, 1}, {1, 1}, 1, cos, sin);
            std::vector<std::int32_t> counts(pos + 2);
            std::iota(counts.begin(), counts.end(), 0);
            std::vector<float> ref_h_out(SH), ref_mixed(H), ref_logits(vocab);
            cpu_ref::mtp_layer_ref(cur_h, cur_e, cos, sin, ref_mtp, {1, 1}, {counts, pos + 2, false},
                                   true, ref_cache, ref_h_out, ref_mixed, lm_w.ref, ref_logits);
            check.compare(ref_h_out, mapped<float>(rt, streams), 4);
            check.compare(ref_mixed, mapped<float>(rt, mixed), 4);
            const auto* ao = mapped<const std::uint32_t>(rt, argout);
            const auto ref_best = static_cast<std::uint32_t>(std::ranges::max_element(ref_logits) - ref_logits.begin());
            check.require(ao[1] == 0u && ao[0] == ref_best, "MTP 1-layer greedy token mismatch at pos " + std::to_string(pos));
            // Chain GPU mtp_hidden_out into pos+1 (MTP-1 -> MTP-2 chaining!).
            cur_h = ref_h_out;
        }
    });

    // 2. Batched M=4 1x-weight-read Q4 linear + HC mix_down/mix_up + batched LM head argmax.
    vr.test("Part C batched M=4 Q4 linear + HC mix + batched LM head argmax", [&](Comparison& check) {
        Arena mem(rt);
        constexpr std::uint32_t M = 4;
        // 2a: linear_q4_g64_batch_kernel at K=512 and K=2048.
        for (const std::uint32_t k : {512u, H}) {
            constexpr std::uint32_t n = 131;
            const auto x_ref = floats(rng, M * k, 0.4f);
            const auto w = affine_q4(mem, rng, n, k, 64, 0x1p-12f);
            const auto x_buf = upload(mem, x_ref), y_buf = mem.elements(M * n);
            Batch batch(rt, linear_q4_batch);
            launch(rt, pipes.get<linear_q4_batch>(), LmHeadParams{M, k, n, 0}, {ceil_div(n, 8u)}, tg128, groups,
                   {x_buf, w.buffer, y_buf}, false);
            (void)batch.finish();
            std::vector<float> expected(M * n);
            cpu_ref::matmul2d(x_ref, w.ref, expected, M, n, k, k, k, n, false, true);
            check.compare(expected, mapped<float>(rt, y_buf), 2);
        }
        // 2b: Batched HC mix_down + mix_up + FP32 & FP16 inject_sq (M=4).
        const auto s0 = floats(rng, M * SH, 0.25f);
        const auto sub_f32 = floats(rng, M * H, 0.30f);
        const auto sub_f16 = half_random(mem, rng, M * Q, 0.25f);
        const auto norm0 = half_random(mem, rng, SH, 0.05f);
        const auto d0 = affine_q4(mem, rng, R, SH, 64, 0x1p-12f);
        const auto u0 = affine_q4(mem, rng, SH, R);
        const auto iw0 = affine_q4(mem, rng, S, SH, 64, 0x1p-12f);
        const auto w_f32 = affine_q4(mem, rng, H, H, 64, 0x1p-12f);
        const auto w_f16 = affine_q4(mem, rng, H, Q, 64, 0x1p-12f);
        const auto u0_rep = mem.take(hc_repacked_up_bytes);
        repack_hc_mix_up(rt.map_shared(u0.buffer).data(), rt.map_shared(u0_rep).data());

        const auto streams = upload(mem, s0), sub_in = upload(mem, sub_f32);
        const auto sq_buf = mem.take(512, {}, true);
        const auto sq0 = sub_slice(sq_buf, 0, M * S * sizeof(float));
        const auto sq1 = sub_slice(sq_buf, 256, M * S * sizeof(float));
        const auto low = mem.elements(M * R), inject = mem.elements(M * S), mixed = mem.elements(M * H);
        const HyperConnParams hp{M, H, S, R, rms_norm_eps, 1, {hc_flag_stream_sq_norm | hc_flag_repacked_mix_up, 0}};
        {
            Batch batch(rt, "batched M=4 HC + inject_sq");
            launch(rt, pipes.get<stream_sq_init>(), hp, {S, M}, tg256, groups, {streams, sq0});
            launch(rt, pipes.get<hc_q4_down_fused_batch>(), hp, {ceil_div(R + S, 2u)}, tg128, groups,
                   {streams, norm0.buffer, sq0, d0.buffer, iw0.buffer, low, inject});
            launch(rt, pipes.get<hc_q4_up_repacked_batch>(), hp, {ceil_div(H, 16u)}, tg256, groups,
                   {streams, norm0.buffer, sq0, low, u0_rep, sq1, mixed});
            launch(rt, pipes.get<linear_q4_inject_sq_batch>(), LmHeadParams{M, H, H, 0}, {ceil_div(H, 8u)}, tg128, groups,
                   {sub_in, w_f32.buffer, inject, streams, sq1});
            launch(rt, pipes.get<hc_q4_down_fused_batch>(), hp, {ceil_div(R + S, 2u)}, tg128, groups,
                   {streams, norm0.buffer, sq1, d0.buffer, iw0.buffer, low, inject});
            launch(rt, pipes.get<hc_q4_up_repacked_batch>(), hp, {ceil_div(H, 16u)}, tg256, groups,
                   {streams, norm0.buffer, sq1, low, u0_rep, sq0, mixed});
            launch(rt, pipes.get<linear_q4_half_inject_sq_batch>(), LmHeadParams{M, Q, H, 0}, {ceil_div(H, 8u)}, tg128, groups,
                   {sub_f16.buffer, w_f16.buffer, inject, streams, sq0}, false);
            (void)batch.finish();
        }
        auto res = s0;
        std::vector<float> mr(M * H), ir(M * S), p0(M * H), p1(M * H);
        cpu_ref::hyper_connection_mix(res, {norm0.ref, d0.ref, u0.ref, iw0.ref}, mr, ir, M);
        cpu_ref::matmul2d(sub_f32, w_f32.ref, p0, M, H, H, H, H, H, false, true);
        cpu_ref::hyper_connection_inject(res, p0, ir, M);
        cpu_ref::hyper_connection_mix(res, {norm0.ref, d0.ref, u0.ref, iw0.ref}, mr, ir, M);
        cpu_ref::matmul2d(sub_f16.ref, w_f16.ref, p1, M, H, Q, Q, Q, H, false, true);
        cpu_ref::hyper_connection_inject(res, p1, ir, M);
        std::vector<float> sq_ref(M * S, 0.0f);
        for (std::uint32_t m = 0; m < M; ++m)
            for (std::uint32_t s = 0; s < S; ++s)
                for (std::uint32_t j = 0; j < H; ++j) {
                    const float v = res[(m * S + s) * H + j];
                    sq_ref[m * S + s] += v * v;
                }
        check.compare(mr, mapped<float>(rt, mixed), 3);
        check.compare(res, mapped<float>(rt, streams), 3);
        check.compare(sq_ref, mapped<float>(rt, sq0), 3);

        // 2c: Batched M=4 LM head argmax + NaN detection.
        constexpr std::uint32_t vocab = 3007, groups_n = 256;
        const auto h_lm = floats(rng, M * H, 0.4f);
        auto w_lm = affine_q4(mem, rng, vocab, H, 64, 0x1p-11f);
        const auto h_lm_buf = upload(mem, h_lm);
        const auto pv = mem.elements(M * groups_n), pi = mem.elements<std::uint32_t>(M * groups_n);
        const auto pn = mem.elements<std::uint32_t>(M * groups_n), out_tf = mem.elements<std::uint32_t>(M * 2);
        {
            Batch batch(rt, lm_q4_g64_argmax_batch);
            launch(rt, pipes.get<lm_q4_g64_argmax_batch>(), LmHeadParams{M, H, vocab, 0}, {groups_n}, tg256, groups,
                   {h_lm_buf, w_lm.buffer, pv, pi, pn});
            launch(rt, pipes.get<argmax2_safe_batch>(), groups_n, {M}, tg256, groups, {pv, pi, pn, out_tf}, false);
            (void)batch.finish();
        }
        std::vector<float> ref_logits(M * vocab);
        cpu_ref::matmul2d(h_lm, w_lm.ref, ref_logits, M, vocab, H, H, H, vocab, false, true);
        const auto* got = mapped<const std::uint32_t>(rt, out_tf);
        for (std::uint32_t m = 0; m < M; ++m) {
            const auto row = std::span(ref_logits).subspan(m * vocab, vocab);
            const auto best = static_cast<std::uint32_t>(std::ranges::max_element(row) - row.begin());
            check.require(got[2 * m + 1] == 0u && got[2 * m] == best,
                          "batched LM head argmax mismatch at token " + std::to_string(m));
        }
        // Poison one row of hidden[2] with NaN -> ONLY token 2 must report has_nan == 1!
        mapped<float>(rt, h_lm_buf)[2 * H + 7] = std::numeric_limits<float>::quiet_NaN();
        {
            Batch batch(rt, "batched LM head NaN check");
            launch(rt, pipes.get<lm_q4_g64_argmax_batch>(), LmHeadParams{M, H, vocab, 0}, {groups_n}, tg256, groups,
                   {h_lm_buf, w_lm.buffer, pv, pi, pn});
            launch(rt, pipes.get<argmax2_safe_batch>(), groups_n, {M}, tg256, groups, {pv, pi, pn, out_tf}, false);
            (void)batch.finish();
        }
        check.require(got[1] == 0u && got[3] == 0u && got[5] == 1u && got[7] == 0u,
                      "batched LM head per-token NaN isolation failed");
    });

    // 3. Lossless draft shortlist argmax (lm_head_q4_g64_shortlist_argmax_kernel).
    vr.test("Part C lossless draft shortlist argmax (global ID + tie + NaN)", [&](Comparison& check) {
        Arena mem(rt);
        constexpr std::uint32_t full_vocab = 6000, shortlist_n = 2053, groups_n = 128;
        const auto x_ref = floats(rng, H, 0.45f);
        auto w = affine_q4(mem, rng, full_vocab, H, 64, 0x1p-11f);
        // Build shuffled unique shortlist of 2053 global vocab IDs, forcing a tie between global IDs 91 and 5432.
        const std::size_t row_bytes = format::q4_g64_row_bytes(H);
        auto* wbytes = rt.map_shared(w.buffer).data();
        std::memcpy(wbytes + std::size_t{5432} * row_bytes, wbytes + std::size_t{91} * row_bytes, row_bytes);
        std::copy_n(w.ref.begin() + std::size_t{91} * H, H, w.ref.begin() + std::size_t{5432} * H);
        auto* m91 = reinterpret_cast<Half*>(wbytes + std::size_t{91} * row_bytes + H / 2);
        auto* m5432 = reinterpret_cast<Half*>(wbytes + std::size_t{5432} * row_bytes + H / 2);
        const Half bump = static_cast<Half>(2.5f);
        const float delta = static_cast<float>(bump) - static_cast<float>(m91[1]);
        m91[1] = m5432[1] = bump;
        for (std::uint32_t j = 0; j < 64; ++j) {
            w.ref[std::size_t{91} * H + j] += delta;
            w.ref[std::size_t{5432} * H + j] += delta;
        }
        std::vector<std::uint32_t> sl;
        sl.reserve(shortlist_n);
        sl.push_back(5432u); // Deliberately place larger global ID BEFORE smaller tied ID 91!
        for (std::uint32_t i = 0; sl.size() < shortlist_n - 1; ++i) {
            const std::uint32_t id = (i * 7u + 13u) % full_vocab;
            if (id != 5432u && id != 91u && id != 5999u) sl.push_back(id);
        }
        sl.push_back(91u);
        // Also poison row 5999 (OUTSIDE shortlist) with NaN -> shortlist must NOT fail!
        std::uint16_t nan_fp16 = 0x7e00u;
        std::memcpy(wbytes + std::size_t{5999} * row_bytes + H / 2 + 2, &nan_fp16, sizeof(nan_fp16));

        const auto x_buf = upload(mem, x_ref);
        const auto sl_buf = mem.put(std::span<const std::uint32_t>(sl));
        const auto pv = mem.elements(groups_n), pi = mem.elements<std::uint32_t>(groups_n);
        const auto pn = mem.elements<std::uint32_t>(groups_n), out2 = mem.elements<std::uint32_t>(2);
        {
            Batch batch(rt, lm_q4_g64_shortlist_argmax);
            launch(rt, pipes.get<lm_q4_g64_shortlist_argmax>(), LmHeadParams{1, H, shortlist_n, 0},
                   {groups_n, 1}, tg256, groups, {x_buf, w.buffer, sl_buf, pv, pi, pn});
            launch(rt, pipes.get<argmax2_safe>(), groups_n, {1}, tg256, groups, {pv, pi, pn, out2}, false);
            (void)batch.finish();
        }
        float best_val = -std::numeric_limits<float>::infinity();
        std::uint32_t best_id = ~0u;
        for (const std::uint32_t id : sl) {
            float dot = 0.0f;
            const auto* row = w.ref.data() + std::size_t{id} * H;
            for (std::uint32_t j = 0; j < H; ++j) dot += x_ref[j] * row[j];
            if (dot > best_val || (dot == best_val && id < best_id)) { best_val = dot; best_id = id; }
        }
        const auto* res = mapped<const std::uint32_t>(rt, out2);
        check.require(res[1] == 0u, "out-of-shortlist NaN falsely triggered shortlist NaN flag");
        check.require(res[0] == best_id, "shortlist global ID mismatch (expected " + std::to_string(best_id) +
                                         ", got " + std::to_string(res[0]) + ")");
        // Now poison a row INSIDE the shortlist -> must flag has_nan == 1!
        const std::uint32_t poisoned_id = sl[shortlist_n / 2];
        std::memcpy(wbytes + std::size_t{poisoned_id} * row_bytes + H / 2 + 2, &nan_fp16, sizeof(nan_fp16));
        {
            Batch batch(rt, "shortlist in-set NaN");
            launch(rt, pipes.get<lm_q4_g64_shortlist_argmax>(), LmHeadParams{1, H, shortlist_n, 0},
                   {groups_n, 1}, tg256, groups, {x_buf, w.buffer, sl_buf, pv, pi, pn});
            launch(rt, pipes.get<argmax2_safe>(), groups_n, {1}, tg256, groups, {pv, pi, pn, out2}, false);
            (void)batch.finish();
        }
        check.require(res[1] == 1u, "in-shortlist NaN was not detected");
    });

    // 4. Unique-expert deduplicated MoE (M=4, heavy expert sharing, full H=2048/I=512 fast path).
    vr.test("Part C unique-expert deduplicated MoE (M=4, shared experts, interleaved)", [&](Comparison& check) {
        Arena mem(rt);
        constexpr std::uint32_t M = 4, ne = 24;
        // Build correlated hidden vectors so all 4 tokens share many of the same top-8 experts!
        const auto base_x = floats(rng, H, 0.32f);
        std::vector<float> x_ref(M * H);
        for (std::uint32_t m = 0; m < M; ++m) {
            const auto noise = floats(rng, H, 0.08f);
            for (std::uint32_t j = 0; j < H; ++j) x_ref[m * H + j] = base_x[j] + noise[j];
        }
        const auto streams_init = floats(rng, M * SH, 0.18f);
        const auto inject_ref = floats(rng, M * S, 0.75f);
        const auto router_w = half_random(mem, rng, ne * H, 0.04f);
        const auto gu = affine_q4(mem, rng, ne * 2 * I, H, 128, 0x1p-12f);
        const auto dn = affine_q4(mem, rng, ne * H, I, 128, 0x1p-11f);
        const auto sg = affine_q4(mem, rng, SI, H, 64, 0x1p-12f);
        const auto su = affine_q4(mem, rng, SI, H, 64, 0x1p-12f);
        const auto sd = affine_q4(mem, rng, H, SI, 64, 0x1p-11f);
        const auto sw = affine_q4(mem, rng, 1, H, 64, 0x1p-12f);

        constexpr std::size_t gu_row_bytes = format::q4_g128_row_bytes(H);
        const auto gu_inter = mem.take(std::uint64_t{ne} * 2 * I * gu_row_bytes);
        for (std::uint32_t e = 0; e < ne; ++e) {
            const auto* src_e = rt.map_shared(gu.buffer).data() + std::size_t{e} * 2 * I * gu_row_bytes;
            auto* dst_e = rt.map_shared(gu_inter).data() + std::size_t{e} * 2 * I * gu_row_bytes;
            for (std::uint32_t j = 0; j < I; ++j) {
                std::memcpy(dst_e + (2 * j) * gu_row_bytes, src_e + j * gu_row_bytes, gu_row_bytes);
                std::memcpy(dst_e + (2 * j + 1) * gu_row_bytes, src_e + (I + j) * gu_row_bytes, gu_row_bytes);
            }
        }

        const auto x_buf = upload(mem, x_ref), inj_buf = upload(mem, inject_ref);
        const auto rlog = mem.elements(M * ne);
        const auto topk_i = mem.elements<std::int32_t>(M * TopK), topk_w = mem.elements(M * TopK);
        const auto u_cnt = mem.elements<std::uint32_t>(1), u_ids = mem.elements<std::uint32_t>(40);
        const auto u_mask = mem.elements<std::uint32_t>(40), u_smap = mem.elements<std::int32_t>(40 * max_spec_m);
        const auto ind_args = mem.elements<std::uint32_t>(3);
        const auto inter = mem.elements<Half>(M * (TopK + 1) * I), sh_w = mem.elements(M);

        for (const bool interleaved : {false, true}) {
            for (const bool norm : {false, true}) {
                const auto streams = upload(mem, streams_init);
                const auto sq_out = mem.elements(M * S, true);
                const MoEParams mp{M, H, ne, TopK, I, SI, std::uint32_t(norm), 0u};
                auto mp_gu = mp;
                if (interleaved) mp_gu.reserved |= moe_flag_interleaved_gate_up;
                auto mp_dr = mp;
                mp_dr.reserved = moe_flag_fuse_hc_inject | moe_flag_accum_stream_sq;
                {
                    Batch batch(rt, "dedup MoE M=4 parity");
                    launch(rt, pipes.get<moe_router_proj_batch>(), mp, {ceil_div(ne, 8u)}, tg128, groups,
                           {x_buf, router_w.buffer, rlog});
                    launch(rt, pipes.get<moe_dedup_plan>(), mp, {1}, tg256, groups,
                           {rlog, topk_i, topk_w, u_cnt, u_ids, u_mask, u_smap, ind_args});
                    launch(rt, pipes.get<moe_q4_gu_dedup>(), mp_gu, {ceil_div(I, 16u), TopK * M + 1}, tg256, groups,
                           {x_buf, u_cnt, u_ids, u_mask, u_smap, interleaved ? gu_inter : gu.buffer,
                            sg.buffer, su.buffer, sw.buffer, inter, sh_w});
                    launch(rt, pipes.get<moe_q4_dr_dedup>(), mp_dr, {ceil_div(H, 4u)}, Grid{64}, groups,
                           {inter, u_cnt, u_ids, u_mask, u_smap, topk_w, sh_w, dn.buffer, sd.buffer,
                            streams, inj_buf, sq_out}, false);
                    (void)batch.finish();
                }
                const std::uint32_t U = *mapped<const std::uint32_t>(rt, u_cnt);
                check.require(U >= TopK && U < M * TopK, "expected deduplicated unique expert count in [8, 32)");
                const auto* uids = mapped<const std::uint32_t>(rt, u_ids);
                for (std::uint32_t u = 1; u < U; ++u)
                    check.require(uids[u] > uids[u - 1], "unique_expert_ids not strictly ascending");

                // Compare against exact sequential M=1 CPU FP32 reference!
                std::vector<float> ref_moe_out(M * H);
                std::vector<float> ref_rlog(M * ne);
                cpu_ref::matmul2d(x_ref, router_w.ref, ref_rlog, M, ne, H, H, H, ne, false, true);
                for (std::uint32_t m = 0; m < M; ++m) {
                    const auto xm = std::span(x_ref).subspan(m * H, H);
                    std::array<std::int32_t, ne> order{};
                    std::iota(order.begin(), order.end(), 0);
                    std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) {
                        return ref_rlog[m * ne + a] > ref_rlog[m * ne + b];
                    });
                    float denom = 0.0f;
                    const float max_l = ref_rlog[m * ne + order[0]];
                    if (norm) { for (std::uint32_t i = 0; i < TopK; ++i) denom += std::exp(ref_rlog[m * ne + order[i]] - max_l); }
                    else { for (std::uint32_t i = 0; i < ne; ++i) denom += std::exp(ref_rlog[m * ne + i] - max_l); }
                    std::array<std::int32_t, TopK> rids{};
                    std::array<float, TopK> rprobs{};
                    for (std::uint32_t i = 0; i < TopK; ++i) {
                        rids[i] = order[i];
                        rprobs[i] = std::exp(ref_rlog[m * ne + order[i]] - max_l) / denom;
                    }
                    check.require(std::ranges::equal(rids, std::span(mapped<const std::int32_t>(rt, topk_i) + m * TopK, TopK)),
                                  "dedup router IDs mismatch");
                    check.compare(rprobs, mapped<const float>(rt, topk_w) + m * TopK);
                    std::vector<float> ym(H, 0.0f), gbuf(I), ubuf(I), tmp(H);
                    for (std::uint32_t slot = 0; slot <= TopK; ++slot) {
                        const bool is_sh = slot == TopK;
                        const auto gw = is_sh ? std::span(sg.ref) : std::span(gu.ref).subspan(rids[slot] * 2 * I * H, I * H);
                        const auto uw = is_sh ? std::span(su.ref) : std::span(gu.ref).subspan((rids[slot] * 2 + 1) * I * H, I * H);
                        const auto dw = is_sh ? std::span(sd.ref) : std::span(dn.ref).subspan(rids[slot] * H * I, H * I);
                        cpu_ref::matmul2d(xm, gw, gbuf, 1, I, H, H, H, I, false, true);
                        cpu_ref::matmul2d(xm, uw, ubuf, 1, I, H, H, H, I, false, true);
                        for (std::uint32_t j = 0; j < I; ++j)
                            gbuf[j] = static_cast<float>(static_cast<Half>(gbuf[j] * sigmoid(gbuf[j]) * ubuf[j]));
                        cpu_ref::matmul2d(gbuf, dw, tmp, 1, H, I, I, I, H, false, true);
                        const float coeff = is_sh ? sigmoid(std::inner_product(xm.begin(), xm.end(), sw.ref.begin(), 0.0f)) : rprobs[slot];
                        for (std::uint32_t j = 0; j < H; ++j) ym[j] += coeff * tmp[j];
                    }
                    std::copy_n(ym.begin(), H, ref_moe_out.begin() + m * H);
                }
                auto ref_streams = streams_init;
                cpu_ref::hyper_connection_inject(ref_streams, ref_moe_out, inject_ref, M);
                std::vector<float> ref_sq(M * S, 0.0f);
                for (std::uint32_t m = 0; m < M; ++m)
                    for (std::uint32_t s = 0; s < S; ++s)
                        for (std::uint32_t j = 0; j < H; ++j) {
                            const float v = ref_streams[(m * S + s) * H + j];
                            ref_sq[m * S + s] += v * v;
                        }
                check.compare(ref_streams, mapped<float>(rt, streams), 3);
                check.compare(ref_sq, mapped<float>(rt, sq_out), 3);
            }
        }
    });

    // 5. Ping-pong DeltaNet M=4 verify + accepted={2, 1, 0} rollback vs sequential M=1.
    vr.test("Part C ping-pong DeltaNet M=4 verify + rollback (accepted=2,1,0)", [&](Comparison& check) {
        Arena mem(rt);
        constexpr std::uint32_t M = 4;
        const auto x_ref = floats(rng, M * H, 0.30f);
        const auto w_qkv = affine_q4(mem, rng, DQKV, H, 64, 0x1p-12f);
        const auto w_z = affine_q4(mem, rng, DV, H, 64, 0x1p-12f);
        const auto w_a = affine_q4(mem, rng, DH, H, 64, 0x1p-12f);
        const auto w_b = affine_q4(mem, rng, DH, H, 64, 0x1p-12f);
        const auto conv_w = half_random(mem, rng, DQKV * C, 0.2f);
        const auto conv_init = half_random(mem, rng, DQKV * C, 0.1f);
        const auto a_log = half_random(mem, rng, DH, 0.2f, -2.0f);
        const auto dt_bias = half_random(mem, rng, DH, 0.2f);
        const auto norm_w = half_random(mem, rng, DVD, 0.1f, 1.0f);
        const auto rec_init = floats(rng, DH * DKD * DVD, 0.05f);

        const auto x_buf = upload(mem, x_ref);
        const auto state0 = upload(mem, rec_init);
        const auto state1 = mem.elements(DH * DKD * DVD, true);
        const auto conv_st = mem.elements<Half>(DQKV * C);
        const auto conv_bkup = mem.elements<Half>(DQKV * C);
        std::memcpy(rt.map_shared(conv_st).data(), rt.map_shared(conv_init.buffer).data(), DQKV * C * sizeof(Half));
        const auto v_conv = mem.elements(M * DQKV), v_z = mem.elements(M * DV);
        const auto v_a = mem.elements(M * DH), v_b = mem.elements(M * DH);
        const auto v_raw = mem.elements<Half>(M * DQKV), out_half = mem.elements<Half>(M * DV);

        constexpr std::uint32_t total_rows = DQKV + DV + 2 * DH;
        const auto dp_m = delta_params(M);
        {
            Batch batch(rt, "DeltaNet M=4 verify");
            launch(rt, pipes.get<dn_in_proj_conv_batch>(), dp_m, {ceil_div(total_rows, 8u), 1}, tg128, groups,
                   {x_buf, w_qkv.buffer, w_z.buffer, w_a.buffer, w_b.buffer,
                    conv_st, conv_bkup, conv_w.buffer, v_conv, v_z, v_a, v_b, v_raw});
            launch(rt, pipes.get<dn_regtiled_verify>(), dp_m, {DH, 1}, Grid{512}, groups,
                   {v_conv, v_z, v_a, v_b, a_log.buffer, dt_bias.buffer, norm_w.buffer,
                    state0, state1, out_half}, false);
            (void)batch.finish();
        }
        // Build sequential M=1 GPU reference across t=0..3 saving snapshots after t=0,1,2,4 tokens!
        const auto seq_state = upload(mem, rec_init);
        const auto seq_conv = mem.elements<Half>(DQKV * C);
        std::memcpy(rt.map_shared(seq_conv).data(), rt.map_shared(conv_init.buffer).data(), DQKV * C * sizeof(Half));
        const auto seq_c1 = mem.elements(DQKV), seq_z1 = mem.elements(DV);
        const auto seq_a1 = mem.elements(DH), seq_b1 = mem.elements(DH), seq_o1 = mem.elements<Half>(DV);
        std::array<std::vector<float>, M + 1> snap_rec;
        std::array<std::vector<float>, M + 1> snap_conv;
        snap_rec[0] = rec_init;
        snap_conv[0] = conv_init.ref;
        std::vector<float> seq_out_all(M * DV);
        for (std::uint32_t t = 0; t < M; ++t) {
            const auto dp1 = delta_params(1);
            Batch batch(rt, "DeltaNet M=1 ref step");
            launch(rt, pipes.get<dn_in_proj_conv>(), dp1, {ceil_div(total_rows, 8u), 1}, tg128, groups,
                   {sub_slice(x_buf, std::uint64_t{t} * H * sizeof(float), H * sizeof(float)),
                    w_qkv.buffer, w_z.buffer, w_a.buffer, w_b.buffer,
                    seq_conv, conv_w.buffer, seq_c1, seq_z1, seq_a1, seq_b1});
            launch(rt, pipes.get<dn_regtiled>(), dp1, {DH, 1}, Grid{512}, groups,
                   {seq_c1, seq_z1, seq_a1, seq_b1, a_log.buffer, dt_bias.buffer, norm_w.buffer,
                    seq_state, seq_o1}, false);
            (void)batch.finish();
            const auto* rptr = mapped<const float>(rt, seq_state);
            snap_rec[t + 1].assign(rptr, rptr + DH * DKD * DVD);
            const auto* cptr = mapped<const Half>(rt, seq_conv);
            snap_conv[t + 1].resize(DQKV * C);
            for (std::size_t i = 0; i < DQKV * C; ++i) snap_conv[t + 1][i] = static_cast<float>(cptr[i]);
            const auto* optr = mapped<const Half>(rt, seq_o1);
            for (std::size_t i = 0; i < DV; ++i) seq_out_all[t * DV + i] = static_cast<float>(optr[i]);
        }
        // Check full M=4 verify outputs, state0 untouched, state1 == snap_rec[4], conv_st == snap_conv[4]!
        check.compare(seq_out_all, mapped<Half>(rt, out_half), 2);
        check.compare(rec_init, mapped<float>(rt, state0));
        check.compare(snap_rec[M], mapped<float>(rt, state1), 2);
        check.compare(snap_conv[M], mapped<Half>(rt, conv_st), 2);

        // Now test rollback for accepted = 2, 1, 0 from untouched state0 & conv_bkup!
        for (const std::uint32_t acc : {2u, 1u, 0u}) {
            auto dp_rb = delta_params(acc);
            dp_rb.reserved = M;
            Batch batch(rt, "DeltaNet rollback");
            launch(rt, pipes.get<dn_regtiled_commit>(), dp_rb, {DH, 1}, Grid{512}, groups,
                   {v_conv, v_a, v_b, a_log.buffer, dt_bias.buffer, state0, state1}, false);
            launch(rt, pipes.get<dn_conv_rollback>(), dp_rb, {ceil_div(DQKV, 256u), 1}, tg256, groups,
                   {conv_bkup, v_raw, conv_st}, false);
            (void)batch.finish();
            check.compare(snap_rec[acc], mapped<float>(rt, state1), 2);
            check.compare(snap_conv[acc], mapped<Half>(rt, conv_st), 2);
        }
    });

    // 6. Batched M=4 QSA (short + long ctx > 2048) + accepted=2 ring rollback + batched PLE + accepted=2 rollback.
    vr.test("Part C batched M=4 QSA + ring rollback + batched PLE + history rollback", [&](Comparison& check) {
        Arena mem(rt);
        constexpr std::uint32_t M = 4;

        // 6a: Batched M=4 QSA across group boundary AND > 2048 Top-512 ranking (pos = 2098 -> kv_len 2099..2102)!
        {
            constexpr std::uint32_t cap = 2200, init_kv = 2098; // 524 groups + 2 tail slots (2096, 2097)
            constexpr std::uint32_t init_groups = init_kv / indexer_compress_ratio; // 524
            constexpr std::uint32_t group_cap = ceil_div(cap, indexer_compress_ratio);
            auto state = qsa_state(mem, cap);
            state.raw_keys_backup = mem.elements<Half>((indexer_compress_ratio + max_spec_m) * qsa_raw_slot_elems, true);

            const auto wq = affine_q4(mem, rng, 2 * Q, H, 64, 0x1p-12f);
            const auto wk = affine_q4(mem, rng, KV, H, 64, 0x1p-12f);
            const auto wv = affine_q4(mem, rng, KV, H, 64, 0x1p-12f);
            const auto wo = affine_q4(mem, rng, H, Q, 64, 0x1p-12f);
            const auto wiq = affine_q4(mem, rng, indexer_qk_dim, H, 64, 0x1p-12f);
            const auto qn = half_random(mem, rng, head_dim, 0.06f);
            const auto kn = half_random(mem, rng, head_dim, 0.06f);
            const auto iqn = half_random(mem, rng, indexer_head_dim, 0.07f);
            const auto ikn = half_random(mem, rng, indexer_head_dim, 0.07f);

            cpu_ref::QSAState oracle_full;
            oracle_full.kv_len = init_kv;
            oracle_full.keys.resize(std::size_t{init_kv} * KV);
            oracle_full.values.resize(std::size_t{init_kv} * KV);
            auto* k_dst = mapped<Half>(rt, state.keys);
            auto* v_dst = mapped<Half>(rt, state.values);
            for (std::size_t i = 0; i < oracle_full.keys.size(); ++i) {
                const Half kh = static_cast<Half>(0.3f * rng.symmetric());
                const Half vh = static_cast<Half>(0.3f * rng.symmetric());
                k_dst[i] = kh; oracle_full.keys[i] = static_cast<float>(kh);
                v_dst[i] = vh; oracle_full.values[i] = static_cast<float>(vh);
            }
            oracle_full.indexer.group_slots = init_groups;
            oracle_full.indexer.keys.resize(std::size_t{init_groups} * indexer_head_dim);
            auto* gk_dst = mapped<Half>(rt, state.group_keys);
            for (std::size_t i = 0; i < oracle_full.indexer.keys.size(); ++i) {
                const Half gh = static_cast<Half>(0.4f * rng.symmetric());
                gk_dst[i] = gh; oracle_full.indexer.keys[i] = static_cast<float>(gh);
            }
            oracle_full.indexer.tail.assign(indexer_compress_ratio * qsa_raw_slot_elems, 0.0f);
            auto* ring_dst = mapped<Half>(rt, state.raw_keys);
            for (std::uint32_t slot = 0; slot < 2; ++slot) {
                const std::int32_t p_tok = static_cast<std::int32_t>(init_groups * indexer_compress_ratio + slot);
                std::array<float, rotary_dim> cf{}, sf{};
                cpu_ref::rope_frequencies({&p_tok, 1}, {1, 1}, 1, cf, sf);
                const std::size_t base = slot * qsa_raw_slot_elems;
                for (std::uint32_t i = 0; i < indexer_head_dim; ++i) {
                    const Half rh = static_cast<Half>(0.35f * rng.symmetric());
                    ring_dst[base + i] = rh;
                    oracle_full.indexer.tail[base + i] = static_cast<float>(rh);
                }
                for (std::uint32_t i = 0; i < rotary_dim; ++i) {
                    const Half ch = static_cast<Half>(cf[i]), sh = static_cast<Half>(sf[i]);
                    ring_dst[base + indexer_head_dim + i] = ch;
                    ring_dst[base + indexer_head_dim + rotary_dim + i] = sh;
                    oracle_full.indexer.tail[base + indexer_head_dim + i] = static_cast<float>(ch);
                    oracle_full.indexer.tail[base + indexer_head_dim + rotary_dim + i] = static_cast<float>(sh);
                }
            }
            auto oracle_acc2 = oracle_full;

            const auto x_ref = floats(rng, M * H, 0.30f);
            const auto streams_init = floats(rng, M * SH, 0.16f);
            const auto inject_ref = floats(rng, M * S, 0.70f);
            const auto x_buf = upload(mem, x_ref);
            const auto streams = upload(mem, streams_init);
            const auto inject = upload(mem, inject_ref);
            const auto sq_out = mem.elements(M * S, true);
            const auto st_buf = mem.take(sizeof(DecodeStepState));
            *mapped<DecodeStepState>(rt, st_buf) = make_decode_step_state(init_kv, cap, M);

            const auto qg = mem.elements(M * 2 * Q), kf = mem.elements(M * KV), vf = mem.elements(M * KV);
            const auto iqk = mem.elements(M * indexer_qk_dim);
            const auto query = mem.elements<Half>(M * Q), gate = mem.elements<Half>(M * Q);
            const auto idx_q = mem.elements<Half>(M * indexer_n_heads * indexer_head_dim);
            const auto scores = mem.elements(M * group_cap), selected = mem.elements<std::int32_t>(M * indexer_max_selected);
            const auto part_o = mem.elements(std::uint64_t{M} * num_attention_heads * SpecVerifyPlan::qsa_partitions * head_dim);
            const auto part_ml = mem.elements(std::uint64_t{M} * num_attention_heads * SpecVerifyPlan::qsa_partitions * 2);
            const auto out_half = mem.elements<Half>(M * Q);

            const QSAParams qp{1, M, init_kv + M, cap, H, num_attention_heads, num_key_value_heads, head_dim, rotary_dim, 0,
                               rms_norm_eps, 1.0f / std::sqrt(static_cast<float>(head_dim))};
            constexpr std::uint32_t total_qsa_rows = 2 * Q + 2 * KV + indexer_qk_dim;
            {
                Batch batch(rt, "batched M=4 QSA long-ctx");
                launch(rt, pipes.get<qsa_qkv_idx_proj_batch>(), qp, {ceil_div(total_qsa_rows, 16u), 1}, tg128, groups,
                       {x_buf, wq.buffer, wk.buffer, wv.buffer, wiq.buffer, qg, kf, vf, iqk});
                launch(rt, pipes.get<qsa_norm_rope_batch>(), st_buf, {19, 1}, tg256, groups,
                       {qg, kf, vf, iqk, qn.buffer, kn.buffer, iqn.buffer, ikn.buffer,
                        query, gate, state.keys, state.values, idx_q, state.raw_keys, state.group_keys, state.raw_keys_backup});
                launch(rt, pipes.get<qsa_idx_score_batch>(), st_buf, {SpecVerifyPlan::idx_score_tgs, M, 1}, tg256, groups,
                       {idx_q, state.group_keys, scores});
                launch(rt, pipes.get<qsa_idx_topk_batch>(), st_buf, {1, M}, tg256, groups, {scores, selected});
                launch(rt, pipes.get<qsa_sparse_flash_batch>(), st_buf, {4, SpecVerifyPlan::qsa_partitions, M}, tg256, groups,
                       {query, state.keys, state.values, selected, part_o, part_ml});
                launch(rt, pipes.get<qsa_sparse_combine_batch>(), st_buf, {num_attention_heads, M, 1}, tg256, groups,
                       {part_o, part_ml, gate, out_half, constant(rt, SpecVerifyPlan::qsa_partitions)});
                launch(rt, pipes.get<linear_q4_half_inject_sq_batch>(), LmHeadParams{M, Q, H, 0}, {ceil_div(H, 8u)}, tg128, groups,
                       {out_half, wo.buffer, inject, streams, sq_out}, false);
                (void)batch.finish();
            }

            const cpu_ref::QSAWeights ref_w{wq.ref, wk.ref, wv.ref, wo.ref, qn.ref, kn.ref, {wiq.ref, iqn.ref, ikn.ref}};
            std::array<std::int32_t, M> positions{};
            std::iota(positions.begin(), positions.end(), static_cast<std::int32_t>(init_kv));
            std::vector<float> cos(M * rotary_dim), sin(M * rotary_dim);
            cpu_ref::rope_frequencies(positions, {1, M}, 1, cos, sin);
            std::vector<std::int32_t> counts(init_kv + M + 1);
            std::iota(counts.begin(), counts.end(), 0);
            std::vector<float> ref_out(M * H);
            cpu_ref::qsa(x_ref, cos, sin, ref_w, {1, M}, {counts, init_kv + M + 1, false}, oracle_full, ref_out);
            auto ref_streams = streams_init;
            cpu_ref::hyper_connection_inject(ref_streams, ref_out, inject_ref, M);
            std::vector<float> ref_sq(M * S, 0.0f);
            for (std::uint32_t m = 0; m < M; ++m)
                for (std::uint32_t s = 0; s < S; ++s)
                    for (std::uint32_t j = 0; j < H; ++j) {
                        const float v = ref_streams[(m * S + s) * H + j];
                        ref_sq[m * S + s] += v * v;
                    }
            check.compare(ref_streams, mapped<float>(rt, streams), 4);
            check.compare(ref_sq, mapped<float>(rt, sq_out), 4);

            // Roll back QSA raw_keys_ring to accepted=2 (pos 2098, 2099 -> completed group 524, 0 tail slots; ring holds 2096..2099).
            {
                Batch batch(rt, qsa_ring_rollback);
                launch(rt, pipes.get<qsa_ring_rollback>(), st_buf, {1}, tg256, groups,
                       {state.raw_keys_backup, state.raw_keys, constant(rt, 2u)}, false);
                (void)batch.finish();
            }
            // Verify ring rollback by advancing 2 accepted tokens on CPU oracle and comparing a follow-up step at pos=2100!
            std::vector<std::int32_t> counts2(init_kv + 3);
            std::iota(counts2.begin(), counts2.end(), 0);
            std::vector<float> dummy_out2(2 * H);
            cpu_ref::qsa(std::span(x_ref).first(2 * H), std::span(cos).first(2 * rotary_dim),
                         std::span(sin).first(2 * rotary_dim), ref_w, {1, 2}, {counts2, init_kv + 3, false},
                         oracle_acc2, dummy_out2);
            // Also test accepted=1 rollback (pos 2098 only -> ring slot 2 = pos 2098, slots 0..1 = pos 2096..2097, slot 3 untouched!).
            {
                Batch batch(rt, "qsa ring rollback acc=1");
                launch(rt, pipes.get<qsa_ring_rollback>(), st_buf, {1}, tg256, groups,
                       {state.raw_keys_backup, state.raw_keys, constant(rt, 1u)}, false);
                (void)batch.finish();
            }
            const auto* ring_got = mapped<const Half>(rt, state.raw_keys);
            const auto* bkup_got = mapped<const Half>(rt, state.raw_keys_backup);
            for (std::uint32_t i = 0; i < qsa_raw_slot_elems; ++i) {
                check.require(ring_got[0 * qsa_raw_slot_elems + i] == bkup_got[0 * qsa_raw_slot_elems + i] &&
                              ring_got[1 * qsa_raw_slot_elems + i] == bkup_got[1 * qsa_raw_slot_elems + i] &&
                              ring_got[2 * qsa_raw_slot_elems + i] == bkup_got[4 * qsa_raw_slot_elems + i],
                              "QSA ring rollback slot mismatch at acc=1");
            }
        }

        // 6b: Batched M=4 PLE injection + accepted={2, 1, 0} history rollback!
        {
            const auto kn = half_random(mem, rng, SH, 0.03f), qn = half_random(mem, rng, SH, 0.04f);
            const auto cn = half_random(mem, rng, SH, 0.05f), conv = half_random(mem, rng, SH * ple_conv_kernel_size, 0.3f);
            const auto kw = affine_q4(mem, rng, SH, ple_embed_dim, 64, 0x1p-12f);
            const auto vw = affine_q4(mem, rng, H, ple_embed_dim, 64, 0x1p-12f);
            const auto emb_ref = floats(rng, M * ple_embed_dim, 0.25f);
            const auto s_init = floats(rng, M * SH, 0.20f);
            const auto hist_init = floats(rng, SH * ple_conv_history, 0.02f);

            std::vector<float> key_ref(M * SH), val_ref(M * H), ple_delta_full(M * SH);
            cpu_ref::matmul2d(emb_ref, kw.ref, key_ref, M, SH, ple_embed_dim, ple_embed_dim, ple_embed_dim, SH, false, true);
            cpu_ref::matmul2d(emb_ref, vw.ref, val_ref, M, H, ple_embed_dim, ple_embed_dim, ple_embed_dim, H, false, true);
            auto hist_ref_full = hist_init;
            cpu_ref::ple(s_init, emb_ref, {kw.ref, vw.ref, kn.ref, qn.ref, cn.ref, conv.ref},
                         {1, M}, {}, hist_ref_full, ple_delta_full);
            std::vector<float> expected_streams = s_init;
            for (std::size_t i = 0; i < expected_streams.size(); ++i) expected_streams[i] += ple_delta_full[i];
            std::vector<float> expected_sq(M * S, 0.0f);
            for (std::uint32_t m = 0; m < M; ++m)
                for (std::uint32_t s = 0; s < S; ++s)
                    for (std::uint32_t j = 0; j < H; ++j) {
                        const float v = expected_streams[(m * S + s) * H + j];
                        expected_sq[m * S + s] += v * v;
                    }

            const auto streams = upload(mem, s_init), keys = upload(mem, key_ref), vals = upload(mem, val_ref);
            const auto hist = upload(mem, hist_init), hist_bkup = mem.elements(SH * ple_conv_history, true);
            const auto sq_out = mem.elements(M * S);
            const auto pp = ple_params(M, ngram_heads * format::engram_row_q4_g64_bytes, DType::Q4_G64);
            {
                Batch batch(rt, ple_fp32_batch);
                launch(rt, pipes.get<ple_fp32_batch>(), pp, {S, 1}, tg256, groups,
                       {streams, keys, vals, kn.buffer, qn.buffer, cn.buffer, conv.buffer, hist, hist_bkup, sq_out}, false);
                (void)batch.finish();
            }
            check.compare(expected_streams, mapped<float>(rt, streams), 2);
            check.compare(hist_ref_full, mapped<float>(rt, hist), 2);
            check.compare(expected_sq, mapped<float>(rt, sq_out), 2);

            // Save post-batch history so we can test rollback for acc = 2, 1, 0 independently!
            std::vector<float> post_batch_hist(mapped<const float>(rt, hist),
                                               mapped<const float>(rt, hist) + SH * ple_conv_history);
            for (const std::uint32_t acc : {2u, 1u, 0u}) {
                std::memcpy(mapped<float>(rt, hist), post_batch_hist.data(), post_batch_hist.size() * sizeof(float));
                {
                    Batch batch(rt, ple_history_rollback);
                    launch(rt, pipes.get<ple_history_rollback>(), pp, {ceil_div(SH, 256u)}, tg256, groups,
                           {hist_bkup, hist, constant(rt, acc)}, false);
                    (void)batch.finish();
                }
                auto hist_ref_acc = hist_init;
                if (acc > 0) {
                    std::vector<float> delta_acc(acc * SH);
                    cpu_ref::ple(std::span(s_init).first(acc * SH), std::span(emb_ref).first(acc * ple_embed_dim),
                                 {kw.ref, vw.ref, kn.ref, qn.ref, cn.ref, conv.ref},
                                 {1, acc}, {}, hist_ref_acc, delta_acc);
                }
                check.compare(hist_ref_acc, mapped<float>(rt, hist), 2);
            }
        }
    });

    // 7. Part C Q2_G64 MoE draft parity (gate_up + down vs FP32 ref, fast path + fallback).
    vr.test("Part C Q2_G64 MoE draft parity (gate_up + down vs FP32 ref)", [&](Comparison& check) {
        Arena mem(rt);
        // 7a: Full H=2048, I=512, SI=512, TopK=8 fast path (interleaved & non-interleaved, norm & unnorm).
        {
            constexpr std::uint32_t ne = 16;
            const auto x_ref = floats(rng, H, 0.35f);
            const auto streams_init = floats(rng, SH, 0.2f);
            const auto inject_ref = floats(rng, S, 0.8f);
            const auto rlogits_ref = floats(rng, ne, 1.5f);
            const auto gu = affine_q2(mem, rng, ne * 2 * I, H, 0x1p-10f);
            const auto down = affine_q2(mem, rng, ne * H, I, 0x1p-9f);
            const auto sg = affine_q4(mem, rng, SI, H, 64, 0x1p-12f);
            const auto su = affine_q4(mem, rng, SI, H, 64, 0x1p-12f);
            const auto sd = affine_q4(mem, rng, H, SI, 64, 0x1p-11f);
            const auto sw = affine_q4(mem, rng, 1, H, 64, 0x1p-12f);

            constexpr std::size_t gu_row_bytes = format::q2_g64_row_bytes(H);
            const auto gu_inter = mem.take(std::uint64_t{ne} * 2 * I * gu_row_bytes);
            const auto* gu_src = rt.map_shared(gu.buffer).data();
            auto* gu_dst = rt.map_shared(gu_inter).data();
            for (std::uint32_t e = 0; e < ne; ++e) {
                const auto* e_src = gu_src + std::size_t{e} * 2 * I * gu_row_bytes;
                auto* e_dst = gu_dst + std::size_t{e} * 2 * I * gu_row_bytes;
                for (std::uint32_t j = 0; j < I; ++j) {
                    std::memcpy(e_dst + (2 * j) * gu_row_bytes, e_src + j * gu_row_bytes, gu_row_bytes);
                    std::memcpy(e_dst + (2 * j + 1) * gu_row_bytes, e_src + (I + j) * gu_row_bytes, gu_row_bytes);
                }
            }

            const auto input = upload(mem, x_ref);
            const auto rlogits = upload(mem, rlogits_ref);
            const auto inject = upload(mem, inject_ref);
            const auto ids = mem.elements<std::int32_t>(TopK);
            const auto probs = mem.elements(TopK);
            const auto inter = mem.elements<Half>((TopK + 1) * I);
            const auto shared_w = mem.elements(1);

            for (const bool interleaved : {false, true}) {
                for (const bool norm : {false, true}) {
                    const auto streams = upload(mem, streams_init);
                    const auto sq_out = mem.elements(S, true);
                    const std::array w{interleaved ? gu_inter : gu.buffer, down.buffer,
                                       sg.buffer, su.buffer, sd.buffer, sw.buffer};
                    MoEParams p_gu{1, H, ne, TopK, I, SI, std::uint32_t(norm),
                                   moe_flag_fuse_router_topk | (interleaved ? moe_flag_interleaved_gate_up : 0u)};
                    MoEParams p_dr{1, H, ne, TopK, I, SI, std::uint32_t(norm),
                                   moe_flag_fuse_hc_inject | moe_flag_accum_stream_sq};
                    {
                        Batch batch(rt, "Q2_G64 MoE v2 parity");
                        moe_gate_up_q2_v2(rt, pipes, p_gu, input, rlogits, ids, probs, w, inter, shared_w);
                        moe_down_q2_v2(rt, pipes, p_dr, inter, ids, probs, shared_w, w, streams, inject, sq_out, false);
                        (void)batch.finish();
                    }

                    std::array<std::int32_t, ne> order{};
                    std::iota(order.begin(), order.end(), 0);
                    std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) { return rlogits_ref[a] > rlogits_ref[b]; });
                    std::array<std::int32_t, TopK> ref_ids{};
                    std::array<float, TopK> ref_probs{};
                    float denom = 0.0f;
                    const float max_l = rlogits_ref[order[0]];
                    if (norm) {
                        for (std::uint32_t i = 0; i < TopK; ++i) denom += std::exp(rlogits_ref[order[i]] - max_l);
                    } else {
                        for (std::uint32_t i = 0; i < ne; ++i) denom += std::exp(rlogits_ref[i] - max_l);
                    }
                    for (std::uint32_t i = 0; i < TopK; ++i) {
                        ref_ids[i] = order[i];
                        ref_probs[i] = std::exp(rlogits_ref[order[i]] - max_l) / denom;
                    }
                    check.require(std::ranges::equal(ref_ids, std::span(mapped<std::int32_t>(rt, ids), TopK)),
                                  "Q2 MoE v2 fused router IDs mismatch");
                    check.compare(ref_probs, mapped<float>(rt, probs));

                    std::vector<float> expected_y(H, 0.0f);
                    std::vector<float> inter_ref((TopK + 1) * I);
                    for (std::uint32_t slot = 0; slot <= TopK; ++slot) {
                        const bool is_sh = slot == TopK;
                        const auto g_w = is_sh ? std::span(sg.ref) : std::span(gu.ref).subspan(ref_ids[slot] * 2 * I * H, I * H);
                        const auto u_w = is_sh ? std::span(su.ref) : std::span(gu.ref).subspan((ref_ids[slot] * 2 + 1) * I * H, I * H);
                        auto dst = std::span(inter_ref).subspan(slot * I, I);
                        std::vector<float> ups(I);
                        cpu_ref::matmul2d(x_ref, g_w, dst, 1, I, H, H, H, I, false, true);
                        cpu_ref::matmul2d(x_ref, u_w, ups, 1, I, H, H, H, I, false, true);
                        for (std::uint32_t j = 0; j < I; ++j) dst[j] = static_cast<Half>(dst[j] * sigmoid(dst[j]) * ups[j]);
                    }
                    const float sh_coeff = sigmoid(std::inner_product(x_ref.begin(), x_ref.end(), sw.ref.begin(), 0.0f));
                    std::vector<float> tmp(H);
                    for (std::uint32_t slot = 0; slot <= TopK; ++slot) {
                        const bool is_sh = slot == TopK;
                        const auto act = std::span(inter_ref).subspan(slot * I, I);
                        const auto dw = is_sh ? std::span(sd.ref) : std::span(down.ref).subspan(ref_ids[slot] * H * I, H * I);
                        const float c = is_sh ? sh_coeff : ref_probs[slot];
                        cpu_ref::matmul2d(act, dw, tmp, 1, H, I, I, I, H, false, true);
                        for (std::uint32_t j = 0; j < H; ++j) expected_y[j] += c * tmp[j];
                    }
                    auto res = streams_init;
                    cpu_ref::hyper_connection_inject(res, expected_y, inject_ref, 1);
                    std::array<float, S> sq_ref{};
                    for (std::uint32_t s = 0; s < S; ++s)
                        for (std::uint32_t j = 0; j < H; ++j) sq_ref[s] += res[s * H + j] * res[s * H + j];
                    check.compare(res, mapped<float>(rt, streams), 3);
                    check.compare(sq_ref, mapped<float>(rt, sq_out), 3);
                }
            }
        }
        // 7b: General fallback path (H=256, I=128, SI=128, TopK=4, non-split, no HC inject).
        {
            constexpr std::uint32_t sh = 256, smid = 128, ne = 12, tk = 4;
            const auto x_ref = floats(rng, sh, 0.35f);
            const auto rlogits_ref = floats(rng, ne, 1.2f);
            const auto gu = affine_q2(mem, rng, ne * 2 * smid, sh, 0x1p-10f);
            const auto down = affine_q2(mem, rng, ne * sh, smid, 0x1p-9f);
            const auto sg = affine_q4(mem, rng, smid, sh, 64, 0x1p-12f);
            const auto su = affine_q4(mem, rng, smid, sh, 64, 0x1p-12f);
            const auto sd = affine_q4(mem, rng, sh, smid, 64, 0x1p-11f);
            const auto sw = affine_q4(mem, rng, 1, sh, 64, 0x1p-12f);

            const auto input = upload(mem, x_ref);
            const auto rlogits = upload(mem, rlogits_ref);
            const auto ids = mem.elements<std::int32_t>(tk);
            const auto probs = mem.elements(tk);
            const auto inter = mem.elements<Half>((tk + 1) * smid);
            const auto shared_w = mem.elements(1);
            const auto out = mem.elements(sh);
            const auto dummy = mem.take(16, {}, true);
            const std::array w{gu.buffer, down.buffer, sg.buffer, su.buffer, sd.buffer, sw.buffer};
            {
                Batch batch(rt, "Q2_G64 MoE v2 fallback parity");
                moe_gate_up_q2_v2(rt, pipes, {1, sh, ne, tk, smid, smid, 1u, moe_flag_fuse_router_topk},
                                  input, rlogits, ids, probs, w, inter, shared_w);
                moe_down_q2_v2(rt, pipes, {1, sh, ne, tk, smid, smid, 1u, 0u},
                               inter, ids, probs, shared_w, w, out, dummy, dummy, false);
                (void)batch.finish();
            }
            std::array<std::int32_t, ne> order{};
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) { return rlogits_ref[a] > rlogits_ref[b]; });
            float denom = 0.0f;
            const float max_l = rlogits_ref[order[0]];
            for (std::uint32_t i = 0; i < tk; ++i) denom += std::exp(rlogits_ref[order[i]] - max_l);
            std::vector<float> expected_y(sh, 0.0f);
            std::vector<float> inter_ref((tk + 1) * smid);
            for (std::uint32_t slot = 0; slot <= tk; ++slot) {
                const bool is_sh = slot == tk;
                const auto g_w = is_sh ? std::span(sg.ref) : std::span(gu.ref).subspan(order[slot] * 2 * smid * sh, smid * sh);
                const auto u_w = is_sh ? std::span(su.ref) : std::span(gu.ref).subspan((order[slot] * 2 + 1) * smid * sh, smid * sh);
                auto dst = std::span(inter_ref).subspan(slot * smid, smid);
                std::vector<float> ups(smid);
                cpu_ref::matmul2d(x_ref, g_w, dst, 1, smid, sh, sh, sh, smid, false, true);
                cpu_ref::matmul2d(x_ref, u_w, ups, 1, smid, sh, sh, sh, smid, false, true);
                for (std::uint32_t j = 0; j < smid; ++j) dst[j] = static_cast<Half>(dst[j] * sigmoid(dst[j]) * ups[j]);
            }
            const float sh_coeff = sigmoid(std::inner_product(x_ref.begin(), x_ref.end(), sw.ref.begin(), 0.0f));
            std::vector<float> tmp(sh);
            for (std::uint32_t slot = 0; slot <= tk; ++slot) {
                const bool is_sh = slot == tk;
                const auto act = std::span(inter_ref).subspan(slot * smid, smid);
                const auto dw = is_sh ? std::span(sd.ref) : std::span(down.ref).subspan(order[slot] * sh * smid, sh * smid);
                const float c = is_sh ? sh_coeff : (std::exp(rlogits_ref[order[slot]] - max_l) / denom);
                cpu_ref::matmul2d(act, dw, tmp, 1, sh, smid, smid, smid, sh, false, true);
                for (std::uint32_t j = 0; j < sh; ++j) expected_y[j] += c * tmp[j];
            }
            check.compare(expected_y, mapped<float>(rt, out), 3);
        }
    });
}

void verify_part_d(Metal4Runtime& rt, const PipelineCache& pipes, VerifyRun& vr, Random& rng) {
    auto pack_q4_kv_head = [](std::span<const float> src, std::uint8_t* dst, std::span<float> dequant) {
        const std::uint32_t d = static_cast<std::uint32_t>(src.size());
        const std::uint32_t groups_32 = d / 32u;
        std::memset(dst, 0, std::size_t{groups_32} * 18u);
        for (std::uint32_t g = 0; g < groups_32; ++g) {
            float amax = 0.0f;
            for (std::uint32_t e = 0; e < 32u; ++e) amax = std::max(amax, std::abs(src[g * 32u + e]));
            const Half scale_h = amax > 0.0f ? static_cast<Half>(std::min(amax / 7.0f, 65504.0f)) : static_cast<Half>(0.0f);
            const float sf = static_cast<float>(scale_h);
            const float inv = sf > 0.0f ? (1.0f / sf) : 0.0f;
            std::memcpy(dst + d / 2u + g * 2u, &scale_h, 2);
            for (std::uint32_t e = 0; e < 32u; ++e) {
                const float r = std::nearbyint(src[g * 32u + e] * inv);
                const int qi = std::clamp(static_cast<int>(r), -8, 7) + 8;
                dst[g * 16u + (e / 2u)] |= static_cast<std::uint8_t>((qi & 15) << ((e & 1u) * 4u));
                dequant[g * 32u + e] = static_cast<float>(qi - 8) * sf;
            }
        }
    };
    auto unpack_q4_kv_head = [](const std::uint8_t* src, std::uint32_t d, std::span<float> dst) {
        const std::uint32_t groups_32 = d / 32u;
        for (std::uint32_t g = 0; g < groups_32; ++g) {
            Half scale_h{};
            std::memcpy(&scale_h, src + d / 2u + g * 2u, 2);
            const float sf = static_cast<float>(scale_h);
            for (std::uint32_t e = 0; e < 32u; ++e) {
                const std::uint8_t b = src[g * 16u + (e / 2u)];
                const int qi = static_cast<int>((b >> ((e & 1u) * 4u)) & 15u);
                dst[g * 32u + e] = static_cast<float>(qi - 8) * sf;
            }
        }
    };
    auto ref_q4_sparse_attn = [&](std::span<const float> q_f32, std::span<const float> gate_f32,
                                  std::span<const float> k_deq, std::span<const float> v_deq,
                                  std::span<const std::int32_t> selected, std::uint32_t sel_w,
                                  std::uint32_t q_len, std::uint32_t kv_len, std::span<float> out_f32) {
        const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        constexpr std::uint32_t gqa = num_attention_heads / num_key_value_heads;
        for (std::uint32_t t = 0; t < q_len; ++t) {
            for (std::uint32_t qh = 0; qh < num_attention_heads; ++qh) {
                const std::uint32_t kh = qh / gqa;
                const auto qv = q_f32.subspan((std::size_t{t} * num_attention_heads + qh) * head_dim, head_dim);
                const auto gv = gate_f32.subspan((std::size_t{t} * num_attention_heads + qh) * head_dim, head_dim);
                float max_l = -std::numeric_limits<float>::infinity();
                std::vector<std::pair<int, float>> live;
                live.reserve(sel_w);
                for (std::uint32_t i = 0; i < sel_w; ++i) {
                    const int pos = selected[std::size_t{t} * sel_w + i];
                    if (pos < 0 || static_cast<std::uint32_t>(pos) >= kv_len || (i > 0 && pos == selected[std::size_t{t} * sel_w + i - 1]))
                        continue;
                    const auto kv = k_deq.subspan((static_cast<std::size_t>(pos) * num_key_value_heads + kh) * head_dim, head_dim);
                    float dot = 0.0f;
                    for (std::uint32_t d = 0; d < head_dim; ++d) dot += qv[d] * kv[d];
                    const float sc = dot * scale;
                    max_l = std::max(max_l, sc);
                    live.emplace_back(pos, sc);
                }
                std::vector<float> acc(head_dim, 0.0f);
                float denom = 0.0f;
                for (const auto& [pos, sc] : live) {
                    const float w = std::exp(sc - max_l);
                    denom += w;
                    const auto vv = v_deq.subspan((static_cast<std::size_t>(pos) * num_key_value_heads + kh) * head_dim, head_dim);
                    for (std::uint32_t d = 0; d < head_dim; ++d) acc[d] += w * vv[d];
                }
                auto dst = out_f32.subspan((std::size_t{t} * num_attention_heads + qh) * head_dim, head_dim);
                for (std::uint32_t d = 0; d < head_dim; ++d) {
                    const float att = denom > 0.0f ? acc[d] / denom : 0.0f;
                    dst[d] = att * sigmoid(gv[d]);
                }
            }
        }
    };

    // 1. Part D Q4_0 QSA KV cache parity (prefill + M=1 + M=4 + kv_len=2100).
    vr.test("Part D Q4_0 QSA KV cache parity (prefill + M=1 + M=4 + kv_len=2100)", [&](Comparison& check) {
        Arena mem(rt);
        constexpr std::uint32_t cap = 2200;
        constexpr std::uint32_t group_cap = ceil_div(cap, indexer_compress_ratio);
        constexpr std::uint64_t hb = qsa_q4_head_bytes(head_dim); // 144 B/head
        auto state = qsa_state(mem, cap, true);
        state.raw_keys_backup = mem.elements<Half>((indexer_compress_ratio + max_spec_m) * qsa_raw_slot_elems, true);

        const auto wq = affine_q4(mem, rng, 2 * Q, H, 64, 0x1p-12f);
        const auto wk = affine_q4(mem, rng, KV, H, 64, 0x1p-12f);
        const auto wv = affine_q4(mem, rng, KV, H, 64, 0x1p-12f);
        const auto wo = affine_q4(mem, rng, H, Q, 64, 0x1p-12f);
        const auto wiq = affine_q4(mem, rng, indexer_qk_dim, H, 64, 0x1p-12f);
        const auto qn = half_random(mem, rng, head_dim, 0.06f);
        const auto kn = half_random(mem, rng, head_dim, 0.06f);
        const auto iqn = half_random(mem, rng, indexer_head_dim, 0.07f);
        const auto ikn = half_random(mem, rng, indexer_head_dim, 0.07f);

        // 1a: Prefill (T = 6) with qsa_norm_rope_cache_q4kv_prefill_kernel + qsa_sparse_attn_q4kv_prefill_kernel.
        {
            constexpr std::uint32_t T = 6;
            const auto x_ref = floats(rng, T * H, 0.30f);
            const auto x_buf = upload(mem, x_ref);
            const auto out_buf = mem.elements(T * H);
            QsaWeights qw{{pipes, {wq.buffer, DType::Q4_G64}}, {pipes, {wk.buffer, DType::Q4_G64}},
                          {pipes, {wv.buffer, DType::Q4_G64}}, {pipes, {wiq.buffer, DType::Q4_G64}},
                          {pipes, {wo.buffer, DType::Q4_G64}}, {qn.buffer, DType::FP16},
                          {kn.buffer, DType::FP16}, {iqn.buffer, DType::FP16}, {ikn.buffer, DType::FP16}, {}};
            QsaWork qsa_work(mem, 0, T, cap, true);
            {
                Batch batch(rt, "Part D Q4KV prefill");
                (void)qsa_work.run(mem, pipes, x_buf, out_buf, state, qw);
                (void)batch.finish();
            }
            // Verify stored Q4_0 K/V match CPU norm+RoPE+Q4_0 quantization AND attended output matches FP32 ref!
            std::vector<float> k_deq(T * KV), v_deq(T * KV);
            const auto* k_bytes = mapped<const std::uint8_t>(rt, state.keys);
            const auto* v_bytes = mapped<const std::uint8_t>(rt, state.values);
            for (std::uint32_t t = 0; t < T; ++t) {
                for (std::uint32_t kh = 0; kh < num_key_value_heads; ++kh) {
                    const std::size_t off = (std::size_t{t} * num_key_value_heads + kh) * hb;
                    unpack_q4_kv_head(k_bytes + off, head_dim, std::span(k_deq).subspan((t * num_key_value_heads + kh) * head_dim, head_dim));
                    unpack_q4_kv_head(v_bytes + off, head_dim, std::span(v_deq).subspan((t * num_key_value_heads + kh) * head_dim, head_dim));
                }
            }
            // Also verify CPU-projected K/V after Q4_0 quant matches GPU dequantized K/V closely.
            std::vector<float> qg_ref(T * 2 * Q), k_proj(T * KV), v_proj(T * KV);
            cpu_ref::matmul2d(x_ref, wq.ref, qg_ref, T, 2 * Q, H, H, H, 2 * Q, false, true);
            cpu_ref::matmul2d(x_ref, wk.ref, k_proj, T, KV, H, H, H, KV, false, true);
            cpu_ref::matmul2d(x_ref, wv.ref, v_proj, T, KV, H, H, H, KV, false, true);
            std::vector<std::uint8_t> tmp_q4(hb);
            std::vector<float> v_cpu_deq(T * KV);
            for (std::uint32_t t = 0; t < T; ++t) {
                for (std::uint32_t kh = 0; kh < num_key_value_heads; ++kh) {
                    pack_q4_kv_head(std::span(v_proj).subspan((t * num_key_value_heads + kh) * head_dim, head_dim),
                                    tmp_q4.data(),
                                    std::span(v_cpu_deq).subspan((t * num_key_value_heads + kh) * head_dim, head_dim));
                }
            }
            // Compare GPU-written Q4_0 V against CPU Q4_0 V (exact up to 1 quant step from rounding boundary).
            float max_v_diff = 0.0f;
            for (std::size_t i = 0; i < v_deq.size(); ++i) max_v_diff = std::max(max_v_diff, std::abs(v_deq[i] - v_cpu_deq[i]));
            check.require(max_v_diff < 0.02f, "Q4KV prefill V quantization mismatch: " + std::to_string(max_v_diff));

            std::vector<float> q_got(T * Q), g_got(T * Q), att_ref(T * Q), out_ref(T * H);
            const auto* q_h = mapped<const Half>(rt, qsa_work.query);
            const auto* g_h = mapped<const Half>(rt, qsa_work.gate);
            for (std::size_t i = 0; i < T * Q; ++i) { q_got[i] = static_cast<float>(q_h[i]); g_got[i] = static_cast<float>(g_h[i]); }
            const auto* sel_ptr = mapped<const std::int32_t>(rt, qsa_work.selected);
            ref_q4_sparse_attn(q_got, g_got, k_deq, v_deq, {sel_ptr, T * qsa_work.width}, qsa_work.width, T, T, att_ref);
            cpu_ref::matmul2d(att_ref, wo.ref, out_ref, T, H, Q, Q, Q, H, false, true);
            check.compare(out_ref, mapped<float>(rt, out_buf), 4);
        }

        // 1b: Long-context kv_len = 2100 (M=1 fused decode at pos=2099 -> kv_len=2100, then M=4 verify at pos=2100 -> kv_len=2101..2104).
        {
            constexpr std::uint32_t init_kv = 2099; // 524 complete groups + 3 tail slots (2096, 2097, 2098)
            constexpr std::uint32_t init_groups = init_kv / indexer_compress_ratio;
            constexpr std::uint32_t M = 4;
            std::vector<float> k_deq(std::size_t{init_kv + 1 + M} * KV, 0.0f);
            std::vector<float> v_deq(std::size_t{init_kv + 1 + M} * KV, 0.0f);
            auto* k_dst = mapped<std::uint8_t>(rt, state.keys);
            auto* v_dst = mapped<std::uint8_t>(rt, state.values);
            std::vector<float> h_tmp(head_dim);
            for (std::uint32_t p_i = 0; p_i < init_kv; ++p_i) {
                for (std::uint32_t kh = 0; kh < num_key_value_heads; ++kh) {
                    const std::size_t byte_off = (std::size_t{p_i} * num_key_value_heads + kh) * hb;
                    const std::size_t flt_off = (std::size_t{p_i} * num_key_value_heads + kh) * head_dim;
                    for (std::uint32_t d = 0; d < head_dim; ++d) h_tmp[d] = 0.35f * rng.symmetric();
                    pack_q4_kv_head(h_tmp, k_dst + byte_off, std::span(k_deq).subspan(flt_off, head_dim));
                    for (std::uint32_t d = 0; d < head_dim; ++d) h_tmp[d] = 0.35f * rng.symmetric();
                    pack_q4_kv_head(h_tmp, v_dst + byte_off, std::span(v_deq).subspan(flt_off, head_dim));
                }
            }
            auto* gk_dst = mapped<Half>(rt, state.group_keys);
            for (std::size_t i = 0; i < std::size_t{init_groups} * indexer_head_dim; ++i)
                gk_dst[i] = static_cast<Half>(0.4f * rng.symmetric());
            auto* ring_dst = mapped<Half>(rt, state.raw_keys);
            for (std::uint32_t slot = 0; slot < 3; ++slot) {
                const std::int32_t p_tok = static_cast<std::int32_t>(init_groups * indexer_compress_ratio + slot);
                std::array<float, rotary_dim> cf{}, sf{};
                cpu_ref::rope_frequencies({&p_tok, 1}, {1, 1}, 1, cf, sf);
                const std::size_t base = slot * qsa_raw_slot_elems;
                for (std::uint32_t i = 0; i < indexer_head_dim; ++i) ring_dst[base + i] = static_cast<Half>(0.35f * rng.symmetric());
                for (std::uint32_t i = 0; i < rotary_dim; ++i) {
                    ring_dst[base + indexer_head_dim + i] = static_cast<Half>(cf[i]);
                    ring_dst[base + indexer_head_dim + rotary_dim + i] = static_cast<Half>(sf[i]);
                }
            }

            // M=1 fused Q4KV decode at pos=2099 (kv_len=2100 > 2048 -> triggers group 524 compress + Top-512 + Flash Q4KV!).
            const auto x1_ref = floats(rng, H, 0.30f);
            const auto x1_buf = upload(mem, x1_ref);
            const auto s1_init = floats(rng, SH, 0.16f);
            const auto inj1_ref = floats(rng, S, 0.70f);
            const auto s1_buf = upload(mem, s1_init), inj1_buf = upload(mem, inj1_ref), sq1_buf = mem.elements(S, true);
            const auto st1_buf = mem.take(sizeof(DecodeStepState));
            *mapped<DecodeStepState>(rt, st1_buf) = make_decode_step_state(init_kv, cap, 1);
            const auto qg1 = mem.elements(2 * Q), k1 = mem.elements(KV), v1 = mem.elements(KV), iqk1 = mem.elements(indexer_qk_dim);
            const auto q1 = mem.elements<Half>(Q), g1 = mem.elements<Half>(Q), iq1 = mem.elements<Half>(indexer_n_heads * indexer_head_dim);
            const auto sc1 = mem.elements(group_cap), sel1 = mem.elements<std::int32_t>(indexer_max_selected);
            const auto po1 = mem.elements(std::uint64_t{num_attention_heads} * FusedDecodePlan::qsa_partitions * head_dim);
            const auto pml1 = mem.elements(std::uint64_t{num_attention_heads} * FusedDecodePlan::qsa_partitions * 2);
            const auto oh1 = mem.elements<Half>(Q);
            const QSAParams qp1{1, 1, init_kv + 1, cap, H, num_attention_heads, num_key_value_heads, head_dim, rotary_dim, 0,
                                rms_norm_eps, 1.0f / std::sqrt(static_cast<float>(head_dim))};
            constexpr std::uint32_t total_qsa_rows = 2 * Q + 2 * KV + indexer_qk_dim;
            {
                Batch batch(rt, "Part D Q4KV M=1 kv_len=2100");
                launch(rt, pipes.get<qsa_qkv_idx_proj>(), qp1, {ceil_div(total_qsa_rows, 8u), 1}, tg128, groups,
                       {x1_buf, wq.buffer, wk.buffer, wv.buffer, wiq.buffer, qg1, k1, v1, iqk1});
                launch(rt, pipes.get<qsa_norm_rope_fused_q4kv>(), st1_buf, {19, 1}, tg256, groups,
                       {qg1, k1, v1, iqk1, qn.buffer, kn.buffer, iqn.buffer, ikn.buffer,
                        q1, g1, state.keys, state.values, iq1, state.raw_keys, state.group_keys});
                launch(rt, pipes.get<qsa_idx_score_decode>(), st1_buf, {FusedDecodePlan::idx_score_tgs, 1}, tg256, groups,
                       {iq1, state.group_keys, sc1});
                launch(rt, pipes.get<qsa_idx_topk_fast>(), st1_buf, {1}, tg256, groups, {sc1, sel1});
                launch(rt, pipes.get<qsa_sparse_flash_q4kv>(), st1_buf, {4, FusedDecodePlan::qsa_partitions, 1}, tg256, groups,
                       {q1, state.keys, state.values, sel1, po1, pml1});
                launch(rt, pipes.get<qsa_sparse_combine>(), st1_buf, {num_attention_heads, 1}, tg256, groups,
                       {po1, pml1, g1, oh1, constant(rt, FusedDecodePlan::qsa_partitions)});
                launch(rt, pipes.get<linear_q4_half_inject_sq>(), LmHeadParams{1, Q, H, 0}, {ceil_div(H, 8u), 1}, tg128, groups,
                       {oh1, wo.buffer, inj1_buf, s1_buf, sq1_buf}, false);
                (void)batch.finish();
            }
            for (std::uint32_t kh = 0; kh < num_key_value_heads; ++kh) {
                const std::size_t boff = (std::size_t{init_kv} * num_key_value_heads + kh) * hb;
                const std::size_t foff = (std::size_t{init_kv} * num_key_value_heads + kh) * head_dim;
                unpack_q4_kv_head(k_dst + boff, head_dim, std::span(k_deq).subspan(foff, head_dim));
                unpack_q4_kv_head(v_dst + boff, head_dim, std::span(v_deq).subspan(foff, head_dim));
            }
            std::vector<float> q1_f(Q), g1_f(Q), att1_ref(Q), o1_ref(H);
            const auto* q1_h = mapped<const Half>(rt, q1);
            const auto* g1_h = mapped<const Half>(rt, g1);
            for (std::uint32_t i = 0; i < Q; ++i) { q1_f[i] = static_cast<float>(q1_h[i]); g1_f[i] = static_cast<float>(g1_h[i]); }
            ref_q4_sparse_attn(q1_f, g1_f, k_deq, v_deq, {mapped<const std::int32_t>(rt, sel1), indexer_max_selected},
                               indexer_max_selected, 1, init_kv + 1, att1_ref);
            check.compare(att1_ref, mapped<Half>(rt, oh1), 4);
            cpu_ref::matmul2d(att1_ref, wo.ref, o1_ref, 1, H, Q, Q, Q, H, false, true);
            auto s1_ref = s1_init;
            cpu_ref::hyper_connection_inject(s1_ref, o1_ref, inj1_ref, 1);
            check.compare(s1_ref, mapped<float>(rt, s1_buf), 4);

            // M=4 batched Q4KV verify at pos=2100 (kv_len=2101..2104 > 2048 -> batch Q4KV norm/cache + Flash batch Q4KV!).
            constexpr std::uint32_t pos4 = init_kv + 1; // 2100
            const auto x4_ref = floats(rng, M * H, 0.30f);
            const auto x4_buf = upload(mem, x4_ref);
            const auto s4_init = floats(rng, M * SH, 0.16f);
            const auto inj4_ref = floats(rng, M * S, 0.70f);
            const auto s4_buf = upload(mem, s4_init), inj4_buf = upload(mem, inj4_ref), sq4_buf = mem.elements(M * S, true);
            const auto st4_buf = mem.take(sizeof(DecodeStepState));
            *mapped<DecodeStepState>(rt, st4_buf) = make_decode_step_state(pos4, cap, M);
            const auto qg4 = mem.elements(M * 2 * Q), k4 = mem.elements(M * KV), v4 = mem.elements(M * KV), iqk4 = mem.elements(M * indexer_qk_dim);
            const auto q4 = mem.elements<Half>(M * Q), g4 = mem.elements<Half>(M * Q), iq4 = mem.elements<Half>(M * indexer_n_heads * indexer_head_dim);
            const auto sc4 = mem.elements(M * group_cap), sel4 = mem.elements<std::int32_t>(M * indexer_max_selected);
            const auto po4 = mem.elements(std::uint64_t{M} * num_attention_heads * SpecVerifyPlan::qsa_partitions * head_dim);
            const auto pml4 = mem.elements(std::uint64_t{M} * num_attention_heads * SpecVerifyPlan::qsa_partitions * 2);
            const auto oh4 = mem.elements<Half>(M * Q);
            const QSAParams qp4{1, M, pos4 + M, cap, H, num_attention_heads, num_key_value_heads, head_dim, rotary_dim, 0,
                                rms_norm_eps, 1.0f / std::sqrt(static_cast<float>(head_dim))};
            {
                Batch batch(rt, "Part D Q4KV M=4 kv_len=2101..2104");
                launch(rt, pipes.get<qsa_qkv_idx_proj_batch>(), qp4, {ceil_div(total_qsa_rows, 16u), 1}, tg128, groups,
                       {x4_buf, wq.buffer, wk.buffer, wv.buffer, wiq.buffer, qg4, k4, v4, iqk4});
                launch(rt, pipes.get<qsa_norm_rope_batch_q4kv>(), st4_buf, {19, 1}, tg256, groups,
                       {qg4, k4, v4, iqk4, qn.buffer, kn.buffer, iqn.buffer, ikn.buffer,
                        q4, g4, state.keys, state.values, iq4, state.raw_keys, state.group_keys, state.raw_keys_backup});
                launch(rt, pipes.get<qsa_idx_score_batch>(), st4_buf, {SpecVerifyPlan::idx_score_tgs, M, 1}, tg256, groups,
                       {iq4, state.group_keys, sc4});
                launch(rt, pipes.get<qsa_idx_topk_batch>(), st4_buf, {1, M}, tg256, groups, {sc4, sel4});
                launch(rt, pipes.get<qsa_sparse_flash_batch_q4kv>(), st4_buf, {4, SpecVerifyPlan::qsa_partitions, M}, tg256, groups,
                       {q4, state.keys, state.values, sel4, po4, pml4});
                launch(rt, pipes.get<qsa_sparse_combine_batch>(), st4_buf, {num_attention_heads, M, 1}, tg256, groups,
                       {po4, pml4, g4, oh4, constant(rt, SpecVerifyPlan::qsa_partitions)});
                launch(rt, pipes.get<linear_q4_half_inject_sq_batch>(), LmHeadParams{M, Q, H, 0}, {ceil_div(H, 8u)}, tg128, groups,
                       {oh4, wo.buffer, inj4_buf, s4_buf, sq4_buf}, false);
                (void)batch.finish();
            }
            for (std::uint32_t m = 0; m < M; ++m) {
                for (std::uint32_t kh = 0; kh < num_key_value_heads; ++kh) {
                    const std::size_t boff = (std::size_t{pos4 + m} * num_key_value_heads + kh) * hb;
                    const std::size_t foff = (std::size_t{pos4 + m} * num_key_value_heads + kh) * head_dim;
                    unpack_q4_kv_head(k_dst + boff, head_dim, std::span(k_deq).subspan(foff, head_dim));
                    unpack_q4_kv_head(v_dst + boff, head_dim, std::span(v_deq).subspan(foff, head_dim));
                }
            }
            std::vector<float> q4_f(M * Q), g4_f(M * Q), att4_ref(M * Q), o4_ref(M * H);
            const auto* q4_h = mapped<const Half>(rt, q4);
            const auto* g4_h = mapped<const Half>(rt, g4);
            for (std::size_t i = 0; i < M * Q; ++i) { q4_f[i] = static_cast<float>(q4_h[i]); g4_f[i] = static_cast<float>(g4_h[i]); }
            const auto* sel4_p = mapped<const std::int32_t>(rt, sel4);
            for (std::uint32_t m = 0; m < M; ++m) {
                ref_q4_sparse_attn(std::span(q4_f).subspan(m * Q, Q), std::span(g4_f).subspan(m * Q, Q),
                                   k_deq, v_deq, {sel4_p + m * indexer_max_selected, indexer_max_selected},
                                   indexer_max_selected, 1, pos4 + m + 1, std::span(att4_ref).subspan(m * Q, Q));
            }
            check.compare(att4_ref, mapped<Half>(rt, oh4), 4);
            cpu_ref::matmul2d(att4_ref, wo.ref, o4_ref, M, H, Q, Q, Q, H, false, true);
            auto s4_ref = s4_init;
            cpu_ref::hyper_connection_inject(s4_ref, o4_ref, inj4_ref, M);
            check.compare(s4_ref, mapped<float>(rt, s4_buf), 4);
        }
    });

    // 2. Part D Q3_G64 MoE v2 (M=1) + dedup (M=4) parity vs FP32 ref.
    vr.test("Part D Q3_G64 MoE v2 (M=1) + dedup (M=4) parity vs FP32 ref", [&](Comparison& check) {
        Arena mem(rt);
        constexpr std::uint32_t ne = 16;
        // Build interleaved Q3_G64 gate_up [E, I, 2, H] + Q3_G64 down [E, H, I] + Q4_G64 shared expert!
        const auto gu = small_q3(mem, rng, ne * 2 * I, H, 0x1p-11f);
        const auto down = small_q3(mem, rng, ne * H, I, 0x1p-10f);
        const auto sg = affine_q4(mem, rng, SI, H, 64, 0x1p-12f);
        const auto su = affine_q4(mem, rng, SI, H, 64, 0x1p-12f);
        const auto sd = affine_q4(mem, rng, H, SI, 64, 0x1p-11f);
        const auto sw = affine_q4(mem, rng, 1, H, 64, 0x1p-12f);
        const auto r_w = half_random(mem, rng, ne * H, 0.08f);

        auto eval_ref_row = [&](std::span<const float> x_row, std::span<const float> rlogits,
                                std::vector<float>& y_out) {
            std::array<std::int32_t, ne> order{};
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) { return rlogits[a] > rlogits[b]; });
            const float max_l = rlogits[order[0]];
            float denom = 0.0f;
            for (std::uint32_t i = 0; i < TopK; ++i) denom += std::exp(rlogits[order[i]] - max_l);
            y_out.assign(H, 0.0f);
            std::vector<float> inter(I), tmp(H);
            for (std::uint32_t slot = 0; slot <= TopK; ++slot) {
                const bool is_sh = slot == TopK;
                if (is_sh) {
                    std::vector<float> gv(SI), uv(SI);
                    cpu_ref::matmul2d(x_row, sg.ref, gv, 1, SI, H, H, H, SI, false, true);
                    cpu_ref::matmul2d(x_row, su.ref, uv, 1, SI, H, H, H, SI, false, true);
                    for (std::uint32_t j = 0; j < SI; ++j) inter[j] = static_cast<Half>(gv[j] * sigmoid(gv[j]) * uv[j]);
                    const float sh_c = sigmoid(std::inner_product(x_row.begin(), x_row.end(), sw.ref.begin(), 0.0f));
                    cpu_ref::matmul2d(inter, sd.ref, tmp, 1, H, SI, SI, SI, H, false, true);
                    for (std::uint32_t j = 0; j < H; ++j) y_out[j] += sh_c * tmp[j];
                } else {
                    const std::size_t e = static_cast<std::size_t>(order[slot]);
                    for (std::uint32_t j = 0; j < I; ++j) {
                        const auto gw = std::span(gu.ref).subspan((e * 2 * I + 2 * j) * H, H);
                        const auto uw = std::span(gu.ref).subspan((e * 2 * I + 2 * j + 1) * H, H);
                        const float g = std::inner_product(x_row.begin(), x_row.end(), gw.begin(), 0.0f);
                        const float u = std::inner_product(x_row.begin(), x_row.end(), uw.begin(), 0.0f);
                        inter[j] = static_cast<Half>(g * sigmoid(g) * u);
                    }
                    const float c = std::exp(rlogits[order[slot]] - max_l) / denom;
                    const auto dw = std::span(down.ref).subspan(e * H * I, H * I);
                    cpu_ref::matmul2d(inter, dw, tmp, 1, H, I, I, I, H, false, true);
                    for (std::uint32_t j = 0; j < H; ++j) y_out[j] += c * tmp[j];
                }
            }
        };

        // 2a: M=1 Q3_G64 MoE v2 (interleaved + fused router + HC inject + stream_sq).
        {
            const auto x_ref = floats(rng, H, 0.35f);
            const auto streams_init = floats(rng, SH, 0.2f);
            const auto inject_ref = floats(rng, S, 0.8f);
            const auto rlogits_ref = floats(rng, ne, 1.5f);
            const auto input = upload(mem, x_ref), rlogits = upload(mem, rlogits_ref);
            const auto streams = upload(mem, streams_init), inject = upload(mem, inject_ref);
            const auto ids = mem.elements<std::int32_t>(TopK), probs = mem.elements(TopK);
            const auto inter = mem.elements<Half>((TopK + 1) * I), sh_w = mem.elements(1), sq_out = mem.elements(S, true);
            const std::array w{gu.buffer, down.buffer, sg.buffer, su.buffer, sd.buffer, sw.buffer};
            {
                Batch batch(rt, "Part D Q3_G64 MoE v2");
                moe_gate_up_q3_v2(rt, pipes, {1, H, ne, TopK, I, SI, 1u, moe_flag_interleaved_gate_up | moe_flag_fuse_router_topk},
                                  input, rlogits, ids, probs, w, inter, sh_w);
                moe_down_q3_v2(rt, pipes, {1, H, ne, TopK, I, SI, 1u, moe_flag_fuse_hc_inject | moe_flag_accum_stream_sq},
                               inter, ids, probs, sh_w, w, streams, inject, sq_out, false);
                (void)batch.finish();
            }
            std::vector<float> y_ref;
            eval_ref_row(x_ref, rlogits_ref, y_ref);
            auto s_ref = streams_init;
            cpu_ref::hyper_connection_inject(s_ref, y_ref, inject_ref, 1);
            std::array<float, S> sq_ref{};
            for (std::uint32_t s = 0; s < S; ++s)
                for (std::uint32_t j = 0; j < H; ++j) sq_ref[s] += s_ref[s * H + j] * s_ref[s * H + j];
            check.compare(s_ref, mapped<float>(rt, streams), 3);
            check.compare(sq_ref, mapped<float>(rt, sq_out), 3);
        }

        // 2b: M=4 Q3_G64 Dedup MoE (shared experts across batch, interleaved, HC inject + stream_sq).
        {
            constexpr std::uint32_t M = 4;
            const auto x_ref = floats(rng, M * H, 0.35f);
            const auto streams_init = floats(rng, M * SH, 0.2f);
            const auto inject_ref = floats(rng, M * S, 0.75f);
            const auto input = upload(mem, x_ref);
            const auto streams = upload(mem, streams_init), inject = upload(mem, inject_ref);
            const auto sq_out = mem.elements(M * S, true);
            const auto rlogits = mem.elements(M * ne);
            const auto topk_idx = mem.elements<std::int32_t>(M * TopK), topk_w = mem.elements(M * TopK);
            const auto u_cnt = mem.elements<std::uint32_t>(1), u_ids = mem.elements<std::uint32_t>(40);
            const auto u_mask = mem.elements<std::uint32_t>(40), u_smap = mem.elements<std::int32_t>(40 * max_spec_m);
            const auto ind_args = mem.elements<std::uint32_t>(3);
            const auto inter = mem.elements<Half>(M * (TopK + 1) * I), sh_w = mem.elements(M);
            const MoEParams mp{M, H, ne, TopK, I, SI, 1u, 0u};
            auto mp_gu = mp;
            mp_gu.reserved = moe_flag_interleaved_gate_up;
            auto mp_dr = mp;
            mp_dr.reserved = moe_flag_fuse_hc_inject | moe_flag_accum_stream_sq;
            {
                Batch batch(rt, "Part D Q3_G64 MoE dedup M=4");
                launch(rt, pipes.get<moe_router_proj_batch>(), mp, {ceil_div(ne, 8u)}, tg128, groups,
                       {input, r_w.buffer, rlogits});
                launch(rt, pipes.get<moe_dedup_plan>(), mp, {1}, tg256, groups,
                       {rlogits, topk_idx, topk_w, u_cnt, u_ids, u_mask, u_smap, ind_args});
                launch(rt, pipes.get<moe_q3_gu_dedup>(), mp_gu, {ceil_div(I, 16u), TopK * M + 1}, tg256, groups,
                       {input, u_cnt, u_ids, u_mask, u_smap, gu.buffer, sg.buffer, su.buffer, sw.buffer, inter, sh_w});
                launch(rt, pipes.get<moe_q3_dr_dedup>(), mp_dr, {ceil_div(H, 4u)}, Grid{64}, groups,
                       {inter, u_cnt, u_ids, u_mask, u_smap, topk_w, sh_w, down.buffer, sd.buffer,
                        streams, inject, sq_out}, false);
                (void)batch.finish();
            }
            std::vector<float> rlogits_ref(M * ne);
            cpu_ref::matmul2d(x_ref, r_w.ref, rlogits_ref, M, ne, H, H, H, ne, false, true);
            std::vector<float> y_all(M * H);
            for (std::uint32_t m = 0; m < M; ++m) {
                std::vector<float> ym;
                eval_ref_row(std::span(x_ref).subspan(m * H, H), std::span(rlogits_ref).subspan(m * ne, ne), ym);
                std::copy(ym.begin(), ym.end(), y_all.begin() + m * H);
            }
            auto s_ref = streams_init;
            cpu_ref::hyper_connection_inject(s_ref, y_all, inject_ref, M);
            std::vector<float> sq_ref(M * S, 0.0f);
            for (std::uint32_t m = 0; m < M; ++m)
                for (std::uint32_t s = 0; s < S; ++s)
                    for (std::uint32_t j = 0; j < H; ++j)
                        sq_ref[m * S + s] += s_ref[(m * S + s) * H + j] * s_ref[(m * S + s) * H + j];
            check.compare(s_ref, mapped<float>(rt, streams), 3);
            check.compare(sq_ref, mapped<float>(rt, sq_out), 3);
        }
    });

    // 3. Part D M5 Neural Accelerator MPP dense + grouped MoE prefill (T=64) parity vs FP32 ref.
    vr.test("Part D M5 Neural Accelerator MPP dense + grouped MoE prefill (T=64) parity vs FP32 ref", [&](Comparison& check) {
        check.require(pipes.has_mpp, "M5 MPP matmul2d pipelines not available on this device");
        Arena mem(rt);
        constexpr std::uint32_t T = 64, ne = 16;

        // 3a: Dense Q4_G64 MPP prefill (Option A 64x64 + Option B zero-scratch + 32x32 edge shape).
        {
            constexpr std::uint32_t N = 512, K = 2048;
            const auto x_ref = floats(rng, T * K, 0.30f);
            const auto w = affine_q4(mem, rng, N, K, 64, 0x1p-12f);
            const auto x_buf = upload(mem, x_ref);
            const auto x_half = mem.elements<Half>(T * K);
            const auto w_half = mem.elements<Half>(N * K);
            const auto y_opt_a = mem.elements(T * N);
            const auto y_opt_b = mem.elements(T * N);
            const LmHeadParams lp{T, K, N, 0};
            const MatMul2dParams mp{T, N, K, matmul_transpose_b, K, K, N, 0};
            {
                Batch batch(rt, "Part D MPP dense prefill T=64");
                launch(rt, pipes.get<cast_f32_to_f16>(), lp, {ceil_div(T * K, 1024u)}, tg256, groups, {x_buf, x_half}, false);
                launch(rt, pipes.get<q4_dequant_half>(), lp, {ceil_div(N, 8u)}, tg256, groups, {w.buffer, w_half}, true);
                launch(rt, pipes.get_mpp<mm_half_64>(), mp, {ceil_div(N, 64u), ceil_div(T, 64u)}, tg128, groups,
                       {x_half, w_half, y_opt_a}, false);
                launch(rt, pipes.get_mpp<linear_q4_mpp>(), lp, {ceil_div(N, 64u), ceil_div(T, 64u)}, tg128, groups,
                       {x_buf, w.buffer, y_opt_b}, false);
                (void)batch.finish();
            }
            std::vector<float> y_ref(T * N);
            cpu_ref::matmul2d(x_ref, w.ref, y_ref, T, N, K, K, K, N, false, true);
            check.compare(y_ref, mapped<float>(rt, y_opt_a), 5);
            check.compare(y_ref, mapped<float>(rt, y_opt_b), 5);
        }

        // 3b: 4-stage GPU grouped MoE prefill (T=64) for BOTH Q3_G64 and Q4_G128 (exercises rows=0, 1..4, and >=5 MPP!).
        {
            const auto x_ref = floats(rng, T * H, 0.25f);
            const auto streams_init = floats(rng, T * SH, 0.15f);
            const auto inject_ref = floats(rng, T * S, 0.70f);
            const auto sh_out_ref = floats(rng, T * H, 0.20f);
            const auto sh_w_ref = floats(rng, T, 0.5f);
            std::vector<float> sh_w_sig(T);
            for (std::uint32_t t = 0; t < T; ++t) sh_w_sig[t] = sigmoid(sh_w_ref[t]);

            // Construct controlled Top-8 routing so expert 15 has 0 tokens, experts 13..14 have 1..4 tokens,
            // and experts 0..12 have 5..64 tokens (hitting ALL grouped MoE code paths in one test!).
            std::vector<std::int32_t> ids_ref(T * TopK);
            std::vector<float> probs_ref(T * TopK);
            for (std::uint32_t t = 0; t < T; ++t) {
                float wsum = 0.0f;
                for (std::uint32_t s = 0; s < TopK; ++s) {
                    std::int32_t e = static_cast<std::int32_t>((t + s) % 13u);
                    if (t < 2 && s == 7) e = 13;       // 2 rows -> small micro-kernel (<=4)
                    else if (t < 4 && s == 7) e = 14;  // 2 rows -> small micro-kernel (<=4)
                    ids_ref[t * TopK + s] = e;
                    const float wv = 0.1f + 0.05f * static_cast<float>((t + s) % 5u);
                    probs_ref[t * TopK + s] = wv;
                    wsum += wv;
                }
                for (std::uint32_t s = 0; s < TopK; ++s) probs_ref[t * TopK + s] /= wsum;
            }

            const auto x_buf = upload(mem, x_ref);
            const auto ids_buf = mem.put(std::span<const std::int32_t>(ids_ref));
            const auto probs_buf = upload(mem, probs_ref);
            const auto sh_out_buf = upload(mem, sh_out_ref);
            const auto sh_w_buf = upload(mem, sh_w_sig);
            const auto inject_buf = upload(mem, inject_ref);
            const auto dummy = mem.take(16, {}, true);

            const auto offsets = mem.elements<std::uint32_t>(ne + 1);
            const auto pair_tok = mem.elements<std::uint32_t>(T * TopK);
            const auto pair_w = mem.elements(T * TopK);
            const auto slot_pair = mem.elements<std::uint32_t>(T * TopK);
            const auto act_exp = mem.elements<std::uint32_t>(ne);
            const auto act_cnt = mem.elements<std::uint32_t>(1);
            const auto max_rows = mem.elements<std::uint32_t>(1);
            const auto grp_in = mem.elements<Half>(std::uint64_t{T} * TopK * H);
            const auto grp_inter = mem.elements<Half>(std::uint64_t{T} * TopK * I);
            const auto grp_down = mem.elements(std::uint64_t{T} * TopK * H);

            const auto gu_q3 = small_q3(mem, rng, ne * 2 * I, H, 0x1p-11f);
            const auto dn_q3 = small_q3(mem, rng, ne * H, I, 0x1p-10f);
            const auto gu_q4 = affine_q4(mem, rng, ne * 2 * I, H, 128, 0x1p-12f);
            const auto dn_q4 = affine_q4(mem, rng, ne * H, I, 128, 0x1p-11f);

            const MoEParams mp{T, H, ne, TopK, I, SI, 1u, 0u};
            auto mp_gu = mp;
            mp_gu.reserved = moe_flag_interleaved_gate_up;
            auto mp_sc = mp;
            mp_sc.reserved = moe_flag_fuse_hc_inject;

            for (const bool is_q3 : {true, false}) {
                const auto streams = upload(mem, streams_init);
                const auto& gu_buf = is_q3 ? gu_q3.buffer : gu_q4.buffer;
                const auto& dn_buf = is_q3 ? dn_q3.buffer : dn_q4.buffer;
                const auto& gu_ref = is_q3 ? gu_q3.ref : gu_q4.ref;
                const auto& dn_ref = is_q3 ? dn_q3.ref : dn_q4.ref;
                {
                    Batch batch(rt, is_q3 ? "Part D grouped MoE Q3 T=64" : "Part D grouped MoE Q4 T=64");
                    launch(rt, pipes.get<moe_prefill_plan>(), mp, {1}, tg256, groups,
                           {ids_buf, probs_buf, offsets, pair_tok, pair_w, slot_pair, act_exp, act_cnt, max_rows});
                    launch(rt, pipes.get<moe_prefill_gather>(), mp, {T * TopK}, tg256, groups,
                           {x_buf, offsets, pair_tok, grp_in});
                    launch(rt, is_q3 ? pipes.get_mpp<moe_prefill_q3_gu>() : pipes.get_mpp<moe_prefill_q4_gu>(),
                           mp_gu, {ceil_div(I, 32u), ne}, tg128, groups, {grp_in, offsets, gu_buf, grp_inter});
                    launch(rt, is_q3 ? pipes.get_mpp<moe_prefill_q3_dn>() : pipes.get_mpp<moe_prefill_q4_dn>(),
                           mp, {ceil_div(H, 32u), ne}, tg128, groups, {grp_inter, offsets, dn_buf, grp_down});
                    launch(rt, pipes.get<moe_prefill_scatter>(), mp_sc, {ceil_div(H, 256u), T}, tg256, groups,
                           {grp_down, slot_pair, probs_buf, sh_out_buf, sh_w_buf, streams, inject_buf, dummy}, false);
                    (void)batch.finish();
                }
                std::vector<float> y_all(T * H, 0.0f);
                std::vector<float> inter_f(I), tmp(H);
                for (std::uint32_t t = 0; t < T; ++t) {
                    const auto x_row = std::span(x_ref).subspan(t * H, H);
                    for (std::uint32_t j = 0; j < H; ++j)
                        y_all[t * H + j] = sh_w_sig[t] * sh_out_ref[t * H + j];
                    for (std::uint32_t s = 0; s < TopK; ++s) {
                        const std::size_t e = static_cast<std::size_t>(ids_ref[t * TopK + s]);
                        const float pw = probs_ref[t * TopK + s];
                        for (std::uint32_t j = 0; j < I; ++j) {
                            const auto gw = std::span(gu_ref).subspan((e * 2 * I + 2 * j) * H, H);
                            const auto uw = std::span(gu_ref).subspan((e * 2 * I + 2 * j + 1) * H, H);
                            const float g = std::inner_product(x_row.begin(), x_row.end(), gw.begin(), 0.0f);
                            const float u = std::inner_product(x_row.begin(), x_row.end(), uw.begin(), 0.0f);
                            inter_f[j] = static_cast<Half>(g * sigmoid(g) * u);
                        }
                        const auto dw = std::span(dn_ref).subspan(e * H * I, H * I);
                        cpu_ref::matmul2d(inter_f, dw, tmp, 1, H, I, I, I, H, false, true);
                        for (std::uint32_t j = 0; j < H; ++j) y_all[t * H + j] += pw * tmp[j];
                    }
                }
                auto s_ref = streams_init;
                cpu_ref::hyper_connection_inject(s_ref, y_all, inject_ref, T);
                check.compare(s_ref, mapped<float>(rt, streams), 8);
            }
        }
    });
}

void verify_part_e(Metal4Runtime& rt, const PipelineCache& pipes, VerifyRun& vr, Random& rng) {
    // 1. Part E WY DeltaNet + GQA/MPP QSA + Fast Indexer prefill parity.
    vr.test("Part E WY DeltaNet + GQA/MPP QSA + Fast Indexer prefill parity", [&](Comparison& check) {
        check.require(pipes.has_mpp, "M5 MPP matmul2d pipelines not available on this device");
        Arena mem(rt);

        // 1a: 4-Stage Chunkwise WY Parallel DeltaNet Prefill (T=130 = 2 full 64-tok chunks + 2-tok tail)
        //     vs exact serial deltanet_prefill_chunk_kernel!
        {
            constexpr std::uint32_t T = 130;
            constexpr std::uint32_t num_chunks = ceil_div(T, 64u);
            constexpr std::uint32_t t_pad = num_chunks * 64u;
            const auto qkv = half_random(mem, rng, std::size_t{T} * DQKV, 0.25f);
            const auto z = half_random(mem, rng, std::size_t{T} * DV, 0.25f);
            const auto a = half_random(mem, rng, std::size_t{T} * DH, 0.35f);
            const auto b = half_random(mem, rng, std::size_t{T} * DH, 0.35f);
            const auto conv_w = half_random(mem, rng, std::size_t{DQKV} * C, 0.20f);
            const auto norm_w = half_random(mem, rng, DVD, 0.10f, 1.0f);
            const auto a_log_v = floats(rng, DH, 0.30f);
            const auto dt_bias_v = floats(rng, DH, 0.25f);
            const auto a_log = upload(mem, a_log_v), dt_bias = upload(mem, dt_bias_v);
            const auto conv_init = half_random(mem, rng, std::size_t{DQKV} * C, 0.20f);
            const auto rec_init_v = floats(rng, std::size_t{DH} * DKD * DVD, 0.12f);

            const auto conv_wy = mem.elements<Half>(std::size_t{DQKV} * C);
            const auto conv_ser = mem.elements<Half>(std::size_t{DQKV} * C);
            std::memcpy(mapped<Half>(rt, conv_wy), mapped<const Half>(rt, conv_init.buffer), std::size_t{DQKV} * C * sizeof(Half));
            std::memcpy(mapped<Half>(rt, conv_ser), mapped<const Half>(rt, conv_init.buffer), std::size_t{DQKV} * C * sizeof(Half));
            const auto rec_wy = upload(mem, rec_init_v);
            const auto rec_ser = upload(mem, rec_init_v);
            const auto out_wy = mem.elements<Half>(std::size_t{T} * DV);
            const auto out_ser = mem.elements<Half>(std::size_t{T} * DV);

            const auto wy_q_hat = mem.elements<Half>(std::uint64_t{linear_num_key_heads} * t_pad * 128u);
            const auto wy_k_hat = mem.elements<Half>(std::uint64_t{linear_num_key_heads} * t_pad * 128u);
            const auto wy_v_conv = mem.elements<Half>(std::uint64_t{DH} * t_pad * 128u);
            const auto wy_g_log = mem.elements(std::uint64_t{DH} * t_pad);
            const auto wy_beta = mem.elements(std::uint64_t{DH} * t_pad);
            const auto wy_W = mem.elements<Half>(std::uint64_t{DH} * t_pad * 128u);
            const auto wy_U = mem.elements<Half>(std::uint64_t{DH} * t_pad * 128u);
            const auto wy_qk_causal = mem.elements<Half>(std::uint64_t{DH} * num_chunks * 64u * 64u);
            const auto wy_G_last = mem.elements(std::uint64_t{DH} * num_chunks);
            const auto wy_q_scaled = mem.elements<Half>(std::uint64_t{DH} * t_pad * 128u);
            const auto wy_k_decay = mem.elements<Half>(std::uint64_t{DH} * t_pad * 128u);
            const auto wy_o_raw = mem.elements(std::uint64_t{T} * DH * DVD);

            const auto dp = delta_params(T);
            {
                Batch batch(rt, "Part E WY DeltaNet T=130");
                const auto dp_buf = constant(rt, dp);
                launch(rt, pipes.get<dn_prefill_conv_prep>(), dp_buf, {2u * linear_num_key_heads + DH, 1u}, tg256, groups,
                       {qkv.buffer, a.buffer, b.buffer, conv_wy, conv_w.buffer, a_log, dt_bias,
                        wy_q_hat, wy_k_hat, wy_v_conv, wy_g_log, wy_beta});
                launch(rt, pipes.get_mpp<dn_prefill_wy_factor>(), dp_buf, {DH, num_chunks, 1u}, tg128, groups,
                       {wy_q_hat, wy_k_hat, wy_v_conv, wy_g_log, wy_beta,
                        wy_W, wy_U, wy_qk_causal, wy_G_last, wy_q_scaled, wy_k_decay});
                launch(rt, pipes.get_mpp<dn_prefill_wy_rec>(), dp_buf, {DH, ceil_div(DVD, 32u), 1u}, tg128, groups,
                       {wy_q_scaled, wy_k_decay, wy_W, wy_U, wy_qk_causal, wy_G_last, rec_wy, wy_o_raw});
                launch(rt, pipes.get<dn_prefill_out_norm>(), dp_buf, {ceil_div(T * DH, 8u)}, tg256, groups,
                       {wy_o_raw, z.buffer, norm_w.buffer, out_wy});
                launch(rt, pipes.get<dn_prefill>(), dp_buf, {linear_num_key_heads, 1u}, tg256, groups,
                       {qkv.buffer, z.buffer, a.buffer, b.buffer, conv_ser, conv_w.buffer, a_log, dt_bias,
                        norm_w.buffer, rec_ser, out_ser}, false);
                (void)batch.finish();
            }
            std::vector<float> out_ser_f(std::size_t{T} * DV), conv_ser_f(std::size_t{DQKV} * C);
            const auto* os_h = mapped<const Half>(rt, out_ser);
            const auto* cs_h = mapped<const Half>(rt, conv_ser);
            for (std::size_t i = 0; i < out_ser_f.size(); ++i) out_ser_f[i] = static_cast<float>(os_h[i]);
            for (std::size_t i = 0; i < conv_ser_f.size(); ++i) conv_ser_f[i] = static_cast<float>(cs_h[i]);
            check.compare(out_ser_f, mapped<Half>(rt, out_wy), 8);
            check.compare(conv_ser_f, mapped<Half>(rt, conv_wy), 1);
            check.compare({mapped<const float>(rt, rec_ser), std::size_t{DH} * DKD * DVD}, mapped<float>(rt, rec_wy), 8);
        }

        // 1b: Dense MPP32 Q4KV QSA FlashPrefill (T=17, pos=48 -> kv_len=65) vs scalar Q4KV prefill reference.
        {
            constexpr std::uint32_t pos = 48, T = 17, kv_len = pos + T, cap = 128;
            constexpr std::uint64_t hb = qsa_q4_head_bytes(head_dim);
            auto state = qsa_state(mem, cap, true);
            auto* k_dst = mapped<std::uint8_t>(rt, state.keys);
            auto* v_dst = mapped<std::uint8_t>(rt, state.values);
            auto pack_q4_head = [&](std::uint8_t* dst) {
                std::memset(dst, 0, hb);
                for (std::uint32_t g = 0; g < head_dim / 32u; ++g) {
                    const Half sh = static_cast<Half>(0.02f + 0.01f * std::abs(rng.symmetric()));
                    std::memcpy(dst + head_dim / 2u + g * 2u, &sh, 2);
                    for (std::uint32_t e = 0; e < 32u; e += 2) {
                        const std::uint8_t q0 = static_cast<std::uint8_t>(rng.next() & 15u);
                        const std::uint8_t q1 = static_cast<std::uint8_t>(rng.next() & 15u);
                        dst[g * 16u + (e / 2u)] = static_cast<std::uint8_t>(q0 | (q1 << 4));
                    }
                }
            };
            for (std::uint32_t p_i = 0; p_i < kv_len; ++p_i) {
                for (std::uint32_t kh = 0; kh < num_key_value_heads; ++kh) {
                    pack_q4_head(k_dst + (std::size_t{p_i} * num_key_value_heads + kh) * hb);
                    pack_q4_head(v_dst + (std::size_t{p_i} * num_key_value_heads + kh) * hb);
                }
            }
            const auto q = half_random(mem, rng, std::size_t{T} * Q, 0.40f);
            const auto g = half_random(mem, rng, std::size_t{T} * Q, 0.60f);
            std::vector<std::int32_t> sel_v(std::size_t{T} * kv_len, -1);
            for (std::uint32_t ti = 0; ti < T; ++ti)
                for (std::uint32_t k = 0; k <= pos + ti; ++k) sel_v[ti * kv_len + k] = static_cast<std::int32_t>(k);
            const auto sel = mem.put(std::span<const std::int32_t>(sel_v));
            const auto out_mpp = mem.elements<Half>(std::size_t{T} * Q);
            const auto out_ref = mem.elements<Half>(std::size_t{T} * Q);
            const QSAParams qp{1, T, kv_len, cap, H, num_attention_heads, num_key_value_heads, head_dim, rotary_dim,
                               kv_len, rms_norm_eps, 1.0f / std::sqrt(static_cast<float>(head_dim))};
            {
                Batch batch(rt, "Part E QSA dense MPP32 Q4KV");
                launch(rt, pipes.get_mpp<qsa_dense_prefill_q4kv_mpp>(), qp,
                       {num_key_value_heads, ceil_div(T, 4u), 1u}, tg128, groups,
                       {q.buffer, g.buffer, state.keys, state.values, sel, out_mpp}, false);
                launch(rt, pipes.get<qsa_sparse_prefill_q4kv>(), qp, {num_attention_heads, T, 1u}, tg256, groups,
                       {q.buffer, g.buffer, state.keys, state.values, sel, out_ref}, false);
                (void)batch.finish();
            }
            std::vector<float> ref_f(std::size_t{T} * Q);
            const auto* rh = mapped<const Half>(rt, out_ref);
            for (std::size_t i = 0; i < ref_f.size(); ++i) ref_f[i] = static_cast<float>(rh[i]);
            check.compare(ref_f, mapped<Half>(rt, out_mpp), 6);
        }

        // 1c: Fast MPP Indexer Scoring + Sparse GQA8 Q4KV FlashPrefill (pos=2080, T=40 -> kv_len=2120 > 2051).
        {
            constexpr std::uint32_t pos = 2080, T = 40, kv_len = pos + T, cap = 2200;
            constexpr std::uint32_t complete = kv_len / indexer_compress_ratio; // 530 > 512!
            constexpr std::uint32_t group_cap = ceil_div(cap, indexer_compress_ratio);
            constexpr std::uint64_t hb = qsa_q4_head_bytes(head_dim);
            auto state = qsa_state(mem, cap, true);
            auto* k_dst = mapped<std::uint8_t>(rt, state.keys);
            auto* v_dst = mapped<std::uint8_t>(rt, state.values);
            for (std::uint32_t p_i = 0; p_i < kv_len; ++p_i) {
                for (std::uint32_t kh = 0; kh < num_key_value_heads; ++kh) {
                    auto* kp = k_dst + (std::size_t{p_i} * num_key_value_heads + kh) * hb;
                    auto* vp = v_dst + (std::size_t{p_i} * num_key_value_heads + kh) * hb;
                    std::memset(kp, 0, hb);
                    std::memset(vp, 0, hb);
                    for (std::uint32_t g = 0; g < head_dim / 32u; ++g) {
                        const Half sk = static_cast<Half>(0.02f + 0.01f * std::abs(rng.symmetric()));
                        const Half sv = static_cast<Half>(0.02f + 0.01f * std::abs(rng.symmetric()));
                        std::memcpy(kp + head_dim / 2u + g * 2u, &sk, 2);
                        std::memcpy(vp + head_dim / 2u + g * 2u, &sv, 2);
                        for (std::uint32_t e = 0; e < 32u; e += 2) {
                            kp[g * 16u + (e / 2u)] = static_cast<std::uint8_t>(rng.next() & 0xFFu);
                            vp[g * 16u + (e / 2u)] = static_cast<std::uint8_t>(rng.next() & 0xFFu);
                        }
                    }
                }
            }
            const auto gk = half_random(mem, rng, std::size_t{complete} * indexer_head_dim, 0.35f);
            std::memcpy(mapped<Half>(rt, state.group_keys), mapped<const Half>(rt, gk.buffer),
                        std::size_t{complete} * indexer_head_dim * sizeof(Half));
            const auto idx_q = half_random(mem, rng, std::size_t{T} * indexer_n_heads * indexer_head_dim, 0.35f);
            std::vector<std::int32_t> counts_v(kv_len + 1u, 1);
            counts_v[0] = 0;
            const auto counts = mem.put(std::span<const std::int32_t>(counts_v));
            const auto bounds = mem.elements<std::uint32_t>(4u * T);
            const auto scores_fast = mem.elements(std::size_t{T} * complete, true);
            const auto scores_ref = mem.elements(std::size_t{T} * complete, true);
            const auto sel = mem.elements<std::int32_t>(std::size_t{T} * indexer_max_selected);
            const auto q = half_random(mem, rng, std::size_t{T} * Q, 0.40f);
            const auto gate = half_random(mem, rng, std::size_t{T} * Q, 0.60f);
            const auto out_gqa = mem.elements<Half>(std::size_t{T} * Q);
            const auto out_ref = mem.elements<Half>(std::size_t{T} * Q);

            const QSAIndexerParams ip{1, T, kv_len, H, indexer_n_heads, 1u, indexer_head_dim, rotary_dim,
                                      indexer_compress_ratio, indexer_budget, complete, group_cap, 1u, 1u,
                                      rms_norm_eps, 1.0f / std::sqrt(static_cast<float>(indexer_head_dim))};
            const QSAParams qp{1, T, kv_len, cap, H, num_attention_heads, num_key_value_heads, head_dim, rotary_dim,
                               indexer_max_selected, rms_norm_eps, 1.0f / std::sqrt(static_cast<float>(head_dim))};
            {
                Batch batch(rt, "Part E QSA fast indexer + GQA8 sparse Q4KV");
                const auto count_arg = constant(rt, kv_len + 1u);
                const auto win_arg = constant(rt, std::array{0u, T});
                launch(rt, pipes.get<idx_bounds>(), ip, {1}, {1}, threads, {counts, count_arg, bounds});
                launch(rt, pipes.get_mpp<qsa_idx_score_fast>(), ip,
                       {ceil_div(complete, 64u), ceil_div(T, 32u), 1u}, tg128, groups,
                       {idx_q.buffer, state.group_keys, bounds, scores_fast, win_arg}, false);
                launch(rt, pipes.get<idx_score>(), ip, {ceil_div(complete, 8u), T, 1u}, tg256, groups,
                       {idx_q.buffer, state.group_keys, bounds, scores_ref, win_arg}, true);
                launch(rt, pipes.get<index_kernel>(), ip, {T, 1u}, tg256, groups,
                       {scores_fast, bounds, counts, count_arg, sel, win_arg});
                launch(rt, pipes.get<qsa_sparse_prefill_q4kv_gqa>(), qp, {num_key_value_heads, T, 1u}, tg128, groups,
                       {q.buffer, gate.buffer, state.keys, state.values, sel, out_gqa}, false);
                launch(rt, pipes.get<qsa_sparse_prefill_q4kv>(), qp, {num_attention_heads, T, 1u}, tg256, groups,
                       {q.buffer, gate.buffer, state.keys, state.values, sel, out_ref}, false);
                (void)batch.finish();
            }
            check.compare({mapped<const float>(rt, scores_ref), std::size_t{T} * complete},
                          mapped<float>(rt, scores_fast), 6);
            std::vector<float> ref_f(std::size_t{T} * Q);
            const auto* rh = mapped<const Half>(rt, out_ref);
            for (std::size_t i = 0; i < ref_f.size(); ++i) ref_f[i] = static_cast<float>(rh[i]);
            check.compare(ref_f, mapped<Half>(rt, out_gqa), 6);
        }
    });

    // 2. Part E M=8 speculative verify + rollback parity (DeltaNet + QSA Q4KV + Q3/Q4 dedup MoE).
    vr.test("Part E M=8 speculative verify + rollback parity (DeltaNet + QSA Q4KV + Q3/Q4 dedup MoE)", [&](Comparison& check) {
        Arena mem(rt);
        constexpr std::uint32_t M = 8;

        // 2a: M=8 Q3_G64 and Q4_G128 dedup MoE with U > 40 unique experts (E=64, TopK=8 -> U=56!).
        {
            constexpr std::uint32_t ne = 64;
            const auto x_ref = floats(rng, M * H, 0.30f);
            const auto streams_init = floats(rng, M * SH, 0.20f);
            const auto inject_ref = floats(rng, M * S, 0.70f);
            const auto sg = affine_q4(mem, rng, SI, H, 64, 0x1p-12f);
            const auto su = affine_q4(mem, rng, SI, H, 64, 0x1p-12f);
            const auto sd = affine_q4(mem, rng, H, SI, 64, 0x1p-11f);
            const auto sw = affine_q4(mem, rng, 1, H, 64, 0x1p-12f);
            const auto gu_q3 = small_q3(mem, rng, ne * 2 * I, H, 0x1p-11f);
            const auto dn_q3 = small_q3(mem, rng, ne * H, I, 0x1p-10f);
            const auto gu_q4 = affine_q4(mem, rng, ne * 2 * I, H, 128, 0x1p-12f);
            const auto dn_q4 = affine_q4(mem, rng, ne * H, I, 128, 0x1p-11f);

            // Craft deterministic router logits across M=8 tokens so unique experts U = 56 (> 40!).
            std::vector<float> rlogits_ref(M * ne, -4.0f);
            for (std::uint32_t m = 0; m < M; ++m) {
                for (std::uint32_t k = 0; k < TopK; ++k) {
                    const std::uint32_t eid = (m * 7u + k) % ne;
                    rlogits_ref[m * ne + eid] = 3.0f - 0.15f * float(k) + 0.03f * float(m);
                }
            }
            const auto input = upload(mem, x_ref);
            const auto rlogits = upload(mem, rlogits_ref);
            const auto inject = upload(mem, inject_ref);
            const auto topk_idx = mem.elements<std::int32_t>(M * TopK);
            const auto topk_w = mem.elements(M * TopK);
            const auto u_cnt = mem.elements<std::uint32_t>(1);
            const auto u_ids = mem.elements<std::uint32_t>(max_spec_unique_experts);
            const auto u_mask = mem.elements<std::uint32_t>(max_spec_unique_experts);
            const auto u_smap = mem.elements<std::int32_t>(max_spec_unique_experts * M);
            const auto ind_args = mem.elements<std::uint32_t>(3);
            const auto inter = mem.elements<Half>(M * (TopK + 1) * I);
            const auto sh_w = mem.elements(M);

            // Also verify moe_router_proj_batch at M=8!
            {
                const auto rw = half_random(mem, rng, ne * H, 0.08f);
                const auto rproj_out = mem.elements(M * ne);
                Batch batch(rt, "Part E M=8 router proj");
                launch(rt, pipes.get<moe_router_proj_batch>(), MoEParams{M, H, ne, TopK, I, SI, 1u, 0u},
                       {ceil_div(ne, 8u)}, tg128, groups, {input, rw.buffer, rproj_out}, false);
                (void)batch.finish();
                std::vector<float> rp_ref(M * ne);
                cpu_ref::matmul2d(x_ref, rw.ref, rp_ref, M, ne, H, H, H, ne, false, true);
                check.compare(rp_ref, mapped<float>(rt, rproj_out), 2);
            }

            for (const bool use_q3 : {true, false}) {
                const auto streams = upload(mem, streams_init);
                const auto sq_out = mem.elements(M * S, true);
                const MoEParams mp{M, H, ne, TopK, I, SI, 1u, 0u};
                auto mp_gu = mp;
                mp_gu.reserved = moe_flag_interleaved_gate_up;
                auto mp_dr = mp;
                mp_dr.reserved = moe_flag_fuse_hc_inject | moe_flag_accum_stream_sq;
                {
                    Batch batch(rt, use_q3 ? "Part E M=8 Q3 dedup MoE" : "Part E M=8 Q4 dedup MoE");
                    launch(rt, pipes.get<moe_dedup_plan>(), mp, {1}, tg256, groups,
                           {rlogits, topk_idx, topk_w, u_cnt, u_ids, u_mask, u_smap, ind_args});
                    launch(rt, use_q3 ? pipes.get<moe_q3_gu_dedup>() : pipes.get<moe_q4_gu_dedup>(), mp_gu,
                           {ceil_div(I, 16u), TopK * M + 1}, tg256, groups,
                           {input, u_cnt, u_ids, u_mask, u_smap, use_q3 ? gu_q3.buffer : gu_q4.buffer,
                            sg.buffer, su.buffer, sw.buffer, inter, sh_w});
                    launch(rt, use_q3 ? pipes.get<moe_q3_dr_dedup>() : pipes.get<moe_q4_dr_dedup>(), mp_dr,
                           {ceil_div(H, 4u)}, Grid{64}, groups,
                           {inter, u_cnt, u_ids, u_mask, u_smap, topk_w, sh_w,
                            use_q3 ? dn_q3.buffer : dn_q4.buffer, sd.buffer, streams, inject, sq_out}, false);
                    (void)batch.finish();
                }
                const std::uint32_t u_got = *mapped<const std::uint32_t>(rt, u_cnt);
                check.require(u_got > 40u && u_got <= max_spec_unique_experts,
                              "expected U > 40 for M=8 dedup MoE, got " + std::to_string(u_got));
                const auto& gu_ref = use_q3 ? gu_q3.ref : gu_q4.ref;
                const auto& dn_ref = use_q3 ? dn_q3.ref : dn_q4.ref;
                std::vector<float> y_all(M * H, 0.0f), inter_f(I), tmp(H);
                for (std::uint32_t m = 0; m < M; ++m) {
                    const auto x_row = std::span(x_ref).subspan(m * H, H);
                    const auto rl = std::span(rlogits_ref).subspan(m * ne, ne);
                    std::array<std::int32_t, ne> order{};
                    std::iota(order.begin(), order.end(), 0);
                    std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) { return rl[a] > rl[b]; });
                    const float max_l = rl[order[0]];
                    float denom = 0.0f;
                    for (std::uint32_t k = 0; k < TopK; ++k) denom += std::exp(rl[order[k]] - max_l);
                    std::vector<float> gv(SI), uv(SI);
                    cpu_ref::matmul2d(x_row, sg.ref, gv, 1, SI, H, H, H, SI, false, true);
                    cpu_ref::matmul2d(x_row, su.ref, uv, 1, SI, H, H, H, SI, false, true);
                    for (std::uint32_t j = 0; j < SI; ++j) inter_f[j] = static_cast<Half>(gv[j] * sigmoid(gv[j]) * uv[j]);
                    const float sh_c = sigmoid(std::inner_product(x_row.begin(), x_row.end(), sw.ref.begin(), 0.0f));
                    cpu_ref::matmul2d(inter_f, sd.ref, tmp, 1, H, SI, SI, SI, H, false, true);
                    for (std::uint32_t j = 0; j < H; ++j) y_all[m * H + j] = sh_c * tmp[j];
                    for (std::uint32_t k = 0; k < TopK; ++k) {
                        const std::size_t e = static_cast<std::size_t>(order[k]);
                        for (std::uint32_t j = 0; j < I; ++j) {
                            const auto gw = std::span(gu_ref).subspan((e * 2 * I + 2 * j) * H, H);
                            const auto uw = std::span(gu_ref).subspan((e * 2 * I + 2 * j + 1) * H, H);
                            const float g = std::inner_product(x_row.begin(), x_row.end(), gw.begin(), 0.0f);
                            const float u = std::inner_product(x_row.begin(), x_row.end(), uw.begin(), 0.0f);
                            inter_f[j] = static_cast<Half>(g * sigmoid(g) * u);
                        }
                        const float pw = std::exp(rl[order[k]] - max_l) / denom;
                        cpu_ref::matmul2d(inter_f, std::span(dn_ref).subspan(e * H * I, H * I), tmp, 1, H, I, I, I, H, false, true);
                        for (std::uint32_t j = 0; j < H; ++j) y_all[m * H + j] += pw * tmp[j];
                    }
                }
                auto s_ref = streams_init;
                cpu_ref::hyper_connection_inject(s_ref, y_all, inject_ref, M);
                std::vector<float> sq_ref(M * S, 0.0f);
                for (std::uint32_t m = 0; m < M; ++m)
                    for (std::uint32_t s = 0; s < S; ++s)
                        for (std::uint32_t j = 0; j < H; ++j)
                            sq_ref[m * S + s] += s_ref[(m * S + s) * H + j] * s_ref[(m * S + s) * H + j];
                check.compare(s_ref, mapped<float>(rt, streams), 4);
                check.compare(sq_ref, mapped<float>(rt, sq_out), 4);
            }
        }

        // 2b: M=8 DeltaNet verify + rollback (committed=5 & committed=1) vs sequential M=1 ground truth.
        {
            const auto x_v = floats(rng, M * H, 0.30f);
            const auto x_buf = upload(mem, x_v);
            const auto wqkv = affine_q4(mem, rng, DQKV, H, 64, 0x1p-12f);
            const auto wz = affine_q4(mem, rng, DV, H, 64, 0x1p-12f);
            const auto wa = affine_q4(mem, rng, DH, H, 64, 0x1p-12f);
            const auto wb = affine_q4(mem, rng, DH, H, 64, 0x1p-12f);
            const auto conv_w = half_random(mem, rng, std::size_t{DQKV} * C, 0.20f);
            const auto a_log = half_random(mem, rng, DH, 0.30f);
            const auto dt_bias = half_random(mem, rng, DH, 0.25f);
            const auto norm_w = half_random(mem, rng, DVD, 0.10f, 1.0f);
            const auto conv_init = half_random(mem, rng, std::size_t{DQKV} * C, 0.20f);
            const auto rec_init_v = floats(rng, std::size_t{DH} * DKD * DVD, 0.12f);

            const auto conv_m8 = mem.elements<Half>(std::size_t{DQKV} * C);
            const auto conv_bak = mem.elements<Half>(std::size_t{DQKV} * C);
            const auto rec_in = upload(mem, rec_init_v);
            const auto rec_out = mem.elements(std::size_t{DH} * DKD * DVD);
            const auto v_conv = mem.elements(std::size_t{M} * DQKV);
            const auto v_z = mem.elements(std::size_t{M} * DV);
            const auto v_a = mem.elements(std::size_t{M} * DH);
            const auto v_b = mem.elements(std::size_t{M} * DH);
            const auto v_raw = mem.elements<Half>(std::size_t{M} * DQKV);
            const auto out_m8 = mem.elements<Half>(std::size_t{M} * DV);
            std::memcpy(mapped<Half>(rt, conv_m8), mapped<const Half>(rt, conv_init.buffer), std::size_t{DQKV} * C * sizeof(Half));

            constexpr std::uint32_t total_proj_rows = DQKV + DV + 2 * DH;
            {
                Batch batch(rt, "Part E M=8 DeltaNet verify");
                const auto dp = delta_params(M);
                launch(rt, pipes.get<dn_in_proj_conv_batch>(), dp, {ceil_div(total_proj_rows, 8u), 1u}, tg128, groups,
                       {x_buf, wqkv.buffer, wz.buffer, wa.buffer, wb.buffer, conv_m8, conv_bak, conv_w.buffer,
                        v_conv, v_z, v_a, v_b, v_raw});
                launch(rt, pipes.get<dn_regtiled_verify>(), dp, {DH, 1u}, Grid{512}, groups,
                       {v_conv, v_z, v_a, v_b, a_log.buffer, dt_bias.buffer, norm_w.buffer, rec_in, rec_out, out_m8}, false);
                (void)batch.finish();
            }

            // Roll back to committed = 5 and compare against 5 sequential M=1 steps!
            constexpr std::uint32_t committed = 5;
            {
                auto dp_rb = delta_params(committed);
                dp_rb.reserved = M;
                Batch batch(rt, "Part E M=8 DeltaNet rollback");
                const auto dp_buf = constant(rt, dp_rb);
                launch(rt, pipes.get<dn_regtiled_commit>(), dp_buf, {DH, 1u}, Grid{512}, groups,
                       {v_conv, v_a, v_b, a_log.buffer, dt_bias.buffer, rec_in, rec_out}, false);
                launch(rt, pipes.get<dn_conv_rollback>(), dp_buf, {ceil_div(DQKV, 256u), 1u}, tg256, groups,
                       {conv_bak, v_raw, conv_m8}, false);
                (void)batch.finish();
            }
            const auto conv_m1 = mem.elements<Half>(std::size_t{DQKV} * C);
            std::memcpy(mapped<Half>(rt, conv_m1), mapped<const Half>(rt, conv_init.buffer), std::size_t{DQKV} * C * sizeof(Half));
            const auto rec_m1 = upload(mem, rec_init_v);
            const auto c1 = mem.elements(DQKV), z1 = mem.elements(DV), a1 = mem.elements(DH), b1 = mem.elements(DH);
            const auto out_m1 = mem.elements<Half>(DV);
            std::vector<float> out_m1_all(std::size_t{committed} * DV);
            for (std::uint32_t step = 0; step < committed; ++step) {
                Batch batch(rt, "Part E M=1 DeltaNet ref");
                const auto dp1 = delta_params(1);
                launch(rt, pipes.get<dn_in_proj_conv>(), dp1, {ceil_div(total_proj_rows, 8u), 1u}, tg128, groups,
                       {sub_slice(x_buf, std::uint64_t{step} * H * sizeof(float), H * sizeof(float)),
                        wqkv.buffer, wz.buffer, wa.buffer, wb.buffer, conv_m1, conv_w.buffer, c1, z1, a1, b1});
                launch(rt, pipes.get<dn_regtiled>(), dp1, {DH, 1u}, Grid{512}, groups,
                       {c1, z1, a1, b1, a_log.buffer, dt_bias.buffer, norm_w.buffer, rec_m1, out_m1}, false);
                (void)batch.finish();
                const auto* o1 = mapped<const Half>(rt, out_m1);
                for (std::uint32_t j = 0; j < DV; ++j) out_m1_all[step * DV + j] = static_cast<float>(o1[j]);
            }
            check.compare(out_m1_all, mapped<Half>(rt, out_m8), 4);
            std::vector<float> conv_m1_f(std::size_t{DQKV} * C);
            const auto* cm1 = mapped<const Half>(rt, conv_m1);
            for (std::size_t i = 0; i < conv_m1_f.size(); ++i) conv_m1_f[i] = static_cast<float>(cm1[i]);
            check.compare(conv_m1_f, mapped<Half>(rt, conv_m8), 1);
            check.compare({mapped<const float>(rt, rec_m1), std::size_t{DH} * DKD * DVD}, mapped<float>(rt, rec_out), 4);
        }

        // 2c: M=8 QSA Q4KV verify + ring rollback (pos=2098 -> kv_len=2106, crosses 2 groups; rollback to committed=3).
        {
            constexpr std::uint32_t pos = 2098, cap = 2200, committed = 3;
            constexpr std::uint32_t group_cap = ceil_div(cap, indexer_compress_ratio);
            constexpr std::uint32_t total_qsa_rows = 2 * Q + 2 * KV + indexer_qk_dim;
            constexpr std::uint64_t hb = qsa_q4_head_bytes(head_dim);
            auto st_m8 = qsa_state(mem, cap, true);
            auto st_m1 = qsa_state(mem, cap, true);
            st_m8.raw_keys_backup = mem.elements<Half>((indexer_compress_ratio + M) * qsa_raw_slot_elems, true);

            const auto wq = affine_q4(mem, rng, 2 * Q, H, 64, 0x1p-12f);
            const auto wk = affine_q4(mem, rng, KV, H, 64, 0x1p-12f);
            const auto wv = affine_q4(mem, rng, KV, H, 64, 0x1p-12f);
            const auto wiq = affine_q4(mem, rng, indexer_qk_dim, H, 64, 0x1p-12f);
            const auto qn = half_random(mem, rng, head_dim, 0.06f);
            const auto kn = half_random(mem, rng, head_dim, 0.06f);
            const auto iqn = half_random(mem, rng, indexer_head_dim, 0.07f);
            const auto ikn = half_random(mem, rng, indexer_head_dim, 0.07f);

            // Seed identical initial Q4KV + group_keys + 2-slot raw_keys tail (2098 % 4 == 2).
            for (std::uint32_t p_i = 0; p_i < pos; ++p_i) {
                for (std::uint32_t kh = 0; kh < num_key_value_heads; ++kh) {
                    const std::size_t off = (std::size_t{p_i} * num_key_value_heads + kh) * hb;
                    auto* kp = mapped<std::uint8_t>(rt, st_m8.keys) + off;
                    auto* vp = mapped<std::uint8_t>(rt, st_m8.values) + off;
                    for (std::uint32_t g = 0; g < head_dim / 32u; ++g) {
                        const Half s0 = static_cast<Half>(0.02f), s1 = static_cast<Half>(0.02f);
                        std::memcpy(kp + head_dim / 2u + g * 2u, &s0, 2);
                        std::memcpy(vp + head_dim / 2u + g * 2u, &s1, 2);
                        for (std::uint32_t e = 0; e < 16u; ++e) {
                            kp[g * 16u + e] = static_cast<std::uint8_t>(rng.next() & 0xFFu);
                            vp[g * 16u + e] = static_cast<std::uint8_t>(rng.next() & 0xFFu);
                        }
                    }
                }
            }
            const auto init_groups = pos / indexer_compress_ratio;
            for (std::size_t i = 0; i < std::size_t{init_groups} * indexer_head_dim; ++i)
                mapped<Half>(rt, st_m8.group_keys)[i] = static_cast<Half>(0.35f * rng.symmetric());
            for (std::size_t i = 0; i < 2u * qsa_raw_slot_elems; ++i)
                mapped<Half>(rt, st_m8.raw_keys)[i] = static_cast<Half>(0.30f * rng.symmetric());
            std::memcpy(rt.map_shared(st_m1.keys).data(), rt.map_shared(st_m8.keys).data(), st_m8.keys.size_bytes);
            std::memcpy(rt.map_shared(st_m1.values).data(), rt.map_shared(st_m8.values).data(), st_m8.values.size_bytes);
            std::memcpy(rt.map_shared(st_m1.group_keys).data(), rt.map_shared(st_m8.group_keys).data(), st_m8.group_keys.size_bytes);
            std::memcpy(rt.map_shared(st_m1.raw_keys).data(), rt.map_shared(st_m8.raw_keys).data(), st_m8.raw_keys.size_bytes);

            const auto x8_v = floats(rng, M * H, 0.30f);
            const auto x8 = upload(mem, x8_v);
            const auto st8_buf = mem.take(sizeof(DecodeStepState));
            *mapped<DecodeStepState>(rt, st8_buf) = make_decode_step_state(pos, cap, M);
            const auto qg8 = mem.elements(M * 2 * Q), k8 = mem.elements(M * KV), v8 = mem.elements(M * KV), iqk8 = mem.elements(M * indexer_qk_dim);
            const auto q8 = mem.elements<Half>(M * Q), g8 = mem.elements<Half>(M * Q), iq8 = mem.elements<Half>(M * indexer_n_heads * indexer_head_dim);
            const auto sc8 = mem.elements(M * group_cap), sel8 = mem.elements<std::int32_t>(M * indexer_max_selected);
            const auto po8 = mem.elements(std::uint64_t{M} * num_attention_heads * SpecVerifyPlan::qsa_partitions * head_dim);
            const auto pml8 = mem.elements(std::uint64_t{M} * num_attention_heads * SpecVerifyPlan::qsa_partitions * 2);
            const auto oh8 = mem.elements<Half>(M * Q);
            const QSAParams qp8{1, M, pos + M, cap, H, num_attention_heads, num_key_value_heads, head_dim, rotary_dim, 0,
                                rms_norm_eps, 1.0f / std::sqrt(static_cast<float>(head_dim))};
            {
                Batch batch(rt, "Part E M=8 QSA Q4KV verify + rollback");
                launch(rt, pipes.get<qsa_qkv_idx_proj_batch>(), qp8, {ceil_div(total_qsa_rows, 16u), 1u}, tg128, groups,
                       {x8, wq.buffer, wk.buffer, wv.buffer, wiq.buffer, qg8, k8, v8, iqk8});
                launch(rt, pipes.get<qsa_norm_rope_batch_q4kv>(), st8_buf, {19, 1u}, tg256, groups,
                       {qg8, k8, v8, iqk8, qn.buffer, kn.buffer, iqn.buffer, ikn.buffer,
                        q8, g8, st_m8.keys, st_m8.values, iq8, st_m8.raw_keys, st_m8.group_keys, st_m8.raw_keys_backup});
                launch(rt, pipes.get<qsa_idx_score_batch>(), st8_buf, {SpecVerifyPlan::idx_score_tgs, M, 1u}, tg256, groups,
                       {iq8, st_m8.group_keys, sc8});
                launch(rt, pipes.get<qsa_idx_topk_batch>(), st8_buf, {1, M}, tg256, groups, {sc8, sel8});
                launch(rt, pipes.get<qsa_sparse_flash_batch_q4kv>(), st8_buf, {4, SpecVerifyPlan::qsa_partitions, M}, tg256, groups,
                       {q8, st_m8.keys, st_m8.values, sel8, po8, pml8});
                launch(rt, pipes.get<qsa_sparse_combine_batch>(), st8_buf, {num_attention_heads, M, 1u}, tg256, groups,
                       {po8, pml8, g8, oh8, constant(rt, SpecVerifyPlan::qsa_partitions)});
                launch(rt, pipes.get<qsa_ring_rollback>(), st8_buf, {1}, tg256, groups,
                       {st_m8.raw_keys_backup, st_m8.raw_keys, constant(rt, committed)}, false);
                (void)batch.finish();
            }
            // Run `committed` sequential M=1 steps on st_m1 and compare output & rolled-back raw_keys ring!
            const auto st1_buf = mem.take(sizeof(DecodeStepState));
            const auto oh1 = mem.elements<Half>(Q);
            std::vector<float> oh1_all(std::size_t{committed} * Q);
            for (std::uint32_t step = 0; step < committed; ++step) {
                *mapped<DecodeStepState>(rt, st1_buf) = make_decode_step_state(pos + step, cap, 1);
                const QSAParams qp1{1, 1, pos + step + 1, cap, H, num_attention_heads, num_key_value_heads, head_dim, rotary_dim, 0,
                                    rms_norm_eps, 1.0f / std::sqrt(static_cast<float>(head_dim))};
                Batch batch(rt, "Part E M=1 QSA Q4KV ref");
                launch(rt, pipes.get<qsa_qkv_idx_proj>(), qp1, {ceil_div(total_qsa_rows, 8u), 1u}, tg128, groups,
                       {sub_slice(x8, std::uint64_t{step} * H * sizeof(float), H * sizeof(float)),
                        wq.buffer, wk.buffer, wv.buffer, wiq.buffer, qg8, k8, v8, iqk8});
                launch(rt, pipes.get<qsa_norm_rope_fused_q4kv>(), st1_buf, {19, 1u}, tg256, groups,
                       {qg8, k8, v8, iqk8, qn.buffer, kn.buffer, iqn.buffer, ikn.buffer,
                        q8, g8, st_m1.keys, st_m1.values, iq8, st_m1.raw_keys, st_m1.group_keys});
                launch(rt, pipes.get<qsa_idx_score_decode>(), st1_buf, {FusedDecodePlan::idx_score_tgs, 1u}, tg256, groups,
                       {iq8, st_m1.group_keys, sc8});
                launch(rt, pipes.get<qsa_idx_topk_fast>(), st1_buf, {1}, tg256, groups, {sc8, sel8});
                launch(rt, pipes.get<qsa_sparse_flash_q4kv>(), st1_buf, {4, FusedDecodePlan::qsa_partitions, 1u}, tg256, groups,
                       {q8, st_m1.keys, st_m1.values, sel8, po8, pml8});
                launch(rt, pipes.get<qsa_sparse_combine>(), st1_buf, {num_attention_heads, 1u}, tg256, groups,
                       {po8, pml8, g8, oh1, constant(rt, FusedDecodePlan::qsa_partitions)}, false);
                (void)batch.finish();
                const auto* h1 = mapped<const Half>(rt, oh1);
                for (std::uint32_t j = 0; j < Q; ++j) oh1_all[step * Q + j] = static_cast<float>(h1[j]);
            }
            check.compare(oh1_all, mapped<Half>(rt, oh8), 4);
            // Active ring tail after pos+committed = 2101 has (2101 % 4) = 1 slot (slot 0)!
            const std::uint32_t tail_slots = (pos + committed) % indexer_compress_ratio;
            std::vector<float> ring_m1_f(std::size_t{tail_slots} * qsa_raw_slot_elems);
            const auto* r1 = mapped<const Half>(rt, st_m1.raw_keys);
            for (std::size_t i = 0; i < ring_m1_f.size(); ++i) ring_m1_f[i] = static_cast<float>(r1[i]);
            check.compare(ring_m1_f, mapped<Half>(rt, st_m8.raw_keys), 2);
        }

        // 2d: M=8 PLE batch + history rollback (committed=5) vs 5 sequential M=1 PLE steps.
        {
            constexpr std::uint32_t committed = 5;
            const auto s_init = floats(rng, M * SH, 0.20f);
            const auto k_v = floats(rng, M * SH, 0.25f);
            const auto v_v = floats(rng, M * H, 0.25f);
            const auto hist_init = floats(rng, std::size_t{SH} * ple_conv_history, 0.15f);
            const auto nk = half_random(mem, rng, SH, 0.08f);
            const auto nq = half_random(mem, rng, SH, 0.08f);
            const auto nc = half_random(mem, rng, SH, 0.08f);
            const auto cw = half_random(mem, rng, std::size_t{SH} * ple_conv_kernel_size, 0.15f);

            const auto s_m8 = upload(mem, s_init), k_buf = upload(mem, k_v), v_buf = upload(mem, v_v);
            const auto hist_m8 = upload(mem, hist_init);
            const auto hist_bak = mem.elements(std::size_t{SH} * ple_conv_history);
            const auto sq8 = mem.elements(M * S);
            {
                Batch batch(rt, "Part E M=8 PLE + rollback");
                launch(rt, pipes.get<ple_fp32_batch>(), ple_params(M), {S, 1u}, tg256, groups,
                       {s_m8, k_buf, v_buf, nk.buffer, nq.buffer, nc.buffer, cw.buffer, hist_m8, hist_bak, sq8});
                launch(rt, pipes.get<ple_history_rollback>(), ple_params(M), {ceil_div(SH, 256u)}, tg256, groups,
                       {hist_bak, hist_m8, constant(rt, committed)}, false);
                (void)batch.finish();
            }
            const auto s_m1 = upload(mem, s_init), hist_m1 = upload(mem, hist_init), sq1 = mem.elements(S);
            for (std::uint32_t step = 0; step < committed; ++step) {
                Batch batch(rt, "Part E M=1 PLE ref");
                launch(rt, pipes.get<ple_fp32>(), ple_params(1), {S, 1u}, tg256, groups,
                       {sub_slice(s_m1, std::uint64_t{step} * SH * sizeof(float), SH * sizeof(float)),
                        sub_slice(k_buf, std::uint64_t{step} * SH * sizeof(float), SH * sizeof(float)),
                        sub_slice(v_buf, std::uint64_t{step} * H * sizeof(float), H * sizeof(float)),
                        nk.buffer, nq.buffer, nc.buffer, cw.buffer, hist_m1, sq1}, false);
                (void)batch.finish();
            }
            check.compare({mapped<const float>(rt, s_m1), std::size_t{committed} * SH}, mapped<float>(rt, s_m8), 2);
            check.compare({mapped<const float>(rt, hist_m1), std::size_t{SH} * ple_conv_history}, mapped<float>(rt, hist_m8), 2);
        }
    });

    // 3. Part E DFlash2 5-layer draft + lm_head top-16 + CandidateSelector parity.
    vr.test("Part E DFlash2 5-layer draft + lm_head top-16 + CandidateSelector parity", [&](Comparison& check) {
        check.require(pipes.has_mpp, "M5 MPP matmul2d pipelines not available on this device");
        Arena mem(rt);

        // 3a: q4e_scatter_tap parity (M=8, 5 tap planes).
        {
            constexpr std::uint32_t M = 8;
            const auto taps_gpu = mem.elements(std::uint64_t{M} * dflash2_fc_in_dim, true);
            std::vector<std::vector<float>> planes(5);
            std::vector<BufferSlice> plane_bufs(5);
            for (std::uint32_t k = 0; k < 5u; ++k) {
                planes[k] = floats(rng, M * H, 0.50f);
                plane_bufs[k] = upload(mem, planes[k]);
            }
            {
                Batch batch(rt, "Part E scatter_tap");
                for (std::uint32_t k = 0; k < 5u; ++k) encode_scatter_tap(rt, pipes, plane_bufs[k], taps_gpu, M, k);
                (void)batch.finish();
            }
            std::vector<float> taps_ref(std::size_t{M} * dflash2_fc_in_dim);
            for (std::uint32_t m = 0; m < M; ++m)
                for (std::uint32_t k = 0; k < 5u; ++k)
                    std::copy_n(planes[k].data() + m * H, H, taps_ref.data() + (m * 5u + k) * H);
            check.compare(taps_ref, mapped<float>(rt, taps_gpu), 1);
        }

        // 3b: DFlash2 5-layer forward parity (BOTH Q4_G64 and FP16 modes; prefill C=10, Split-KV wrap-around at pos=2048,
        //     and short-context C=0 single-dispatch!).
        constexpr std::uint32_t kv_dim = dflash2_num_kv_heads * dflash2_head_dim; // 256
        auto cpu_qwen3_rmsnorm = [](const float* x, const std::vector<float>& w, float* out,
                                    std::uint32_t rows, std::uint32_t width) {
            for (std::uint32_t r = 0; r < rows; ++r) {
                const float* xr = x + std::size_t{r} * width;
                float* yr = out + std::size_t{r} * width;
                double sq = 0.0;
                for (std::uint32_t i = 0; i < width; ++i) sq += double(xr[i]) * double(xr[i]);
                const float inv = 1.0f / std::sqrt(static_cast<float>(sq / double(width)) + 1e-6f);
                for (std::uint32_t i = 0; i < width; ++i) yr[i] = (xr[i] * inv) * w[i];
            }
        };
        auto cpu_neox_rope_head = [](float* v, std::uint32_t pos) {
            constexpr std::uint32_t d = dflash2_head_dim, half_d = d / 2u;
            for (std::uint32_t i = 0; i < half_d; ++i) {
                const double freq = 1.0 / std::pow(1e7, double(2u * i) / double(d));
                const double ang = double(pos) * freq;
                const float c = static_cast<float>(std::cos(ang));
                const float s = static_cast<float>(std::sin(ang));
                const float a = v[i], b = v[i + half_d];
                v[i] = a * c - b * s;
                v[i + half_d] = b * c + a * s;
            }
        };
        auto cpu_dynconv = [](const std::vector<float>& x, const std::vector<float>& dyn,
                              const std::vector<float>& base, const std::vector<float>* res,
                              std::vector<float>& out, std::uint32_t Llen, std::uint32_t stage) {
            constexpr std::uint32_t gs = dflash2_conv_group_size, ng = H / gs;
            out.resize(std::size_t{Llen} * H);
            for (std::uint32_t t = 0; t < Llen; ++t) {
                const float* d0 = dyn.data() + (t * 4u + stage * 2u) * ng;
                const float* d1 = d0 + ng;
                const float* b0 = base.data() + (stage * 2u) * H;
                const float* b1 = b0 + H;
                for (std::uint32_t c = 0; c < H; ++c) {
                    const std::uint32_t g = c / gs;
                    float acc = (b0[c] + d0[g]) * x[t * H + c];
                    if (t > 0u) acc += (b1[c] + d1[g]) * x[(t - 1u) * H + c];
                    if (res) acc += (*res)[t * H + c];
                    out[t * H + c] = acc;
                }
            }
        };

        // Shared non-linear FP16 weights for 1 synthetic layer (bound across all 5 layers so verify stays snappy).
        const auto hidden_norm = half_random(mem, rng, H, 0.08f, 1.0f);
        const auto out_norm_w = half_random(mem, rng, H, 0.08f, 1.0f);
        const auto hid_proj = half_random(mem, rng, dflash2_selector_rank * H, 0.02f);
        const auto in_norm = half_random(mem, rng, H, 0.08f, 1.0f);
        const auto post_norm = half_random(mem, rng, H, 0.08f, 1.0f);
        const auto attn_base = half_random(mem, rng, 4u * H, 0.15f, 0.25f);
        const auto mlp_base = half_random(mem, rng, 4u * H, 0.15f, 0.25f);
        const auto q_norm = half_random(mem, rng, dflash2_head_dim, 0.08f, 1.0f);
        const auto k_norm = half_random(mem, rng, dflash2_head_dim, 0.08f, 1.0f);

        for (const bool is_q4 : {true, false}) {
            Arena sub_mem(rt);
            // Build 1-layer weight set in Q4_G64 or FP16.
            struct MatW { BufferSlice buf; std::vector<float> ref; DType dt; };
            auto make_w = [&](std::uint32_t rows, std::uint32_t cols, float amp) -> MatW {
                if (is_q4) {
                    auto q = affine_q4(sub_mem, rng, rows, cols, 64, amp);
                    return {q.buffer, std::move(q.ref), DType::Q4_G64};
                }
                auto h = half_random(sub_mem, rng, std::size_t{rows} * cols, amp * 32.0f);
                return {h.buffer, std::move(h.ref), DType::FP16};
            };
            const auto fc_w = make_w(H, dflash2_fc_in_dim, 0x1p-13f);
            const auto attn_kp = make_w(dflash2_conv_proj_out, H, 0x1p-12f);
            const auto q_w = make_w(H, H, 0x1p-12f);
            const auto k_w = make_w(kv_dim, H, 0x1p-12f);
            const auto v_w = make_w(kv_dim, H, 0x1p-12f);
            const auto o_w = make_w(H, H, 0x1p-12f);
            const auto mlp_kp = make_w(dflash2_conv_proj_out, H, 0x1p-12f);
            const auto gate_w = make_w(dflash2_intermediate_size, H, 0x1p-12f);
            const auto up_w = make_w(dflash2_intermediate_size, H, 0x1p-12f);
            const auto dn_w = make_w(H, dflash2_intermediate_size, 0x1p-12f);

            DFlash2Cache df2{};
            df2.fc = {fc_w.buf, fc_w.dt};
            df2.hidden_norm = {hidden_norm.buffer, DType::FP16};
            df2.norm = {out_norm_w.buffer, DType::FP16};
            df2.hidden_proj = {hid_proj.buffer, DType::FP16};
            df2.is_q4 = is_q4;
            df2.loaded = true;
            for (std::uint32_t l = 0; l < dflash2_num_layers; ++l) {
                auto& L = df2.layers[l];
                L.in_norm = {in_norm.buffer, DType::FP16};
                L.post_norm = {post_norm.buffer, DType::FP16};
                L.attn_base = {attn_base.buffer, DType::FP16};
                L.attn_kproj = {attn_kp.buf, attn_kp.dt};
                L.q_proj = {q_w.buf, q_w.dt};
                L.k_proj = {k_w.buf, k_w.dt};
                L.v_proj = {v_w.buf, v_w.dt};
                L.o_proj = {o_w.buf, o_w.dt};
                L.q_norm = {q_norm.buffer, DType::FP16};
                L.k_norm = {k_norm.buffer, DType::FP16};
                L.mlp_base = {mlp_base.buffer, DType::FP16};
                L.mlp_kproj = {mlp_kp.buf, mlp_kp.dt};
                L.gate_proj = {gate_w.buf, gate_w.dt};
                L.up_proj = {up_w.buf, up_w.dt};
                L.down_proj = {dn_w.buf, dn_w.dt};
            }

            // Build synthetic Q4_G64 LM head (V_test=4096) for Top-16 kernel test inside the same step!
            constexpr std::uint32_t V_test = 4096;
            const auto lm_q4_w = affine_q4(sub_mem, rng, V_test, H, 64, 0x1p-12f);
            ModelCache mc_fake{};
            mc_fake.pipes = pipes;
            mc_fake.lm_head = {pipes, {lm_q4_w.buffer, DType::Q4_G64}};

            Sequence seq(rt);
            constexpr std::uint64_t kv_elems = std::uint64_t{dflash2_sliding_window} * kv_dim;
            for (std::uint32_t l = 0; l < dflash2_num_layers; ++l) {
                seq.dflash2_k_cache[l] = seq.mtp_arena.elements(kv_elems, true);
                seq.dflash2_v_cache[l] = seq.mtp_arena.elements(kv_elems, true);
            }
            DFlash2Plan plan(rt);
            plan.target_proj = plan.arena.elements(16u * H);
            plan.h_buf = plan.arena.elements(dflash2_block_size * H);
            plan.h_norm = plan.arena.elements(dflash2_block_size * H);
            plan.h_conv = plan.arena.elements(dflash2_block_size * H);
            plan.dyn_buf = plan.arena.elements(dflash2_block_size * dflash2_conv_proj_out);
            plan.q_buf = plan.arena.elements(dflash2_block_size * H);
            plan.k_ctx = plan.arena.elements(16u * kv_dim);
            plan.v_ctx = plan.arena.elements(16u * kv_dim);
            plan.k_noise_f32 = plan.arena.elements(dflash2_block_size * kv_dim);
            plan.v_noise_f32 = plan.arena.elements(dflash2_block_size * kv_dim);
            plan.k_noise = plan.arena.elements(dflash2_block_size * kv_dim);
            plan.v_noise = plan.arena.elements(dflash2_block_size * kv_dim);
            plan.attn_out = plan.arena.elements(dflash2_block_size * H);
            plan.attn_partial_o = plan.arena.elements(std::uint64_t{DFlash2Plan::splitkv_parts} * dflash2_block_size * H);
            plan.attn_partial_ml = plan.arena.elements(std::uint64_t{DFlash2Plan::splitkv_parts} * dflash2_block_size * dflash2_num_q_heads * 2u);
            plan.o_out = plan.arena.elements(dflash2_block_size * H);
            plan.mlp_inter = plan.arena.elements(dflash2_block_size * dflash2_intermediate_size);
            plan.mlp_down = plan.arena.elements(dflash2_block_size * H);
            plan.out_norm = plan.arena.elements(dflash2_block_size * H);
            plan.proj_h = plan.arena.elements(7u * dflash2_selector_rank);
            plan.topk_partial_vals = plan.arena.elements(std::uint64_t{DFlash2Plan::topk_groups_full} * 7u * 16u);
            plan.topk_partial_ids = plan.arena.elements<std::uint32_t>(std::uint64_t{DFlash2Plan::topk_groups_full} * 7u * 16u);
            plan.topk_out_vals = plan.arena.elements(7u * 16u);
            plan.topk_out_ids = plan.arena.elements<std::uint32_t>(7u * 16u);
            plan.dummy = plan.arena.take(16, "df2 verify dummy", true);

            // CPU mirror of 5-layer sliding ring KV cache
            std::array<std::vector<float>, dflash2_num_layers> cpu_kc, cpu_vc;
            for (std::uint32_t l = 0; l < dflash2_num_layers; ++l) {
                cpu_kc[l].assign(kv_elems, 0.0f);
                cpu_vc[l].assign(kv_elems, 0.0f);
            }
            auto cpu_project_ctx = [&](const std::vector<float>& taps, std::uint32_t C_cnt, std::uint32_t start_pos) {
                if (!C_cnt) return;
                std::vector<float> tproj(std::size_t{C_cnt} * H);
                cpu_ref::matmul2d(taps, fc_w.ref, tproj, C_cnt, H, dflash2_fc_in_dim, dflash2_fc_in_dim, dflash2_fc_in_dim, H, false, true);
                cpu_qwen3_rmsnorm(tproj.data(), hidden_norm.ref, tproj.data(), C_cnt, H);
                std::vector<float> kc(std::size_t{C_cnt} * kv_dim), vc(std::size_t{C_cnt} * kv_dim);
                cpu_ref::matmul2d(tproj, k_w.ref, kc, C_cnt, kv_dim, H, H, H, kv_dim, false, true);
                cpu_ref::matmul2d(tproj, v_w.ref, vc, C_cnt, kv_dim, H, H, H, kv_dim, false, true);
                for (std::uint32_t i = 0; i < C_cnt; ++i) {
                    const std::uint32_t p_abs = start_pos + i;
                    const std::uint32_t slot = p_abs % dflash2_sliding_window;
                    for (std::uint32_t h = 0; h < dflash2_num_kv_heads; ++h) {
                        float* k_ptr = kc.data() + (i * dflash2_num_kv_heads + h) * dflash2_head_dim;
                        cpu_qwen3_rmsnorm(k_ptr, k_norm.ref, k_ptr, 1u, dflash2_head_dim);
                        cpu_neox_rope_head(k_ptr, p_abs);
                        for (std::uint32_t l = 0; l < dflash2_num_layers; ++l) {
                            std::copy_n(k_ptr, dflash2_head_dim,
                                        cpu_kc[l].data() + (slot * dflash2_num_kv_heads + h) * dflash2_head_dim);
                            std::copy_n(vc.data() + (i * dflash2_num_kv_heads + h) * dflash2_head_dim, dflash2_head_dim,
                                        cpu_vc[l].data() + (slot * dflash2_num_kv_heads + h) * dflash2_head_dim);
                        }
                    }
                }
            };
            auto cpu_forward_5l = [&](const std::vector<float>& taps, std::uint32_t C_cnt, std::uint32_t ctx_start,
                                      const std::vector<float>& noise_in, std::uint32_t Llen,
                                      std::vector<float>& out_h, std::vector<float>& out_proj) {
                cpu_project_ctx(taps, C_cnt, ctx_start);
                const std::uint32_t noise_start = ctx_start + C_cnt;
                std::vector<float> h = noise_in, hn(Llen * H), dyn(Llen * dflash2_conv_proj_out), hc;
                std::vector<float> q(Llen * H), kn(Llen * kv_dim), vn(Llen * kv_dim), att(Llen * H), o(Llen * H);
                std::vector<float> mg(Llen * dflash2_intermediate_size), mu(Llen * dflash2_intermediate_size), md(Llen * H);
                const float inv_sqrt_d = 1.0f / std::sqrt(float(dflash2_head_dim));
                for (std::uint32_t l = 0; l < dflash2_num_layers; ++l) {
                    cpu_qwen3_rmsnorm(h.data(), in_norm.ref, hn.data(), Llen, H);
                    cpu_ref::matmul2d(hn, attn_kp.ref, dyn, Llen, dflash2_conv_proj_out, H, H, H, dflash2_conv_proj_out, false, true);
                    cpu_dynconv(hn, dyn, attn_base.ref, nullptr, hc, Llen, 0u);
                    cpu_ref::matmul2d(hc, q_w.ref, q, Llen, H, H, H, H, H, false, true);
                    cpu_ref::matmul2d(hc, k_w.ref, kn, Llen, kv_dim, H, H, H, kv_dim, false, true);
                    cpu_ref::matmul2d(hc, v_w.ref, vn, Llen, kv_dim, H, H, H, kv_dim, false, true);
                    for (std::uint32_t t = 0; t < Llen; ++t) {
                        for (std::uint32_t qh = 0; qh < dflash2_num_q_heads; ++qh) {
                            float* qp = q.data() + (t * dflash2_num_q_heads + qh) * dflash2_head_dim;
                            cpu_qwen3_rmsnorm(qp, q_norm.ref, qp, 1u, dflash2_head_dim);
                            cpu_neox_rope_head(qp, noise_start + t);
                        }
                        for (std::uint32_t kh = 0; kh < dflash2_num_kv_heads; ++kh) {
                            float* kp = kn.data() + (t * dflash2_num_kv_heads + kh) * dflash2_head_dim;
                            cpu_qwen3_rmsnorm(kp, k_norm.ref, kp, 1u, dflash2_head_dim);
                            cpu_neox_rope_head(kp, noise_start + t);
                        }
                    }
                    // Sliding-window causal GQA attention
                    constexpr std::uint32_t gqa = dflash2_num_q_heads / dflash2_num_kv_heads;
                    for (std::uint32_t t = 0; t < Llen; ++t) {
                        const std::uint32_t pq = noise_start + t;
                        const std::uint32_t p_min = pq >= dflash2_sliding_window ? (pq - dflash2_sliding_window + 1u) : 0u;
                        for (std::uint32_t qh = 0; qh < dflash2_num_q_heads; ++qh) {
                            const std::uint32_t kh = qh / gqa;
                            const float* qp = q.data() + (t * dflash2_num_q_heads + qh) * dflash2_head_dim;
                            float m_acc = -std::numeric_limits<float>::infinity();
                            std::vector<float> scores;
                            scores.reserve((noise_start > p_min ? noise_start - p_min : 0u) + t + 1u);
                            for (std::uint32_t pk = p_min; pk < noise_start; ++pk) {
                                const std::uint32_t sl = pk % dflash2_sliding_window;
                                const float* kp = cpu_kc[l].data() + (sl * dflash2_num_kv_heads + kh) * dflash2_head_dim;
                                float d = 0.0f;
                                for (std::uint32_t i = 0; i < dflash2_head_dim; ++i) d += qp[i] * kp[i];
                                d *= inv_sqrt_d;
                                m_acc = std::max(m_acc, d);
                                scores.push_back(d);
                            }
                            for (std::uint32_t nt = 0; nt <= t; ++nt) {
                                const float* kp = kn.data() + (nt * dflash2_num_kv_heads + kh) * dflash2_head_dim;
                                float d = 0.0f;
                                for (std::uint32_t i = 0; i < dflash2_head_dim; ++i) d += qp[i] * kp[i];
                                d *= inv_sqrt_d;
                                m_acc = std::max(m_acc, d);
                                scores.push_back(d);
                            }
                            float denom = 0.0f;
                            float* ap = att.data() + (t * dflash2_num_q_heads + qh) * dflash2_head_dim;
                            std::fill_n(ap, dflash2_head_dim, 0.0f);
                            std::size_t idx = 0;
                            for (std::uint32_t pk = p_min; pk < noise_start; ++pk) {
                                const float w = std::exp(scores[idx++] - m_acc);
                                denom += w;
                                const std::uint32_t sl = pk % dflash2_sliding_window;
                                const float* vp = cpu_vc[l].data() + (sl * dflash2_num_kv_heads + kh) * dflash2_head_dim;
                                for (std::uint32_t i = 0; i < dflash2_head_dim; ++i) ap[i] += w * vp[i];
                            }
                            for (std::uint32_t nt = 0; nt <= t; ++nt) {
                                const float w = std::exp(scores[idx++] - m_acc);
                                denom += w;
                                const float* vp = vn.data() + (nt * dflash2_num_kv_heads + kh) * dflash2_head_dim;
                                for (std::uint32_t i = 0; i < dflash2_head_dim; ++i) ap[i] += w * vp[i];
                            }
                            const float inv_l = denom > 0.0f ? (1.0f / denom) : 0.0f;
                            for (std::uint32_t i = 0; i < dflash2_head_dim; ++i) ap[i] *= inv_l;
                        }
                    }
                    cpu_ref::matmul2d(att, o_w.ref, o, Llen, H, H, H, H, H, false, true);
                    cpu_dynconv(o, dyn, attn_base.ref, &h, hn, Llen, 1u);
                    h.swap(hn);
                    cpu_qwen3_rmsnorm(h.data(), post_norm.ref, hn.data(), Llen, H);
                    cpu_ref::matmul2d(hn, mlp_kp.ref, dyn, Llen, dflash2_conv_proj_out, H, H, H, dflash2_conv_proj_out, false, true);
                    cpu_dynconv(hn, dyn, mlp_base.ref, nullptr, hc, Llen, 0u);
                    cpu_ref::matmul2d(hc, gate_w.ref, mg, Llen, dflash2_intermediate_size, H, H, H, dflash2_intermediate_size, false, true);
                    cpu_ref::matmul2d(hc, up_w.ref, mu, Llen, dflash2_intermediate_size, H, H, H, dflash2_intermediate_size, false, true);
                    for (std::size_t i = 0; i < mg.size(); ++i) mg[i] = mg[i] * sigmoid(mg[i]) * mu[i];
                    cpu_ref::matmul2d(mg, dn_w.ref, md, Llen, H, dflash2_intermediate_size, dflash2_intermediate_size, dflash2_intermediate_size, H, false, true);
                    cpu_dynconv(md, dyn, mlp_base.ref, &h, hn, Llen, 1u);
                    h.swap(hn);
                }
                out_h.resize(std::size_t{Llen} * H);
                cpu_qwen3_rmsnorm(h.data(), out_norm_w.ref, out_h.data(), Llen, H);
                out_proj.resize(std::size_t{Llen - 1u} * dflash2_selector_rank);
                cpu_ref::matmul2d(std::span(out_h).subspan(H), hid_proj.ref, out_proj,
                                  Llen - 1u, dflash2_selector_rank, H, H, H, dflash2_selector_rank, false, true);
            };

            // Populate shortlist_ids with 512 valid IDs inside [0, V_test) so encode_dflash2_draft_step
            // exercises the FULL 1-CB pipeline (5 layers + sel_proj + lm_head top-16) without needing 248K weights!
            constexpr std::uint32_t sl_test = 512u;
            plan.shortlist_ids = plan.arena.elements<std::uint32_t>(sl_test);
            std::vector<std::uint32_t> sl_vec(sl_test);
            for (std::uint32_t i = 0; i < sl_test; ++i) sl_vec[i] = (i * 7u + 5u) % V_test;
            std::memcpy(mapped<std::uint32_t>(rt, plan.shortlist_ids), sl_vec.data(), sl_test * sizeof(std::uint32_t));

            // Case 1: Prefill C=10 (exercises df2_prefill_q4 / df2_prefill_f16!) at start_pos=0,
            //         then C=0, L=6 short-context draft step at pos=10 (exercises C==0 & single-dispatch df2_attn!).
            {
                const auto taps_pre = floats(rng, 10u * dflash2_fc_in_dim, 0.20f);
                const auto taps_pre_buf = upload(sub_mem, taps_pre);
                const auto noise_v = floats(rng, 6u * H, 0.25f);
                std::memcpy(mapped<float>(rt, plan.h_buf), noise_v.data(), noise_v.size() * sizeof(float));
                {
                    Batch batch(rt, "Part E DFlash2 prefill C=10 + C=0 short-ctx", ResidencyGroup::mtp);
                    encode_dflash2_prefill_kv_chunk(rt, pipes, df2, seq, taps_pre_buf,
                                                    plan.target_proj, plan.k_ctx, plan.v_ctx, 10u, 0u, true);
                    encode_dflash2_draft_step(rt, mc_fake, df2, seq, plan, plan.dummy, 0u, 6u, 10u, sl_test);
                    (void)batch.finish();
                }
                cpu_project_ctx(taps_pre, 10u, 0u);
                std::vector<float> ref_h, ref_proj;
                cpu_forward_5l({}, 0u, 10u, noise_v, 6u, ref_h, ref_proj);
                check.compare(ref_h, mapped<float>(rt, plan.out_norm), is_q4 ? 12.0f : 4.0f);
                check.compare(ref_proj, mapped<float>(rt, plan.proj_h), is_q4 ? 12.0f : 4.0f);
            }

            // Case 2: Ring wrap-around + Split-KV (ctx_start_pos=2045, C=3 -> noise_start_pos=2048 >= 128, L=8)!
            {
                // Seed slots 1900..2044 into both GPU and CPU sliding-window ring caches.
                for (std::uint32_t l = 0; l < dflash2_num_layers; ++l) {
                    auto* gk = mapped<float>(rt, seq.dflash2_k_cache[l]);
                    auto* gv = mapped<float>(rt, seq.dflash2_v_cache[l]);
                    for (std::uint32_t p = 0; p < dflash2_sliding_window; ++p) {
                        for (std::uint32_t j = 0; j < kv_dim; ++j) {
                            const float vk = 0.20f * rng.symmetric();
                            const float vv = 0.20f * rng.symmetric();
                            const std::size_t idx = std::size_t{p} * kv_dim + j;
                            gk[idx] = vk; cpu_kc[l][idx] = vk;
                            gv[idx] = vv; cpu_vc[l][idx] = vv;
                        }
                    }
                }
                const auto taps_step = floats(rng, 3u * dflash2_fc_in_dim, 0.20f);
                const auto taps_step_buf = upload(sub_mem, taps_step);
                const auto noise_v = floats(rng, 8u * H, 0.25f);
                std::memcpy(mapped<float>(rt, plan.h_buf), noise_v.data(), noise_v.size() * sizeof(float));
                {
                    Batch batch(rt, "Part E DFlash2 Split-KV wrap-around 2048", ResidencyGroup::mtp);
                    encode_dflash2_draft_step(rt, mc_fake, df2, seq, plan, taps_step_buf, 3u, 8u, 2045u, sl_test);
                    (void)batch.finish();
                }
                std::vector<float> ref_h, ref_proj;
                cpu_forward_5l(taps_step, 3u, 2045u, noise_v, 8u, ref_h, ref_proj);
                check.compare(ref_h, mapped<float>(rt, plan.out_norm), is_q4 ? 12.0f : 4.0f);
                check.compare(ref_proj, mapped<float>(rt, plan.proj_h), is_q4 ? 12.0f : 4.0f);

                // 3c: Verify BOTH full-vocab (V_test=4096) AND shortlist (512) LM Head Top-16 bit-exact!
                if (is_q4) {
                    const float* out_gpu_p = mapped<const float>(rt, plan.out_norm);
                    std::vector<float> hid7(7u * H);
                    std::copy_n(out_gpu_p + H, 7u * H, hid7.begin());
                    std::vector<float> full_logits(7u * V_test);
                    cpu_ref::matmul2d(hid7, lm_q4_w.ref, full_logits, 7u, V_test, H, H, H, V_test, false, true);

                    // Check shortlist Top-16 already produced inside the 1-CB draft step above!
                    const float* sl_v = mapped<const float>(rt, plan.topk_out_vals);
                    const std::uint32_t* sl_i = mapped<const std::uint32_t>(rt, plan.topk_out_ids);
                    for (std::uint32_t m = 0; m < 7u; ++m) {
                        std::vector<std::pair<float, std::uint32_t>> row(sl_test);
                        for (std::uint32_t s = 0; s < sl_test; ++s) row[s] = {full_logits[m * V_test + sl_vec[s]], sl_vec[s]};
                        std::partial_sort(row.begin(), row.begin() + 16, row.end(), [](auto a, auto b) {
                            return a.first > b.first || (a.first == b.first && a.second < b.second);
                        });
                        std::array<float, 16> rv{};
                        for (std::uint32_t k = 0; k < 16u; ++k) {
                            check.require(sl_i[m * 16u + k] == row[k].second, "DFlash2 shortlist top-16 ID mismatch");
                            rv[k] = row[k].first;
                        }
                        check.compare(rv, sl_v + m * 16u, 2);
                    }

                    // Check full-vocab Top-16 (shortlist_size=0, num_tgs=32) on V_test=4096!
                    constexpr std::uint32_t ntgs_full = 32u;
                    const DFlash2TopKParams tp_full{7u, H, V_test, 1u, 0u, ntgs_full, 0u, 0u};
                    {
                        Batch batch(rt, "Part E DFlash2 full Top-16", ResidencyGroup::mtp);
                        launch(rt, pipes.get<df2_topk16_s1>(), tp_full, {ntgs_full}, tg256, groups,
                               {plan.out_norm, lm_q4_w.buffer, plan.dummy, plan.topk_partial_vals, plan.topk_partial_ids});
                        launch(rt, pipes.get<df2_topk16_s2>(), tp_full, {7u}, tg256, groups,
                               {plan.topk_partial_vals, plan.topk_partial_ids, plan.topk_out_vals, plan.topk_out_ids}, false);
                        (void)batch.finish();
                    }
                    const float* fv = mapped<const float>(rt, plan.topk_out_vals);
                    const std::uint32_t* fi = mapped<const std::uint32_t>(rt, plan.topk_out_ids);
                    for (std::uint32_t m = 0; m < 7u; ++m) {
                        std::vector<std::pair<float, std::uint32_t>> row(V_test);
                        for (std::uint32_t v = 0; v < V_test; ++v) row[v] = {full_logits[m * V_test + v], v};
                        std::partial_sort(row.begin(), row.begin() + 16, row.end(), [](auto a, auto b) {
                            return a.first > b.first || (a.first == b.first && a.second < b.second);
                        });
                        std::array<float, 16> rv{};
                        for (std::uint32_t k = 0; k < 16u; ++k) {
                            check.require(fi[m * 16u + k] == row[k].second, "DFlash2 full top-16 ID mismatch");
                            rv[k] = row[k].first;
                        }
                        check.compare(rv, fv + m * 16u, 2);
                    }

                    // 3d: Verify CPU CandidateSelector::select parity against exact FP64 reference!
                    constexpr std::uint32_t cb_vocab = 256u;
                    std::vector<Half> pred_cb(cb_vocab * dflash2_selector_rank);
                    std::vector<Half> succ_cb(cb_vocab * dflash2_selector_rank);
                    for (auto& h : pred_cb) h = static_cast<Half>(0.35f * rng.symmetric());
                    for (auto& h : succ_cb) h = static_cast<Half>(0.35f * rng.symmetric());
                    std::vector<float> unary_v(7u * 16u);
                    std::vector<std::uint32_t> cand_v(7u * 16u);
                    for (std::uint32_t pos = 0; pos < 7u; ++pos) {
                        for (std::uint32_t k = 0; k < 16u; ++k) {
                            unary_v[pos * 16u + k] = 2.0f * rng.symmetric();
                            cand_v[pos * 16u + k] = (pos * 23u + k * 11u + 7u) % cb_vocab;
                        }
                    }
                    const std::uint32_t anchor = 19u;
                    std::array<TokenId, 7> got_path{};
                    std::array<float, 7 * 16> got_scores{};
                    dflash2_cpu_candidate_select(pred_cb.data(), succ_cb.data(),
                                                 mapped<const float>(rt, plan.proj_h),
                                                 unary_v.data(), cand_v.data(), anchor, 7u,
                                                 got_path.data(), got_scores.data());
                    std::vector<float> ref_scores(7u * 16u);
                    std::uint32_t pred = anchor;
                    const float* ph = mapped<const float>(rt, plan.proj_h);
                    for (std::uint32_t pos = 0; pos < 7u; ++pos) {
                        double best_sc = -1e30;
                        std::uint32_t best_k = 0;
                        for (std::uint32_t k = 0; k < 16u; ++k) {
                            const std::uint32_t cid = cand_v[pos * 16u + k];
                            double dot = 0.0;
                            for (std::uint32_t r = 0; r < dflash2_selector_rank; ++r) {
                                dot += double(float(pred_cb[pred * dflash2_selector_rank + r])) *
                                       double(ph[pos * dflash2_selector_rank + r]) *
                                       double(float(succ_cb[cid * dflash2_selector_rank + r]));
                            }
                            const double sc = double(unary_v[pos * 16u + k]) + dot;
                            ref_scores[pos * 16u + k] = static_cast<float>(sc);
                            if (sc > best_sc) { best_sc = sc; best_k = k; }
                        }
                        pred = cand_v[pos * 16u + best_k];
                        check.require(got_path[pos] == pred, "DFlash2 CandidateSelector path mismatch at pos " + std::to_string(pos));
                    }
                    check.compare(ref_scores, got_scores.data(), 1);
                }
            }
        }
    });
}

} // namespace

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
    verify_lm_q4(rt, vr, rng);
    verify_delta(rt, pipes, vr, rng);
    verify_qsa(rt, pipes, vr, rng);
    verify_idx_ranking(rt, vr, rng);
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
    verify_part_c(rt, pipes, vr, rng);
    verify_part_d(rt, pipes, vr, rng);
    verify_part_e(rt, pipes, vr, rng);
    // Use a separate transient runtime so verify_all() can be called twice and
    // does not change the model's loaded pipelines or live sequence state.
    Metal4Runtime mpp({options.runtime.device_registry_id});
    verify_matmul(mpp, vr, options.shaders);
    return std::move(vr.report);
}

// CLI-only diagnostics; keep platform handles and internal timing out of the public engine API.
void print_run_memory_stats(std::ostream& out) { memory_stats(out, ", "); }
double current_metal_allocated_mb() {
    @autoreleasepool {
        const id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        return static_cast<double>(device.currentAllocatedSize) / (1024.0 * 1024.0);
    }
}
double last_engram_stall_ms() noexcept { return eng_wait_ms; }
DecodeResult decode_greedy(Qwen4Engine& engine, TokenId token) {
    last_reusable_timing = {};
    const DecodeScope scope(nullptr);
    return engine.decode_step(token);
}

void run_profile(Qwen4Engine& engine, TokenId token, const DecodeResult& single_batch, std::ostream& out) {
    const auto baseline_reusable = last_reusable_timing;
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
    if (baseline_reusable.used) {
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

void run_benchmarks(bool full_footprint, bool engram_nocache) {
    EngineOptions opts;
    opts.max_context_tokens = 64;
    opts.prefill_chunk_tokens = 8;
    opts.engram.tokens_per_slot = 16;
    opts.engram.no_cache = engram_nocache;
    const SyntheticMode mode = full_footprint ? SyntheticMode::full_footprint : SyntheticMode::dram_benchmark;
    const auto weight_bytes = bytes_for_weights(mode);
    std::cout << std::fixed << std::setprecision(3);
    TempEngram temp;
    std::vector<TokenId> ids(46);
    for (std::uint32_t i = 0; i < ids.size(); ++i) ids[i] = (i * 1931u + 1723u) % V;
    const auto rows = hash_tokens(ids, 0);
    // The second prefill starts with an empty history; materialize that working set too.
    auto materialized = rows;
    auto second = hash_tokens(std::span(ids).subspan(38, 8), 0);
    materialized.insert(materialized.end(), second.begin(), second.end());
    engram::generate_synthetic_engram(temp.file, 0, materialized);
    {
        Metal4Runtime rt(opts.runtime);
        std::cout << "Metal device: " << rt.device_info().name << " recommended_working_set_bytes="
                  << rt.device_info().recommended_working_set_bytes << '\n';
        check_weight_budget(rt, weight_bytes, opts, format::engram_page_bytes);
        const std::array entries{mm_half, router_kernel, moe_decode, q4_bw, mm_int4};
        rt.compile_shaders(std::span(entries).first(rt.device_info().supports_int4_tensor_views ? 5 : 4), opts.shaders);
        bench_q4_bandwidth(rt);
        MatmulWork half(rt, 1024, 1024, 1024, false, 91, false);
        bench_matmul(rt, half, "MPP FP16");
        {
            MatmulWork larger(rt, 2048, 2048, 2048, false, 91, false);
            bench_matmul(rt, larger, "MPP FP16");
        }
        if (rt.device_info().supports_int4_tensor_views) {
            for (const auto size : {1024u, 2048u}) {
                MatmulWork quant(rt, size, size, size, true, 91, false);
                bench_matmul(rt, quant, "MPP FP16 x INT4");
            }
        } else {
            std::cout << "SKIP MPP INT4: SDK/device doesn't expose usable int4 tensor views\n";
        }
        bench_moe(rt);
        bench_overlap(rt, half, temp.file, std::span(rows).subspan(6), opts.engram);
        memory_stats("microbench");
    }
    Qwen4Engine engine(opts);
    std::cout << "Loading " << weight_bytes << " synthetic weight bytes\n" << std::flush;
    engine.load_synthetic({mode, 0, temp.file});
    memory_stats("full stack loaded");
    const auto report = [](std::string_view label, const DecodeResult& r, std::uint32_t count) {
        std::cout << label << " new_tokens=" << count << " wall_ms=" << r.wall_ms
                  << " tokens/s=" << 1000 * count / r.wall_ms << " engram_encode_stall_ms=" << eng_wait_ms;
        if (r.gpu_ms) std::cout << " gpu_ms=" << *r.gpu_ms;
        std::cout << '\n' << std::flush;
    };
    report("40-layer prefill M=4 (base, not MTP)", engine.prefill(std::span(ids).first(4)), 4);
    (void)engine.decode_step(ids[4]); // Warm caches; still use materialized pages.
    report("40-layer decode M=1", engine.decode_step(ids[5]), 1);
    std::cout << "SKIP MTP speculative verification: draft forward contract unavailable\n";
    report("40-layer prefill M=8", engine.prefill(std::span(ids).subspan(38, 8)), 8);
    memory_stats("full stack benchmark");
}

} // namespace qwen4
