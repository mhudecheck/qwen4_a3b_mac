#include "dflash2.hpp"
#include "engine_sampling.hpp"
#include <CommonCrypto/CommonDigest.h>
#include <fstream>
#include <numeric>

namespace qwen4::engine_detail {
void dflash2_cpu_candidate_select_sampled(SelectorCodebook& pred_cb, SelectorCodebook& succ_cb,
                                          const float* proj_h, const float* unary,
                                          const std::uint32_t* cand_ids, std::uint32_t anchor_id,
                                          std::uint32_t k_drafts, const SamplingOptions& opts,
                                          const std::uint8_t* token_seen,
                                          SamplingTracker& tracker,
                                          TokenId* out_path, DraftProposal* out_proposals,
                                          float* out_scores) {
    constexpr std::uint32_t R = dflash2_selector_rank, Top = dflash2_selector_top_k;
    std::uint32_t pred = anchor_id;
    float query[R];
    std::array<TokenId, dflash2_block_size> block_seen{};
    std::uint32_t block_seen_n = 0;
    const bool use_pen = (opts.presence_penalty != 0.0f || opts.repeat_penalty != 1.0f);

    for (std::uint32_t pos = 0; pos < k_drafts; ++pos) {
        const Half* p_row = pred_cb.row(pred);
        const float* h_row = proj_h + std::uint64_t{pos} * R;
        for (std::uint32_t r = 0; r < R; ++r) query[r] = static_cast<float>(p_row[r]) * h_row[r];

        std::array<float, Top> scores{};
        const auto dots = succ_cb.dots(query, cand_ids + pos * Top);
        float best_sc = -std::numeric_limits<float>::infinity();
        std::uint32_t best_k = 0;
        for (std::uint32_t k = 0; k < Top; ++k) {
            const std::uint32_t cid = cand_ids[pos * Top + k];
            float sc = -std::numeric_limits<float>::infinity();
            if (cid < V) {
                float u_val = unary[pos * Top + k];
                if (use_pen) {
                    bool seen = (token_seen && token_seen[cid] != 0u);
                    if (!seen) {
                        for (std::uint32_t j = 0; j < block_seen_n; ++j) {
                            if (block_seen[j] == cid) { seen = true; break; }
                        }
                    }
                    u_val = apply_logit_penalty_cpu(u_val, seen, opts.presence_penalty, opts.repeat_penalty);
                }
                sc = u_val + dots[k];
            }
            scores[k] = sc;
            if (sc > best_sc) {
                best_sc = sc;
                best_k = k;
            }
        }

        if (out_scores) std::copy(scores.begin(), scores.end(), out_scores + pos * Top);

        DraftProposal prop{};
        if (opts.temperature > 0.0f) {
            const double inv_t = 1.0 / static_cast<double>(opts.temperature);
            const double max_s = static_cast<double>(best_sc);
            double sum_w = 0.0;
            for (std::uint32_t k = 0; k < Top; ++k) {
                const std::uint32_t cid = cand_ids[pos * Top + k];
                if (cid < V && std::isfinite(scores[k])) {
                    const double w = std::exp((static_cast<double>(scores[k]) - max_s) * inv_t);
                    prop.q.ids[prop.q.count] = cid;
                    prop.q.probs[prop.q.count] = w;
                    sum_w += w;
                    ++prop.q.count;
                }
            }
            if (prop.q.count == 0u || !(sum_w > 0.0)) {
                throw std::runtime_error("DFlash2 CandidateSelector produced empty distribution");
            }
            for (std::uint32_t i = 0; i < prop.q.count; ++i) prop.q.probs[i] /= sum_w;
            prop.token = sample_from_dist(prop.q, tracker.next_uniform());
        } else {
            prop.token = cand_ids[pos * Top + best_k];
            prop.q.count = 1u;
            prop.q.ids[0] = prop.token;
            prop.q.probs[0] = 1.0;
        }

        pred = prop.token;
        out_path[pos] = pred;
        out_proposals[pos] = prop;
        if (block_seen_n < block_seen.size()) block_seen[block_seen_n++] = pred;
    }
}

void dflash2_cpu_candidate_select(SelectorCodebook& pred_cb, SelectorCodebook& succ_cb,
                                  const float* proj_h, const float* unary,
                                  const std::uint32_t* cand_ids, std::uint32_t anchor_id,
                                  std::uint32_t k_drafts, TokenId* out_path,
                                  float* out_scores) {
    constexpr std::uint32_t R = dflash2_selector_rank, Top = dflash2_selector_top_k;
    std::uint32_t pred = anchor_id;
    float query[R];
    for (std::uint32_t pos = 0; pos < k_drafts; ++pos) {
        const Half* p_row = pred_cb.row(pred);
        const float* h_row = proj_h + std::uint64_t{pos} * R;
        for (std::uint32_t r = 0; r < R; ++r) query[r] = static_cast<float>(p_row[r]) * h_row[r];
        const auto dots = succ_cb.dots(query, cand_ids + pos * Top);
        float best_sc = -std::numeric_limits<float>::infinity();
        std::uint32_t best_k = 0;
        for (std::uint32_t k = 0; k < Top; ++k) {
            const std::uint32_t cid = cand_ids[pos * Top + k];
            float sc = -std::numeric_limits<float>::infinity();
            if (cid < V) {
                sc = unary[pos * Top + k] + dots[k];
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

std::uint32_t dflash2_prefix_length(const float* scores, std::uint32_t count, float threshold) {
    double confidence = 1.0;
    for (std::uint32_t row = 0; row < count; ++row) {
        const auto begin = scores + row * dflash2_selector_top_k;
        const auto end = begin + dflash2_selector_top_k;
        const float best = *std::max_element(begin, end);
        double mass = 0.0;
        for (auto score = begin; score != end; ++score) mass += std::exp(double(*score) - best);
        confidence /= mass;
        if (row > 0 && confidence < threshold) return row;
    }
    return count;
}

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

DraftScreenWeights load_draft_screen(Arena& memory, const std::filesystem::path& path,
                                     std::span<const std::byte> head, const Q4M5File& draft) {
    using Digest = std::array<unsigned char, CC_SHA256_DIGEST_LENGTH>;
    constexpr std::array<char, 8> expected_magic{'Q','4','D','S','C','R','1','\0'};
    const auto sha256 = [](std::span<const std::byte> bytes) {
        if (bytes.size() > std::numeric_limits<CC_LONG>::max())
            throw std::invalid_argument("checkpoint is too large for the draft screen format");
        Digest digest{};
        CC_SHA256(bytes.data(), static_cast<CC_LONG>(bytes.size()), digest.data());
        return digest;
    };
    const auto read = [](std::istream& file, std::span<std::byte> bytes) {
        if (!file.read(reinterpret_cast<char*>(bytes.data()), bytes.size()))
            throw std::runtime_error("truncated projected draft vocabulary");
    };
    std::ifstream file(path, std::ios::binary);
    if (!file || std::filesystem::file_size(path) != expected_magic.size() + 3u * sizeof(Digest) +
                                                        DraftScreenWeights::payload_bytes)
        throw std::runtime_error("invalid projected draft vocabulary size: " + path.string());
    std::array<char, 8> magic{};
    std::array<Digest, 3> digests{};
    read(file, std::as_writable_bytes(std::span(magic)));
    read(file, std::as_writable_bytes(std::span(digests)));
    if (magic != expected_magic || digests[0] != sha256(head) ||
        digests[1] != sha256(std::span(draft.address(0), draft.file_bytes())))
        throw std::runtime_error("projected draft vocabulary does not match the loaded checkpoints");

    std::vector<std::byte> payload(DraftScreenWeights::payload_bytes);
    read(file, payload);
    if (digests[2] != sha256(payload))
        throw std::runtime_error("projected draft vocabulary checksum mismatch");
    const auto tokens = std::span(payload).last(V * sizeof(TokenId));
    std::vector<TokenId> token_ids(V);
    std::memcpy(token_ids.data(), tokens.data(), tokens.size());
    std::vector<bool> seen(V);
    for (const auto token : token_ids) {
        if (token >= V || seen[token])
            throw std::runtime_error("invalid token permutation in projected draft vocabulary");
        seen[token] = true;
    }

    auto remaining = std::span<const std::byte>(payload);
    const auto upload = [&](std::uint64_t size) {
        const auto result = memory.put(remaining.first(size));
        remaining = remaining.subspan(size);
        return result;
    };
    return {upload(H * DraftScreenWeights::rank * sizeof(Half)),
            upload(DraftScreenWeights::catalog_bytes), upload(V * sizeof(float)), upload(tokens.size())};
}

// Part E: DFlash2 5-layer parallel block-drafting & sliding-window KV fill encoders.
void encode_df2_linear(Metal4Runtime& rt, const PipelineCache& pipes, bool is_q4,
                       std::uint32_t m, std::uint32_t n, std::uint32_t k,
                       BufferSlice in_s, BufferSlice w_s, BufferSlice out_s, bool barrier) {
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

static DFlash2StepState draft_params(std::uint32_t rows, std::uint32_t length, std::uint32_t start) {
    const auto pos = start + rows;
    return {
        {rows, dflash2_num_kv_heads, dflash2_head_dim, start, dflash2_sliding_window, 1u, 1e-6f, 1e7f},
        {length, dflash2_num_q_heads, dflash2_head_dim, pos, 0u, 0u, 1e-6f, 1e7f},
        {length, dflash2_num_kv_heads, dflash2_head_dim, pos, 0u, 0u, 1e-6f, 1e7f},
        {length, dflash2_num_q_heads, dflash2_num_kv_heads, dflash2_head_dim,
         pos, dflash2_sliding_window, dflash2_sliding_window, 1u}
    };
}

// The ANE emits raw K/V. Bind one complete layer plane at a time, including
// rejected rows. The shader checks the live count before it reads either plane.
static void record_projected_kv(Metal4Runtime& rt, const PipelineCache& pipes, const DFlash2Cache& df2,
                                const Sequence& seq, BufferSlice packed, std::uint32_t projected_rows,
                                BufferSlice params, bool barrier_after) {
    const auto pitch = projected_rows * AneDraftContext::kv_dim * sizeof(float);
    for (std::uint32_t l = 0; l < dflash2_num_layers; ++l) {
        const auto keys = sub_slice(packed, (2 * l) * pitch, pitch);
        const auto values = sub_slice(packed, (2 * l + 1) * pitch, pitch);
        launch(rt, pipes.get<df2_kv_rope>(), params, {ceil_div(projected_rows * dflash2_num_kv_heads, 4u)}, tg128, groups,
               {keys, values, df2.layers[l].k_norm.slice, seq.dflash2_k_cache[l], seq.dflash2_v_cache[l]},
               barrier_after && l + 1 == dflash2_num_layers);
    }
}

void encode_dflash2_projected_kv(Metal4Runtime& rt, const PipelineCache& pipes, const DFlash2Cache& df2,
                                 const Sequence& seq, BufferSlice packed, std::uint32_t projected_rows,
                                 std::uint32_t rows, std::uint32_t pos, bool barrier_after) {
    if (rows > projected_rows || projected_rows > AneDraftContext::tile)
        throw std::logic_error("invalid DFlash2 context projection length");
    if (rows)
        record_projected_kv(rt, pipes, df2, seq, packed, projected_rows,
                            constant(rt, draft_params(rows, 0, pos).context), barrier_after);
}

static bool split_attention(std::uint32_t pos) {
    return DFlash2Plan::splitkv_parts > 1u && pos >= 128u;
}

static void record_draft(Metal4Runtime& rt, const ModelCache& model_cache, const DFlash2Cache& df2,
                         const Sequence& seq, const DFlash2Plan& plan, BufferSlice ctx_taps,
                         std::uint32_t C, std::uint32_t Llen, bool use_splitkv, std::uint32_t shortlist_len,
                         bool use_screen, BufferSlice step) {
    const auto& pipes = model_cache.pipes;
    const auto context = sub_slice(step, offsetof(DFlash2StepState, context), sizeof(DFlash2RopeCacheParams));
    const auto query = sub_slice(step, offsetof(DFlash2StepState, query), sizeof(DFlash2RopeCacheParams));
    const auto noise = sub_slice(step, offsetof(DFlash2StepState, noise), sizeof(DFlash2RopeCacheParams));
    const auto ap = sub_slice(step, offsetof(DFlash2StepState, attention), sizeof(DFlash2AttnParams));
    const std::uint32_t k_drafts = Llen - 1u;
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
        launch(rt, pipes.get<df2_q_rope>(), query,
               {ceil_div(Llen * dflash2_num_q_heads, 4u)}, tg128, groups,
               {plan.q_buf, L.q_norm.slice, plan.q_buf}, false);
        if (C > 0u) {
            launch(rt, pipes.get<df2_kv_rope>(), context,
                   {ceil_div(C * dflash2_num_kv_heads, 4u)}, tg128, groups,
                   {plan.k_ctx, plan.v_ctx, L.k_norm.slice, seq.dflash2_k_cache[l], seq.dflash2_v_cache[l]}, false);
        }
        launch(rt, pipes.get<df2_kv_rope>(), noise,
               {ceil_div(Llen * dflash2_num_kv_heads, 4u)}, tg128, groups,
               {plan.k_noise_f32, plan.v_noise_f32, L.k_norm.slice, plan.k_noise, plan.v_noise}, true);

        // Sliding-window causal GQA attention (Split-KV for noise_start_pos >= 128, single-dispatch for short ctx!)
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
    if (use_screen && df2.screen.basis.buffer.id) {
        struct ScreenParams { std::uint32_t rows, vocab, partitions, picks; };
        using W = DraftScreenWeights;
        constexpr auto candidate_count = W::partitions * W::picks;
        const auto h = sub_slice(plan.out_norm, H * sizeof(float), k_drafts * H * sizeof(float));
        const ScreenParams params{k_drafts, V, W::partitions, W::picks};
        launch(rt, pipes.get<df2_sel_proj>(), DFlash2LinearParams{k_drafts, W::rank, H, 0u},
               {W::rank / 16u, ceil_div(k_drafts, 8u)}, tg128, groups,
               {h, df2.screen.basis, plan.screen.projected}, false);
        launch(rt, pipes.get<df2_screen_rms>(), params, {k_drafts}, tg256, groups, {h, plan.screen.rms});
        launch(rt, pipes.get_mpp<df2_screen_project>(), DFlash2LinearParams{k_drafts, V, W::rank, 0u},
               {ceil_div(V, 64u), ceil_div(k_drafts, 16u)}, tg128, groups,
               {plan.screen.projected, df2.screen.catalog, plan.screen.scores});
        launch(rt, pipes.get<df2_screen_pick>(), params, {W::partitions, k_drafts}, Grid{32}, groups,
               {plan.screen.scores, df2.screen.bias, plan.screen.rms, df2.screen.tokens, plan.screen.candidates});
        const DFlash2TopKParams exact{1u, H, V, 0u, candidate_count, W::merge_groups, 0u, 0u};
        launch(rt, pipes.get<df2_screen_exact>(), exact, {W::merge_groups, k_drafts}, tg128, groups,
               {h, model_cache.lm_head.slice, plan.screen.candidates, plan.topk_partial_vals, plan.topk_partial_ids});
        launch(rt, pipes.get<df2_screen_trans>(), ScreenParams{k_drafts, V, W::merge_groups, W::picks},
               {ceil_div(k_drafts * W::merge_groups * dflash2_selector_top_k, 128u)}, tg128, groups,
               {plan.topk_partial_vals, plan.topk_partial_ids, plan.screen.ordered_vals, plan.screen.ordered_ids});
        const DFlash2TopKParams merge{k_drafts, H, V, 0u, candidate_count, W::merge_groups, 0u, 0u};
        launch(rt, pipes.get<df2_topk16_s2>(), merge, {k_drafts}, tg256, groups,
               {plan.screen.ordered_vals, plan.screen.ordered_ids, plan.topk_out_vals, plan.topk_out_ids}, false);
        return;
    }
    const bool use_sl = (shortlist_len > 0u && shortlist_len < V);
    const std::uint32_t num_tgs = use_sl ? DFlash2Plan::topk_groups_shortlist : DFlash2Plan::topk_groups_full;
    const DFlash2TopKParams tp{k_drafts, H, V, 1u, use_sl ? shortlist_len : 0u, num_tgs, 0u, 0u};
    launch(rt, pipes.get<df2_topk16_s1>(), tp, {num_tgs}, tg256, groups,
           {plan.out_norm, model_cache.lm_head.slice, use_sl ? plan.shortlist_ids : plan.dummy,
            plan.topk_partial_vals, plan.topk_partial_ids}, true);
    launch(rt, pipes.get<df2_topk16_s2>(), tp, {k_drafts}, tg256, groups,
           {plan.topk_partial_vals, plan.topk_partial_ids, plan.topk_out_vals, plan.topk_out_ids}, false);
}

void encode_dflash2_draft_step(Metal4Runtime& rt, const ModelCache& model_cache, const DFlash2Cache& df2,
                               const Sequence& seq, const DFlash2Plan& plan, BufferSlice ctx_taps,
                               std::uint32_t rows, std::uint32_t length, std::uint32_t start,
                               std::uint32_t shortlist_len, bool screen) {
    record_draft(rt, model_cache, df2, seq, plan, ctx_taps, rows, length, split_attention(start + rows),
                 shortlist_len, screen, constant(rt, draft_params(rows, length, start)));
}

Submission submit_dflash2_draft(Metal4Runtime& rt, const ModelCache& model_cache, const DFlash2Cache& df2,
                                 const Sequence& seq, DFlash2Plan& plan, std::uint32_t rows,
                                 std::uint32_t projected_rows, std::uint32_t length,
                                 std::uint32_t start, bool screen) {
    if (length < 2u || length > dflash2_block_size || rows > max_spec_m || projected_rows > max_spec_m ||
        (projected_rows && (!rows || rows > projected_rows)))
        throw std::logic_error("invalid DFlash2 draft or projection length");
    const auto split = split_attention(start + rows);
    const auto key = projected_rows ? max_spec_m + projected_rows : rows;
    auto& slot = plan.drafts[split][key];
    screen = screen && df2.screen.basis.buffer.id;
    const auto shortlist = screen ? 0u : plan.shortlist_len;
    *mapped<DFlash2StepState>(rt, plan.step_state) = draft_params(rows, length, start);
    if (slot.batch.id && (slot.length != length || slot.shortlist != shortlist || slot.screen != screen)) {
        rt.release_reusable_batch(slot.batch);
        slot = {};
    }
    if (!slot.batch.id) {
        rt.begin_reusable_batch("Qwen4 DFlash2 Draft (5-layer + Top-16)", ResidencyGroup::mtp);
        try {
            if (projected_rows) {
                const auto params = sub_slice(plan.step_state, offsetof(DFlash2StepState, context),
                                              sizeof(DFlash2RopeCacheParams));
                record_projected_kv(rt, model_cache.pipes, df2, seq, plan.ane_context_kv, projected_rows, params, true);
            }
            record_draft(rt, model_cache, df2, seq, plan, seq.dflash2_pending_taps,
                         projected_rows ? 0u : rows, length, split, shortlist, screen, plan.step_state);
            slot = {rt.finish_reusable_batch(), length, shortlist, screen};
        } catch (...) {
            rt.cancel_batch();
            throw;
        }
    }
    return rt.submit_reusable(slot.batch);
}
} // namespace qwen4::engine_detail
