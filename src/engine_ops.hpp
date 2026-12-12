#pragma once
#include "engine_pipelines.hpp"
#include "q4m5_loader.hpp"
#include "qwen4/cpu_ref.hpp"
#include <numeric>

namespace qwen4::engine_detail {
void fill_engram(Metal4Runtime& rt, BufferSlice dest, std::span<const engram::HeadRows> rows, std::uint64_t seed);
BufferSlice sub_slice(BufferSlice b, std::uint64_t offset, std::uint64_t size);

Grid simd_group(const PipelineInfo& p, std::uint32_t count = 8);

void cast(Metal4Runtime& rt, const PipelineCache& pipes, bool half, BufferSlice x, BufferSlice y,
          std::uint32_t n, bool barrier_after = true);
inline std::uint32_t simds_per_group(const PipelineInfo& pipe, Grid tg) { return tg.x / pipe.thread_execution_width; }

struct LinearPipeline {
    PipelineInfo pipe;
    Grid group;
    std::uint32_t simds;

    LinearPipeline() = default;
    LinearPipeline(const PipelineInfo& p, std::uint32_t count)
        : pipe(p), group(simd_group(p, count)), simds(simds_per_group(p, group)) {}
};

void linear(Metal4Runtime& rt, const LinearPipeline& kernel, const LmHeadParams& p,
            BufferSlice x, BufferSlice w, BufferSlice y, bool barrier_after = true);

void linear(Metal4Runtime& rt, std::string_view entry, const LmHeadParams& p,
            BufferSlice x, BufferSlice w, BufferSlice y, bool barrier_after = true);

LinearPipeline linear_pipeline(const PipelineCache& pipes, DType type);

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
            BufferSlice y, bool barrier_after = true);

void linear_inject(Metal4Runtime& rt, const PipelineCache& pipes, const LmHeadParams& p, BufferSlice x, BufferSlice w,
                   BufferSlice inject, BufferSlice streams);

// Wave 2 (Part D): Reusable scratch & dispatch helpers for M5 GPU Neural Accelerator (MPP) prefill.
struct MppPrefillScratch {
    static constexpr std::uint64_t max_w_elems = std::uint64_t{8192} * 2048; // 32 MiB FP16
    BufferSlice w_half{};
    BufferSlice x_half{};
    bool enabled = false;
};

BufferSlice cast_to_half_mpp(Metal4Runtime& rt, const PipelineCache& pipes, const MppPrefillScratch& mpp,
                             std::uint32_t m, std::uint32_t k, BufferSlice x_f32, std::uint32_t first_row = 0,
                             bool barrier_after = true);

void linear_prefill_mpp(Metal4Runtime& rt, const PipelineCache& pipes, const MppPrefillScratch& mpp,
                        const LmHeadParams& p, BufferSlice x_f32, const LinearWeight& w, BufferSlice y_f32,
                        bool barrier_after = true, BufferSlice x_half_precast = {});

bool linear_prefill_mpp_half_in(Metal4Runtime& rt, const PipelineCache& pipes, const MppPrefillScratch& mpp,
                                const LmHeadParams& p, BufferSlice x_half, const LinearWeight& w,
                                BufferSlice y_f32);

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
                 bool affine_q4 = false);

// Fused splits partition the output only: each group repeats gate/up work.
// Use enough groups for M=1, but don't multiply that work on longer chunks.
std::uint32_t moe_output_splits(std::uint32_t rows);

void route(Metal4Runtime& rt, const PipelineInfo& pipe, const MoEParams& p,
           BufferSlice x, BufferSlice w, BufferSlice ids, BufferSlice probs);
void route_logits_only(Metal4Runtime& rt, const PipelineCache& pipes, const MoEParams& p, BufferSlice x,
                       const LinearWeight& w, BufferSlice logits);
void route_projected(Metal4Runtime& rt, const PipelineCache& pipes, const MoEParams& p, BufferSlice x,
                     const LinearWeight& w, BufferSlice logits, BufferSlice ids, BufferSlice probs);
void apply_moe(Metal4Runtime& rt, const PipelineInfo& pipe, const MoEParams& p, BufferSlice x, BufferSlice ids, BufferSlice probs,
               const std::array<BufferSlice, 6>& w, BufferSlice out, std::uint32_t splits);
void moe_gate_up_q4(Metal4Runtime& rt, const PipelineCache& pipes, const MoEParams& p, BufferSlice x, BufferSlice ids,
                    const std::array<BufferSlice, 6>& w, BufferSlice inter, BufferSlice shared);

void moe_down_q4(Metal4Runtime& rt, const PipelineCache& pipes, const MoEParams& p, BufferSlice inter, BufferSlice ids, BufferSlice probs,
                 BufferSlice shared, const std::array<BufferSlice, 6>& w, BufferSlice out, BufferSlice inject);

void moe_gate_up_q4_v2(Metal4Runtime& rt, const PipelineCache& pipes, const MoEParams& p, BufferSlice x,
                       BufferSlice router_logits, BufferSlice ids, BufferSlice probs,
                       const std::array<BufferSlice, 6>& w, BufferSlice inter, BufferSlice shared);

void moe_down_q4_v2(Metal4Runtime& rt, const PipelineCache& pipes, const MoEParams& p, BufferSlice inter,
                    BufferSlice ids, BufferSlice probs, BufferSlice shared, const std::array<BufferSlice, 6>& w,
                    BufferSlice out, BufferSlice inject, BufferSlice stream_sq, bool barrier_after = true);

void moe_gate_up_q2_v2(Metal4Runtime& rt, const PipelineCache& pipes, const MoEParams& p, BufferSlice x,
                       BufferSlice router_logits, BufferSlice ids, BufferSlice probs,
                       const std::array<BufferSlice, 6>& w, BufferSlice inter, BufferSlice shared);

void moe_down_q2_v2(Metal4Runtime& rt, const PipelineCache& pipes, const MoEParams& p, BufferSlice inter,
                    BufferSlice ids, BufferSlice probs, BufferSlice shared, const std::array<BufferSlice, 6>& w,
                    BufferSlice out, BufferSlice inject, BufferSlice stream_sq, bool barrier_after = true);

void moe_gate_up_q3_v2(Metal4Runtime& rt, const PipelineCache& pipes, const MoEParams& p, BufferSlice x,
                       BufferSlice router_logits, BufferSlice ids, BufferSlice probs,
                       const std::array<BufferSlice, 6>& w, BufferSlice inter, BufferSlice shared);

void moe_down_q3_v2(Metal4Runtime& rt, const PipelineCache& pipes, const MoEParams& p, BufferSlice inter,
                    BufferSlice ids, BufferSlice probs, BufferSlice shared, const std::array<BufferSlice, 6>& w,
                    BufferSlice out, BufferSlice inject, BufferSlice stream_sq, bool barrier_after = true);

DeltaNetParams delta_params(std::uint32_t t);
void delta_fast_scan(Metal4Runtime& rt, const PipelineCache& pipes, const DeltaNetParams& p, BufferSlice qkv, BufferSlice z,
                     BufferSlice a, BufferSlice b, BufferSlice conv, BufferSlice conv_w, BufferSlice log, BufferSlice dt,
                     BufferSlice norm, BufferSlice state, BufferSlice convolved, BufferSlice out);

PLEParams ple_params(std::uint32_t t, std::uint32_t staged_stride = format::engram_page_bytes,
                    DType row_format = DType::Q4_BLOCK32);
struct LayerState {
    // Delta: convolution and recurrent matrices. QSA: KV and indexer cache.
    BufferSlice conv{}, recurrent{}, keys{}, values{}, group_keys{}, raw_keys{};
    // Part C: Lazy ping-pong DeltaNet bank 1 & speculative verify/rollback buffers.
    BufferSlice recurrent_alt{}, conv_backup{};
    BufferSlice verify_convolved{}, verify_a{}, verify_b{}, verify_qkv_raw{};
    BufferSlice raw_keys_backup{};
};

inline constexpr std::uint64_t qsa_raw_slot_elems = indexer_head_dim + 2 * rotary_dim;
inline constexpr std::uint64_t qsa_raw_slot_bytes = qsa_raw_slot_elems * sizeof(Half);
inline constexpr std::uint64_t qsa_q4_head_bytes(std::uint32_t d = head_dim) noexcept {
    return (std::uint64_t{d} / 32u) * 18u; // 144 B/head at D=256 (128 B nibbles + 16 B scales)
}
inline constexpr std::uint64_t qsa_kv_bytes_per_token(bool q4_kv) noexcept {
    return q4_kv ? (std::uint64_t{num_key_value_heads} * qsa_q4_head_bytes(head_dim))
                 : (std::uint64_t{KV} * sizeof(Half));
}
static_assert(qsa_q4_head_bytes(head_dim) == 144 && qsa_kv_bytes_per_token(true) == 288 &&
              qsa_kv_bytes_per_token(false) == 1024);

LayerState qsa_state(Arena& mem, std::uint32_t cap, bool q4_kv = false);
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
                // Production counts are the identity mapping. Once every row in this window
                // needs ranking, reuse the parallel selector and its direct physical expansion.
                if ((pos + first + 1u) / index.group_size > indexer_group_budget) {
                    DecodeStepState step{};
                    step.pos = pos + first;
                    step.query_tokens = window;
                    step.group_size = index.group_size;
                    step.token_budget = index.token_budget;
                    step.group_capacity = complete; // Score rows are packed at this chunk's live group count.
                    const auto row_bytes = std::uint64_t{width} * sizeof(std::int32_t);
                    launch(rt, pipes.get<qsa_idx_topk_batch>(), step, {1, window}, tg256, groups,
                           {scores, sub_slice(selected, first * row_bytes, window * row_bytes)});
                } else {
                    launch(rt, pipes.get<index_kernel>(), index, {window, 1}, tg256, groups,
                           {scores, bounds, counts, count_arg, selected, win_arg});
                }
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
} // namespace qwen4::engine_detail
