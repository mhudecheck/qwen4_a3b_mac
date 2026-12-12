#pragma once
#include "engine_model.hpp"
#include "draft_shortlist.hpp"

namespace qwen4::engine_detail {
// Persistent fused M=1 decode scratch & Metal 4 reusable batches (P1.1 + P1.2 + Wave 2A/2B).
struct FusedDecodePlan {
    static constexpr std::uint32_t qsa_partitions = 8;
    static constexpr std::uint32_t lm_groups = 1024;
    static constexpr std::uint32_t topk_groups = 256;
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
    // Lazy Penalized Top-K scratch (allocated only when sampling.active()):
    BufferSlice topk_params{}, topk_partial_vals{}, topk_partial_ids{}, topk_partial_has_nan{};
    BufferSlice topk_out_vals{}, topk_out_ids{}, topk_out_has_nan{};
    BufferSlice full_logits{};
    BufferSlice dflash2_taps{};

    // Indexed by DeltaNet ping-pong bank (0 = eager baseline, 1 = lazy after speculative verify).
    std::array<ReusableBatchHandle, 2> batch_a{};
    std::array<ReusableBatchHandle, 2> batch_b{};
    std::array<ReusableBatchHandle, 2> batch_b_long{};
    std::array<ReusableBatchHandle, 2> batch_b_sample{};
    std::array<ReusableBatchHandle, 2> batch_b_long_sample{};
    bool valid = false;

    explicit FusedDecodePlan(Metal4Runtime& rt) : arena(rt) {}
    ~FusedDecodePlan() { release_batches(); }

    void ensure_topk_buffers() {
        if (topk_params.buffer.id) return;
        topk_params = arena.take(sizeof(LmHeadTopKParams), "Fused LmHeadTopKParams", true);
        topk_partial_vals = arena.elements(std::uint64_t{topk_groups} * max_gpu_top_k);
        topk_partial_ids = arena.elements<std::uint32_t>(std::uint64_t{topk_groups} * max_gpu_top_k);
        topk_partial_has_nan = arena.elements<std::uint32_t>(topk_groups);
        topk_out_vals = arena.elements(max_gpu_top_k);
        topk_out_ids = arena.elements<std::uint32_t>(max_gpu_top_k);
        topk_out_has_nan = arena.elements<std::uint32_t>(1);
    }

    void release_batches() noexcept {
        for (std::uint32_t bank = 0; bank < 2; ++bank) {
            if (batch_b_long_sample[bank].id) { try { arena.rt.release_reusable_batch(batch_b_long_sample[bank]); } catch (...) {} batch_b_long_sample[bank] = {}; }
            if (batch_b_sample[bank].id) { try { arena.rt.release_reusable_batch(batch_b_sample[bank]); } catch (...) {} batch_b_sample[bank] = {}; }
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
    static constexpr std::uint32_t topk_groups_full = 256;
    static constexpr std::uint32_t topk_groups_shortlist = 128;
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
    // Lazy Penalized Top-K scratch (allocated only when sampling.active()):
    BufferSlice topk_params{}, topk_partial_vals{}, topk_partial_ids{}, topk_partial_has_nan{};
    BufferSlice topk_out_vals{}, topk_out_ids{}, topk_out_has_nan{};

    ReusableBatchHandle draft_batch{};
    std::uint32_t cached_shortlist_len = ~0u;
    bool cached_include_topk = false;
    ReusableBatchHandle draft_batch_sample{};
    std::uint32_t cached_sample_shortlist_len = ~0u;
    bool cached_sample_include_topk = false;

    explicit MtpPlan(Metal4Runtime& rt) : arena(rt, false, ResidencyGroup::mtp) {}
    ~MtpPlan() { release_batches(); }

    void ensure_topk_buffers() {
        if (topk_params.buffer.id) return;
        topk_params = arena.take(sizeof(LmHeadTopKParams), "MTP LmHeadTopKParams", true);
        topk_partial_vals = arena.elements(std::uint64_t{topk_groups_full} * max_gpu_top_k);
        topk_partial_ids = arena.elements<std::uint32_t>(std::uint64_t{topk_groups_full} * max_gpu_top_k);
        topk_partial_has_nan = arena.elements<std::uint32_t>(topk_groups_full);
        topk_out_vals = arena.elements(max_gpu_top_k);
        topk_out_ids = arena.elements<std::uint32_t>(max_gpu_top_k);
        topk_out_has_nan = arena.elements<std::uint32_t>(1);
    }

    void release_batches() noexcept {
        if (draft_batch_sample.id) { try { arena.rt.release_reusable_batch(draft_batch_sample); } catch (...) {} draft_batch_sample = {}; }
        cached_sample_shortlist_len = ~0u;
        cached_sample_include_topk = false;
        if (draft_batch.id) { try { arena.rt.release_reusable_batch(draft_batch); } catch (...) {} draft_batch = {}; }
        cached_shortlist_len = ~0u;
        cached_include_topk = false;
    }
};

// Keep the existing Metal parameter layouts. All five layers read the same
// changing absolute positions from four 32-byte records in one shared buffer.
struct DFlash2StepState {
    DFlash2RopeCacheParams context, query, noise;
    DFlash2AttnParams attention;
};
static_assert(sizeof(DFlash2StepState) == 128 && std::is_standard_layout_v<DFlash2StepState>);

// Compact persistent DFlash2 5-layer parallel block-drafting scratch (MAX_C=8, MAX_L=8 -> ~1.7 MiB GPU!).
struct DFlash2Plan {
    static constexpr std::uint32_t splitkv_parts = 8;
    static constexpr std::uint32_t topk_groups_full = 512;
    static constexpr std::uint32_t topk_groups_shortlist = 128;

    Arena arena;
    BufferSlice target_proj{}, ane_context_kv{};
    // Rows per K/V part in the pending ANE projection, including rejected rows.
    // Zero invalidates this scratch on append or restore.
    std::uint32_t pending_projected_rows = 0;
    // Completed draft output in topk_out_* and proj_h. No outstanding submission.
    struct PreparedDraft { std::uint32_t pos = 0, anchor = 0, length = 0, shortlist = 0; };
    PreparedDraft prepared{};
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

    struct {
        BufferSlice projected{}, scores{}, rms{}, candidates{}, ordered_vals{}, ordered_ids{};
    } screen;

    struct DraftSlot {
        ReusableBatchHandle batch{};
        std::uint32_t length = 0, shortlist = 0;
        bool screen = false;
    };
    // Positive indices are Metal context lengths. Projected inputs have a
    // separate range keyed on K/V pitch, which can exceed the live row count.
    static constexpr auto context_slots = 1u + 2u * max_spec_m;
    std::array<std::array<DraftSlot, context_slots>, 2> drafts{};
    BufferSlice step_state{};

    explicit DFlash2Plan(Metal4Runtime& rt) : arena(rt, false, ResidencyGroup::mtp) {
        step_state = arena.take(sizeof(DFlash2StepState), "DFlash2 step state");
    }
    void release_drafts() noexcept {
        for (auto& mode : drafts) {
            for (auto& slot : mode) {
                if (!slot.batch.id) continue;
                try { arena.rt.release_reusable_batch(slot.batch); } catch (...) {}
                slot = {};
            }
        }
    }
    ~DFlash2Plan() { release_drafts(); }
};

enum class SpecQsaPath : std::uint32_t {
    split, partitioned_mpp, paired_queries, wide_paired_queries, shifted_queries, wide_shifted_queries, count
};

// Persistent batched M=2..8 speculative verify scratch & lazily cached reusable ICBs (Parts C & E).
struct SpecVerifyPlan {
    static constexpr std::uint32_t qsa_partitions = qsa_verify_partitions;
    static constexpr std::uint32_t lm_groups = 512;
    static constexpr std::uint32_t topk_groups = 256;
    static constexpr std::uint32_t idx_score_tgs = 64;

    struct BatchSlot {
        ReusableBatchHandle batch_b{};
        ReusableBatchHandle batch_b_long{};
        ReusableBatchHandle batch_b_sample{};
        ReusableBatchHandle batch_b_long_sample{};
        std::array<ReusableBatchHandle,2> early_context{};
        std::array<ReusableBatchHandle,2> after_context{};
        BufferSlice bound_engram{};
    };

    Arena arena;
    bool matrix_delta_verify = false;
    bool consistent_verify = false;
    BufferSlice step_state{}, dense_qsa_params{};
    BufferSlice qsa_union_keys{}, qsa_union_counts{};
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
    // Lazy Penalized Top-K scratch (allocated only when sampling.active()):
    BufferSlice topk_params{}, topk_partial_vals{}, topk_partial_ids{}, topk_partial_has_nan{};
    BufferSlice topk_out_vals{}, topk_out_ids{}, topk_out_has_nan{};
    BufferSlice dflash2_taps{};

    // Layer zero uses DeltaNet and shares its dispatches across QSA layouts.
    static constexpr std::size_t state_banks = 2;
    static constexpr auto path_count = static_cast<std::size_t>(SpecQsaPath::count);
    std::array<std::array<ReusableBatchHandle, state_banks>, max_spec_m - 1> batch_a{};
    std::array<std::array<BatchSlot, state_banks * path_count>, max_spec_m - 1> slots{};

    explicit SpecVerifyPlan(Metal4Runtime& rt) : arena(rt) {}
    ~SpecVerifyPlan() { release_batches(); }

    void ensure_topk_buffers() {
        if (topk_params.buffer.id) return;
        topk_params = arena.take(sizeof(LmHeadTopKParams), "Spec LmHeadTopKParams", true);
        topk_partial_vals = arena.elements(std::uint64_t{topk_groups} * max_spec_m * max_gpu_top_k);
        topk_partial_ids = arena.elements<std::uint32_t>(std::uint64_t{topk_groups} * max_spec_m * max_gpu_top_k);
        topk_partial_has_nan = arena.elements<std::uint32_t>(std::uint64_t{topk_groups} * max_spec_m);
        topk_out_vals = arena.elements(std::uint64_t{max_spec_m} * max_gpu_top_k);
        topk_out_ids = arena.elements<std::uint32_t>(std::uint64_t{max_spec_m} * max_gpu_top_k);
        topk_out_has_nan = arena.elements<std::uint32_t>(max_spec_m);
    }

    void release_batches() noexcept {
        for (auto& m_batches : batch_a) {
            for (auto& batch : m_batches) {
                if (batch.id) { try { arena.rt.release_reusable_batch(batch); } catch (...) {} batch = {}; }
            }
        }
        for (auto& m_slots : slots) {
            for (auto& s : m_slots) {
                for (auto* segment : {&s.early_context, &s.after_context}) {
                    for (auto& batch : *segment) {
                        if (batch.id) { try { arena.rt.release_reusable_batch(batch); } catch (...) {} batch = {}; }
                    }
                }
                if (s.batch_b_long_sample.id) { try { arena.rt.release_reusable_batch(s.batch_b_long_sample); } catch (...) {} s.batch_b_long_sample = {}; }
                if (s.batch_b_sample.id) { try { arena.rt.release_reusable_batch(s.batch_b_sample); } catch (...) {} s.batch_b_sample = {}; }
                if (s.batch_b_long.id) { try { arena.rt.release_reusable_batch(s.batch_b_long); } catch (...) {} s.batch_b_long = {}; }
                if (s.batch_b.id) { try { arena.rt.release_reusable_batch(s.batch_b); } catch (...) {} s.batch_b = {}; }
                s.bound_engram = {};
            }
        }
    }
};

DecodeStepState make_decode_step_state(std::uint32_t pos, std::uint32_t max_context, std::uint32_t query_tokens = 1);
inline constexpr Grid qsa_merge_group(std::uint32_t partitions) {
    return {partitions == 8 && head_dim == 256 ? head_dim / 4 : head_dim};
}

void encode_scatter_tap(Metal4Runtime& rt, const PipelineCache& pipes, BufferSlice mixed, BufferSlice taps,
                        std::uint32_t rows, std::uint32_t tap_idx);

void project_ane_ple(Metal4Runtime& rt, AnePle& projection, BufferSlice staged, DType format,
                     std::uint32_t rows, BufferSlice keys, BufferSlice values);
} // namespace qwen4::engine_detail
