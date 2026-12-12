#pragma once
#include "engine_plans.hpp"

namespace qwen4::engine_detail {
// Part E: DFlash2 5-layer parallel block-drafting & sliding-window KV fill encoders.
void encode_df2_linear(Metal4Runtime& rt, const PipelineCache& pipes, bool is_q4,
                       std::uint32_t m, std::uint32_t n, std::uint32_t k,
                       BufferSlice in_s, BufferSlice w_s, BufferSlice out_s, bool barrier = true);

void encode_dflash2_prefill_kv_chunk(Metal4Runtime& rt, const PipelineCache& pipes, const DFlash2Cache& df2,
                                     const Sequence& seq, BufferSlice taps_in, BufferSlice target_proj,
                                     BufferSlice k_ctx, BufferSlice v_ctx, std::uint32_t C,
                                     std::uint32_t ctx_start_pos, bool barrier_after);

// The ANE emits raw K/V. Keep K normalization, absolute RoPE positions and ring layout
// identical across backends by using the same Metal kernel as the all-Metal path.
void encode_dflash2_projected_kv(Metal4Runtime& rt, const PipelineCache& pipes, const DFlash2Cache& df2,
                                 const Sequence& seq, BufferSlice packed, std::uint32_t projected_rows,
                                 std::uint32_t rows, std::uint32_t pos, bool barrier_after);

void encode_dflash2_draft_step(Metal4Runtime& rt, const ModelCache& model_cache, const DFlash2Cache& df2,
                               const Sequence& seq, const DFlash2Plan& plan, BufferSlice ctx_taps,
                               std::uint32_t C, std::uint32_t Llen, std::uint32_t ctx_start_pos,
                               std::uint32_t shortlist_len, bool use_screen = false);

Submission submit_dflash2_draft(Metal4Runtime& rt, const ModelCache& model_cache, const DFlash2Cache& df2,
                                 const Sequence& seq, DFlash2Plan& plan, std::uint32_t rows,
                                 std::uint32_t projected_rows, std::uint32_t length,
                                 std::uint32_t start, bool screen);
} // namespace qwen4::engine_detail
