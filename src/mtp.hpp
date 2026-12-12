#pragma once
#include "engine_plans.hpp"

namespace qwen4::engine_detail {
// Part C: Encode reusable 1-layer Qwen4 MTP draft step (M=1, with lossless shortlist or full 248K LM head).
void encode_mtp_draft_step(Metal4Runtime& rt, const ModelCache& model_cache, const MtpCache& mtp,
                           const Sequence& seq, const MtpPlan& plan, std::uint32_t max_context,
                           std::uint32_t shortlist_len, bool include_topk, bool q4_kv,
                           BufferSlice token_seen = {});

// Part C: Exact MTP KV-only catchup chunk (m in 1..5 tokens starting at start_pos).
// Populates seq.mtp_qsa keys/values/raw_keys/group_keys without running MoE or LM head.
void encode_mtp_kv_sync_chunk(Metal4Runtime& rt, const PipelineCache& pipes, const MtpCache& mtp,
                              const Sequence& seq, const MtpPlan& plan, BufferSlice embed_chunk,
                              BufferSlice h_chunk, std::uint32_t m, std::uint32_t start_pos,
                              std::uint32_t max_context, bool q4_kv, bool barrier_after);
} // namespace qwen4::engine_detail
