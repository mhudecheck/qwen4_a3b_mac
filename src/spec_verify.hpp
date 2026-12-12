#pragma once
#include "engine_plans.hpp"

namespace qwen4::engine_detail {
// Batched target verification for two to eight rows using reusable Metal commands.

void encode_spec_batch_a(Metal4Runtime& rt, const ModelCache& model_cache, const Sequence& seq,
                         const SpecVerifyPlan& plan, std::uint32_t M, std::uint32_t state_bank,
                         bool norm_topk, bool interleaved_gate_up);

void encode_spec_batch_b(Metal4Runtime& rt, const ModelCache& model_cache, const Sequence& seq,
                         const SpecVerifyPlan& plan, BufferSlice engram_staged, DType engram_row_format,
                         std::uint32_t M, std::uint32_t state_bank, std::uint32_t max_context,
                         bool norm_topk, bool interleaved_gate_up, bool include_qsa_topk, bool q4_kv,
                         SpecQsaPath path, bool capture_dflash2, BufferSlice token_seen = {},
                         std::uint32_t first_layer = 1u, std::uint32_t end_layer = num_hidden_layers);

// Use encode_spec_rollback when appending MTP sync to the same command buffer.
// Otherwise submit_spec_rollback replays the sequence's cached rollback commands.
void encode_spec_rollback(Metal4Runtime& rt, const ModelCache& model_cache, const Sequence& seq,
                          const SpecVerifyPlan& plan, std::uint32_t state_bank, std::uint32_t committed);
Submission submit_spec_rollback(Metal4Runtime& rt, const ModelCache& model_cache, const Sequence& seq,
                                SpecVerifyPlan& plan, std::uint32_t state_bank, std::uint32_t committed);
} // namespace qwen4::engine_detail
