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

// Part C: Zero-barrier rollback across all 30 DeltaNet layers, 10 QSA layers, and PLE (called iff committed < M).
void encode_spec_rollback(Metal4Runtime& rt, const ModelCache& model_cache, const Sequence& seq,
                          std::uint32_t pre_pos, std::uint32_t M, std::uint32_t committed,
                          std::uint32_t max_context, std::uint32_t state_bank);
} // namespace qwen4::engine_detail
