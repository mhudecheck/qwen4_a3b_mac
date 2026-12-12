#pragma once
#include "gpu_support.hpp"
#include <bit>
#include <string_view>

namespace qwen4::engine_detail {
using namespace config;
using namespace gpu_detail;
using namespace metal4;
using namespace shader;
using namespace std::string_view_literals;
using format::DType;
using Half = _Float16;
using Clock = std::chrono::steady_clock;
static_assert(sizeof(Half) == 2 && std::endian::native == std::endian::little);

inline constexpr auto H = hidden_size, S = hc_count, R = hc_lowrank, SH = hc_hidden_size;
inline constexpr auto E = num_experts, I = moe_intermediate_size, SI = shared_expert_intermediate_size;
inline constexpr auto Q = qsa_query_dim, KV = qsa_kv_dim, V = vocab_size;
inline constexpr auto DQKV = linear_qkv_dim, DV = linear_value_dim, DH = linear_num_value_heads;
inline constexpr auto DKD = linear_key_head_dim, DVD = linear_value_head_dim;
inline constexpr auto C = linear_conv_kernel_dim;
inline constexpr auto page_bytes_per_token = ngram_heads * format::engram_page_bytes;
inline constexpr auto mixer = hf_keys::mixer_prefix;
inline constexpr std::uint32_t TopK = num_experts_per_tok;
inline constexpr std::uint32_t max_spec_m = 8;
inline constexpr std::uint32_t max_spec_unique_experts = TopK * max_spec_m; // 64
} // namespace qwen4::engine_detail
