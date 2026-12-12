#pragma once
#include <string_view>
namespace qwen4::engine_detail {
using namespace std::string_view_literals;
inline constexpr auto idx_score = "qsa_indexer_score_kernel"sv;
inline constexpr auto idx_bounds = "qsa_indexer_query_bounds_kernel"sv;
inline constexpr auto index_kernel = "qsa_indexer_topk_kernel"sv;
inline constexpr auto lm_q4 = "lm_head_q4_kernel"sv;
inline constexpr auto mm_half = "mpp_matmul2d_half_kernel"sv;
inline constexpr auto mm_int4 = "mpp_matmul2d_int4_kernel"sv;
} // namespace qwen4::engine_detail
