#pragma once
#include "fixtures.hpp"
#include "comparison.hpp"
namespace qwen4::verify_detail {
using namespace std::string_view_literals;
inline constexpr auto idx_score = "qsa_indexer_score_kernel"sv;
inline constexpr auto idx_bounds = "qsa_indexer_query_bounds_kernel"sv;
inline constexpr auto index_kernel = "qsa_indexer_topk_kernel"sv;
inline constexpr auto lm_q4 = "lm_head_q4_kernel"sv;
void verify_idx_ranking(metal4::Metal4Runtime &, VerifyRun &, gpu_detail::Random &);
void verify_lm_q4(metal4::Metal4Runtime &, VerifyRun &, gpu_detail::Random &);
} // namespace qwen4::verify_detail
