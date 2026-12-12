#pragma once
#include "../shared_kernels.hpp"
#include "fixtures.hpp"
#include "comparison.hpp"
namespace qwen4::verify_detail {
using engine_detail::idx_score, engine_detail::idx_bounds, engine_detail::index_kernel, engine_detail::lm_q4;
void verify_idx_ranking(metal4::Metal4Runtime &, VerifyRun &, gpu_detail::Random &);
void verify_lm_q4(metal4::Metal4Runtime &, VerifyRun &, gpu_detail::Random &);
} // namespace qwen4::verify_detail
