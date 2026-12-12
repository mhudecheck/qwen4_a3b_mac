#pragma once
#include "engine_dimensions.hpp"

namespace qwen4::engine_detail {
// HC down folds a half-precision 1+norm into its Q4-decoded weights. Pack the
// same factors in [stream,1024-channel tile,word,half,lane,4] order. HC up
// still needs the original norm for its FP32 addition.
inline void pack_hc_down_norm(const Half* norm, Half* packed) {
    static_assert(S == 4 && H == 2048);
    for (std::uint32_t v = 0; v < SH / 4u; ++v) {
        const auto index = packed_projection_index(0u, 1u, v);
        for (std::uint32_t d = 0; d < 4u; ++d)
            packed[index * 4u + d] = Half(1.0f + float(norm[v * 4u + d]));
    }
}
} // namespace qwen4::engine_detail
