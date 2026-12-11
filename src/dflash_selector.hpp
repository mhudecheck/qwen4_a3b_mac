#pragma once

#include "dflash_shape.hpp"

#include <arm_neon.h>
#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

namespace qwen4 {
class SelectorCodebook {
    static constexpr auto rank = dflash_shape::dflash2_selector_rank;
    static constexpr auto width = dflash_shape::dflash2_selector_top_k;
    using Half = _Float16;
    struct Entry {
        std::uint32_t token = ~0u;
        std::array<Half, rank> values;
    };
    const Half* source_ = nullptr;
    std::vector<Entry> cache_;

    const Half* source(std::uint32_t token) const {
        return source_ + std::size_t{token} * rank;
    }

    static uint16x4_t load4(const Half* src) {
        uint16x4_t v;
        std::memcpy(&v, src, sizeof(v));
        return v;
    }

public:
    SelectorCodebook() = default;
    SelectorCodebook(const Half* source, std::size_t capacity) : source_(source), cache_(capacity) {}

    const Half* row(std::uint32_t token) {
        if (cache_.empty()) return source(token);
        auto& entry = cache_[token % cache_.size()];
        if (entry.token != token) {
            std::memcpy(entry.values.data(), source(token), sizeof(entry.values));
            entry.token = token;
        }
        return entry.values.data();
    }

    // One lane per candidate. Transpose four half rows before conversion to
    // preserve the original multiply, add and rounding order in each dot.
    std::array<float, width> dots(const float* query, const std::uint32_t* ids) {
        static_assert(width == 16 && rank % 4 == 0);
        const Half* rows[width];
        for (unsigned k = 0; k < width; ++k) {
            if (k + 1 < width && ids[k + 1] < config::vocab_size) {
                const auto next = ids[k + 1];
                if (cache_.empty() || cache_[next % cache_.size()].token != next)
                    __builtin_prefetch(source(next));
            }
            rows[k] = ids[k] < config::vocab_size ? row(ids[k]) : source_;
        }
        // Later lookups can evict earlier candidates from the same cache slot.
        if (!cache_.empty()) {
            for (unsigned k = 0; k < width; ++k)
                if (ids[k] < config::vocab_size && cache_[ids[k] % cache_.size()].token != ids[k])
                    rows[k] = source(ids[k]);
        }
        float32x4_t sum[4]{};
        for (unsigned r = 0; r < rank; r += 4) {
            const auto q = vld1q_f32(query + r);
            #pragma clang loop unroll(full)
            for (unsigned g = 0; g < 4; ++g) {
                const auto* tile = rows + 4 * g;
                const auto ab = vtrn_u16(load4(tile[0] + r), load4(tile[1] + r));
                const auto cd = vtrn_u16(load4(tile[2] + r), load4(tile[3] + r));
                const auto even = vtrn_u32(vreinterpret_u32_u16(ab.val[0]), vreinterpret_u32_u16(cd.val[0]));
                const auto odd = vtrn_u32(vreinterpret_u32_u16(ab.val[1]), vreinterpret_u32_u16(cd.val[1]));
                const auto convert = [](uint32x2_t v) { return vcvt_f32_f16(vreinterpret_f16_u32(v)); };
                sum[g] = vaddq_f32(sum[g], vmulq_laneq_f32(convert(even.val[0]), q, 0));
                sum[g] = vaddq_f32(sum[g], vmulq_laneq_f32(convert(odd.val[0]), q, 1));
                sum[g] = vaddq_f32(sum[g], vmulq_laneq_f32(convert(even.val[1]), q, 2));
                sum[g] = vaddq_f32(sum[g], vmulq_laneq_f32(convert(odd.val[1]), q, 3));
            }
        }
        std::array<float, width> result;
        for (unsigned g = 0; g < 4; ++g) vst1q_f32(result.data() + 4 * g, sum[g]);
        return result;
    }
};
} // namespace qwen4
