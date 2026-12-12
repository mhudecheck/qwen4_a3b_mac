#pragma once

#include "dflash_shape.hpp"

#include <arm_neon.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace qwen4 {
class DirectCodebook {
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
    DirectCodebook() = default;
    DirectCodebook(const Half* source, std::size_t capacity) : source_(source), cache_(capacity) {}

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

namespace qwen4 {
class SelectorCodebook {
    static constexpr auto rank = dflash_shape::dflash2_selector_rank;
    static constexpr auto width = dflash_shape::dflash2_selector_top_k;
    using Half = _Float16;
    static constexpr unsigned ways = 4;
    struct alignas(32) Set {
        std::array<std::uint32_t, ways> tags{~0u, ~0u, ~0u, ~0u};
        std::array<std::uint32_t, ways> last{};
    };
    const Half* source_ = nullptr;
    std::vector<Set> sets_;
    std::vector<std::array<Half, rank>> cache_;
    std::uint32_t clock_ = 0;

    // The four tags and ages fit in a single cache line. Keep the payloads
    // separate so replacing a row only copies its 512 bytes of FP16 values.
    const Half* lookup(std::uint32_t token, const std::uint32_t*& tag) {
        const auto index = token % sets_.size();
        auto& set = sets_[index];
        const auto match = vceqq_u32(vld1q_u32(set.tags.data()), vdupq_n_u32(token));
        // A zero result means a miss. Otherwise the lane is encoded as 1..4.
        constexpr uint32x4_t lanes{1, 2, 3, 4};
        auto way = vmaxvq_u32(vandq_u32(match, lanes)) - 1;
        if (way >= ways) {
            const auto age = vsubq_u32(vdupq_n_u32(clock_), vld1q_u32(set.last.data()));
            const auto oldest = vceqq_u32(age, vdupq_n_u32(vmaxvq_u32(age)));
            way = vmaxvq_u32(vandq_u32(oldest, lanes)) - 1;
            auto& dst = cache_[index * ways + way];
            std::memcpy(dst.data(), source(token), sizeof(dst));
            set.tags[way] = token;
        }
        set.last[way] = ++clock_;
        tag = &set.tags[way];
        return cache_[index * ways + way].data();
    }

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
    SelectorCodebook(const Half* source, std::size_t capacity)
        : source_(source), sets_(capacity / ways), cache_(sets_.size() * ways) {}

    const Half* row(std::uint32_t token) {
        const std::uint32_t* tag = nullptr;
        return sets_.empty() ? source(token) : lookup(token, tag);
    }

    // One lane per candidate. Transpose four half rows before conversion to
    // preserve the original multiply, add and rounding order in each dot.
    std::array<float, width> dots(const float* query, const std::uint32_t* ids) {
        static_assert(width == 16 && rank % 4 == 0);
        const Half* rows[width];
        if (sets_.empty()) {
            for (unsigned k = 0; k < width; ++k)
                rows[k] = ids[k] < config::vocab_size ? source(ids[k]) : source_;
        } else {
            const std::uint32_t* tags[width]{};
            for (unsigned k = 0; k < width; ++k)
                rows[k] = ids[k] < config::vocab_size ? lookup(ids[k], tags[k]) : source_;
            // A later lookup may evict an earlier candidate in the same set.
            for (unsigned k = 0; k < width; ++k)
                if (ids[k] < config::vocab_size && *tags[k] != ids[k]) rows[k] = source(ids[k]);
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

namespace qwen4::engine_detail {
// Keep the original double-precision softmax and summation order. Rounding
// the mass even once to float can change the verifier width near a cutoff.
inline bool dflash2_cut_row(const float* begin, std::uint32_t row, float threshold, double& confidence) {
    const auto end = begin + dflash_shape::dflash2_selector_top_k;
    const float best = *std::max_element(begin, end);
    double mass = 0.0;
    for (auto score = begin; score != end; ++score) mass += std::exp(double(*score) - best);
    confidence /= mass;
    return row > 0 && confidence < threshold;
}

inline std::uint32_t dflash2_prefix_length(const float* scores, std::uint32_t count, float threshold) {
    double confidence = 1.0;
    for (std::uint32_t row = 0; row < count; ++row)
        if (dflash2_cut_row(scores + row * dflash_shape::dflash2_selector_top_k, row, threshold, confidence))
            return row;
    return count;
}

// Greedy selection has no RNG or sampling state. Once a row fails the
// confidence test, neither its token nor later scores are needed.
inline std::uint32_t dflash2_cpu_candidate_select(
        SelectorCodebook& pred_cb, SelectorCodebook& succ_cb, const float* proj_h,
        const float* unary, const std::uint32_t* cand_ids, std::uint32_t anchor_id,
        std::uint32_t k_drafts, std::uint32_t* out_path, float* out_scores = nullptr,
        float threshold = 0.0f) {
    constexpr auto R = dflash_shape::dflash2_selector_rank, Top = dflash_shape::dflash2_selector_top_k;
    double confidence = 1.0;
    std::uint32_t pred = anchor_id;
    float query[R], scratch[Top];
    for (std::uint32_t pos = 0; pos < k_drafts; ++pos) {
        if (pred >= config::vocab_size) throw std::runtime_error("invalid DFlash2 predecessor");
        const auto* p_row = pred_cb.row(pred);
        const float* h_row = proj_h + std::uint64_t{pos} * R;
        for (std::uint32_t r = 0; r < R; ++r) query[r] = static_cast<float>(p_row[r]) * h_row[r];
        const auto* ids = cand_ids + pos * Top;
        const auto dots = succ_cb.dots(query, ids);
        auto* scores = out_scores ? out_scores + pos * Top : scratch;
        float best_sc = -std::numeric_limits<float>::infinity();
        std::uint32_t best_k = 0;
        for (std::uint32_t k = 0; k < Top; ++k) {
            const float sc = ids[k] < config::vocab_size ? unary[pos * Top + k] + dots[k]
                                                         : -std::numeric_limits<float>::infinity();
            scores[k] = sc;
            if (sc > best_sc) {
                best_sc = sc;
                best_k = k;
            }
        }
        if (threshold > 0.0f && dflash2_cut_row(scores, pos, threshold, confidence)) return pos;
        pred = ids[best_k];
        out_path[pos] = pred;
    }
    return k_drafts;
}
} // namespace qwen4::engine_detail
