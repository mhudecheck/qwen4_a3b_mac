// CPU-only BF16 -> Q4M5 conversion. One call handles at most one expert plane.
// Keep the original bfloat16 values as the regression target through every pass.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#if defined(__aarch64__) && !defined(BF16_GSQ_SCALAR)
#include <arm_neon.h>
#endif

namespace {
#if defined(__aarch64__) && !defined(BF16_GSQ_SCALAR)
constexpr unsigned candidate_count = 1 + 7 + 24; // RTN, symmetric and asymmetric clips

// Each SIMD lane scores a distinct clipping candidate. Keep the FP64
// reduction in original channel order and break ties by candidate index.
unsigned q3_clipping(const float* w, const float* h, const float* slopes, const float* offsets) {
    double scores[candidate_count];
    constexpr unsigned vectors = 4;
    static_assert(candidate_count % (4 * vectors) == 0);
    for (unsigned base = 0; base < candidate_count; base += 4 * vectors) {
        float32x4_t s[vectors], b[vectors], divisor[vectors];
        float64x2_t lo[vectors]{}, hi[vectors]{};
        #pragma clang loop unroll(full)
        for (unsigned n = 0; n < vectors; ++n) {
            s[n] = vld1q_f32(slopes + base + 4 * n);
            b[n] = vld1q_f32(offsets + base + 4 * n);
            // A stored zero scale always reconstructs the bias.
            divisor[n] = vbslq_f32(vceqzq_f32(s[n]), vdupq_n_f32(1.f), s[n]);
        }
        for (unsigned j = 0; j < 64; ++j) {
            const auto weight = vdupq_n_f32(w[j]);
            const auto x = vdupq_n_f64(w[j]);
            const auto mass = vdupq_n_f64(h[j]);
            #pragma clang loop unroll(full)
            for (unsigned n = 0; n < vectors; ++n) {
                const auto value = vdivq_f32(vsubq_f32(weight, b[n]), divisor[n]);
                // Saturating round-to-nearest, ties away from zero, just as in trial().
                const auto q = vcvtq_f32_u32(vminq_u32(vcvtaq_u32_f32(value), vdupq_n_u32(7u)));
                const auto fit = vaddq_f32(vmulq_f32(q, s[n]), b[n]);
                const auto a = vsubq_f64(x, vcvt_f64_f32(vget_low_f32(fit)));
                const auto c = vsubq_f64(x, vcvt_high_f64_f32(fit));
                lo[n] = vaddq_f64(lo[n], vmulq_f64(vmulq_f64(mass, a), a));
                hi[n] = vaddq_f64(hi[n], vmulq_f64(vmulq_f64(mass, c), c));
            }
        }
        #pragma clang loop unroll(full)
        for (unsigned n = 0; n < vectors; ++n) {
            vst1q_f64(scores + base + 4 * n, lo[n]);
            vst1q_f64(scores + base + 4 * n + 2, hi[n]);
        }
    }
    return std::min_element(scores, scores + candidate_count) - scores;
}
#endif

template<unsigned Bits>
bool group(const float* w, const float* h, std::uint8_t* payload, std::uint8_t* meta) {
    constexpr unsigned width = Bits == 4 ? 128 : 64;
    constexpr float top = (1u << Bits) - 1;
    std::array<std::uint8_t, width> best{}, q{};
    double mass = 0, mean = 0;
    float lo = w[0], hi = w[0];
    for (unsigned j = 0; j < width; ++j) {
        if (!std::isfinite(w[j]) || std::abs(w[j]) > 65504.f || !std::isfinite(h[j]) || h[j] < 0)
            return false;
        mass += h[j];
        mean += double(h[j]) * w[j];
        lo = std::min(lo, w[j]);
        hi = std::max(hi, w[j]);
    }
    if (!(mass > 0)) return false;
    mean /= mass;
    double error = std::numeric_limits<double>::infinity();
    _Float16 params[2]{};
    const auto trial = [&](double slope, double offset) {
        const _Float16 scale = std::clamp(slope, 0., 65504.);
        const _Float16 bias = std::clamp(offset, -65504., 65504.);
        const float s = scale, b = bias;
        double score = 0;
        for (unsigned j = 0; j < width; ++j) {
            const float code = s == 0 ? 0 : std::clamp(std::round((w[j] - b) / s), 0.f, top);
            q[j] = static_cast<std::uint8_t>(code);
            const double delta = double(w[j]) - (code * s + b);
            score += h[j] * delta * delta;
        }
        if (score >= error) return false;
        error = score;
        params[0] = scale;
        params[1] = bias;
        best = q;
        return true;
    };
    // Include min/max RTN and evaluate the stored FP16 parameters. The
    // coordinate updates below can never increase the weighted objective.
    const float span = hi - lo;
    const auto candidates = [&](auto&& score) {
        score(span / top, lo);
        const float radius = std::max(std::abs(lo), std::abs(hi));
        for (float ratio : {1.f, .95f, .9f, .85f, .8f, .75f, .7f})
            score(2 * ratio * radius / top, -ratio * radius);
        for (unsigned left = 0; left <= 4; ++left)
            for (unsigned right = 0; right <= 4; ++right)
                if (left || right) score(span * (1. - .04 * (left + right)) / top, lo + .04 * span * left);
    };
#if defined(__aarch64__) && !defined(BF16_GSQ_SCALAR)
    if constexpr (Bits == 3) {
        float slopes[candidate_count], offsets[candidate_count];
        unsigned i = 0;
        candidates([&](double slope, double offset) {
            const unsigned slot = i++;
            if (slot >= candidate_count) return;
            slopes[slot] = static_cast<_Float16>(std::clamp(slope, 0., 65504.));
            offsets[slot] = static_cast<_Float16>(std::clamp(offset, -65504., 65504.));
        });
        if (i != candidate_count) return false;
        const unsigned winner = q3_clipping(w, h, slopes, offsets);
        trial(slopes[winner], offsets[winner]);
    } else
#endif
    {
        candidates([&](double slope, double offset) {
            if (error > 0) trial(slope, offset);
        });
    }
    for (unsigned iter = 0; iter < 6 && error > 0; ++iter) {
        double mq = 0;
        for (unsigned j = 0; j < width; ++j) mq += double(h[j]) * best[j];
        mq /= mass;
        double var = 0, cov = 0;
        for (unsigned j = 0; j < width; ++j) {
            const double dq = best[j] - mq;
            var += h[j] * dq * dq;
            cov += h[j] * dq * (w[j] - mean);
        }
        const double slope = static_cast<_Float16>(var > 0 ? std::clamp(cov / var, 0., 65504.) : 0.);
        if (!trial(slope, mean - slope * mq)) break;
    }
    std::memcpy(meta, params, 4);
    for (unsigned j = 0; j < width; j += 8) {
        std::uint32_t word = 0;
        for (unsigned k = 0; k < 8; ++k) word |= std::uint32_t(best[j + k]) << (Bits * k);
        std::memcpy(payload + (j / 8) * Bits, &word, Bits);
    }
    return true;
}

template<unsigned Bits>
bool pack(const std::uint16_t* src, const float* h, std::uint8_t* out,
          unsigned rows, unsigned cols, bool gate_up) {
    constexpr unsigned width = Bits == 4 ? 128 : 64;
    const unsigned stride = cols * Bits / 8 + 4 * (cols / width);
    for (unsigned i = 0; i < rows; ++i) {
        const unsigned row = gate_up ? (i % (rows / 2)) * 2 + i / (rows / 2) : i;
        auto* dst = out + std::size_t(row) * stride;
        for (unsigned j = 0; j < cols; j += width) {
            float w[width];
            for (unsigned k = 0; k < width; ++k)
                w[k] = std::bit_cast<float>(std::uint32_t(src[k]) << 16);
            src += width;
            auto* meta = dst + (Bits == 3 ? (j / width) * 28 : cols * Bits / 8 + (j / width) * 4);
            auto* codes = Bits == 3 ? meta + 4 : dst + j * Bits / 8;
            if (!group<Bits>(w, h + j, codes, meta)) return false;
        }
    }
    return true;
}
} // namespace

extern "C" bool pack_bf16_gsq(const std::uint16_t* src, const float* h, std::uint8_t* out,
                              unsigned rows, unsigned cols, unsigned bits, bool gate_up) {
    static_assert(std::endian::native == std::endian::little && sizeof(_Float16) == 2);
    if (!rows || !cols || (gate_up && rows % 2) || cols % (bits == 4 ? 128 : 64)) return false;
    switch (bits) {
        case 2: return pack<2>(src, h, out, rows, cols, gate_up);
        case 3: return pack<3>(src, h, out, rows, cols, gate_up);
        case 4: return pack<4>(src, h, out, rows, cols, gate_up);
        default: return false;
    }
}
