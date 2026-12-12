#pragma once

#include <arm_neon.h>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>

namespace qwen4::packing {

// The same search applies to Q4 histograms and to individual rotated weights.
template<unsigned MaxCode, class Score>
std::pair<float, float> clipped_range(float lo, float hi, Score score) {
#pragma clang fp contract(off)
    double best_error = std::numeric_limits<double>::infinity();
    std::pair<float, float> best{(hi - lo) / float(MaxCode), lo};
    // Try the original range first. Retain its wire bytes on any tie.
    for (int step = 0; step < 16; ++step) {
        const float trim = (hi - lo) * (float(step) / 150.0f);
        const float candidate_scale = (hi - lo - 2.0f * trim) / float(MaxCode);
        const float candidate_bias = lo + trim;
        const double error = score(candidate_scale, candidate_bias);
        if (error < best_error) {
            best_error = error;
            best = {candidate_scale, candidate_bias};
        }
        if (error == 0) break;
    }
    return best;
}

// A Q4 group has only 16 distinct source values. Score the actual stored
// FP16 pair against the histogram, using the encoder's own code table.
template<unsigned MaxCode, class Encode>
std::pair<float, float> clipped_histogram(const char* packed, float scale, float bias,
                                          float lo, float hi, Encode& encode) {
    std::array<unsigned, 16> freq{};
    for (unsigned i = 0; i < 32; ++i) {
        const auto byte = static_cast<std::uint8_t>(packed[i]);
        ++freq[byte & 15];
        ++freq[byte >> 4];
    }
    return clipped_range<MaxCode>(lo, hi, [&](float candidate_scale, float candidate_bias) {
#pragma clang fp contract(off)
        const auto [s, b, codes] = encode(candidate_scale, candidate_bias);
        double error = 0.0;
        for (unsigned q = 0; q < freq.size(); ++q) {
            if (freq[q] == 0) continue;
            const double diff = double(q * scale + bias) - double(codes[q] * s + b);
            error += freq[q] * diff * diff;
        }
        return error;
    });
}

template<class Encode>
std::pair<float, float> clipped_q3(const char* packed, float scale, float bias,
                                   float lo, float hi, Encode encode) {
    return clipped_histogram<7>(packed, scale, bias, lo, hi, encode);
}

template<class Encode>
std::pair<float, float> clipped_q2(const char* packed, float scale, float bias,
                                   float lo, float hi, Encode encode) {
    return clipped_histogram<3>(packed, scale, bias, lo, hi, encode);
}

// The normalized Walsh-Hadamard transform produces arbitrary floats.
// Score one clipping trial without writing out the quantized group. The
// four-lane round-to-nearest-away matches the scalar encoder. Accumulate
// errors in the original order to preserve ties and the exact wire bytes.
template<unsigned MaxCode, unsigned Group>
inline double rotated_group_error(const float* row, float s, float b) {
#pragma clang fp contract(off)
    static_assert(Group % 4 == 0);
    const auto step = vdupq_n_f32(s == 0 ? 1.f : s);
    const auto offset = vdupq_n_f32(b);
    double error = 0;
    for (unsigned i = 0; i < Group; i += 4) {
        const auto x = vld1q_f32(row + i);
        const auto q = vcvtaq_u32_f32(vdivq_f32(vsubq_f32(x, offset), step));
        const auto clamped = vcvtq_f32_u32(vminq_u32(q, vdupq_n_u32(MaxCode)));
        const auto decoded = vaddq_f32(vmulq_n_f32(clamped, s), offset);
        const auto lo = vsubq_f64(vcvt_f64_f32(vget_low_f32(x)), vcvt_f64_f32(vget_low_f32(decoded)));
        const auto hi = vsubq_f64(vcvt_high_f64_f32(x), vcvt_high_f64_f32(decoded));
        const auto lo2 = vmulq_f64(lo, lo), hi2 = vmulq_f64(hi, hi);
        error += lo2[0];
        error += lo2[1];
        error += hi2[0];
        error += hi2[1];
    }
    return error;
}

// Four consecutive bytes make one LSB-first word on the wire.
inline void pack_q2_group(char* dst, const std::uint8_t* codes) {
    for (unsigned i = 0; i < 64; i += 4)
        dst[i / 4] = static_cast<char>(codes[i] | (codes[i + 1] << 2) |
                                      (codes[i + 2] << 4) | (codes[i + 3] << 6));
}

inline void fwht_512_normalized_inplace(float* x) {
#pragma clang fp contract(off)
    for (unsigned h = 1; h < 512; h *= 2) {
        for (unsigned i = 0; i < 512; i += 2 * h) {
            for (unsigned j = i; j < i + h; ++j) {
                const float a = x[j], b = x[j + h];
                x[j] = a + b;
                x[j + h] = a - b;
            }
        }
    }
    const float scale = 1.0f / std::sqrt(512.0f);
    for (unsigned i = 0; i < 512; ++i) x[i] *= scale;
}
} // namespace qwen4::packing
