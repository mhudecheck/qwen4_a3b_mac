#pragma once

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
