#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>

namespace qwen4::packing {

// A Q4 group has only 16 distinct source values. Score the actual stored
// FP16 pair against the histogram, using the encoder's own Q3 code table.
template<class Encode>
std::pair<float, float> clipped_q3(const char* packed, float scale, float bias,
                                   float lo, float hi, Encode encode) {
#pragma clang fp contract(off)
    std::array<unsigned, 16> freq{};
    for (unsigned i = 0; i < 32; ++i) {
        const auto byte = static_cast<std::uint8_t>(packed[i]);
        ++freq[byte & 15];
        ++freq[byte >> 4];
    }
    double best_error = std::numeric_limits<double>::infinity();
    std::pair<float, float> best{(hi - lo) / 7.0f, lo};
    // Try the original range first. Retain its wire bytes on any tie.
    for (int step = 0; step < 16; ++step) {
        const float trim = (hi - lo) * (float(step) / 150.0f);
        const float candidate_scale = (hi - lo - 2.0f * trim) / 7.0f;
        const float candidate_bias = lo + trim;
        const auto [s, b, codes] = encode(candidate_scale, candidate_bias);
        double error = 0.0;
        for (unsigned q = 0; q < freq.size(); ++q) {
            if (freq[q] == 0) continue;
            const double diff = double(q * scale + bias) - double(codes[q] * s + b);
            error += freq[q] * diff * diff;
        }
        if (error < best_error) {
            best_error = error;
            best = {candidate_scale, candidate_bias};
        }
        if (error == 0) break;
    }
    return best;
}
} // namespace qwen4::packing
