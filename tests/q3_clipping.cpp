#include "../tools/q3_clipping.hpp"

#include <algorithm>
#include <iostream>
#include <random>
#include <tuple>

int main() {
    // Use the same wire precision and rounding rule as the Q3 packer. The
    // reference below evaluates all 64 source weights without a histogram.
    const auto encode = [](float scale, float bias, float s, float b) {
        s = static_cast<_Float16>(s);
        b = static_cast<_Float16>(b);
        std::array<unsigned, 16> codes{};
        for (unsigned j = 0; j < 16; ++j)
            if (s != 0)
                codes[j] = unsigned(std::clamp(std::round((j * scale + bias - b) / s), 0.f, 7.f));
        return std::tuple{s, b, codes};
    };
    std::mt19937 rng(42);
    double total = 0, optimized = 0;
    for (unsigned n = 0; n < 2048; ++n) {
        const float scale = n == 0 ? 0.f : n == 1 ? 1.e-10f : n % 2 ? -0.03125f : 0.046875f;
        const float bias = n == 1 ? 0.f : (int(n % 31) - 15) * 0.015625f;
        std::array<char, 32> packed{};
        std::array<unsigned, 64> q{};
        for (unsigned i = 0; i < q.size(); ++i) {
            q[i] = rng() % 16;
            packed[i / 2] |= q[i] << (4 * (i % 2));
        }
        const auto [a, z] = std::minmax_element(q.begin(), q.end());
        const float lo = (scale < 0 ? *z : *a) * scale + bias;
        const float hi = (scale < 0 ? *a : *z) * scale + bias;
        const auto fit = [&](float s, float b) { return encode(scale, bias, s, b); };
        const auto score = [&](float s, float b) {
            const auto [stored_s, stored_b, codes] = fit(s, b);
            double sum = 0;
            for (auto j : q) {
                const double error = double(j * scale + bias) - double(codes[j] * stored_s + stored_b);
                sum += error * error;
            }
            return sum;
        };
        const auto [s, b] = qwen4::packing::clipped_q3(packed.data(), scale, bias, lo, hi, fit);
        const double original = score((hi - lo) / 7, lo);
        const double chosen = score(s, b);
        if (!std::isfinite(chosen) || chosen > original) return 1;
        for (unsigned i = 1; i < 16; ++i) {
            const float trim = (hi - lo) * (float(i) / 150);
            if (chosen > score((hi - lo - 2 * trim) / 7, lo + trim)) return 1;
        }
        total += original;
        optimized += chosen;
    }
    std::cout << "Q3 groups 2048, squared error " << total << " -> " << optimized << '\n';
    return optimized < total ? 0 : 1;
}
