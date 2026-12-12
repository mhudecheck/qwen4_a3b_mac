#include "../tools/q3_clipping.hpp"
#include "../include/qwen4/config.hpp"

#include <algorithm>
#include <bit>
#include <cstring>
#include <iostream>
#include <random>
#include <tuple>

namespace {
template<unsigned MaxCode, unsigned Group>
bool test_rotated_score() {
#pragma clang fp contract(off)
    std::mt19937 rng(17 + MaxCode);
    std::array<float, Group> row;
    for (unsigned trial = 0; trial < 1024; ++trial) {
        const float s = static_cast<_Float16>(trial == 0 ? 0.f : trial == 1 ? 1.e-7f : (rng() % 256 + 1) / 8192.f);
        const float b = static_cast<_Float16>((int(rng() % 128) - 64) / 512.f);
        double scalar = 0;
        for (unsigned i = 0; i < Group; ++i) {
            // Include half-integer ties, both saturation directions and a zero scale.
            row[i] = i < 16 ? b + (float(i) + .5f) * s : (int(rng() % 4096) - 2048) / 4096.f;
            const float q = s == 0 ? 0.f : std::clamp(std::round((row[i] - b) / s), 0.f, float(MaxCode));
            const double diff = double(row[i]) - double(q * s + b);
            scalar += diff * diff;
        }
        if (qwen4::packing::rotated_group_error<MaxCode, Group>(row.data(), s, b) != scalar) return false;
    }
    return true;
}

bool test_q2_clipping() {
    std::mt19937 rng(73);
    double total = 0, optimized = 0;
    for (unsigned n = 0; n < 1024; ++n) {
        // Two outliers and a central cluster. Include reversed, constant and
        // underflowing source ranges (all candidates tie after FP16 rounding).
        const float scale = n == 0 ? 0.f : n == 1 ? 1.e-10f : n % 2 ? -.03125f : .046875f;
        const float bias = n == 1 ? 0.f : (int(n % 31) - 15) * .015625f;
        std::array<unsigned, 64> q{0, 15};
        for (unsigned i = 2; i < q.size(); ++i) q[i] = 5 + rng() % 6;
        std::array<char, 32> packed{};
        for (unsigned i = 0; i < q.size(); ++i) packed[i / 2] |= q[i] << (4 * (i % 2));
        const float lo = std::min(bias, 15 * scale + bias), hi = std::max(bias, 15 * scale + bias);
        const auto encode = [&](float s, float b) {
            s = static_cast<_Float16>(s);
            b = static_cast<_Float16>(b);
            std::array<unsigned, 16> codes{};
            if (s != 0) for (unsigned i = 0; i < codes.size(); ++i)
                codes[i] = unsigned(std::clamp(std::round((i * scale + bias - b) / s), 0.f, 3.f));
            return std::tuple{s, b, codes};
        };
        const auto score = [&](float s, float b) {
            const auto [stored_s, stored_b, codes] = encode(s, b);
            double sum = 0;
            for (auto j : q) {
                const double diff = double(j * scale + bias) - double(codes[j] * stored_s + stored_b);
                sum += diff * diff;
            }
            return sum / q.size();
        };
        const auto [s, b] = qwen4::packing::clipped_q2(packed.data(), scale, bias, lo, hi, encode);
        const double original = score((hi - lo) / 3, lo), chosen = score(s, b);
        if (!std::isfinite(chosen) || chosen > original) return false;
        if (chosen == original && (s != (hi - lo) / 3 || b != lo)) return false;
        for (unsigned i = 1; i < 16; ++i) {
            const float trim = (hi - lo) * (float(i) / 150);
            if (chosen > score((hi - lo - 2 * trim) / 3, lo + trim)) return false;
        }
        total += original;
        optimized += chosen;
    }
    std::cout << "Q2 groups 1024, mean squared error " << total / 1024 << " -> " << optimized / 1024 << '\n';
    return optimized < total;
}

bool test_fwht() {
    using qwen4::packing::fwht_512_normalized_inplace;
    std::mt19937 rng(17);
    std::array<float, 512> x{};
    const auto norm = [](const auto& v) {
        double sum = 0;
        for (float a : v) sum += double(a) * a;
        return std::sqrt(sum);
    };
    for (unsigned trial = 0; trial < 32; ++trial) {
        for (float& a : x) a = (int(rng() % 4096) - 2048) / 1024.f;
        const auto original = x;
        fwht_512_normalized_inplace(x.data());
        if (!(std::abs(norm(x) - norm(original)) < 1.e-5)) return false;
        fwht_512_normalized_inplace(x.data());
        for (unsigned i = 0; i < x.size(); ++i)
            if (!(std::abs(x[i] - original[i]) < 1.e-5f)) return false;
    }
    // Check both energy spreading and the natural (not sequency-sorted) order.
    for (unsigned spike : {0u, 1u, 173u, 511u}) {
        x.fill(0);
        x[spike] = 8.f;
        fwht_512_normalized_inplace(x.data());
        for (unsigned i = 0; i < x.size(); ++i) {
            const float sign = std::popcount(i & spike) % 2 ? -1.f : 1.f;
            if (!(std::abs(x[i] - sign * 8.f / std::sqrt(512.f)) < 1.e-6f)) return false;
        }
    }
    std::cout << "FWHT-512 involution, L2 norm and spike spreading passed\n";
    return true;
}

bool test_q2_wire() {
    using namespace qwen4::format;
    static_assert(q2_g64_row_bytes(512) == 160 && q2_g64_row_bytes(2048) == 640);
    std::mt19937 rng(103);
    std::array<std::uint8_t, 2048> codes{};
    for (unsigned i = 0; i < codes.size(); ++i) codes[i] = i < 16 ? i % 4 : rng() % 4;
    for (unsigned k : {512u, 2048u}) {
        std::array<char, q2_g64_row_bytes(2048)> row;
        row.fill(0x55);
        for (unsigned i = 0; i < k; i += 64)
            qwen4::packing::pack_q2_group(row.data() + i / 4, codes.data() + i);
        for (unsigned i = 0; i < k; i += 16) {
            std::uint32_t word;
            std::memcpy(&word, row.data() + i / 4, sizeof(word));
            if (!i && word != 0xe4e4e4e4u) return false;
            for (unsigned j = 0; j < 16; ++j)
                if (((word >> (2 * j)) & 3) != codes[i + j]) return false;
        }
        // No group may write into the trailing half2 plane.
        if (q2_g64_row_bytes(k) != k / 4 + 4 * (k / 64)) return false;
        for (unsigned i = k / 4; i < q2_g64_row_bytes(k); ++i)
            if (row[i] != 0x55) return false;
    }
    std::cout << "Q2_G64 LSB-first codes and 160/640-byte rows passed\n";
    return true;
}
} // namespace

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
    if (!test_q2_clipping() || !test_fwht() || !test_q2_wire()) return 1;
    if (!test_rotated_score<3, 64>() || !test_rotated_score<7, 64>() || !test_rotated_score<15, 128>()) return 1;
    std::cout << "Rotated Q2/Q3/Q4 scoring matched scalar error on 3072 groups\n";
    return optimized < total ? 0 : 1;
}
