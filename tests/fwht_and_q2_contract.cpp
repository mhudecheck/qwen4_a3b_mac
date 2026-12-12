#include "qwen4/cpu_ref.hpp"
#include "qwen4/shader_types.h"

#include <array>
#include <cmath>
#include <cstdio>
#include <stdexcept>

using namespace qwen4;

static_assert(format::q2_g64_row_bytes(512) == 160);
static_assert(format::q2_g64_row_bytes(2048) == 640);
static_assert(256 * (1024 * format::q2_g64_row_bytes(2048) + 2048 * format::q2_g64_row_bytes(512))
              == 240ULL * 1024 * 1024);
static_assert((format::q4m5_valid_flags_mask & format::q4m5_flag_fwht_moe_down) != 0);
static_assert(shader::moe_flag_fwht_down == (1u << 4));

static void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

static void expect_invalid(auto operation) {
    try { operation(); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("invalid size accepted");
}

static void test_fwht() {
    std::array<float, 512> x{};
    for (std::size_t i = 0; i < x.size(); ++i) x[i] = std::sin(0.37f * static_cast<float>(i));
    const auto original = x;
    const auto norm = [](const auto& values) {
        double sum = 0;
        for (double v : values) sum += v * v;
        return std::sqrt(sum);
    };
    cpu_ref::fwht_512_normalized(x);
    check(std::abs(norm(x) - norm(original)) < 1e-4, "FWHT L2 norm");
    cpu_ref::fwht_512_normalized(x);
    for (std::size_t i = 0; i < x.size(); ++i)
        check(std::abs(x[i] - original[i]) < 1e-5, "FWHT involution");
    x.fill(0);
    x[317] = 1;
    cpu_ref::fwht_512_normalized(x);
    for (float v : x) check(std::abs(std::abs(v) - 1 / std::sqrt(512.0)) < 1e-6, "FWHT spike");
    expect_invalid([&] { cpu_ref::fwht_512_normalized(std::span{x}.first(511)); });
}

template<std::size_t K>
static void test_row() {
    static_assert(format::q2_g64_row_bytes(K) == 20 * (K / 64));
    std::array<std::byte, 20 * (K / 64)> row{};
    std::array<float, K> dst{};
    for (std::size_t i = 0; i < K / 4; ++i)
        row[i] = i % 2 ? std::byte{0x1b} : std::byte{0xe4};
    for (std::size_t g = 0; g < K / 64; ++g) {
        // Successive FP16 high bytes give scales 1, 1.25, ..., 1.75, 2, 2.5, 3, 3.5.
        row[K / 4 + 4 * g + 1] = static_cast<std::byte>(0x3c + g);
        row[K / 4 + 4 * g + 3] = std::byte{0xc0};
    }
    cpu_ref::dequantize_q2_g64_row(row, dst);
    constexpr float codes[] = {0, 1, 2, 3, 3, 2, 1, 0};
    for (std::size_t i = 0; i < K; ++i) {
        constexpr float scales[] = {1, 1.25f, 1.5f, 1.75f, 2, 2.5f, 3, 3.5f};
        const float scale = scales[i / 64];
        check(dst[i] == codes[i % 8] * scale - 2, "Q2_G64 decode");
    }
    expect_invalid([&] { cpu_ref::dequantize_q2_g64_row(std::span{row}.first(row.size() - 1), dst); });
    expect_invalid([&] { cpu_ref::dequantize_q2_g64_row(row, std::span{dst}.first(K - 1)); });
}

int main() {
    test_fwht();
    test_row<64>();
    test_row<512>();
    std::puts("FWHT-512 and Q2_G64 contracts passed");
}
