// CPU-only BF16 -> Q4M5 conversion. One call handles at most one expert plane.
// Keep the original bfloat16 values as the regression target through every pass.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

namespace {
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
    trial(span / top, lo);
    if (error > 0) {
        const float radius = std::max(std::abs(lo), std::abs(hi));
        for (float ratio : {1.f, .95f, .9f, .85f, .8f, .75f, .7f})
            trial(2 * ratio * radius / top, -ratio * radius);
        for (unsigned left = 0; left <= 4; ++left)
            for (unsigned right = 0; right <= 4; ++right)
                if (left || right) trial(span * (1. - .04 * (left + right)) / top, lo + .04 * span * left);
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
