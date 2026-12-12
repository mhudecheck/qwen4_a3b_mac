#pragma once
// Linked only into collect_hessian. No activations leave the native process.
#include "qwen4/config.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <optional>
#include <ostream>
#include <stdexcept>
#include <vector>

namespace qwen4::precision {
inline constexpr unsigned experts = config::num_experts, hidden = config::hidden_size;
inline constexpr unsigned intermediate = config::moe_intermediate_size;

struct Moments {
    std::vector<double> gate = std::vector<double>(experts * hidden);
    std::vector<double> down = std::vector<double>(experts * intermediate);
    std::array<std::uint64_t, experts> counts{};

    void collect(unsigned pairs, const std::uint32_t* offsets, const _Float16* x, const _Float16* y) {
        if (offsets[0] || offsets[experts] != pairs || !std::is_sorted(offsets, offsets + experts + 1))
            throw std::runtime_error("bad grouped expert offsets");
        for (unsigned e = 0; e < experts; ++e) {
            counts[e] += offsets[e + 1] - offsets[e];
            for (unsigned r = offsets[e]; r < offsets[e + 1]; ++r) {
                for (unsigned i = 0; i < hidden; ++i) {
                    const double z = x[r * hidden + i];
                    gate[e * hidden + i] += z * z;
                }
                for (unsigned i = 0; i < intermediate; ++i) {
                    const double z = y[r * intermediate + i];
                    down[e * intermediate + i] += z * z;
                }
            }
        }
    }

    std::uint64_t pairs() const {
        return std::accumulate(counts.begin(), counts.end(), std::uint64_t{0});
    }

    // Preserve the old single-layer wire format, repeated in ascending layer order.
    void write(std::ostream& out) const {
        for (const auto* array : {&gate, &down}) {
            if (!std::ranges::all_of(*array, [](double v) { return std::isfinite(v); }))
                throw std::runtime_error("non-finite sum");
            out.write(reinterpret_cast<const char*>(array->data()), array->size() * sizeof(double));
        }
        out.write(reinterpret_cast<const char*>(counts.data()), counts.size() * sizeof(counts[0]));
        if (!out) throw std::runtime_error("cannot write calibration data");
    }
};

// Unselected layers allocate no moment buffers.
inline std::array<std::optional<Moments>, config::num_hidden_layers> moments;
} // namespace qwen4::precision
