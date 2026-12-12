#pragma once
// Linked only into collect_hessian. No activations leave the native process.
#include <sstream>

namespace qwen4::precision {
constexpr unsigned experts = 256, hidden = 2048, intermediate = 512;
inline unsigned layer = 0;
inline std::vector<double> gate(experts * hidden), down(experts * intermediate);
inline std::array<std::uint64_t, experts> counts{};
inline void collect(unsigned pairs, const std::uint32_t* offsets, const _Float16* x, const _Float16* y) {
    if (offsets[0] || offsets[experts] != pairs) throw std::runtime_error("unexpected grouped extent");
    for (unsigned e = 0; e < experts; ++e) {
        if (offsets[e] > offsets[e+1] || offsets[e+1] > pairs) throw std::runtime_error("bad expert offsets");
        counts[e] += offsets[e+1] - offsets[e];
        for (unsigned r = offsets[e]; r < offsets[e+1]; ++r) {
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
} // namespace qwen4::precision
