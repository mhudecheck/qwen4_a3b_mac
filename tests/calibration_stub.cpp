// CPU-only engine fixture. Exercise the real CLI and binary stream without Metal or weights.
#include "precision/hessian.hpp"
#include <fstream>
#include <iostream>
#include <limits>
#include <string>

namespace qwen4 {
using TokenId = std::uint32_t;
struct EngineOptions {
    unsigned max_context_tokens, prefill_chunk_tokens;
};
struct Qwen4Engine {
    explicit Qwen4Engine(EngineOptions) {}
    std::string mode, log;
    void load_checkpoint(std::array<const char*, 2> args) {
        mode = args[0];
        log = args[1];
    }
    void prefill(const std::vector<TokenId>& ids) {
        using namespace precision;
        std::ofstream(log, std::ios::app) << ids.size() << '\n';
        const auto rows = static_cast<unsigned>(ids.size());
        const auto pairs = rows * config::num_experts_per_tok;
        std::vector<_Float16> x(pairs * hidden), y(pairs * intermediate);
        for (unsigned l = 0; l < moments.size(); ++l) {
            if (!moments[l] || mode.ends_with("missing")) continue;
            std::array<std::uint32_t, experts + 1> offsets{};
            for (unsigned e = 0; e < experts; ++e)
                offsets[e + 1] = offsets[e] + (e >= l && e < l + config::num_experts_per_tok ? rows : 0);
            if (mode.ends_with("bad-offsets")) offsets[1] = pairs;
            for (unsigned r = 0; r < pairs; ++r) {
                x[r * hidden] = -float(l + 1);
                y[(r + 1) * intermediate - 1] = l + 0.5f;
            }
            moments[l]->collect(pairs, offsets.data(), x.data(), y.data());
            if (mode.ends_with("nan")) moments[l]->gate[0] = std::numeric_limits<double>::quiet_NaN();
        }
    }
};
} // namespace qwen4
#include "precision/collect_main.hpp"
