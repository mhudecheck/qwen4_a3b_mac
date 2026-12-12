#pragma once
// Included only in the offline collector. The serving binary has no capture code.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <span>
#include <stdexcept>
#include <string>

namespace draft_distill {
inline thread_local std::FILE* tape = nullptr;
inline constexpr std::uint64_t first_seed = 918200;
inline constexpr std::uint32_t token_limit = 288;

// A matching request must have the exact seed, limit and entire tokenized
// prompt in the local corpus. Scope the handle to one request, even on cancel.
class Request {
public:
    Request(std::span<const std::uint32_t> tokens, std::uint32_t limit, std::uint64_t seed) {
        const auto* directory = std::getenv("QWEN4_DRAFT_CORPUS");
        if (!directory || !*directory || limit != token_limit || seed < first_seed || seed >= first_seed + 10000) return;
        const auto id = std::to_string(seed - first_seed);
        const std::filesystem::path root(directory);
        std::ifstream prompt(root / (id + ".ids"));
        if (!prompt) return;
        for (auto actual : tokens) {
            std::uint32_t expected;
            if (!(prompt >> expected) || expected != actual) return;
        }
        if (!(prompt >> std::ws).eof()) return;
        tape = std::fopen((root / (id + ".bin")).c_str(), "wbx");
        if (!tape) throw std::runtime_error("cannot create a new draft training tape");
    }
    Request(const Request&) = delete;
    Request& operator=(const Request&) = delete;
    ~Request() {
        if (tape) std::fclose(tape);
        tape = nullptr;
    }
};

template<class T> inline void write(const T* data, std::size_t count) {
    if (std::fwrite(data, sizeof(T), count, tape) != count)
        throw std::runtime_error("draft training tape write failed");
}

// Store only causal target states through the first rejection. The last
// teacher row is the correction or bonus. Draft-only features cover all K.
inline void record(std::uint32_t pos, std::uint32_t anchor, std::uint32_t k,
                   std::uint32_t width, std::uint32_t committed, const std::uint32_t* decisions,
                   const float* target, const float* hidden, const float* intermediate,
                   const float* conv, const float* query, const float* logits, const std::uint32_t* ids) {
    const std::array<std::uint32_t, 6> header{0x31464451, pos, anchor, k, width, committed};
    write(header.data(), header.size());
    for (unsigned i = 0; i < committed; ++i) write(decisions + 2u * i, 1);
    write(target, std::min(k, committed) * 2048u);
    write(hidden + 2048u, k * 2048u);
    // A bias change applies to every coefficient in a Q4 group. The down
    // projection therefore needs only the sum of each group's inputs.
    std::array<float, 8 * 96> sums{};
    for (unsigned i = 0; i < (k + 1u) * 96u * 64u; ++i) {
        const auto x = intermediate[i];
        sums[i / 64u] += k >= 3 ? float(static_cast<_Float16>(std::clamp(x, -65504.f, 65504.f))) : x;
    }
    write(sums.data(), (k + 1u) * 96u);
    for (unsigned i = 1; i <= k; ++i) write(conv + i * 512u + 256u, 256);
    write(query, k * 256u);
    write(logits, k * 16u);
    write(ids, k * 16u);
    if (std::fflush(tape)) throw std::runtime_error("draft training tape flush failed");
}
} // namespace draft_distill
