#pragma once

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <istream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace qwen4::draft_shortlist {
inline std::vector<std::uint32_t> read_prior(std::istream& input, std::uint32_t vocab_size) {
    std::vector<std::uint8_t> seen(vocab_size);
    std::vector<std::uint32_t> ids;
    std::string word;
    while (input >> word) {
        std::uint32_t id = 0;
        const auto end = word.data() + word.size();
        const auto [ptr, error] = std::from_chars(word.data(), end, id);
        if (error != std::errc{} || ptr != end || id >= vocab_size)
            throw std::invalid_argument("draft shortlist prior contains an invalid token ID: " + word);
        if (seen[id]) throw std::invalid_argument("duplicate token ID in draft shortlist prior: " + word);
        seen[id] = 1;
        ids.push_back(id);
    }
    if (!input.eof() || input.bad()) throw std::runtime_error("failed reading draft shortlist prior");
    if (ids.empty()) throw std::invalid_argument("draft shortlist prior is empty");
    return ids;
}

inline std::vector<std::uint32_t> build(std::uint32_t target, std::uint32_t vocab_size,
                                        std::span<const std::uint32_t> stops, std::span<const std::uint32_t> history,
                                        std::span<const std::uint32_t> prior) {
    if (target > vocab_size) throw std::invalid_argument("draft shortlist exceeds vocabulary");
    std::vector<std::uint32_t> ids;
    ids.reserve(target);
    std::vector<std::uint8_t> seen(vocab_size);
    const auto add = [&](std::uint32_t id) {
        if (id < vocab_size && !seen[id] && ids.size() < target) {
            ids.push_back(id);
            seen[id] = 1;
        }
    };
    for (auto id : stops) add(id);
    for (auto id : history) add(id);
    // At a 32K head, reserve up to 2048 rows for the prior. Smaller heads scale proportionally.
    const auto prior_end = std::min<std::size_t>(target, ids.size() + target / 16);
    for (auto id : prior) {
        if (ids.size() >= prior_end) break;
        add(id);
    }
    for (std::uint32_t id = 0; ids.size() < target; ++id) add(id);
    return ids;
}
} // namespace qwen4::draft_shortlist
