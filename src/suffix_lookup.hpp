#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace qwen4::suffix_lookup {

// Retain one model context. Absolute positions make expired chain entries
// detectable without unlinking them when the token ring wraps.
class OutputSuffixLookup {
    static constexpr std::size_t capacity = 1u << 18;
    static constexpr std::size_t anchor = 4;
    static constexpr std::uint64_t base = 0x100000001b3ULL;
    static constexpr std::uint64_t outgoing = base * base * base * base;

    std::vector<std::uint32_t> tokens_;
    std::vector<std::size_t> heads_, previous_;
    std::size_t end_ = 0;
    std::uint64_t hash_ = 0;

    std::uint32_t token(std::size_t pos) const { return tokens_[pos % capacity]; }

    std::size_t bucket() const {
        auto x = hash_;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return (x ^ (x >> 31)) % capacity;
    }

public:
    OutputSuffixLookup() : tokens_(capacity), heads_(capacity), previous_(capacity) {}

    void reset(std::span<const std::uint32_t> prompt_tokens) {
        std::fill(heads_.begin(), heads_.end(), 0);
        end_ = hash_ = 0;
        append(prompt_tokens);
    }

    void append(std::span<const std::uint32_t> new_tokens) {
        for (auto id : new_tokens) {
            hash_ = hash_ * base + id;
            if (end_ >= anchor) hash_ -= outgoing * token(end_ - anchor);
            tokens_[end_ % capacity] = id;
            ++end_;
            if (end_ >= anchor) {
                auto& head = heads_[bucket()];
                previous_[end_ % capacity] = head;
                head = end_;  // exclusive anchor end = first continuation token
            }
        }
    }

    std::size_t propose(std::span<std::uint32_t> out_draft, std::size_t max_width,
                        std::size_t min_match = 4, std::size_t max_match = 16) const {
        min_match = std::max(min_match, anchor);
        const auto begin = end_ - std::min(end_, capacity);
        if (!max_width || out_draft.empty() || min_match > max_match || end_ - begin <= min_match)
            return 0;

        std::size_t best = 0, continuation = 0;
        auto pos = previous_[end_ % capacity];  // skip the suffix itself
        for (unsigned i = 0; i < 32 && pos >= begin + min_match; ++i) {
            const auto limit = std::min(max_match, pos - begin);
            if (limit <= best) break;
            // Verify even the anchor: unrelated hashes may share a bucket.
            std::size_t matched = 0;
            while (matched < limit && token(pos - matched - 1) == token(end_ - matched - 1))
                ++matched;
            if (matched >= min_match && matched > best) {
                best = matched;
                continuation = pos;
            }
            pos = previous_[pos % capacity];
        }
        if (!best) return 0;
        const auto count = std::min({max_width, out_draft.size(), end_ - continuation});
        for (std::size_t i = 0; i < count; ++i) out_draft[i] = token(continuation + i);
        return count;
    }
};

}  // namespace qwen4::suffix_lookup
