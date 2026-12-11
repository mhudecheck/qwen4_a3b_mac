#pragma once

#include "qwen4/engine.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>

namespace qwen4 {
struct ThinkLoopGuard {
    static constexpr qwen4::TokenId im_start_token_id = 248045;
    static constexpr qwen4::TokenId think_start_token_id = 248068;
    static constexpr qwen4::TokenId think_end_token_id = 248069;
    static constexpr std::size_t ngram_len = 12;
    static constexpr std::size_t min_repeats = 3;
    static constexpr std::size_t window_len = 768;

    bool enabled = false;
    std::uint32_t max_think_tokens = 0;
    bool in_think = false;
    bool triggered = false;
    std::vector<qwen4::TokenId> think_ids;
    std::uint32_t turn_limit = 0;

    void reset(std::span<const qwen4::TokenId> prompt_tokens, std::uint32_t output_budget) {
        turn_limit = max_think_tokens;
        if (enabled && max_think_tokens && output_budget >= 32) {
            const auto reserve = std::clamp(output_budget / 4u, 16u, 256u);
            turn_limit = std::min(max_think_tokens, output_budget - reserve);
        }
        in_think = false;
        triggered = false;
        think_ids.clear();
        std::size_t start = prompt_tokens.size();
        while (start > 0 && prompt_tokens[start - 1] != im_start_token_id) --start;
        for (std::size_t i = start; i < prompt_tokens.size(); ++i) {
            if (prompt_tokens[i] == think_start_token_id) in_think = true;
            else if (prompt_tokens[i] == think_end_token_id) in_think = false;
        }
    }

    bool repeats_phrases() const {
        // Compare a 64-token passage against earlier, disjoint text. Count each
        // covered token once, even where adjacent four-token phrases overlap.
        constexpr std::size_t passage_size = 64, phrase_size = 4, separation = 12;
        const auto n = think_ids.size();
        if (n < 3 * passage_size || n % 8 != 0) return false;
        const auto* begin = think_ids.data() + (n > window_len ? n - window_len : 0);
        const auto* end = think_ids.data() + n;
        const auto* passage = end - passage_size;
        // Qwen's standalone period, question mark and exclamation point.
        const auto sentence_end = [](qwen4::TokenId id) { return id == 13 || id == 30 || id == 0; };
        // Two paragraph breaks rule out densely repeated ordinary source lines.
        if (std::count(passage, end, 271u) < 2 ||
            std::count_if(passage, end, sentence_end) < 3) return false;
        std::uint64_t covered = 0;
        bool recurrent_ending = false;
        for (auto* phrase = passage; phrase <= end - phrase_size; ++phrase) {
            const auto* first = std::search(begin, passage, phrase, phrase + phrase_size);
            if (first == passage) continue;
            covered |= std::uint64_t{15} << (phrase - passage);
            if (recurrent_ending || !sentence_end(phrase[phrase_size - 1]) ||
                phrase - first < 2 * static_cast<std::ptrdiff_t>(separation)) continue;
            // Across at least three separated clauses, the same short phrase
            // must close a sentence. A single earlier quotation is insufficient.
            const auto* limit = phrase - separation + phrase_size;
            recurrent_ending = std::search(first + separation, limit, phrase, phrase + phrase_size) != limit;
        }
        return recurrent_ending && std::popcount(covered) >= 44;
    }

    void observe(qwen4::TokenId tok) {
        if (tok == think_start_token_id) {
            in_think = true;
            triggered = false;
            think_ids.clear();
            return;
        }
        if (tok == think_end_token_id) {
            in_think = false;
            triggered = false;
            return;
        }
        if (!in_think) return;
        think_ids.push_back(tok);
        if (turn_limit > 0 && think_ids.size() >= turn_limit) {
            triggered = true;
            return;
        }
        if (!enabled || think_ids.size() < ngram_len) return;
        const std::size_t len = think_ids.size();
        const std::size_t tail_start = len - ngram_len;
        const std::size_t win_start = len > window_len ? (len - window_len) : 0;
        std::size_t hits = 1;
        for (std::size_t i = win_start; i < tail_start; ++i) {
            if (think_ids[i] == think_ids[tail_start]) {
                bool eq = true;
                for (std::size_t j = 1; j < ngram_len; ++j) {
                    if (think_ids[i + j] != think_ids[tail_start + j]) { eq = false; break; }
                }
                if (eq && ++hits >= min_repeats) {
                    triggered = true;
                    return;
                }
            }
        }
        if (repeats_phrases()) triggered = true;
    }
};
}
