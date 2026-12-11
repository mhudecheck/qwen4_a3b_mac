#include "../src/think_loop_guard.hpp"

#include <array>
#include <iostream>
#include <stdexcept>

namespace {
using qwen4::ThinkLoopGuard;
using qwen4::TokenId;
constexpr std::array opening{ThinkLoopGuard::think_start_token_id};

void require(bool condition, const char* explanation) {
    if (!condition) throw std::runtime_error(explanation);
}

// Each sentence has a different subject. No twelve-token sequence repeats.
std::vector<TokenId> clauses(TokenId separator, bool mostly_new) {
    std::vector<TokenId> stream;
    for (TokenId i = 0; i < 48; ++i) {
        stream.push_back(1000 + 2 * i);
        if (mostly_new)
            for (TokenId j = 0; j < 9; ++j) stream.push_back(5000 + i * 9 + j);
        const TokenId stem = 100 + (i % 3) * 10;
        stream.insert(stream.end(), {stem, stem + 1, stem + 2, 13, separator});
    }
    return stream;
}

std::size_t first_trigger(ThinkLoopGuard& guard, std::span<const TokenId> generated) {
    for (std::size_t i = 0; i < generated.size(); ++i) {
        guard.observe(generated[i]);
        if (guard.triggered) return i + 1;
    }
    return 0;
}
}

int main() {
    try {
        ThinkLoopGuard guard{true, 0};
        const auto loop = clauses(271, false);
        guard.reset(opening, 8192);
        require(first_trigger(guard, loop) == 192, "recombined short prose phrases escaped");
        guard.reset(opening, 8192);
        require(!first_trigger(guard, clauses(198, false)), "repeated source lines tripped the prose rule");
        guard.reset(opening, 8192);
        require(!first_trigger(guard, clauses(271, true)), "new material with repeated labels was cut short");

        const std::array closed{guard.think_start_token_id, guard.think_end_token_id};
        guard.reset(closed, 256);
        require(!first_trigger(guard, loop), "guard observed final answer tokens");
        const std::array previous_turn{guard.think_start_token_id, guard.im_start_token_id, TokenId{40}};
        guard.reset(previous_turn, 256);
        require(!first_trigger(guard, loop), "earlier chat turn leaked its reasoning channel");
        guard.observe(guard.think_start_token_id);
        require(first_trigger(guard, loop) == 192, "generated opening failed to start a fresh guard");

        std::vector<TokenId> exact;
        for (int i = 0; i < 3; ++i)
            for (TokenId j = 0; j < 12; ++j) exact.push_back(100 + j);
        guard.reset(opening, 256);
        require(first_trigger(guard, exact) == 36, "original exact phrase trip changed");
        guard.enabled = false;
        guard.reset(opening, 256);
        require(!first_trigger(guard, loop), "disabled guard still inspected repetitions");

        ThinkLoopGuard limited{true, 3072};
        for (const auto [budget, limit] : {std::pair{31u, 3072u}, {32u, 16u}, {64u, 48u},
                                          {256u, 192u}, {1024u, 768u}, {8192u, 3072u}}) {
            limited.reset(opening, budget);
            require(limited.turn_limit == limit, "reasoning reserve boundary changed");
        }
        limited.reset(opening, 64);
        for (unsigned i = 0; i < 47; ++i) limited.observe(2000 + i);
        require(!limited.triggered, "cap fired before the last reasoning token");
        limited.observe(2047);
        require(limited.triggered, "deterministic cap failed to reserve final-answer tokens");
        limited.enabled = false;
        limited.reset(opening, 64);
        require(limited.turn_limit == 3072, "guard-off configuration changed");
        limited.enabled = true;
        limited.max_think_tokens = 8;
        limited.reset(opening, 64);
        require(limited.turn_limit == 8, "smaller user cap was replaced");
        limited.max_think_tokens = 0;
        limited.reset(opening, 64);
        require(limited.turn_limit == 0, "explicitly unlimited reasoning budget changed");
        limited.max_think_tokens = 3072;
        limited.reset(closed, 32);
        require(!first_trigger(limited, loop), "budget cap affected a direct answer");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
