// Optional checkpoint-backed public API check. Only one engine is resident at a time.
#include "qwen4/engine.hpp"
#include <algorithm>
#include <array>
#include <iostream>

int main(int argc, char** argv) {
    if (argc != 4) { std::cerr << "usage: test-mtp-parity BASE ENGRAM MTP\n"; return 2; }
    qwen4::EngineOptions opts;
    opts.max_context_tokens = 16;
    opts.prefill_chunk_tokens = 8;
    qwen4::Qwen4Engine engine(opts);
    engine.load_checkpoint({argv[1], argv[2], argv[3]});
    constexpr std::array<qwen4::TokenId, 2> prompt{248045, 846};
    std::vector<qwen4::TokenId> reference;
    auto greedy = engine.prefill(prompt);
    reference.push_back(greedy.greedy_token);
    while (greedy.context_tokens < opts.max_context_tokens) {
        greedy = engine.decode_step(greedy.greedy_token);
        reference.push_back(greedy.greedy_token);
    }
    auto result = engine.prefill(prompt);
    std::size_t i = 0;
    while (result.context_tokens < opts.max_context_tokens) {
        auto step = engine.decode_mtp_step(result.greedy_token);
        if (step.draft_accepted && step.draft_token != reference.at(i + 1)) return 1;
        i += 1 + step.draft_accepted;
        result = std::move(step.base);
        if (result.context_tokens != prompt.size() + i || result.greedy_token != reference.at(i) ||
            result.logits.size() != qwen4::config::vocab_size ||
            std::max_element(result.logits.begin(), result.logits.end()) - result.logits.begin() != result.greedy_token)
            return 1;
    }
    std::cout << "PASS: MTP public result tokens, context and full logits through context limit\n";
    (void)engine.prefill(prompt);
    engine.save_prefix_checkpoint(0);
    constexpr std::array<qwen4::TokenId, 1> suffix{271};
    const auto expected = engine.prefill_continue(suffix);
    engine.save_prefix_checkpoint(1);
    constexpr std::array<qwen4::TokenId, 4> extended{248045, 846, 271, 198};
    if (engine.restore_prefix_checkpoint(extended, 0) != prompt.size()) return 1;
    if (engine.prefill_continue(suffix).logits != expected.logits) return 1;
    if (engine.restore_prefix_checkpoint(extended, 1) != 0) return 1;
    engine.reset_sequence();
    if (engine.restore_prefix_checkpoint(extended, 0) != 0) return 1;
    std::cout << "PASS: live prefix restore reproduces logits and expired slots miss\n";
}
