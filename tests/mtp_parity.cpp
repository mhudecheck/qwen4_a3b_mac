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

    const auto initial = engine.prefill(prompt);
    engine.save_prefix_checkpoint(1, initial.logits);
    (void)engine.decode_step(initial.greedy_token);
    qwen4::TokenId retry_token{};
    if (engine.restore_prefix_checkpoint(prompt, 1) != 0 ||
        engine.restore_prefix_checkpoint(prompt, 1, &retry_token) != prompt.size() ||
        retry_token != initial.greedy_token) return 1;
    // Changing a retry's sampling settings must also change the distribution used for its first token.
    qwen4::SamplingOptions sampling{.temperature = 1.5f, .presence_penalty = 1.0f, .seed = 42};
    engine.set_sampling(sampling);
    if (engine.restore_prefix_checkpoint(prompt, 1, &retry_token) != prompt.size()) return 1;
    const auto retry_next = engine.decode_step(retry_token);
    const auto cold = engine.prefill(prompt);
    if (retry_token != cold.greedy_token) return 1;
    const auto cold_next = engine.decode_step(cold.greedy_token);
    if (retry_next.greedy_token != cold_next.greedy_token || retry_next.logits != cold_next.logits) return 1;
    std::cout << "PASS: exact prompt retries reproduce greedy and seeded cold generation\n";

    const auto generate = [&](qwen4::SpeculativeMode mode) {
        std::vector<qwen4::TokenId> output{engine.prefill(prompt).greedy_token};
        constexpr std::size_t count = 10;
        while (output.size() < count) {
            const auto remaining = static_cast<std::uint32_t>(count - output.size());
            const auto step = engine.decode_speculative_step(output.back(),
                {remaining == 1 ? qwen4::SpeculativeMode::none : mode, std::min(3u, remaining - 1)});
            output.insert(output.end(), step.tokens.begin(), step.tokens.end());
        }
        return output;
    };
    const auto sampled = generate(qwen4::SpeculativeMode::none);
    if (generate(qwen4::SpeculativeMode::mtp) != sampled) return 1;
    std::cout << "PASS: canonical MTP and single-token decode reproduce the same seeded sample\n";
}
