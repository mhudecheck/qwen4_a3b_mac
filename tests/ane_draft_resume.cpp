// Real-checkpoint regression for restoring after overlapped DFlash2 projection.
#include "qwen4/engine.hpp"
#include <array>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
using namespace qwen4;
void check(Qwen4Engine& engine) {
    // Start a chat turn asking for Python code. A seven-token proposal exercises partial rejection.
    const std::vector<TokenId> prompt{248045, 872, 198, 1984, 264, 1589, 304, 12712, 13, 248046, 198, 248045, 77091, 198};
    SpeculativeOptions spec;
    spec.mode = SpeculativeMode::dflash2;
    spec.parallel_verify = true;
    spec.draft_tokens = 7;
    spec.shortlist_size = 0; // Rebuilding the shortlist after restore must not change the comparison.
    std::vector<TokenId> history = prompt;
    TokenId input = engine.prefill(prompt).greedy_token;
    const auto first_input = input;

    const auto advance = [&] {
        auto step = engine.decode_speculative_step(input, spec);
        history.push_back(input);
        history.insert(history.end(), step.tokens.begin(), step.tokens.end() - 1);
        input = step.tokens.back();
        return step;
    };
    const auto reject_suffix = [&] {
        for (unsigned i = 0; i < 12; ++i) {
            const auto step = advance();
            if (step.accepted_count < step.draft_count) return step.tokens.size();
        }
        throw std::runtime_error("Fixture did not encounter a rejected draft suffix");
    };

    const auto pending = reject_suffix();
    engine.save_prefix_checkpoint();
    const auto saved_input = input;
    auto requested = history;
    requested.push_back(input); // Request a strict extension of the saved prefix.
    const auto before = engine.ane_draft_rows();
    const auto expected = advance();
    const auto normal_work = engine.ane_draft_rows() - before;

    reject_suffix(); // Leave the scratch buffer populated from a different position.
    if (engine.restore_prefix_checkpoint(requested) != requested.size() - 1)
        throw std::runtime_error("Prefix restore failed");
    const auto after_restore = engine.ane_draft_rows();
    const auto replay = engine.decode_speculative_step(saved_input, spec);
    if (replay.tokens != expected.tokens || replay.accepted_count != expected.accepted_count ||
        replay.draft_count != expected.draft_count)
        throw std::runtime_error("Restored draft or target decisions changed");
    // The original step reused its projection. A restored step must regenerate each
    // saved pending row even when a stale projection would produce the same tokens.
    if (engine.ane_draft_rows() - after_restore != normal_work + pending)
        throw std::runtime_error("Restored sequence used stale ANE context");
    // Continue first with a borrowed prefix, then with the owned copy after replay.
    std::array<TokenId, 2> extension{replay.tokens.back(), 198};
    const auto borrowed = engine.prefill_continue(extension);
    const auto next = engine.decode_speculative_step(borrowed.greedy_token, spec);
    if (engine.restore_prefix_checkpoint(requested) != requested.size() - 1)
        throw std::runtime_error("Second prefix restore failed");
    const auto again = engine.decode_speculative_step(saved_input, spec);
    if (again.tokens != replay.tokens) throw std::runtime_error("Repeated prefix restore changed tokens");
    engine.save_prefix_checkpoint(1);
    auto longer = requested;
    longer.insert(longer.end(), again.tokens.begin(), again.tokens.end());
    if (engine.restore_prefix_checkpoint(longer, 1) != longer.size() - 1)
        throw std::runtime_error("Continuation checkpoint was not restored");
    const auto owned = engine.prefill_continue(extension);
    if (owned.greedy_token != borrowed.greedy_token || owned.logits != borrowed.logits)
        throw std::runtime_error("Borrowed and restored continuations differ");
    const auto check_next = engine.decode_speculative_step(owned.greedy_token, spec);
    if (next.tokens != check_next.tokens || next.accepted_count != check_next.accepted_count)
        throw std::runtime_error("Draft after continuation changed");
    engine.reset_sequence();
    if (engine.restore_prefix_checkpoint(requested) != 0 || engine.prefill(prompt).greedy_token != first_input)
        throw std::runtime_error("Sequence reset retained old draft state");

    // Count all work on the originating step. Exercise a rejected prefix, a
    // normal reuse, a width change and restoration over a newer cached result.
    engine.save_prefix_checkpoint();
    std::vector<SpeculativeStepResult> reference;
    input = first_input;
    for (unsigned i = 0; i < 10; ++i) {
        reference.push_back(engine.decode_speculative_step(input, spec));
        input = reference.back().tokens.back();
    }
    auto start = prompt;
    start.push_back(first_input);
    const auto rewind = [&] {
        if (engine.restore_prefix_checkpoint(start) != prompt.size())
            throw std::runtime_error("Failed to reset chained run");
        input = first_input;
    };
    rewind();
    spec.pipeline_budget = 128;
    unsigned reused = 0;
    bool ready = false;
    for (const auto& normal : reference) {
        const auto step = engine.decode_speculative_step(input, spec);
        if (normal.tokens != step.tokens || normal.accepted_count != step.accepted_count ||
            normal.draft_count != step.draft_count || step.reused_draft != ready)
            throw std::runtime_error("Queued draft diverged");
        ready = step.chained;
        reused += step.reused_draft;
        input = step.tokens.back();
    }
    if (!reused) throw std::runtime_error("Chained draft was never reused");
    rewind();
    const auto queue = [&] {
        for (unsigned i = 0; i < 10; ++i) {
            const auto step = engine.decode_speculative_step(input, spec);
            input = step.tokens.back();
            if (step.chained) return;
        }
        throw std::runtime_error("No draft to invalidate");
    };
    queue();
    auto short_spec = spec;
    short_spec.draft_tokens = 2;
    short_spec.pipeline_budget = 3;
    const auto short_step = engine.decode_speculative_step(input, short_spec);
    if (short_step.chained || short_step.reused_draft)
        throw std::runtime_error("Queued draft bypassed width or budget guard");
    rewind();
    queue();
    rewind();
    const auto restarted = engine.decode_speculative_step(input, spec);
    if (restarted.reused_draft || restarted.tokens != reference.front().tokens)
        throw std::runtime_error("Restored sequence reused an invalid draft");
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 5) { std::cerr << "usage: test-ane-draft-resume BASE ENGRAM DFLASH2 COREML_MODEL\n"; return 2; }
    try {
        qwen4::EngineOptions options;
        options.max_context_tokens = 256;
        options.ane_draft_context_model = argv[4];
        qwen4::Qwen4Engine engine(options);
        engine.load_checkpoint({argv[1], argv[2], {}, argv[3]});
        check(engine);
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
    std::cout << "DFlash2 rollback, checkpoint replay and sequence reset passed\n";
}
