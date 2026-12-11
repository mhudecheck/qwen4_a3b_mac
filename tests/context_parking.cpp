#include "qwen4/engine.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
void require(bool passes, const char* detail) {
    if (!passes) throw std::runtime_error(detail);
}
}

int main() {
    using namespace qwen4;
    try {
        EngineOptions opts;
        opts.max_context_tokens = 64;
        opts.prefill_chunk_tokens = 8;
        Qwen4Engine engine(opts);
        engine.load_synthetic();
        SamplingOptions deterministic;
        deterministic.temperature = 0.7f;
        deterministic.presence_penalty = 0.2f;
        deterministic.top_k = 12;
        deterministic.seed = 492;
        const std::array<TokenId, 5> original{41, 59, 26, 53, 58};
        const std::array<TokenId, 3> unrelated{1, 92, 65};

        // Compare with a completely uninterrupted run, including the next PRNG draw.
        const auto prepare = [&] {
            engine.set_sampling(deterministic);
            const auto prefix = engine.prefill(original);
            engine.save_prefix_checkpoint(0, prefix.logits);
            return engine.decode_step(prefix.greedy_token);
        };
        const auto baseline = prepare();
        const auto suffix = engine.decode_step(baseline.greedy_token);
        for (const bool fail : {false, true}) {
            const auto before = prepare();
            require(before.greedy_token == baseline.greedy_token && before.logits == baseline.logits,
                    "baseline fixture changed between repetitions");
            bool short_failed = false;
            try {
                const auto parked = engine.try_short_context(4);
                require(static_cast<bool>(parked), "short context not admitted");
                require(!engine.try_short_context(4), "nested short context admitted");
                TokenId leaked = 0;
                require(!engine.restore_prefix_checkpoint(original, 0, &leaked), "parked checkpoint leaked");
                auto short_sampling = deterministic;
                short_sampling.seed = 19;
                engine.set_sampling(short_sampling);
                const auto short_result = engine.prefill(unrelated);
                engine.save_prefix_checkpoint(0, short_result.logits);
                (void)engine.decode_step(short_result.greedy_token);
                if (fail) (void)engine.decode_step(short_result.greedy_token);
            } catch (const std::out_of_range&) {
                short_failed = true;
            } catch (const std::invalid_argument&) {
                short_failed = true;
            }
            require(short_failed == fail, "temporary context capacity mismatch");
            const auto resumed = engine.decode_step(before.greedy_token);
            require(resumed.context_tokens == suffix.context_tokens && resumed.greedy_token == suffix.greedy_token &&
                    resumed.logits == suffix.logits, "restored logits, sequence length or sampled output differ");
            TokenId exact = 0;
            require(engine.restore_prefix_checkpoint(original, 0, &exact) == original.size(),
                    "long checkpoint was overwritten");
        }
        std::array<TokenId, 22> before_recovery{};
        for (std::size_t i = 0; i < before_recovery.size(); ++i)
            before_recovery[i] = static_cast<TokenId>(41 + i);
        auto recovery = before_recovery;
        recovery[20] = 3;
        engine.set_sampling(deterministic);
        std::vector<std::size_t> boundaries;
        const auto track = [&](std::size_t pos) { boundaries.push_back(pos); };
        // Compare identical chunk schedules. A width change can alter the
        // floating-point reduction tree even without checkpoint restoration.
        const auto capped = engine.prefill(recovery, [&](std::size_t pos) {
            track(pos);
            if (pos == 16) engine.save_prefix_checkpoint(2);
        }, 4);
        require(boundaries == std::vector<std::size_t>{4, 8, 12, 16, 20}, "retry ignored chunk cap");
        boundaries.clear();
        require(engine.restore_prefix_checkpoint(recovery, 2) == 16, "capped checkpoint was not restored");
        engine.set_sampling(deterministic);
        const auto resumed_cap = engine.prefill_continue(std::span(recovery).subspan(16), track, 4);
        require(boundaries == std::vector<std::size_t>{20}, "cached retry ignored chunk cap");
        require(resumed_cap.greedy_token == capped.greedy_token && resumed_cap.logits == capped.logits,
                "cached capped prefill differs from cold capped prefill");
        boundaries.clear();
        engine.set_sampling(deterministic);
        const auto cold_recovery = engine.prefill(recovery, track);
        require(boundaries == std::vector<std::size_t>{8, 16}, "retry leaked chunk cap to next prompt");
        require(!capped.logits.empty() && cold_recovery.logits.size() == capped.logits.size(),
                "prefill did not return comparable logits");
        float width_diff = 0.0f;
        for (std::size_t i = 0; i < capped.logits.size(); ++i) {
            const auto diff = std::abs(cold_recovery.logits[i] - capped.logits[i]);
            require(std::isfinite(diff), "nonfinite prefill result");
            width_diff = std::max(width_diff, diff);
        }
        std::cout << "Fresh prefill at widths 4 and 8, max logit difference " << width_diff << '\n';
        boundaries.clear();
        engine.set_sampling(deterministic);
        const auto first = engine.prefill(before_recovery, [&](std::size_t position) {
            if (position == 16) engine.save_prefix_checkpoint(2);
        });
        engine.save_prefix_checkpoint(1, first.logits);
        (void)engine.decode_step(first.greedy_token);
        require(engine.restore_prefix_checkpoint(recovery, 2) == 16, "guard checkpoint was not restored");
        engine.set_sampling(deterministic);
        const auto cached_recovery = engine.prefill_continue(std::span(recovery).subspan(16), track);
        require(boundaries.empty(), "normal continuation inherited a retry cap");
        require(cached_recovery.greedy_token == cold_recovery.greedy_token &&
                cached_recovery.logits == cold_recovery.logits, "cached guard recovery differs from cold prefill");
        TokenId old_token = 0;
        require(!engine.restore_prefix_checkpoint(before_recovery, 1, &old_token),
                "rewound recovery kept the stale newer full-prompt checkpoint");
        std::cout << "PASS bounded context parking, logits, sampled output, checkpoints and exception recovery\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
