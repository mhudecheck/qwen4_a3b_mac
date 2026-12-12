#pragma once
#include "engine_pipelines.hpp"
#include "dflash_selector.hpp"
#include <deque>
#include <random>
#include <unordered_map>

namespace qwen4::engine_detail {
inline float apply_logit_penalty_cpu(float val, bool seen, float presence_penalty, float repeat_penalty) noexcept {
    if (!seen) return val;
    val -= presence_penalty;
    if (repeat_penalty != 1.0f) {
        val = (val > 0.0f) ? (val / repeat_penalty) : (val * repeat_penalty);
    }
    return val;
}

inline std::uint32_t effective_top_k(const SamplingOptions& opts) noexcept {
    if (opts.temperature == 0.0f) return 1u;
    return opts.top_k == 0u ? max_gpu_top_k : std::min(opts.top_k, max_gpu_top_k);
}

struct TopKDist {
    std::uint32_t count = 0;
    std::array<TokenId, max_gpu_top_k> ids{};
    std::array<double, max_gpu_top_k> probs{};

    [[nodiscard]] double prob_of(TokenId tok) const noexcept {
        for (std::uint32_t i = 0; i < count; ++i) {
            if (ids[i] == tok) return probs[i];
        }
        return 0.0;
    }
};

struct DraftProposal {
    TokenId token = 0;
    TopKDist q{};
};

TokenId sample_from_dist(const TopKDist& dist, double u);

TopKDist build_target_probs(const float* vals, const std::uint32_t* ids, std::uint32_t k,
                            const SamplingOptions& opts,
                            std::span<const TokenId> extra_penalized = {});
struct SamplingTracker {
    SamplingOptions opts{};
    std::uint64_t rng_state = 0;
    bool rng_seeded = false;
    std::unique_ptr<Arena> arena;
    BufferSlice token_seen_buf{};
    std::vector<std::uint32_t> counts;
    std::deque<TokenId> recent;

    explicit SamplingTracker(Metal4Runtime& rt)
        : arena(std::make_unique<Arena>(rt, false, ResidencyGroup::shared)) {}

    void swap(SamplingTracker& other) noexcept {
        std::swap(opts, other.opts);
        std::swap(rng_state, other.rng_state);
        std::swap(rng_seeded, other.rng_seeded);
        arena.swap(other.arena);
        std::swap(token_seen_buf, other.token_seen_buf);
        counts.swap(other.counts);
        recent.swap(other.recent);
    }

    void release() noexcept {
        arena->clear();
        token_seen_buf = {};
        counts.clear();
        recent.clear();
    }

    void ensure_buffers(Metal4Runtime& rt) {
        if (!token_seen_buf.buffer.id) {
            token_seen_buf = arena->take(V, "sampling token_seen", true);
            counts.assign(V, 0u);
            recent.clear();
        }
    }

    void reseed(bool force_if_zero = false) {
        if (opts.seed != 0u) {
            rng_state = engram::splitmix64(opts.seed ^ 0x9e3779b97f4a7c15ull);
            rng_seeded = true;
        } else if (!rng_seeded || force_if_zero) {
            std::random_device rd;
            const auto t = static_cast<std::uint64_t>(
                std::chrono::high_resolution_clock::now().time_since_epoch().count());
            const auto r = (static_cast<std::uint64_t>(rd()) << 32) ^ static_cast<std::uint64_t>(rd());
            rng_state = engram::splitmix64(t ^ r ^ 0xd1b54a32d192ed03ull);
            rng_seeded = true;
        }
    }

    void set_options(const SamplingOptions& next) {
        next.validate();
        opts = next;
        reseed(false);
    }

    void reset_history(Metal4Runtime& rt, bool reseed_deterministic = false) {
        if (token_seen_buf.buffer.id) {
            auto view = rt.map_shared(token_seen_buf);
            std::memset(view.data(), 0, V);
            std::fill(counts.begin(), counts.end(), 0u);
        }
        recent.clear();
        if (reseed_deterministic && opts.seed != 0u) reseed(false);
    }

    [[nodiscard]] const std::uint8_t* seen_ptr(Metal4Runtime& rt) const {
        return token_seen_buf.buffer.id ? mapped<const std::uint8_t>(rt, token_seen_buf) : nullptr;
    }

    void record_token(Metal4Runtime& rt, TokenId tok) {
        if (!opts.active() || tok >= V) return;
        ensure_buffers(rt);
        auto* seen = mapped<std::uint8_t>(rt, token_seen_buf);
        if (++counts[tok] == 1u) seen[tok] = UINT8_MAX;
        if (opts.repeat_last_n > 0u) {
            recent.push_back(tok);
            while (recent.size() > opts.repeat_last_n) {
                const TokenId old = recent.front();
                recent.pop_front();
                if (old < V && counts[old] > 0u && --counts[old] == 0u) {
                    seen[old] = 0u;
                }
            }
        }
    }

    double next_uniform() noexcept {
        if (!rng_seeded) reseed(true);
        rng_state += engram::splitmix_gamma;
        const std::uint64_t z = engram::splitmix64(rng_state);
        return static_cast<double>(z >> 11) * 0x1.0p-53;
    }
};

// Outside verification, a token is either absent (0) or present in every row (0xff).
// Bit m describes history after drafts[0..m). Only tokens entering or leaving the
// window change. The tracker belongs to this sequence and is idle until the GPU
// finishes. Undo the tentative counts on every exit, including submission errors.
class VerifySeenMask {
    SamplingTracker& tracker;
    const std::span<const TokenId> drafts;
    std::uint8_t* const seen;
    std::size_t expired = 0;

    TokenId oldest(std::size_t i) const noexcept {
        const auto& recent = tracker.recent;
        return i < recent.size() ? recent[i] : drafts[i - recent.size()];
    }
public:
    VerifySeenMask(SamplingTracker& history, Metal4Runtime& rt, std::span<const TokenId> ids)
        : tracker(history), drafts(ids), seen(mapped<std::uint8_t>(rt, history.token_seen_buf)) {
        if (ids.size() >= 8 || std::ranges::any_of(ids, [](TokenId id) { return id >= V; }))
            throw std::invalid_argument("invalid draft for penalty projection");
        const auto window = history.opts.repeat_last_n;
        for (std::size_t i = 0; i < ids.size(); ++i) {
            const auto future = static_cast<std::uint8_t>(0xffu << (i + 1u));
            if (++history.counts[ids[i]] == 1) seen[ids[i]] |= future;
            while (window && history.recent.size() + i + 1 - expired > window) {
                const auto id = oldest(expired++);
                if (--history.counts[id] == 0) seen[id] &= ~future;
            }
        }
    }
    VerifySeenMask(const VerifySeenMask&) = delete;
    VerifySeenMask& operator=(const VerifySeenMask&) = delete;
    ~VerifySeenMask() {
        for (std::size_t i = 0; i < expired; ++i) {
            const auto id = oldest(i);
            ++tracker.counts[id];
            seen[id] = UINT8_MAX;
        }
        for (const auto id : drafts)
            seen[id] = --tracker.counts[id] ? UINT8_MAX : 0;
    }
};

TokenId sample_from_full_logits(std::span<const float> logits, SamplingTracker& sampling, Metal4Runtime& rt);

void dflash2_cpu_candidate_select_sampled(SelectorCodebook& pred_cb, SelectorCodebook& succ_cb,
                                          const float* proj_h, const float* unary,
                                          const std::uint32_t* cand_ids, std::uint32_t anchor_id,
                                          std::uint32_t k_drafts, const SamplingOptions& opts,
                                          const std::uint8_t* token_seen,
                                          SamplingTracker& tracker,
                                          TokenId* out_path, DraftProposal* out_proposals,
                                          float* out_scores = nullptr);

void dflash2_cpu_candidate_select(SelectorCodebook& pred_cb, SelectorCodebook& succ_cb,
                                  const float* proj_h, const float* unary,
                                  const std::uint32_t* cand_ids, std::uint32_t anchor_id,
                                  std::uint32_t k_drafts, TokenId* out_path,
                                  float* out_scores = nullptr);

// Estimate the usefulness of each additional verifier row from the draft's
// candidate logits. The cutoff depends on earlier proposals and the current
// distribution, never on which token was sampled from the current row.
std::uint32_t dflash2_prefix_length(const float* scores, std::uint32_t count, float threshold);
} // namespace qwen4::engine_detail
