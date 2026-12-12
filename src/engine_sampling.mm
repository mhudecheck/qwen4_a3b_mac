#include "engine_sampling.hpp"
#include <numeric>

namespace qwen4::engine_detail {
TokenId sample_from_dist(const TopKDist& dist, double u) {
    if (dist.count == 0u) throw std::runtime_error("sampling distribution is empty");
    double acc = 0.0;
    for (std::uint32_t i = 0; i < dist.count; ++i) {
        acc += dist.probs[i];
        if (u < acc) return dist.ids[i];
    }
    return dist.ids[dist.count - 1u];
}

TopKDist build_target_probs(const float* vals, const std::uint32_t* ids, std::uint32_t k,
                            const SamplingOptions& opts,
                            std::span<const TokenId> extra_penalized) {
    std::array<std::pair<float, TokenId>, max_gpu_top_k> items{};
    std::uint32_t n = 0;
    const bool apply_extra = !extra_penalized.empty() &&
                             (opts.presence_penalty != 0.0f || opts.repeat_penalty != 1.0f);
    for (std::uint32_t i = 0; i < k && n < max_gpu_top_k; ++i) {
        if (ids[i] >= V || !std::isfinite(vals[i])) continue;
        float v = vals[i];
        if (apply_extra) {
            for (const TokenId ep : extra_penalized) {
                if (ep == ids[i]) {
                    v = apply_logit_penalty_cpu(v, true, opts.presence_penalty, opts.repeat_penalty);
                    break;
                }
            }
        }
        items[n++] = {v, ids[i]};
    }
    if (n == 0u) throw std::runtime_error("GPU top-K returned no valid token");
    if (apply_extra) {
        std::sort(items.begin(), items.begin() + n, [](const auto& a, const auto& b) {
            return a.first > b.first || (a.first == b.first && a.second < b.second);
        });
    }
    TopKDist dist{};
    if (opts.temperature <= 0.0f) {
        dist.count = 1u;
        dist.ids[0] = items[0].second;
        dist.probs[0] = 1.0;
        return dist;
    }
    const double inv_t = 1.0 / static_cast<double>(opts.temperature);
    const double max_v = static_cast<double>(items[0].first);
    std::array<double, max_gpu_top_k> probs{};
    double sum_w = 0.0;
    for (std::uint32_t i = 0; i < n; ++i) {
        const double w = std::exp((static_cast<double>(items[i].first) - max_v) * inv_t);
        probs[i] = w;
        sum_w += w;
    }
    if (!(sum_w > 0.0) || !std::isfinite(sum_w)) {
        dist.count = 1u;
        dist.ids[0] = items[0].second;
        dist.probs[0] = 1.0;
        return dist;
    }
    for (std::uint32_t i = 0; i < n; ++i) probs[i] /= sum_w;

    std::uint32_t keep = n;
    if (opts.top_p < 1.0f) {
        double cumsum = 0.0;
        keep = 0u;
        const double p_thresh = static_cast<double>(opts.top_p);
        for (std::uint32_t i = 0; i < n; ++i) {
            if (i == 0u || cumsum < p_thresh) {
                cumsum += probs[i];
                keep = i + 1u;
            } else {
                break;
            }
        }
        if (cumsum > 0.0) {
            for (std::uint32_t i = 0; i < keep; ++i) probs[i] /= cumsum;
        }
    }
    dist.count = keep;
    for (std::uint32_t i = 0; i < keep; ++i) {
        dist.ids[i] = items[i].second;
        dist.probs[i] = probs[i];
    }
    return dist;
}
TokenId sample_from_full_logits(std::span<const float> logits, SamplingTracker& sampling, Metal4Runtime& rt) {
    const std::uint32_t k = effective_top_k(sampling.opts);
    const std::uint8_t* seen = sampling.seen_ptr(rt);
    const bool use_pen = seen != nullptr &&
                         (sampling.opts.presence_penalty != 0.0f || sampling.opts.repeat_penalty != 1.0f);
    std::array<float, max_gpu_top_k> top_v{};
    std::array<std::uint32_t, max_gpu_top_k> top_id{};
    std::uint32_t cnt = 0;
    float min_v = -std::numeric_limits<float>::infinity();
    std::uint32_t min_id = ~0u;
    std::uint32_t min_slot = 0u;
    const auto better = [](float va, std::uint32_t ia, float vb, std::uint32_t ib) noexcept {
        return va > vb || (va == vb && ia < ib);
    };
    const auto n_vocab = static_cast<std::uint32_t>(logits.size());
    for (std::uint32_t id = 0; id < n_vocab; ++id) {
        const float v = use_pen
            ? apply_logit_penalty_cpu(logits[id], seen[id] != 0u,
                                      sampling.opts.presence_penalty, sampling.opts.repeat_penalty)
            : logits[id];
        if (cnt < k) {
            top_v[cnt] = v;
            top_id[cnt] = id;
            if (cnt == 0u || better(min_v, min_id, v, id)) {
                min_v = v;
                min_id = id;
                min_slot = cnt;
            }
            ++cnt;
        } else if (better(v, id, min_v, min_id)) {
            top_v[min_slot] = v;
            top_id[min_slot] = id;
            float wv = top_v[0];
            std::uint32_t wi = top_id[0];
            std::uint32_t ws = 0u;
            for (std::uint32_t j = 1; j < k; ++j) {
                if (better(wv, wi, top_v[j], top_id[j])) {
                    wv = top_v[j];
                    wi = top_id[j];
                    ws = j;
                }
            }
            min_v = wv;
            min_id = wi;
            min_slot = ws;
        }
    }
    std::array<std::pair<float, std::uint32_t>, max_gpu_top_k> sorted{};
    for (std::uint32_t i = 0; i < cnt; ++i) sorted[i] = {top_v[i], top_id[i]};
    std::sort(sorted.begin(), sorted.begin() + cnt, [](const auto& a, const auto& b) {
        return a.first > b.first || (a.first == b.first && a.second < b.second);
    });
    for (std::uint32_t i = 0; i < cnt; ++i) {
        top_v[i] = sorted[i].first;
        top_id[i] = sorted[i].second;
    }
    const TopKDist dist = build_target_probs(top_v.data(), top_id.data(), cnt, sampling.opts);
    return (sampling.opts.temperature <= 0.0f) ? dist.ids[0] : sample_from_dist(dist, sampling.next_uniform());
}
} // namespace qwen4::engine_detail
