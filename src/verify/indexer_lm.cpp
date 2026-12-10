#include "indexer_lm.hpp"
#include "qwen4/cpu_ref.hpp"
#include <cmath>
#include <numeric>
namespace qwen4::verify_detail {
using namespace config;
using namespace shader;
constexpr auto H = hidden_size;
void verify_idx_ranking(Metal4Runtime &rt, VerifyRun &vr, Random &rng) {
    constexpr std::uint32_t t = 2, kv = 17, groups_count = 4, gs = 4, budget = 8;
    constexpr std::uint32_t heads = indexer_n_heads, d = indexer_head_dim, width = budget + gs - 1;
    Arena mem(rt);
    const auto q = half_random(mem, rng, t * heads * d, 0.5f), k = half_random(mem, rng, groups_count * d, 0.6f);
    const auto bounds = mem.elements<std::uint32_t>(t * 4);
    const auto scores = mem.elements(t * groups_count), selected = mem.elements<std::int32_t>(t * width);
    std::array<std::int32_t, kv + 1> counts{};
    std::iota(counts.begin(), counts.end(), 0);
    const auto mask = mem.put(std::span<const std::int32_t>(counts));
    const float scale = 1.0f / std::sqrt(float(d));
    const QSAIndexerParams p{1, t, kv,           H,    heads, 1, d, rotary_dim, gs, budget, groups_count, groups_count,
                             1, 1, rms_norm_eps, scale};
    vr.test(idx_score, [&](Comparison &check) {
        Batch batch(rt, "QSA ranking with a reduced group budget");
        const auto count = constant(rt, kv + 1), win = constant(rt, std::array{0u, t});
        launch(rt, idx_bounds, p, {1}, {1}, threads, {mask, count, bounds});
        launch(rt, idx_score, p, {1, t, 1}, tg256, groups, {q.buffer, k.buffer, bounds, scores, win});
        launch(rt, index_kernel, p, {t, 1}, tg256, groups, {scores, bounds, mask, count, selected, win});
        (void)batch.finish();
        std::vector<float> dots(t * heads * groups_count), ref(t * groups_count);
        cpu_ref::matmul2d(q.ref, k.ref, dots, t * heads, groups_count, d, d, d, groups_count, false, true);
        for (std::uint32_t i = 0; i < t; ++i)
            for (std::uint32_t g = 0; g < groups_count; ++g)
                for (std::uint32_t h = 0; h < heads; ++h)
                    ref[i * groups_count + g] += scale * std::max(0.f, dots[(i * heads + h) * groups_count + g]);
        check.compare(ref, mapped<float>(rt, scores));
        const auto *out = mapped<std::int32_t>(rt, selected);
        for (std::uint32_t i = 0; i < t; ++i) {
            std::array<std::int32_t, groups_count> order{0, 1, 2, 3};
            std::stable_sort(order.begin(), order.end(),
                             [&](auto a, auto b) { return ref[i * groups_count + a] > ref[i * groups_count + b]; });
            for (std::uint32_t j = 0; j < budget; ++j)
                check.require(out[i * width + j] == order[j / gs] * int(gs) + int(j % gs), "ranked groups differ");
            check.require(out[i * width + budget] == (i == 1 ? 16 : -1) && out[i * width + budget + 1] == -1 &&
                              out[i * width + budget + 2] == -1,
                          "ranked tail differs");
        }
    });
    vr.test(idx_bounds, [&](Comparison &check) {
        const std::array<unsigned, 8> ref{0, 4, 16, 0, 0, 4, 17, 0};
        check.require(std::equal(ref.begin(), ref.end(), mapped<std::uint32_t>(rt, bounds)),
                      "incorrect causal group bounds");
    });
}

void verify_lm_q4(Metal4Runtime &rt, VerifyRun &vr, Random &rng) {
    vr.test(lm_q4, [&](Comparison &check) {
        Arena mem(rt);
        constexpr std::uint32_t w = 97, n = 23;
        const auto x = floats(rng, w, 0.4f);
        const auto weight = small_q4(mem, rng, n, w);
        const auto y = mem.elements(n);
        Batch batch(rt, lm_q4);
        launch(rt, lm_q4, LmHeadParams{1, w, n, 0}, {ceil_div(n, 8), 1}, tg256, groups,
               {upload(mem, x), weight.buffer, y});
        (void)batch.finish();
        std::vector<float> expected(n);
        cpu_ref::matmul2d(x, weight.ref, expected, 1, n, w, w, w, n, false, true);
        check.compare(expected, mapped<float>(rt, y));
    });
}

} // namespace qwen4::verify_detail
