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

    vr.test("QSA long-context selector ordering and padding", [&](Comparison &check) {
        // Two adjacent queries span a group boundary at the 262K context limit.
        constexpr unsigned n = 262144, rows = 2, group_count = n / gs;
        std::vector<std::int32_t> identity(n + 1);
        std::iota(identity.begin(), identity.end(), 0);
        const auto mask = mem.put(std::span<const std::int32_t>(identity));
        for (const unsigned take : {512u, 16u}) {
            const unsigned width = take * gs + gs - 1;
            std::vector<float> values(rows * group_count);
            std::vector<std::int32_t> expected(rows * width, -1);
            for (unsigned m = 0; m < rows; ++m) {
                const unsigned kv = n - rows + m + 1, active = kv / gs;
                auto row = std::span(values).subspan(m * group_count, group_count);
                for (unsigned g = 0; g < group_count; ++g) {
                    if (take == 512) row[g] = static_cast<float>((g * 131u + m) % 701u);
                    else if (g % 32767u) row[g] = std::numeric_limits<float>::quiet_NaN();
                    else row[g] = g ? -std::numeric_limits<float>::infinity() : -0.0f;
                }
                std::vector<unsigned> order(active);
                std::iota(order.begin(), order.end(), 0u);
                std::stable_sort(order.begin(), order.end(), [&](unsigned a, unsigned b) {
                    if (std::isnan(row[a])) return false;
                    return std::isnan(row[b]) || row[a] > row[b];
                });
                for (unsigned i = 0; i < take * gs; ++i)
                    expected[m * width + i] = static_cast<int>(order[i / gs] * gs + i % gs);
                for (unsigned i = 0; i < kv % gs; ++i)
                    expected[m * width + take * gs + i] = static_cast<int>(active * gs + i);
            }
            auto params = p;
            params.query_len = rows; params.kv_len = n; params.token_budget = take * gs;
            params.group_count = group_count; params.group_capacity = group_count;
            DecodeStepState step{};
            step.pos = n - rows; step.query_tokens = rows; step.token_budget = take * gs;
            step.group_size = gs; step.group_capacity = group_count;
            const auto sc = upload(mem, values);
            const auto bound = mem.elements<unsigned>(rows * 4);
            const auto generic = mem.elements<std::int32_t>(rows * width);
            const auto batched = mem.elements<std::int32_t>(rows * width);
            const auto decode = mem.elements<std::int32_t>(width);
            Batch batch(rt, "Long packed, batched and decode selectors");
            const auto len = constant(rt, n + 1), window = constant(rt, std::array{0u, rows});
            launch(rt, idx_bounds, params, {1}, {1}, threads, {mask, len, bound});
            launch(rt, index_kernel, params, {rows, 1}, tg256, groups, {sc, bound, mask, len, generic, window});
            launch(rt, "qsa_indexer_topk_batch_kernel", step, {1, rows}, tg256, groups, {sc, batched});
            step.pos = n - 1; step.kv_len = n; step.query_tokens = 1; step.complete_groups = group_count;
            const BufferSlice final_row{sc.buffer, sc.offset_bytes + group_count * sizeof(float), group_count * sizeof(float)};
            launch(rt, "qsa_indexer_topk_fast_kernel", step, {1}, tg256, groups, {final_row, decode});
            (void)batch.finish();
            for (const auto result : {generic, batched})
                check.require(std::equal(expected.begin(), expected.end(), mapped<std::int32_t>(rt, result)),
                              "long selector disagrees with stable CPU order or tail");
            check.require(std::equal(expected.end() - width, expected.end(), mapped<std::int32_t>(rt, decode)),
                          "long decode selector disagrees with stable CPU order");
        }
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
