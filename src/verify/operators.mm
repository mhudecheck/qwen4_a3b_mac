#include "engine_checks.hpp"
#include "../engine_plans.hpp"
#include "indexer_cache_reference.hpp"
#include "matmul.hpp"
#include <numeric>

namespace qwen4::engine_detail {
using namespace verify_detail;

void verify_common(Metal4Runtime& rt, const PipelineCache& pipes, VerifyRun& vr, Random& rng) {
    vr.test(rms_kernel, [&](Comparison& check) {
        Arena mem(rt);
        constexpr unsigned rows = 3, width = 160;
        const auto v = floats(rng, rows * width, 2), gate_ref = floats(rng, rows * width, 0.9f);
        const auto x = upload(mem, v), gate = upload(mem, gate_ref), out = mem.elements(rows * width);
        const auto w = half_random(mem, rng, width, 0.2f);
        std::vector<float> reference(rows * width);
        for (auto mode : {RMSNormMode::one_plus_weight, RMSNormMode::gated_sigmoid, RMSNormMode::gated_silu}) {
            RMSNormParams p{rows, width, mode == RMSNormMode::one_plus_weight ? 32u : width, mode, rms_norm_eps, {}};
            Batch batch(rt, rms_kernel);
            launch(rt, rms_kernel, p, {rows * width / p.group_size}, tg128, groups, {x, w.buffer, out, gate});
            (void)batch.finish();
            if (mode == RMSNormMode::one_plus_weight) cpu_ref::rms_norm(v, w.ref, reference, rows, width, 32);
            else cpu_ref::rms_norm_gated(v, w.ref, gate_ref, reference, rows, width,
                mode == RMSNormMode::gated_sigmoid ? cpu_ref::GateActivation::sigmoid : cpu_ref::GateActivation::silu);
            check.compare(reference, mapped<float>(rt, out));
        }
    });
    vr.test(rope_kernel, [&](Comparison& check) {
        Arena mem(rt);
        constexpr std::uint32_t t = 3, heads = 2;
        const std::vector<std::int32_t> pos{7, 8, 9, 11, 13, 15, 21, 22, 23};
        const auto ids = mem.put(std::span(pos));
        auto x = floats(rng, t * heads * head_dim, 1.0f);
        const auto data = upload(mem, x);
        std::vector<float> cos(t * rotary_dim), sin(t * rotary_dim);
        cpu_ref::rope_frequencies(pos, {1, t}, 3, cos, sin);
        cpu_ref::partial_rope(x, cos, sin, {1, t}, heads, head_dim);
        Batch batch(rt, rope_kernel);
        launch(rt, rope_kernel, RopeParams{1, t, heads, head_dim, rotary_dim, 0, 3, rope_theta, 11, 11, 10, 0},
               {t * heads * rotary_dim / 2}, tg128, threads, {data, ids});
        (void)batch.finish();
        check.compare(x, mapped<float>(rt, data));
    });
    // A residual/readout stack exercises dependencies within the same submission.
    // Check the individual intermediates as well as the final sliced logits.
    constexpr std::uint32_t rows = 2, vocab = 49;
    Arena mem(rt);
    const auto stream_ref = floats(rng, rows * SH, 0.2f);
    const auto sub_ref = floats(rng, rows * H, 0.03f);
    const auto hw = half_random(mem, rng, SH, 0.03f);
    const auto down = half_random(mem, rng, SH * R, 0.005f);
    const auto up = half_random(mem, rng, SH * R, 0.009f);
    const auto iw = half_random(mem, rng, SH * S, 0.005f);
    const auto readout = half_random(mem, rng, vocab * H, 0.04f);
    const auto input = upload(mem, stream_ref), sub = upload(mem, sub_ref);
    const auto mixed = mem.elements(rows * H), iw_out = mem.elements(rows * S);
    const auto streams = mem.elements(rows * SH), final = mem.elements(rows * H), out = mem.elements(vocab);
    const cpu_ref::HyperConnWeights hw_ref{hw.ref, down.ref, up.ref, iw.ref};
    std::vector<float> mr(rows * H), ir(rows * S), sr(stream_ref), fr(rows * H), yr(vocab);
    cpu_ref::hyper_connection_mix(stream_ref, hw_ref, mr, ir, rows);
    cpu_ref::hyper_connection_inject(sr, sub_ref, ir, rows);
    cpu_ref::hyper_connection_mix(sr, {hw.ref, down.ref, up.ref, {}}, fr, {}, rows);
    cpu_ref::matmul2d(std::span(fr).subspan(H), readout.ref, yr, 1, vocab, H, H, H, vocab, false, true);
    vr.test("HC → residual → final HC → LM head mini-stack", [&](Comparison& check) {
        Batch batch(rt, "mini stack");
        HyperConnParams p{rows, H, S, R, rms_norm_eps, 1, {}};
        launch(rt, hc_mix, p, {rows}, tg256, groups,
               {input, hw.buffer, down.buffer, up.buffer, iw.buffer, mixed, iw_out});
        launch(rt, hc_inject, p, {rows * SH}, tg256, threads, {input, sub, iw_out, streams});
        p.compute_injection = 0;
        launch(rt, hc_mix, p, {rows}, tg256, groups,
               {streams, hw.buffer, down.buffer, up.buffer, iw.buffer, final, iw_out});
        launch(rt, lm_kernel, LmHeadParams{1, H, vocab, 1}, {ceil_div(vocab, 8), 1}, tg256, groups,
               {final, readout.buffer, out});
        (void)batch.finish();
        check.compare(yr, mapped<float>(rt, out));
    });
    vr.test(hc_mix, [&](Comparison& c) { c.compare(mr, mapped<float>(rt, mixed)); c.compare(ir, mapped<float>(rt, iw_out)); });
    vr.test(hc_inject, [&](Comparison& c) { c.compare(sr, mapped<float>(rt, streams)); });
    vr.test(lm_kernel, [&](Comparison& c) { c.compare(yr, mapped<float>(rt, out)); });
    vr.test("parallel HC mix (decode and prefill)", [&](Comparison& check) {
        const auto normed = mem.elements(rows * SH), low = mem.elements(rows * R);
        for (const auto count : {1u, rows}) {
            Batch batch(rt, "parallel HC parity");
            HyperConnParams p{count, H, S, R, rms_norm_eps, 1, {}};
            mix_streams(rt, pipes, p, input, hw.buffer, down.buffer, up.buffer, iw.buffer, mixed, iw_out, normed, low);
            launch(rt, hc_inject, p, {count * SH}, tg256, threads, {input, sub, iw_out, streams});
            p.compute_injection = 0;
            mix_streams(rt, pipes, p, streams, hw.buffer, down.buffer, up.buffer, iw.buffer, final, iw_out, normed, low);
            (void)batch.finish();
            check.compare(std::span(mr).first(count * H), mapped<float>(rt, mixed));
            check.compare(std::span(ir).first(count * S), mapped<float>(rt, iw_out));
            check.compare(std::span(fr).first(count * H), mapped<float>(rt, final));
        }
    });
}

void verify_q4_common(Metal4Runtime& rt, const PipelineCache& pipes, VerifyRun& vr, Random& rng) {
    for (const auto entry : {linear_q4, lm_q4_g64}) vr.test(entry, [&](Comparison& check) {
        Arena mem(rt);
        constexpr std::uint32_t rows = 3, n = 33;
        for (const auto k : {192u, H}) { // Strided and vector-aligned weight rows.
            const auto x = floats(rng, rows * k, 0.55f);
            const auto w = affine_q4(mem, rng, n, k);
            const auto input = upload(mem, x), out = mem.elements(rows * n);
            const auto first = entry == lm_q4_g64 ? rows - 1 : 0u, count = rows - first;
            Batch batch(rt, entry);
            linear(rt, entry, {count, k, n, first}, input, w.buffer, out);
            (void)batch.finish();
            std::vector<float> expected(count * n);
            cpu_ref::matmul2d(std::span(x).subspan(first * k), w.ref, expected, count, n, k, k, k, n, false, true);
            check.compare(expected, mapped<float>(rt, out));
        }
    });
    vr.test("Q4_G64 HC down/up and fused linear injection", [&](Comparison& check) {
        Arena mem(rt);
        constexpr std::uint32_t rows = 2;
        const auto streams = floats(rng, rows * SH, 0.2f), x = floats(rng, rows * H, 0.5f);
        const auto norm = half_random(mem, rng, SH, 0.05f);
        const auto d = affine_q4(mem, rng, R, SH, 64, 0x1p-12f), u = affine_q4(mem, rng, SH, R);
        const auto iw = affine_q4(mem, rng, S, SH, 64, 0x1p-12f), w = affine_q4(mem, rng, H, H);
        const auto io = upload(mem, streams), input = upload(mem, x), mixed = mem.elements(rows * H);
        const auto inject = mem.elements(rows * S), normed = mem.elements(rows * SH), low = mem.elements(rows * R);
        std::vector<float> expected(rows * H), gates(rows * S), projected(rows * H);
        auto residual = streams;
        cpu_ref::hyper_connection_mix(streams, {norm.ref, d.ref, u.ref, iw.ref}, expected, gates, rows);
        cpu_ref::matmul2d(x, w.ref, projected, rows, H, H, H, H, H, false, true);
        cpu_ref::hyper_connection_inject(residual, projected, gates, rows);
        Batch batch(rt, "Q4 HC");
        mix_streams(rt, pipes, {rows, H, S, R, rms_norm_eps, 1, {}}, io, norm.buffer, d.buffer, u.buffer, iw.buffer,
                    mixed, inject, normed, low, true);
        linear_inject(rt, pipes, {rows, H, H, 0}, input, w.buffer, inject, io);
        (void)batch.finish();
        check.compare(expected, mapped<float>(rt, mixed));
        check.compare(gates, mapped<float>(rt, inject));
        check.compare(residual, mapped<float>(rt, io));
    });
    vr.test("argmax_stage1_kernel + argmax_stage2_kernel", [&](Comparison& check) {
        Arena mem(rt);
        const ArgmaxWork argmax(mem);
        for (const auto n : {7u, V}) {
            auto values = floats(rng, n, 0.65f);
            for (auto& v : values) v -= 2.0f;
            // Check the last element in a nonmultiple-of-256 vocabulary and
            // the earliest index when equal maxima are in different groups.
            for (const auto tie : {false, true}) {
                values.back() = -1.0f;
                if (tie) values[n / 7] = values.back();
                const auto logits = upload(mem, values);
                Batch batch(rt, "argmax parity");
                argmax.run(rt, pipes, n, logits);
                (void)batch.finish();
                const auto expected = std::ranges::max_element(values) - values.begin();
                check.require(*mapped<TokenId>(rt, argmax.token) == expected, "wrong argmax index");
            }
        }
    });
}

void verify_linears_q3(Metal4Runtime& rt, VerifyRun& vr, Random& rng) {
    constexpr std::uint32_t rows = 4, k = 192, n = 13;
    Arena mem(rt);
    const auto ref = floats(rng, rows * k, 0.65f);
    const auto input = upload(mem, ref), out = mem.elements(rows * n);
    const auto w = small_q3(mem, rng, n, k);
    for (const auto entry : {lm_q3, linear_q3}) vr.test(entry, [&](Comparison& check) {
        const auto first = entry == lm_q3 ? rows - 1 : 0u, count = rows - first;
        Batch batch(rt, entry);
        linear(rt, entry, {count, k, n, first}, input, w.buffer, out);
        (void)batch.finish();
        std::vector<float> expected(count * n);
        cpu_ref::matmul2d(std::span(ref).subspan(first * k), w.ref, expected, count, n, k, k, k, n, false, true);
        check.compare(expected, mapped<float>(rt, out));
    });
    vr.test("Q3 embedding row decode (including tail blocks)", [&](Comparison& check) {
        for (auto k : {97u, H}) {
            const auto w = small_q3(mem, rng, 3, k);
            const auto* packed = mapped<const format::Q3Block64>(rt, w.buffer) + 2 * q3_blocks(k);
            std::vector<float> actual(k);
            cpu_ref::dequantize_q3_g64_row({packed, q3_blocks(k)}, actual);
            check.require(std::ranges::equal(std::span(w.ref).last(k), actual), "FP32 Q3 embedding row differs");
        }
    });
}

void reference_routed_small(const MoEParams& p, cpu_ref::In input, cpu_ref::Indices chosen, cpu_ref::In probs,
                           const std::array<cpu_ref::In, 6>& w, cpu_ref::Out expected) {
    const auto h = p.hidden_size, mid = p.intermediate_size, shared = p.shared_intermediate_size;
    auto project = [](cpu_ref::In x, cpu_ref::In matrix, cpu_ref::Out y) {
        const auto k = static_cast<std::uint32_t>(x.size()), n = static_cast<std::uint32_t>(y.size());
        cpu_ref::matmul2d(x, matrix, y, 1, n, k, k, k, n, false, true);
    };
    for (std::uint32_t r = 0; r < p.rows; ++r) {
        const auto x = input.subspan(r * h, h);
        const auto y = expected.subspan(r * h, h);
        std::ranges::fill(y, 0.f);
        auto ids = chosen.subspan(r * p.top_k, p.top_k);
        std::vector<std::uint32_t> order(p.top_k);
        std::iota(order.begin(), order.end(), 0);
        std::ranges::sort(order, [&](auto a, auto b) { return ids[a] < ids[b]; });
        std::vector<float> gu(2 * mid), tmp(h), g(shared), u(shared);
        for (const auto i : order) {
            const auto e = ids[i];
            project(x, w[0].subspan(e * 2 * mid * h, 2 * mid * h), gu);
            for (std::uint32_t j = 0; j < mid; ++j) gu[j] = gu[j] * sigmoid(gu[j]) * gu[mid + j];
            project(std::span(gu).first(mid), w[1].subspan(e * h * mid, h * mid), tmp);
            const auto coeff = probs[r * p.top_k + i];
            for (std::uint32_t j = 0; j < h; ++j) y[j] += coeff * tmp[j];
        }
        float shared_coeff = 0;
        project(x, w[5], std::span(&shared_coeff, 1));
        project(x, w[2], g);
        project(x, w[3], u);
        for (std::uint32_t i = 0; i < shared; ++i) g[i] = g[i] * sigmoid(g[i]) * u[i];
        project(g, w[4], tmp);
        for (std::uint32_t i = 0; i < h; ++i) y[i] += sigmoid(shared_coeff) * tmp[i];
    }
}

void verify_moe(Metal4Runtime& rt, VerifyRun& vr, Random& rng) {
    vr.test(router_kernel, [&](Comparison& check) {
        constexpr std::uint32_t rows = 4;
        Arena mem(rt);
        const auto ref = floats(rng, rows * H, 0.3f);
        const auto w = half_random(mem, rng, E * H, 0.15f);
        const auto x = upload(mem, ref), ids = mem.elements<std::int32_t>(rows * TopK), probs = mem.elements(rows * TopK);
        std::vector<float> logs(rows * E), prob(rows * TopK);
        std::vector<std::int32_t> indices(rows * TopK);
        for (bool norm : {false, true}) {
            cpu_ref::moe_top8(ref, w.ref, rows, norm, logs, prob, indices);
            for (const auto count : {1u, rows}) {
                Batch batch(rt, router_kernel);
                route(rt, rt.pipeline(router_kernel), {count, H, E, TopK, I, SI, std::uint32_t(norm), 0}, x, w.buffer, ids, probs);
                (void)batch.finish();
                check.require(std::equal(indices.begin(), indices.begin() + count * TopK,
                                         mapped<std::int32_t>(rt, ids)), "wrong Top-8 expert IDs");
                check.compare(std::span(prob).first(count * TopK), mapped<float>(rt, probs));
            }
        }
    });
    const auto verify_fused = [&](Comparison& check, std::uint32_t rows, std::uint32_t h,
                                  std::uint32_t mid, std::uint32_t shared) {
        constexpr std::uint32_t ks = TopK, ne = ks;
        Arena mem(rt);
        const auto ref = floats(rng, rows * h, 0.45f);
        const auto gateup = small_q4(mem, rng, ne * 2 * mid, h), down = small_q4(mem, rng, ne * h, mid);
        const auto sg = half_random(mem, rng, shared * h, 0.13f), su = half_random(mem, rng, shared * h, 0.11f);
        const auto sd = half_random(mem, rng, h * shared, 0.09f), sw = half_random(mem, rng, h, 0.12f);
        const auto x = upload(mem, ref), out = mem.elements(rows * h);
        std::vector<std::int32_t> idx(rows * ks);
        auto probs = floats(rng, rows * ks, 0.16f);
        for (std::uint32_t r = 0; r < rows; ++r)
            for (std::uint32_t j = 0; j < ks; ++j) { idx[r * ks + j] = (j + r) % ne; probs[r * ks + j] = std::abs(probs[r * ks + j]); }
        const auto ids = mem.put(std::span<const std::int32_t>(idx)), p = upload(mem, probs);
        const std::array w{gateup.buffer, down.buffer, sg.buffer, su.buffer, sd.buffer, sw.buffer};
        std::vector<float> expected(rows * h);
        reference_routed_small({rows, h, ne, ks, mid, shared, 1, 0}, ref, idx, probs,
                              {gateup.ref, down.ref, sg.ref, su.ref, sd.ref, sw.ref}, expected);
        for (const auto splits : {3u, moe_output_splits(rows), 64u}) {
            Batch batch(rt, moe_decode);
            apply_moe(rt, rt.pipeline(moe_decode), {rows, h, ne, ks, mid, shared, 1, 0}, x, ids, p, w, out, splits);
            (void)batch.finish();
            check.compare(expected, mapped<float>(rt, out));
        }
    };
    vr.test(moe_decode, [&](Comparison& check) { verify_fused(check, 4, 65, 35, 41); });
    vr.test("fused Top-8 MoE (full widths, M=1)", [&](Comparison& check) { verify_fused(check, 1, H, I, SI); });
    vr.test(moe_prefill, [&](Comparison& check) {
        constexpr std::uint32_t h = 64, mid = 32, rows = 6, ne = 3;
        Arena mem(rt);
        const auto x = half_random(mem, rng, rows * h, 0.8f);
        const auto gu = half_random(mem, rng, ne * 2 * mid * h, 0.25f);
        const std::array<std::uint32_t, ne + 1> offsets{0, 2, 2, rows};
        const auto offsets_buf = mem.put(std::span<const std::uint32_t>(offsets));
        const auto gpu = mem.elements<Half>(rows * mid);
        Batch batch(rt, moe_prefill);
        launch(rt, moe_prefill, MoEParams{rows, h, ne, 1, mid, mid, 1, 0}, {1, 1, ne}, tg128, groups,
               {x.buffer, gu.buffer, offsets_buf, gpu});
        (void)batch.finish();
        std::vector<float> ref(rows * mid);
        for (std::uint32_t e = 0; e < ne; ++e) {
            const auto first = offsets[e], count = offsets[e + 1] - first;
            if (!count) continue;
            std::vector<float> z(count * 2 * mid);
            cpu_ref::matmul2d(std::span(x.ref).subspan(first * h), std::span(gu.ref).subspan(e * 2 * mid * h), z,
                              count, 2 * mid, h, h, h, 2 * mid, false, true);
            for (std::uint32_t r = 0; r < count; ++r)
                for (std::uint32_t j = 0; j < mid; ++j) {
                    const auto g = z[r * 2 * mid + j];
                    ref[(first + r) * mid + j] = g * sigmoid(g) * z[r * 2 * mid + mid + j];
                }
        }
        check.compare(ref, mapped<Half>(rt, gpu));
    });
}

void verify_moe_q3(Metal4Runtime& rt, VerifyRun& vr, Random& rng) {
    vr.test(moe_q3, [&](Comparison& check) {
        constexpr std::uint32_t max_rows = 5, h = 128, mid = 64, shared = 33, ne = 9;
        Arena mem(rt);
        const auto ref = floats(rng, max_rows * h, 0.48f);
        const auto gu = small_q3(mem, rng, ne * 2 * mid, h), down = small_q3(mem, rng, ne * h, mid);
        const auto sg = half_random(mem, rng, shared * h, 0.13f), su = half_random(mem, rng, shared * h, 0.11f);
        const auto sd = half_random(mem, rng, h * shared, 0.09f), sw = half_random(mem, rng, h, 0.12f);
        const auto x = upload(mem, ref), out = mem.elements(max_rows * h);
        std::vector<std::int32_t> idx(max_rows * TopK);
        auto coeffs = floats(rng, max_rows * TopK, 0.22f);
        for (std::uint32_t r = 0; r < max_rows; ++r) for (std::uint32_t j = 0; j < TopK; ++j) {
            idx[r * TopK + j] = (2 * j + r) % ne;
            coeffs[r * TopK + j] = std::abs(coeffs[r * TopK + j]);
        }
        const auto ids = mem.put(std::span<const std::int32_t>(idx)), probs = upload(mem, coeffs);
        for (const auto rows : {1u, 4u, max_rows}) {
            const MoEParams p{rows, h, ne, TopK, mid, shared, 1, 0};
            std::vector<float> expected(rows * h);
            reference_routed_small(p, ref, idx, coeffs, {gu.ref, down.ref, sg.ref, su.ref, sd.ref, sw.ref}, expected);
            Batch batch(rt, moe_q3);
            apply_moe(rt, rt.pipeline(moe_q3), p, x, ids, probs,
                      {gu.buffer, down.buffer, sg.buffer, su.buffer, sd.buffer, sw.buffer}, out, moe_output_splits(rows));
            (void)batch.finish();
            check.compare(expected, mapped<float>(rt, out));
        }
    });
}

void verify_moe_q4(Metal4Runtime& rt, const PipelineCache& pipes, VerifyRun& vr, Random& rng) {
    vr.test("distributed router projection + GPU Top-8 (decode, prefill and ties)", [&](Comparison& check) {
        Arena mem(rt);
        constexpr std::uint32_t rows = 2;
        auto input_ref = floats(rng, rows * H, 0.45f);
        const auto router = half_random(mem, rng, E * H, 0.025f);
        const LinearWeight router_w{pipes, {router.buffer, DType::FP16}};
        const auto input = upload(mem, input_ref), logits = mem.elements(rows * E), probs = mem.elements(rows * TopK);
        const auto ids = mem.elements<std::int32_t>(rows * TopK);
        std::array<float, rows * E> ref_logits{};
        std::array<float, rows * TopK> ref_probs{};
        std::array<std::int32_t, rows * TopK> ref_ids{};
        for (const bool ties : {false, true}) {
            if (ties) {
                std::ranges::fill(input_ref, 0.f);
                std::ranges::fill(std::span(mapped<float>(rt, input), input_ref.size()), 0.f);
            }
            for (const bool norm : {false, true}) {
                cpu_ref::moe_top8(input_ref, router.ref, rows, norm, ref_logits, ref_probs, ref_ids);
                for (const auto count : {1u, rows}) {
                    Batch batch(rt, "distributed router parity");
                    route_projected(rt, pipes, {count, H, E, TopK, I, SI, std::uint32_t(norm), 0},
                                    input, router_w, logits, ids, probs);
                    (void)batch.finish();
                    check.compare(std::span(ref_logits).first(count * E), mapped<float>(rt, logits));
                    check.compare(std::span(ref_probs).first(count * TopK), mapped<float>(rt, probs));
                    check.require(std::ranges::equal(std::span(ref_ids).first(count * TopK),
                                     std::span(mapped<std::int32_t>(rt, ids), count * TopK)), "wrong expert IDs");
                }
            }
        }
    });
    vr.test("Q4_G128 routed gate_up/down + Q4_G64 shared, with and without HC inject", [&](Comparison& check) {
        constexpr std::uint32_t rows = 2, h = 512, mid = 512, ks = 3, experts = 5;
        Arena mem(rt);
        const auto x = floats(rng, rows * h, 0.45f), before = floats(rng, rows * h * S, 0.16f);
        const auto gu = affine_q4(mem, rng, experts * 2 * mid, h, 128);
        const auto down = affine_q4(mem, rng, experts * h, mid, 128);
        const auto sg = affine_q4(mem, rng, mid, h), su = affine_q4(mem, rng, mid, h);
        const auto sd = affine_q4(mem, rng, h, mid), sw = affine_q4(mem, rng, 1, h);
        const std::array w{gu.buffer, down.buffer, sg.buffer, su.buffer, sd.buffer, sw.buffer};
        const std::array<std::int32_t, rows * ks> ids_ref{4, 0, 3, 2, 4, 1};
        const std::array<float, rows * ks> weights_ref{0.4f, 0.3f, 0.1f, 0.6f, 0.2f, 0.1f};
        const std::array<float, rows * S> inject_ref{0.8f, 1.1f, 0.3f, 0.2f, 1.3f, 0.4f, 0.9f, 0.6f};
        const auto ids = mem.put(std::span<const std::int32_t>(ids_ref));
        const auto probs = mem.put(std::span<const float>(weights_ref)), inject = mem.put(std::span<const float>(inject_ref));
        const auto input = upload(mem, x), streams = upload(mem, before), out = mem.elements(rows * h);
        const auto inter = mem.elements<Half>(rows * (ks + 1) * mid), shared = mem.elements(rows);
        MoEParams p{rows, h, experts, ks, mid, mid, 0, 0};
        std::vector<float> expected(rows * h), inter_ref(rows * (ks + 1) * mid), shared_ref(rows);
        for (std::uint32_t row = 0; row < rows; ++row) {
            const auto src = std::span(x).subspan(row * h, h);
            for (std::uint32_t slot = 0; slot <= ks; ++slot) {
                const bool is_shared = slot == ks;
                const auto g = is_shared ? std::span(sg.ref) : std::span(gu.ref).subspan(ids_ref[row * ks + slot] * 2 * mid * h, mid * h);
                const auto u = is_shared ? std::span(su.ref) : std::span(gu.ref).subspan((ids_ref[row * ks + slot] * 2 + 1) * mid * h, mid * h);
                auto dst = std::span(inter_ref).subspan((row * (ks + 1) + slot) * mid, mid);
                std::array<float, mid> ups{};
                cpu_ref::matmul2d(src, g, dst, 1, mid, h, h, h, mid, false, true);
                cpu_ref::matmul2d(src, u, ups, 1, mid, h, h, h, mid, false, true);
                // Only the SwiGLU output rounds to FP16 at the shader ABI boundary.
                for (std::uint32_t i = 0; i < mid; ++i) dst[i] = static_cast<Half>(dst[i] * sigmoid(dst[i]) * ups[i]);
            }
            shared_ref[row] = sigmoid(std::inner_product(src.begin(), src.end(), sw.ref.begin(), 0.0f));
            std::array<float, h> projected{};
            for (std::uint32_t slot = 0; slot <= ks; ++slot) {
                const auto activation = std::span(inter_ref).subspan((row * (ks + 1) + slot) * mid, mid);
                const bool is_shared = slot == ks;
                const auto wdown = is_shared ? std::span(sd.ref) : std::span(down.ref).subspan(ids_ref[row * ks + slot] * h * mid, h * mid);
                const auto coeff = is_shared ? shared_ref[row] : weights_ref[row * ks + slot];
                cpu_ref::matmul2d(activation, wdown, projected, 1, h, mid, mid, mid, h, false, true);
                for (std::uint32_t j = 0; j < h; ++j) expected[row * h + j] += coeff * projected[j];
            }
        }
        auto residual = before;
        for (std::uint32_t row = 0; row < rows; ++row)
            for (std::uint32_t stream = 0; stream < S; ++stream)
                for (std::uint32_t j = 0; j < h; ++j)
                    residual[(row * S + stream) * h + j] += expected[row * h + j] * inject_ref[row * S + stream];
        Batch batch(rt, "two-stage affine Q4 MoE");
        moe_gate_up_q4(rt, pipes, p, input, ids, w, inter, shared);
        moe_down_q4(rt, pipes, p, inter, ids, probs, shared, w, out, inject);
        p.reserved = 1;
        moe_down_q4(rt, pipes, p, inter, ids, probs, shared, w, streams, inject);
        (void)batch.finish();
        check.compare(inter_ref, mapped<Half>(rt, inter));
        check.compare(shared_ref, mapped<float>(rt, shared));
        check.compare(expected, mapped<float>(rt, out));
        check.compare(residual, mapped<float>(rt, streams));
    });
}

void verify_delta(Metal4Runtime& rt, const PipelineCache& pipes, VerifyRun& vr, Random& rng, bool fast_only) {
    for (const auto entry : {dn_decode, dn_prefill, dn_fast}) {
        if ((entry == dn_fast) != fast_only) continue;
        const auto t = entry == dn_prefill ? 5u : 1u;
        const bool fast = entry == dn_fast;
        vr.test(fast ? "deltanet_conv1d_decode_kernel + deltanet_decode_fast_kernel"sv : entry, [&](Comparison& check) {
            const std::uint32_t km = fast ? linear_num_key_heads : 2, kd = fast ? DKD : 16;
            const std::uint32_t vm = fast ? DH : 4, vd = fast ? DVD : 12, h = 24;
            const std::uint32_t k = km * kd, v = vm * vd, w = 2 * k + v, taps = 4;
            const DeltaNetParams p{1, t, h, taps, km, kd, vm, vd, 3, taps, 1, 0,
                                    rms_norm_eps, delta_l2_eps, 1.0f / std::sqrt(float(kd)), 0};
            Arena mem(rt);
            const auto qkv = half_random(mem, rng, t * w, 0.4f), z = half_random(mem, rng, t * v, 0.5f);
            const auto a = half_random(mem, rng, t * vm, 0.2f), b = half_random(mem, rng, t * vm, 0.4f);
            const auto conv = half_random(mem, rng, w * taps, 0.2f);
            auto history = half_random(mem, rng, w * taps, 0.1f);
            const auto norm = half_random(mem, rng, vd, 0.1f, 1.0f);
            const auto al = floats(rng, vm, 0.2f), dt = floats(rng, vm, 0.2f);
            const auto log = upload(mem, al), bias = upload(mem, dt);
            auto recurrent = floats(rng, vm * kd * vd, 0.05f);
            const auto state = upload(mem, recurrent), o = mem.elements<Half>(t * v);
            const auto wo = half_random(mem, rng, h * v, 0.06f), projected = HalfData{mem.elements<Half>(t * h), {}};
            const auto convolved = fast ? mem.elements(w) : BufferSlice{};
            const auto run = [&] {
                Batch batch(rt, entry);
                if (fast) delta_fast_scan(rt, pipes, p, qkv.buffer, z.buffer, a.buffer, b.buffer, history.buffer,
                                          conv.buffer, log, bias, norm.buffer, state, convolved, o);
                else launch(rt, entry, p, {km, 1}, tg256, groups,
                            {qkv.buffer, z.buffer, a.buffer, b.buffer, history.buffer, conv.buffer, log, bias, norm.buffer, state, o});
                if (t == 5) launch(rt, dn_out, p, {ceil_div(h, 8), t, 1}, tg256, groups,
                                   {o, wo.buffer, projected.buffer, constant(rt, 0u)});
                (void)batch.finish();
            };
            run();
            std::vector<float> q(t * k), keys(t * k), val(t * v), decay(t * vm), beta(t * vm);
            for (std::uint32_t row = 0; row < t; ++row) {
                for (std::uint32_t c = 0; c < w; ++c) {
                    auto* old = history.ref.data() + c * taps;
                    const float new_value = qkv.ref[row * w + c];
                    float x = 0;
                    for (std::uint32_t j = 0; j + 1 < taps; ++j) x += old[j + 1] * conv.ref[c * taps + j];
                    x += new_value * conv.ref[c * taps + taps - 1];
                    std::move(old + 1, old + taps, old);
                    old[taps - 1] = new_value;
                    x *= sigmoid(x);
                    if (c < k) q[row * k + c] = x;
                    else if (c < 2 * k) keys[row * k + c - k] = x;
                    else val[row * v + c - 2 * k] = x;
                }
                for (std::uint32_t head = 0; head < vm; ++head) {
                    const auto i = row * vm + head;
                    decay[i] = -std::exp(al[head]) * std::log1p(std::exp(a.ref[i] + dt[head]));
                    beta[i] = sigmoid(b.ref[i]);
                }
            }
            if (fast) {
                const auto* cv = mapped<float>(rt, convolved);
                check.compare(q, cv);
                check.compare(keys, cv + k);
                check.compare(val, cv + 2 * k);
            }
            const cpu_ref::DeltaInputs di{q, keys, val, decay, beta};
            const cpu_ref::DeltaShape ds{{1, t}, km, kd, vm, vd};
            std::vector<float> core(t * v), ref(t * v);
            if (t == 1) cpu_ref::gated_delta_recurrent(di, ds, recurrent, core);
            else cpu_ref::gated_delta_chunkwise(di, ds, recurrent, core, p.chunk_size);
            cpu_ref::rms_norm_gated(core, norm.ref, z.ref, ref, t * vm, vd);
            check.compare(ref, mapped<Half>(rt, o));
            check.compare(recurrent, mapped<float>(rt, state));
            check.compare(history.ref, mapped<Half>(rt, history.buffer));
            if (t == 5) vr.test(dn_out, [&](Comparison& readout) {
                // Compare against a matmul on the correctly rounded core activations.
                for (auto& x : ref) x = static_cast<Half>(x);
                std::vector<float> expected(t * h);
                cpu_ref::matmul2d(ref, wo.ref, expected, t, h, v, v, v, h, false, true);
                readout.compare(expected, mapped<Half>(rt, projected.buffer));
            });
        });
    }
}

void verify_ple(Metal4Runtime& rt, VerifyRun& vr, Random& rng, bool compact) {
    vr.test(compact ? "ple_engram_inject_kernel (compact Q4_BLOCK32)"sv : ple_kernel, [&](Comparison& check) {
        constexpr std::uint32_t t = 4;
        Arena mem(rt);
        const auto seed = rng.next();
        std::array<engram::HeadRows, t> rows{};
        for (auto& row : rows) for (auto& id : row) id = rng.next() % 32768;
        const auto pages = mem.take(t * page_bytes_per_token);
        fill_engram(rt, pages, rows, seed);
        const auto wire = std::span(mapped<const format::EngramRow>(rt, pages), t * ngram_heads);
        std::vector<float> embeds(t * ple_embed_dim);
        cpu_ref::engram_dequantize(wire, embeds);
        auto staged = pages;
        if (compact) {
            staged = mem.take(t * ngram_heads * format::engram_row_q4_bytes);
            auto packed = rt.map_shared(staged);
            for (std::size_t i = 0; i < wire.size(); ++i)
                std::memcpy(packed.data() + i * format::engram_row_q4_bytes, wire[i].blocks.data(), format::engram_row_q4_bytes);
        }
        const auto key = half_random(mem, rng, SH * ple_embed_dim, 0.012f);
        const auto val = half_random(mem, rng, H * ple_embed_dim, 0.013f);
        const auto kn = half_random(mem, rng, SH, 0.03f), qn = half_random(mem, rng, SH, 0.04f);
        const auto cn = half_random(mem, rng, SH, 0.05f), conv = half_random(mem, rng, SH * ple_conv_kernel_size, 0.3f);
        const auto x = half_random(mem, rng, t * SH, 0.1f);
        const std::array<std::uint8_t, t> mask{1, 0, 1, 1};
        const auto mask_arg = mem.put(std::span<const std::uint8_t>(mask));
        auto history_ref = floats(rng, SH * ple_conv_history, 0.015f);
        const auto history = upload(mem, history_ref);
        std::vector<float> expected(t * SH);
        const cpu_ref::PLEWeights w{key.ref, val.ref, kn.ref, qn.ref, cn.ref, conv.ref};
        cpu_ref::ple(x.ref, embeds, w, {1, t}, mask, history_ref, expected);
        for (std::size_t i = 0; i < expected.size(); ++i) expected[i] += x.ref[i];
        Batch batch(rt, ple_kernel);
        const auto stride = compact ? ngram_heads * format::engram_row_q4_bytes : format::engram_page_bytes;
        launch(rt, ple_kernel, ple_params(t, stride), {S, 1}, tg256, groups,
            {staged, x.buffer, key.buffer, val.buffer, kn.buffer, qn.buffer, cn.buffer, conv.buffer,
             history, constant(rt, 9u), mask_arg});
        (void)batch.finish();
        check.compare(expected, mapped<Half>(rt, x.buffer));
        check.compare(history_ref, mapped<float>(rt, history));
    });
}

void verify_ple_affine(Metal4Runtime& rt, const PipelineCache& pipes, VerifyRun& vr, Random& rng, DType type) {
    constexpr std::uint32_t t = 3;
    const bool q4 = type == DType::Q4_G64;
    const auto pp = ple_params(t, ngram_heads * (q4 ? format::engram_row_q4_g64_bytes : format::engram_row_q3_bytes), type);
    Arena mem(rt);
    const auto quantize = [&](Arena& arena, std::uint32_t rows, std::uint32_t width) {
        return q4 ? affine_q4(arena, rng, rows, width, 64, 0x1p-12f) : small_q3(arena, rng, rows, width, 0x1p-11f);
    };
    const auto embeds = quantize(mem, t * ngram_heads, ngram_head_dim);
    const auto kn = half_random(mem, rng, SH, 0.03f), qn = half_random(mem, rng, SH, 0.04f);
    const auto cn = half_random(mem, rng, SH, 0.05f), conv = half_random(mem, rng, SH * ple_conv_kernel_size, 0.3f);
    const auto stream = half_random(mem, rng, t * SH, 0.1f);
    const auto initial = floats(rng, SH * ple_conv_history, 0.015f);
    vr.test(q4 ? "ple_engram_inject_kernel (compact Q4_G64)" : "ple_engram_inject_kernel (compact Q3_G64)", [&](Comparison& check) {
        const auto key = half_random(mem, rng, SH * ple_embed_dim, 0.012f);
        const auto val = half_random(mem, rng, H * ple_embed_dim, 0.013f);
        const auto history = upload(mem, initial);
        const std::array<std::uint8_t, t> mask{1, 0, 1};
        auto expected_history = initial;
        std::vector<float> expected(t * SH);
        cpu_ref::ple(stream.ref, embeds.ref, {key.ref, val.ref, kn.ref, qn.ref, cn.ref, conv.ref},
                     {1, t}, mask, expected_history, expected);
        for (std::size_t i = 0; i < expected.size(); ++i) expected[i] += stream.ref[i];
        Batch batch(rt, ple_kernel);
        launch(rt, ple_kernel, pp, {S, 1}, tg256, groups,
            {embeds.buffer, stream.buffer, key.buffer, val.buffer, kn.buffer, qn.buffer, cn.buffer, conv.buffer,
             history, constant(rt, 8u), mem.put(std::span<const std::uint8_t>(mask))});
        (void)batch.finish();
        check.compare(expected, mapped<Half>(rt, stream.buffer));
        check.compare(expected_history, mapped<float>(rt, history));
    });
    vr.test(q4 ? "PLE compact Q4 with Q4 key/value projections" : "PLE compact Q3 with Q3 key/value projections", [&](Comparison& check) {
        Arena work(rt);
        const auto key_w = quantize(work, SH, ple_embed_dim), value_w = quantize(work, H, ple_embed_dim);
        const auto embeddings = work.elements(t * ple_embed_dim);
        const auto key = work.elements(t * SH), value = work.elements(t * H);
        const auto history = upload(work, initial);
        std::copy(stream.ref.begin(), stream.ref.end(), mapped<Half>(rt, stream.buffer));
        auto expected_history = initial;
        std::vector<float> expected(t * SH);
        cpu_ref::ple(stream.ref, embeds.ref, {key_w.ref, value_w.ref, kn.ref, qn.ref, cn.ref, conv.ref},
                     {1, t}, {}, expected_history, expected);
        for (std::size_t i = 0; i < expected.size(); ++i) expected[i] += stream.ref[i];
        Batch batch(rt, "PLE split projections");
        launch(rt, ple_unpack, pp, {t * ple_embed_dim}, tg128, threads, {embeds.buffer, embeddings});
        const auto projection = linear_pipeline(pipes, type);
        linear(rt, projection, {t, ple_embed_dim, SH, 0}, embeddings, key_w.buffer, key, false);
        linear(rt, projection, {t, ple_embed_dim, H, 0}, embeddings, value_w.buffer, value);
        launch(rt, ple_apply, pp, {S}, tg256, groups,
            {stream.buffer, key, value, kn.buffer, qn.buffer, cn.buffer, conv.buffer, history});
        (void)batch.finish();
        check.compare(embeds.ref, mapped<float>(rt, embeddings));
        check.compare(expected, mapped<Half>(rt, stream.buffer));
        check.compare(expected_history, mapped<float>(rt, history));
    });
}

void verify_decoder_block(Metal4Runtime& rt, const PipelineCache& pipes, VerifyRun& vr, Random& rng,
                          const cpu_ref::QSAWeights& qsa_weights, const QsaWeights& qsa_weight) {
    vr.test("one-block QSA/MoE decoder and sliced logits", [&](Comparison& check) {
        constexpr std::uint32_t t = 2, mid = 19, shared = 21, experts = 9, vocab = 37;
        Arena mem(rt);
        QsaWork qsa(mem, 0, t, t);
        const auto cache = qsa_state(mem, t);
        const auto norm = half_random(mem, rng, SH, 0.03f);
        const auto mix_down = half_random(mem, rng, SH * R, 0.008f), mix_up = half_random(mem, rng, SH * R, 0.01f);
        const auto injector = half_random(mem, rng, SH * S, 0.008f);
        const auto router = half_random(mem, rng, experts * H, 0.018f);
        const auto gu = small_q4(mem, rng, experts * 2 * mid, H), down = small_q4(mem, rng, experts * H, mid);
        const auto sg = half_random(mem, rng, shared * H, 0.027f), su = half_random(mem, rng, shared * H, 0.028f);
        const auto sd = half_random(mem, rng, H * shared, 0.035f), sw = half_random(mem, rng, H, 0.022f);
        const auto readout = half_random(mem, rng, vocab * H, 0.012f);
        const std::array routed{gu.buffer, down.buffer, sg.buffer, su.buffer, sd.buffer, sw.buffer};
        auto ref_streams = floats(rng, t * SH, 0.14f);
        const auto stream = upload(mem, ref_streams), mixed = mem.elements(t * H), inj = mem.elements(t * S);
        const auto block = mem.elements(t * H), logits = mem.elements(vocab);
        const auto ids = mem.elements<std::int32_t>(t * TopK), probs = mem.elements(t * TopK);
        const MoEParams mp{t, H, experts, TopK, mid, shared, 1, 0};
        {
            Batch batch(rt, "causal decoder block");
            const auto run_mix = [&](bool inject) {
                launch(rt, hc_mix, HyperConnParams{t, H, S, R, rms_norm_eps, std::uint32_t(inject), {}}, {t}, tg256, groups,
                    {stream, norm.buffer, mix_down.buffer, mix_up.buffer, injector.buffer, mixed, inj});
            };
            const auto add = [&] {
                launch(rt, hc_inject, HyperConnParams{t, H, S, R, rms_norm_eps, 1, {}}, {t * SH}, tg256, threads,
                       {stream, block, inj, stream});
            };
            run_mix(true);
            qsa.run(mem, pipes, mixed, block, cache, qsa_weight);
            add();
            run_mix(true);
            route(rt, pipes.get<router_kernel>(), mp, mixed, router.buffer, ids, probs);
            apply_moe(rt, pipes.get<moe_decode>(), mp, mixed, ids, probs, routed, block, 2);
            add();
            run_mix(false);
            launch(rt, lm_kernel, LmHeadParams{1, H, vocab, t - 1}, {ceil_div(vocab, 8), 1}, tg256, groups,
                   {mixed, readout.buffer, logits});
            (void)batch.finish();
        }
        const cpu_ref::HyperConnWeights hc{norm.ref, mix_down.ref, mix_up.ref, injector.ref};
        std::vector<float> xm(t * H), xb(t * H), injection(t * S), cos(t * rotary_dim), sin(t * rotary_dim);
        const std::array<std::int32_t, t> positions{0, 1};
        const std::array<std::int32_t, t + 1> counts{0, 1, 2};
        cpu_ref::rope_frequencies(positions, {1, t}, 1, cos, sin);
        cpu_ref::QSAState ref_cache;
        cpu_ref::hyper_connection_mix(ref_streams, hc, xm, injection, t);
        cpu_ref::qsa(xm, cos, sin, qsa_weights, {1, t}, {counts, t + 1, false}, ref_cache, xb);
        cpu_ref::hyper_connection_inject(ref_streams, xb, injection, t);
        cpu_ref::hyper_connection_mix(ref_streams, hc, xm, injection, t);
        std::vector<float> router_logits(t * experts), p(t * TopK), expected(vocab);
        std::vector<std::int32_t> route_ids(t * TopK);
        cpu_ref::matmul2d(xm, router.ref, router_logits, t, experts, H, H, H, experts, false, true);
        for (std::uint32_t r = 0; r < t; ++r) {
            std::array<std::int32_t, experts> order{};
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) {
                return router_logits[r * experts + a] > router_logits[r * experts + b];
            });
            float denom = 0;
            for (std::uint32_t i = 0; i < TopK; ++i) {
                route_ids[r * TopK + i] = order[i];
                denom += (p[r * TopK + i] = std::exp(router_logits[r * experts + order[i]] - router_logits[r * experts + order[0]]));
            }
            for (std::uint32_t i = 0; i < TopK; ++i) p[r * TopK + i] /= denom;
        }
        reference_routed_small(mp, xm, route_ids, p, {gu.ref, down.ref, sg.ref, su.ref, sd.ref, sw.ref}, xb);
        cpu_ref::hyper_connection_inject(ref_streams, xb, injection, t);
        cpu_ref::hyper_connection_mix(ref_streams, {norm.ref, mix_down.ref, mix_up.ref, {}}, xm, {}, t);
        cpu_ref::matmul2d(std::span(xm).subspan(H), readout.ref, expected, 1, vocab, H, H, H, vocab, false, true);
        check.compare(expected, mapped<float>(rt, logits), 3);
    });
}

void verify_qsa(Metal4Runtime& rt, const PipelineCache& pipes, VerifyRun& vr, Random& rng) {
    Arena persistent(rt);
    constexpr std::uint32_t cap = 9;
    const auto state = qsa_state(persistent, cap);
    std::map<std::string_view, HalfData, std::less<>> ws;
    auto add = [&](std::string_view name, std::uint32_t size, float amplitude) {
        ws.emplace(name, half_random(persistent, rng, size, amplitude));
    };
    add("self_attn.q_proj.weight", 2 * Q * H, 0.016f);
    add("self_attn.k_proj.weight", KV * H, 0.017f);
    add("self_attn.v_proj.weight", KV * H, 0.018f);
    add("self_attn.o_proj.weight", H * Q, 0.014f);
    add("self_attn.q_norm.weight", head_dim, 0.07f);
    add("self_attn.k_norm.weight", head_dim, 0.06f);
    add("self_attn.indexer.index_qk_proj.weight", indexer_qk_dim * H, 0.019f);
    add("self_attn.indexer.q_layernorm.weight", indexer_head_dim, 0.08f);
    add("self_attn.indexer.k_layernorm.weight", indexer_head_dim, 0.07f);
    const auto w = resolve_qsa(pipes, [&](std::string_view name) { return WeightSlice{ws.at(name).buffer}; });
    const auto ref = [&](std::string_view name) -> cpu_ref::In { return ws.at(name).ref; };
    const cpu_ref::QSAWeights weights{
        ref("self_attn.q_proj.weight"), ref("self_attn.k_proj.weight"), ref("self_attn.v_proj.weight"),
        ref("self_attn.o_proj.weight"), ref("self_attn.q_norm.weight"), ref("self_attn.k_norm.weight"),
        {ref("self_attn.indexer.index_qk_proj.weight"), ref("self_attn.indexer.q_layernorm.weight"),
         ref("self_attn.indexer.k_layernorm.weight")}};
    cpu_ref::QSAState oracle;
    cpu_ref::QSAIndexerState oracle_indexer;
    verify_detail::IndexerCacheReference stored_keys;
    std::uint32_t pos = 0;
    for (const auto t : {5u, 2u, 1u, 1u}) {
        Arena mem(rt);
        const auto x = half_random(mem, rng, t * H, 0.32f);
        const auto out = mem.elements(t * H);
        QsaWork work(mem, pos, t, cap);
        const auto c = mapped<Half>(rt, work.cos), s = mapped<Half>(rt, work.sin);
        const std::vector<float> cos(c, c + t * rotary_dim), sin(s, s + t * rotary_dim);
        const auto counts = std::span(mapped<std::int32_t>(rt, work.counts), pos + t + 1);
        const cpu_ref::CompressionMask mask{counts, pos + t + 1, false};
        std::vector<float> expected(t * H);
        cpu_ref::qsa(x.ref, cos, sin, weights, {1, t}, mask, oracle, expected);
        std::vector<std::int32_t> ids(t * indexer_max_selected);
        cpu_ref::qsa_indexer(x.ref, cos, sin, weights.indexer, {1, t}, mask, oracle_indexer, ids);
        const auto name = pos == 0 ? qsa_out : t != 1 ? "QSA continuation across a partial group"sv :
            (pos + 1) % indexer_compress_ratio == 0 ? "QSA decode (completes a group)"sv : "QSA decode (partial group)"sv;
        vr.test(name, [&](Comparison& check) {
            Batch batch(rt, "QSA parity");
            work.run(mem, pipes, upload(mem, x.ref), out, state, w);
            (void)batch.finish();
            check.compare(expected, mapped<float>(rt, out), 2);
        });
        vr.test(qkv_kernel, [&](Comparison& check) {
            check.compare(oracle.keys, mapped<Half>(rt, state.keys), 2);
            check.compare(oracle.values, mapped<Half>(rt, state.values));
        });
        vr.test(work.all_decode_tokens_fit ? "QSA decode direct selection"sv : index_kernel, [&](Comparison& check) {
            const auto* actual = mapped<std::int32_t>(rt, work.selected);
            const auto tail = indexer_compress_ratio - 1;
            for (std::uint32_t r = 0; r < t; ++r) {
                const auto* want = ids.data() + r * indexer_max_selected;
                const auto* got = actual + r * work.width;
                // When all groups fit, the shader skips sorting the complete
                // groups. Sparse softmax is permutation-invariant; the tail
                // and unused slots must still match exactly.
                const auto complete = (pos + r + 1) / indexer_compress_ratio * indexer_compress_ratio;
                std::vector<std::int32_t> expected_groups(want, want + complete), actual_groups(got, got + complete);
                std::ranges::sort(expected_groups);
                std::ranges::sort(actual_groups);
                check.require(expected_groups == actual_groups &&
                      std::all_of(got + complete, got + work.budget, [](auto id) { return id == -1; }) &&
                      std::equal(want + indexer_budget, want + indexer_budget + tail, got + work.budget),
                      "KV selection mismatch at incoming row " + std::to_string(r));
            }
        });
        vr.test(work.all_decode_tokens_fit ? idx_raw_key : idx_proj, [&](Comparison& check) {
            std::vector<float> raw(t * indexer_qk_dim);
            cpu_ref::matmul2d(x.ref, weights.indexer.qk, raw, t, indexer_qk_dim, H, H, H,
                             indexer_qk_dim, false, true);
            stored_keys.append(raw, cos, sin, weights.indexer.k_norm);
            const auto* chunk_cache = mapped<Half>(rt, work.chunk_raw);
            const auto* ring_cache = mapped<Half>(rt, state.raw_keys);
            for (std::uint32_t i = 0; i < t; ++i) {
                const auto expect_key = std::span(raw).subspan((i + 1) * indexer_qk_dim - indexer_head_dim, indexer_head_dim);
                check.compare(expect_key, chunk_cache + (work.tail_before + i) * qsa_raw_slot_elems);
                if (pos + i >= work.complete * indexer_compress_ratio) {
                    const auto ring_slot = (pos + i) % indexer_compress_ratio;
                    check.compare(expect_key, ring_cache + ring_slot * qsa_raw_slot_elems);
                }
            }
        });
        vr.test(idx_compress, [&](Comparison& check) {
            // Compare every completed group, including those from previous chunks.
            constexpr float compressed_fp16_factor = 4;
            check.require(stored_keys.keys.size() == oracle_indexer.keys.size(), "compressed reference extent differs");
            check.compare(stored_keys.keys, mapped<Half>(rt, state.group_keys), compressed_fp16_factor);
        });
        vr.test(sparse_kernel, [&](Comparison& check) {
            std::vector<float> q(t * Q), gate(t * Q), qg(t * 2 * Q), attended(t * Q);
            cpu_ref::matmul2d(x.ref, weights.q, qg, t, 2 * Q, H, H, H, 2 * Q, false, true);
            for (std::uint32_t i = 0; i < t * num_attention_heads; ++i) {
                cpu_ref::rms_norm(std::span(qg).subspan(i * 2 * head_dim, head_dim), weights.q_norm,
                    std::span(q).subspan(i * head_dim, head_dim), 1, head_dim, head_dim);
                std::copy_n(qg.data() + (2 * i + 1) * head_dim, head_dim, gate.data() + i * head_dim);
            }
            cpu_ref::partial_rope(q, cos, sin, {1, t}, num_attention_heads, head_dim);
            cpu_ref::qsa_attention(q, oracle.keys, oracle.values, ids, {1, t}, oracle.kv_len,
                                   indexer_max_selected, attended);
            for (std::size_t i = 0; i < attended.size(); ++i) attended[i] *= sigmoid(gate[i]);
            check.compare(attended, mapped<Half>(rt, work.attended), 2);
        });
        pos += t;
    }
    verify_decoder_block(rt, pipes, vr, rng, weights, w);
}

void verify_qsa_quant(Metal4Runtime& rt, const PipelineCache& pipes, VerifyRun& vr, Random& rng, DType dtype) {
    const bool q4 = dtype == DType::Q4_G64;
    vr.test(q4 ? "QSA Q4_G64 projections (prefill and decode cache)" :
                 "QSA mixed Q3/FP16 projections (prefill and decode cache)", [&](Comparison& check) {
        Arena mem(rt);
        constexpr std::uint32_t cap = 5;
        const auto cache = qsa_state(mem, cap);
        constexpr auto q = "self_attn.q_proj.weight"sv, k = "self_attn.k_proj.weight"sv;
        constexpr auto v = "self_attn.v_proj.weight"sv, o = "self_attn.o_proj.weight"sv;
        constexpr auto iq = "self_attn.indexer.index_qk_proj.weight"sv;
        const auto quantize = [&](std::uint32_t rows, std::uint32_t width) {
            return q4 ? affine_q4(mem, rng, rows, width) : small_q3(mem, rng, rows, width);
        };
        std::map qw{std::pair{q, quantize(2 * Q, H)}, {v, quantize(KV, H)},
                    {o, quantize(H, Q)}, {iq, quantize(indexer_qk_dim, H)}};
        if (q4) qw.emplace(k, quantize(KV, H));
        const std::map hw{
            std::pair{k, half_random(mem, rng, KV * H, 0.016f)},
            {"self_attn.q_norm.weight"sv, half_random(mem, rng, head_dim, 0.07f)},
            {"self_attn.k_norm.weight"sv, half_random(mem, rng, head_dim, 0.06f)},
            {"self_attn.indexer.q_layernorm.weight"sv, half_random(mem, rng, indexer_head_dim, 0.08f)},
            {"self_attn.indexer.k_layernorm.weight"sv, half_random(mem, rng, indexer_head_dim, 0.09f)}};
        const auto w = resolve_qsa(pipes, [&](std::string_view name) {
            const auto it = qw.find(name);
            return it != qw.end() ? WeightSlice{it->second.buffer, dtype} : WeightSlice{hw.at(name).buffer};
        });
        const cpu_ref::QSAWeights weights{qw.at(q).ref, q4 ? qw.at(k).ref : hw.at(k).ref, qw.at(v).ref, qw.at(o).ref,
            hw.at("self_attn.q_norm.weight").ref, hw.at("self_attn.k_norm.weight").ref,
            {qw.at(iq).ref, hw.at("self_attn.indexer.q_layernorm.weight").ref,
             hw.at("self_attn.indexer.k_layernorm.weight").ref}};
        cpu_ref::QSAState oracle;
        std::uint32_t pos = 0;
        for (const auto t : {4u, 1u}) {
            Arena work(rt);
            QsaWork qsa(work, pos, t, cap);
            const auto x = floats(rng, t * H, 0.4f);
            const auto input = upload(work, x), output = work.elements(t * H);
            const auto* c = mapped<Half>(rt, qsa.cos);
            const auto* s = mapped<Half>(rt, qsa.sin);
            const std::vector<float> cos(c, c + t * rotary_dim), sin(s, s + t * rotary_dim);
            const auto counts = std::span(mapped<std::int32_t>(rt, qsa.counts), qsa.end + 1);
            std::vector<float> expected(t * H), raw(t * indexer_qk_dim);
            cpu_ref::qsa(x, cos, sin, weights, {1, t}, {counts, qsa.end + 1, false}, oracle, expected);
            cpu_ref::matmul2d(x, weights.indexer.qk, raw, t, indexer_qk_dim, H, H, H, indexer_qk_dim, false, true);
            Batch batch(rt, "QSA quantized");
            qsa.run(work, pipes, input, output, cache, w);
            (void)batch.finish();
            check.compare(expected, mapped<float>(rt, output), 4);
            check.compare(oracle.keys, mapped<Half>(rt, cache.keys), 2);
            check.compare(oracle.values, mapped<Half>(rt, cache.values));
            const auto* chunk_cache = mapped<Half>(rt, qsa.chunk_raw);
            const auto* ring_cache = mapped<Half>(rt, cache.raw_keys);
            for (std::uint32_t i = 0; i < t; ++i) {
                const auto expect_key = std::span(raw).subspan((i + 1) * indexer_qk_dim - indexer_head_dim, indexer_head_dim);
                check.compare(expect_key, chunk_cache + (qsa.tail_before + i) * qsa_raw_slot_elems);
                if (pos + i >= qsa.complete * indexer_compress_ratio) {
                    const auto ring_slot = (pos + i) % indexer_compress_ratio;
                    check.compare(expect_key, ring_cache + ring_slot * qsa_raw_slot_elems);
                }
            }
            pos += t;
        }
    });
}
} // namespace qwen4::engine_detail
