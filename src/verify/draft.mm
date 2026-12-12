#include "engine_checks.hpp"
#include "../engine_plans.hpp"
#include "../engine_sampling.hpp"
#include "../fused_layers.hpp"
#include "../dflash2.hpp"
#include "indexer_cache_reference.hpp"
#include "dflash_reference.hpp"
#include "moe_reference.hpp"
#include "matmul.hpp"
#include <iostream>

namespace qwen4::engine_detail {
using namespace verify_detail;

void fill_qsa_q4_fixture(Metal4Runtime& rt, const LayerState& state, std::uint32_t kv_len, Random& rng) {
    constexpr std::uint64_t hb = qsa_q4_head_bytes(head_dim);
    auto* k_dst = mapped<std::uint8_t>(rt, state.keys);
    auto* v_dst = mapped<std::uint8_t>(rt, state.values);
    auto pack_q4_head = [&](std::uint8_t* dst) {
        std::memset(dst, 0, hb);
        for (std::uint32_t g = 0; g < head_dim / 32u; ++g) {
            const Half sh = static_cast<Half>(0.02f + 0.01f * std::abs(rng.symmetric()));
            std::memcpy(dst + head_dim / 2u + g * 2u, &sh, 2);
            for (std::uint32_t e = 0; e < 32u; e += 2) {
                const std::uint8_t q0 = static_cast<std::uint8_t>(rng.next() & 15u);
                const std::uint8_t q1 = static_cast<std::uint8_t>(rng.next() & 15u);
                dst[g * 16u + (e / 2u)] = static_cast<std::uint8_t>(q0 | (q1 << 4));
            }
        }
    };
    for (std::uint32_t p_i = 0; p_i < kv_len; ++p_i) {
        for (std::uint32_t kh = 0; kh < num_key_value_heads; ++kh) {
            pack_q4_head(k_dst + (std::size_t{p_i} * num_key_value_heads + kh) * hb);
            pack_q4_head(v_dst + (std::size_t{p_i} * num_key_value_heads + kh) * hb);
        }
    }
}

void verify_dense_qsa_mpp(Metal4Runtime& rt, const PipelineCache& pipes, Arena& mem, Random& rng,
                          Comparison& check, std::uint32_t pos, std::uint32_t T, std::uint32_t parts) {
    const std::uint32_t kv_len = pos + T, cap = ceil_div(kv_len, 32u) * 32u;
    auto state = qsa_state(mem, cap, true);
    fill_qsa_q4_fixture(rt, state, kv_len, rng);
    // Larger logits force the partition merge to rescale distinct local maxima.
    const auto q = half_random(mem, rng, std::size_t{T} * Q, parts > 1 ? 24.0f : 0.40f);
    const auto g = half_random(mem, rng, std::size_t{T} * Q, 0.60f);
    std::vector<std::int32_t> sel_v(std::size_t{T} * kv_len, -1);
    for (std::uint32_t ti = 0; ti < T; ++ti)
        for (std::uint32_t k = 0; k <= pos + ti; ++k) sel_v[ti * kv_len + k] = static_cast<std::int32_t>(k);
    const auto sel = mem.put(std::span<const std::int32_t>(sel_v));
    const auto out_mpp = mem.elements<Half>(std::size_t{T} * Q);
    const auto out_ref = mem.elements<Half>(std::size_t{T} * Q);
    const QSAParams qp{1, T, kv_len, cap, H, num_attention_heads, num_key_value_heads, head_dim, rotary_dim,
                       kv_len, rms_norm_eps, 1.0f / std::sqrt(static_cast<float>(head_dim))};
    const std::size_t heads = std::size_t{T} * num_attention_heads;
    const auto ml = mem.elements(heads * parts * 2);
    const auto partial = parts == 1 ? out_mpp : mem.elements(heads * parts * head_dim);
    if (parts > 1) {
        std::fill_n(mapped<float>(rt, ml), heads * parts * 2, std::numeric_limits<float>::quiet_NaN());
        std::fill_n(mapped<float>(rt, partial), heads * parts * head_dim, std::numeric_limits<float>::quiet_NaN());
    }
    {
        Batch batch(rt, "QSA dense Q4KV vs scalar causal reference");
        launch(rt, pipes.get_mpp<qsa_dense_prefill_q4kv_mpp>(), qp,
               {num_key_value_heads, ceil_div(T, 4u), parts}, tg128, groups,
               {q.buffer, g.buffer, state.keys, state.values, ml, partial});
        if (parts > 1) {
            launch(rt, pipes.get<qsa_sparse_combine_batch>(), make_decode_step_state(pos, cap, T),
                   {num_attention_heads, T, 1}, qsa_merge_group(parts), groups,
                   {partial, ml, g.buffer, out_mpp, constant(rt, parts)});
        }
        launch(rt, pipes.get<qsa_sparse_prefill_q4kv>(), qp, {num_attention_heads, T, 1u}, tg256, groups,
               {q.buffer, g.buffer, state.keys, state.values, sel, out_ref}, false);
        (void)batch.finish();
    }
    const auto* ref = mapped<const Half>(rt, out_ref);
    const std::vector<float> expected(ref, ref + std::size_t{T} * Q);
    check.compare(expected, mapped<Half>(rt, out_mpp), 1);
    if (parts == 1) return;

    const auto* stats = mapped<const float>(rt, ml);
    const auto* values = mapped<const float>(rt, partial);
    for (std::size_t h = 0; h < heads; ++h) {
        const auto t = static_cast<std::uint32_t>(h / num_attention_heads);
        const auto group_end = pos + std::min(T, (t / 4 + 1) * 4);
        const auto tiles = ceil_div(group_end, 32u);
        for (std::uint32_t part = 0; part < parts; ++part) {
            const auto first = (tiles * part / parts) * 32;
            const auto end = std::min(pos + t + 1, (tiles * (part + 1) / parts) * 32);
            const auto i = h * parts + part;
            const float mx = stats[2 * i], mass = stats[2 * i + 1];
            if (first < end) {
                check.require(std::isfinite(mx) && std::isfinite(mass) && mass >= 1.0f,
                              "active MPP partition has invalid softmax statistics");
            } else {
                check.require(mx == -std::numeric_limits<float>::infinity() && mass == 0.0f,
                              "empty MPP partition has nonzero softmax weight");
                check.require(std::all_of(values + i * head_dim, values + (i + 1) * head_dim,
                                          [](float x) { return x == 0.0f; }),
                              "empty MPP partition has nonzero attention output");
            }
        }
    }
}

void verify_sparse_qsa_mpp(Metal4Runtime& rt, const PipelineCache& pipes, Comparison& check,
                           Random& rng, std::uint32_t pos, std::uint32_t rows, std::uint32_t fallback_tile) {
    Arena mem(rt);
    constexpr auto parts = SpecVerifyPlan::qsa_partitions;
    const auto len = pos + rows, tiles = ceil_div(rows, qsa_union_rows);
    const auto step = make_decode_step_state(pos, len, rows);
    const QSAParams params{1, rows, len, len, H, num_attention_heads, num_key_value_heads,
                           head_dim, rotary_dim, 0, rms_norm_eps, step.softmax_scale};
    auto state = qsa_state(mem, len, true);
    fill_qsa_q4_fixture(rt, state, len, rng);
    const auto q = half_random(mem, rng, std::size_t{rows} * Q, 4.0f);
    const auto gate = half_random(mem, rng, std::size_t{rows} * Q, 0.60f);
    std::vector<std::int32_t> selected(std::size_t{rows} * indexer_max_selected, -1);
    std::vector<std::vector<std::uint32_t>> expected(tiles);
    for (std::uint32_t tile = 0; tile < tiles; ++tile) {
        std::vector<std::uint32_t> offsets(ceil_div(len, indexer_compress_ratio), ~0u);
        for (std::uint32_t lane = 0; lane < qsa_union_rows && tile * qsa_union_rows + lane < rows; ++lane) {
            const auto row = tile * qsa_union_rows + lane;
            const auto end = pos + row + 1u;
            const auto complete = end / indexer_compress_ratio;
            const auto largest = std::min(complete, indexer_group_budget);
            const auto first = tile == fallback_tile ? lane * indexer_group_budget : row;
            const auto offset = std::size_t{row} * indexer_max_selected;
            auto record = [&](std::uint32_t g) {
                if (offsets[g] == ~0u) {
                    offsets[g] = static_cast<std::uint32_t>(expected[tile].size());
                    expected[tile].push_back((g + 1u) << qsa_union_rows);
                }
                expected[tile][offsets[g]] |= 1u << lane;
            };
            for (std::uint32_t i = 0; i < largest; ++i) {
                const bool identity = complete <= indexer_group_budget;
                const auto group = identity ? i : (first + i) % complete;
                record(group);
                if (!identity)
                    for (std::uint32_t j = 0; j < indexer_compress_ratio; ++j)
                        selected[offset + i * indexer_compress_ratio + j] = group * indexer_compress_ratio + j;
            }
            const auto tail = end % indexer_compress_ratio;
            if (tail != 0u) record(complete);
            for (std::uint32_t j = 0; j < tail; ++j)
                selected[offset + indexer_budget + j] = complete * indexer_compress_ratio + j;
        }
    }
    const auto selection = mem.put(std::span<const std::int32_t>(selected));
    const auto keys = mem.elements<std::uint32_t>(tiles * qsa_union_rows * qsa_union_groups_per_row);
    const auto counts = mem.elements<std::uint32_t>(tiles);
    const std::size_t heads = std::size_t{rows} * num_attention_heads;
    const auto ml = mem.elements(heads * parts * 2u);
    const auto partial = mem.elements(heads * parts * head_dim);
    const auto out = mem.elements<Half>(heads * head_dim);
    const auto merge = [&] {
        launch(rt, pipes.get<qsa_sparse_combine_batch>(), step, {num_attention_heads, rows},
               qsa_merge_group(parts), groups, {partial, ml, gate.buffer, out, constant(rt, parts)}, false);
    };
    {
        Batch batch(rt, "Q4 sparse verifier reference");
        launch(rt, pipes.get<qsa_sparse_flash_batch_q4kv>(), step, {4, parts, rows}, tg256, groups,
               {q.buffer, state.keys, state.values, selection, partial, ml});
        merge();
        (void)batch.finish();
    }
    const auto* result = mapped<const Half>(rt, out);
    const std::vector<Half> reference(result, result + heads * head_dim);
    std::fill_n(mapped<float>(rt, ml), heads * parts * 2u, std::numeric_limits<float>::quiet_NaN());
    std::fill_n(mapped<float>(rt, partial), heads * parts * head_dim, std::numeric_limits<float>::quiet_NaN());
    {
        Batch batch(rt, "Shared sparse QSA with per-row fallback");
        launch(rt, pipes.get<qsa_verify_union>(), step, {tiles}, tg256, groups, {selection, keys, counts});
        launch(rt, pipes.get<qsa_verify_sparse_fallback>(), step, {4, parts, rows}, tg256, groups,
               {q.buffer, state.keys, state.values, selection, partial, ml, counts}, false);
        launch(rt, pipes.get_mpp<qsa_verify_union_mpp>(), params, {num_key_value_heads, tiles, parts}, tg128, groups,
               {q.buffer, gate.buffer, state.keys, state.values, ml, partial, keys, counts});
        merge();
        (void)batch.finish();
    }
    for (std::uint32_t tile = 0; tile < tiles; ++tile) {
        const auto count = mapped<const std::uint32_t>(rt, counts)[tile];
        const auto offset = std::size_t{tile} * qsa_union_rows * Q;
        const auto length = std::size_t{std::min<std::uint32_t>(qsa_union_rows, rows - tile * qsa_union_rows)} * Q;
        if (tile == fallback_tile) {
            check.require(count == 0u, "low-overlap tile did not select scalar attention");
            check.require(std::memcmp(reference.data() + offset, result + offset, length * sizeof(Half)) == 0,
                          "scalar fallback changed the attention output");
        } else {
            const auto* actual = mapped<const std::uint32_t>(rt, keys) + tile * qsa_union_rows * qsa_union_groups_per_row;
            check.require(count == expected[tile].size() &&
                              std::equal(expected[tile].begin(), expected[tile].end(), actual),
                          "shared selection changed the ordered group union or a query mask");
            const std::vector<float> values(reference.begin() + offset, reference.begin() + offset + length);
            check.compare(values, result + offset, 1);
        }
    }
}

void verify_part_e(Metal4Runtime& rt, const PipelineCache& pipes, VerifyRun& vr, Random& rng) {
    vr.test("Q4 batched QSA dense and paired paths with identical partials", [&](Comparison& check) {
        Arena mem(rt);
        constexpr std::uint32_t cap = 2056, partitions = SpecVerifyPlan::qsa_partitions;
        auto fixture_rng = rng;
        const auto state = qsa_state(mem, cap, true);
        fill_qsa_q4_fixture(rt, state, cap, fixture_rng);
        const auto query = half_random(mem, fixture_rng, max_spec_m * Q, 0.65f);
        const auto gate = half_random(mem, fixture_rng, max_spec_m * Q, 0.55f);
        const auto dummy = mem.take(16, "unused short QSA selection");
        const auto union_counts = mem.elements<std::uint32_t>(max_spec_m, true);
        const auto o0 = mem.elements(max_spec_m * Q * partitions);
        const auto o1 = mem.elements(max_spec_m * Q * partitions);
        const auto ml0 = mem.elements(max_spec_m * num_attention_heads * partitions * 2);
        const auto ml1 = mem.elements(max_spec_m * num_attention_heads * partitions * 2);
        const auto result0 = mem.elements<Half>(max_spec_m * Q);
        const auto result1 = mem.elements<Half>(max_spec_m * Q);
        const auto same = [&](BufferSlice a, BufferSlice b, std::size_t size) {
            return std::memcmp(rt.map_shared(a).data(), rt.map_shared(b).data(), size) == 0;
        };

        for (const std::uint32_t rows : {2u, 3u, 4u, 5u, 6u, 7u, 8u}) {
            for (const std::uint32_t pos : {0u, 1u, 7u, 8u, 16u, 63u, 128u - rows, 129u - rows,
                                            127u, 128u, 136u, 191u, 255u - rows, 256u - rows, 257u - rows,
                                            281u, 504u, 1024u, 2048u - rows, 2049u - rows}) {
                const auto step = make_decode_step_state(pos, cap, rows);
                Batch batch(rt, "Q4 paired attention parity");
                // A zero union count selects the full scalar implementation.
                launch(rt, pipes.get<qsa_verify_sparse_fallback>(), step, {4, partitions, rows}, tg256, groups,
                       {query.buffer, state.keys, state.values, dummy, o0, ml0, union_counts}, false);
                launch(rt, pipes.get<qsa_sparse_flash_batch_q4kv>(), step, {4, partitions, rows}, tg256, groups,
                       {query.buffer, state.keys, state.values, dummy, o1, ml1});
                const auto count = constant(rt, partitions);
                const auto grid = Grid{num_attention_heads, rows, 1};
                launch(rt, pipes.get<qsa_sparse_combine_batch>(), step, grid, qsa_merge_group(partitions), groups,
                       {o0, ml0, gate.buffer, result0, count}, false);
                launch(rt, pipes.get<qsa_sparse_combine_batch>(), step, grid, qsa_merge_group(partitions), groups,
                       {o1, ml1, gate.buffer, result1, count}, false);
                (void)batch.finish();
                const auto location = " at position " + std::to_string(pos) + " with " + std::to_string(rows) + " rows";
                check.require(same(o0, o1, rows * Q * partitions * sizeof(float)), "partial vectors changed" + location);
                check.require(same(ml0, ml1, rows * num_attention_heads * partitions * 2 * sizeof(float)),
                              "partial softmax changed" + location);
                check.require(same(result0, result1, rows * Q * sizeof(Half)), "merged attention changed" + location);
                if (pos + rows <= qsa_query_pair_cache_tokens) {
                    const bool extra_group = rows % 2u == 0 && qsa_query_pair_starts_with_single(pos, rows);
                    Batch paired(rt, "Q4 attention query row pairs");
                    const auto pipeline = pos + rows <= qsa_short_cache_tokens
                        ? pipes.get<qsa_query_pair_q4kv>() : pipes.get<qsa_query_pair_wide_q4kv>();
                    launch(rt, pipeline, step,
                           {4, partitions, ceil_div(rows, 2u) + extra_group}, tg128, groups,
                           {query.buffer, state.keys, state.values, o1, ml1});
                    const auto pair_count = constant(rt, partitions);
                    launch(rt, pipes.get<qsa_sparse_combine_batch>(), step, grid, qsa_merge_group(partitions), groups,
                           {o1, ml1, gate.buffer, result1, pair_count}, false);
                    (void)paired.finish();
                    check.require(same(o0, o1, rows * Q * partitions * sizeof(float)),
                                  "query pairs changed partial vectors" + location);
                    check.require(same(ml0, ml1, rows * num_attention_heads * partitions * 2 * sizeof(float)),
                                  "query pairs changed partial softmax" + location);
                    check.require(same(result0, result1, rows * Q * sizeof(Half)),
                                  "query pairs changed merged attention" + location);
                }
            }
        }
    });

    vr.test("QSA split-KV MPP verifier against scalar causal attention", [&](Comparison& check) {
        Arena mem(rt);
        auto split_rng = rng;
        constexpr auto parts = SpecVerifyPlan::qsa_partitions;
        // 34 keys leave whole partitions empty and the final tile masked for one query.
        verify_dense_qsa_mpp(rt, pipes, mem, split_rng, check, 27, 7, parts);
        // 516 keys exercise the production dispatch and multiple KV tiles per partition.
        verify_dense_qsa_mpp(rt, pipes, mem, split_rng, check, 509, 7, parts);
    });

    vr.test("QSA sparse MPP preserves selected groups and falls back by tile", [&](Comparison& check) {
        auto sparse_rng = rng;
        verify_sparse_qsa_mpp(rt, pipes, check, sparse_rng, 2045u, 8u, ~0u);
        verify_sparse_qsa_mpp(rt, pipes, check, sparse_rng, 8192u, 8u, 1u);
        verify_sparse_qsa_mpp(rt, pipes, check, sparse_rng, 8191u, 7u, 0u);
    });

    // 1. Part E WY DeltaNet + GQA/MPP QSA + Fast Indexer prefill parity.
    vr.test("Part E WY DeltaNet + GQA/MPP QSA + Fast Indexer prefill parity", [&](Comparison& check) {
        check.require(pipes.has_mpp, "M5 MPP matmul2d pipelines not available on this device");
        Arena mem(rt);

        // 1a: 4-Stage Chunkwise WY Parallel DeltaNet Prefill (T=130 = 2 full 64-tok chunks + 2-tok tail)
        //     vs exact serial deltanet_prefill_chunk_kernel!
        {
            constexpr std::uint32_t T = 130;
            constexpr std::uint32_t num_chunks = ceil_div(T, 64u);
            constexpr std::uint32_t t_pad = num_chunks * 64u;
            const auto qkv = half_random(mem, rng, std::size_t{T} * DQKV, 0.25f);
            const auto z = half_random(mem, rng, std::size_t{T} * DV, 0.25f);
            const auto a = half_random(mem, rng, std::size_t{T} * DH, 0.35f);
            const auto b = half_random(mem, rng, std::size_t{T} * DH, 0.35f);
            const auto conv_w = half_random(mem, rng, std::size_t{DQKV} * C, 0.20f);
            const auto norm_w = half_random(mem, rng, DVD, 0.10f, 1.0f);
            const auto a_log_v = floats(rng, DH, 0.30f);
            const auto dt_bias_v = floats(rng, DH, 0.25f);
            const auto a_log = upload(mem, a_log_v), dt_bias = upload(mem, dt_bias_v);
            const auto conv_init = half_random(mem, rng, std::size_t{DQKV} * C, 0.20f);
            const auto rec_init_v = floats(rng, std::size_t{DH} * DKD * DVD, 0.12f);

            const auto conv_wy = mem.elements<Half>(std::size_t{DQKV} * C);
            const auto conv_ser = mem.elements<Half>(std::size_t{DQKV} * C);
            std::memcpy(mapped<Half>(rt, conv_wy), mapped<const Half>(rt, conv_init.buffer), std::size_t{DQKV} * C * sizeof(Half));
            std::memcpy(mapped<Half>(rt, conv_ser), mapped<const Half>(rt, conv_init.buffer), std::size_t{DQKV} * C * sizeof(Half));
            const auto rec_wy = upload(mem, rec_init_v);
            const auto rec_ser = upload(mem, rec_init_v);
            const auto out_wy = mem.elements<Half>(std::size_t{T} * DV);
            const auto out_ser = mem.elements<Half>(std::size_t{T} * DV);

            const auto wy_q_hat = mem.elements<Half>(std::uint64_t{linear_num_key_heads} * t_pad * 128u);
            const auto wy_k_hat = mem.elements<Half>(std::uint64_t{linear_num_key_heads} * t_pad * 128u);
            const auto wy_v_conv = mem.elements<Half>(std::uint64_t{DH} * t_pad * 128u);
            const auto wy_g_log = mem.elements(std::uint64_t{DH} * t_pad);
            const auto wy_beta = mem.elements(std::uint64_t{DH} * t_pad);
            const auto wy_W = mem.elements<Half>(std::uint64_t{DH} * t_pad * 128u);
            const auto wy_U = mem.elements<Half>(std::uint64_t{DH} * t_pad * 128u);
            const auto wy_qk_causal = mem.elements<Half>(std::uint64_t{DH} * num_chunks * 64u * 64u);
            const auto wy_G_last = mem.elements(std::uint64_t{DH} * num_chunks);
            const auto wy_q_scaled = mem.elements<Half>(std::uint64_t{DH} * t_pad * 128u);
            const auto wy_k_decay = mem.elements<Half>(std::uint64_t{DH} * t_pad * 128u);
            const auto wy_o_raw = mem.elements(std::uint64_t{T} * DH * DVD);

            const auto dp = delta_params(T);
            {
                Batch batch(rt, "Part E WY DeltaNet T=130");
                const auto dp_buf = constant(rt, dp);
                launch(rt, pipes.get<dn_prefill_conv_prep>(), dp_buf, {2u * linear_num_key_heads + DH, 1u}, tg256, groups,
                       {qkv.buffer, a.buffer, b.buffer, conv_wy, conv_w.buffer, a_log, dt_bias,
                        wy_q_hat, wy_k_hat, wy_v_conv, wy_g_log, wy_beta});
                launch(rt, pipes.get_mpp<dn_prefill_wy_factor>(), dp_buf, {DH, num_chunks, 1u}, tg128, groups,
                       {wy_q_hat, wy_k_hat, wy_v_conv, wy_g_log, wy_beta,
                        wy_W, wy_U, wy_qk_causal, wy_G_last, wy_q_scaled, wy_k_decay});
                launch(rt, pipes.get_mpp<dn_prefill_wy_rec>(), dp_buf, {DH, ceil_div(DVD, 32u), 1u}, tg128, groups,
                       {wy_q_scaled, wy_k_decay, wy_W, wy_U, wy_qk_causal, wy_G_last, rec_wy, wy_o_raw});
                launch(rt, pipes.get<dn_prefill_out_norm>(), dp_buf, {ceil_div(T * DH, 8u)}, tg256, groups,
                       {wy_o_raw, z.buffer, norm_w.buffer, out_wy});
                launch(rt, pipes.get<dn_prefill>(), dp_buf, {linear_num_key_heads, 1u}, tg256, groups,
                       {qkv.buffer, z.buffer, a.buffer, b.buffer, conv_ser, conv_w.buffer, a_log, dt_bias,
                        norm_w.buffer, rec_ser, out_ser}, false);
                (void)batch.finish();
            }
            std::vector<float> out_ser_f(std::size_t{T} * DV), conv_ser_f(std::size_t{DQKV} * C);
            const auto* os_h = mapped<const Half>(rt, out_ser);
            const auto* cs_h = mapped<const Half>(rt, conv_ser);
            for (std::size_t i = 0; i < out_ser_f.size(); ++i) out_ser_f[i] = static_cast<float>(os_h[i]);
            for (std::size_t i = 0; i < conv_ser_f.size(); ++i) conv_ser_f[i] = static_cast<float>(cs_h[i]);
            check.compare(out_ser_f, mapped<Half>(rt, out_wy), 8);
            check.compare(conv_ser_f, mapped<Half>(rt, conv_wy), 1);
            check.compare({mapped<const float>(rt, rec_ser), std::size_t{DH} * DKD * DVD}, mapped<float>(rt, rec_wy), 8);
        }

        // Dense Q4KV prefill, including the partially filled last query group.
        verify_dense_qsa_mpp(rt, pipes, mem, rng, check, 48, 17, 1);

        // 1c: Fast MPP Indexer Scoring + Sparse GQA8 Q4KV FlashPrefill (pos=2080, T=40 -> kv_len=2120 > 2051).
        {
            constexpr std::uint32_t pos = 2080, T = 40, kv_len = pos + T, cap = 2200;
            constexpr std::uint32_t complete = kv_len / indexer_compress_ratio; // 530 > 512!
            constexpr std::uint32_t group_cap = ceil_div(cap, indexer_compress_ratio);
            constexpr std::uint64_t hb = qsa_q4_head_bytes(head_dim);
            auto state = qsa_state(mem, cap, true);
            auto* k_dst = mapped<std::uint8_t>(rt, state.keys);
            auto* v_dst = mapped<std::uint8_t>(rt, state.values);
            for (std::uint32_t p_i = 0; p_i < kv_len; ++p_i) {
                for (std::uint32_t kh = 0; kh < num_key_value_heads; ++kh) {
                    auto* kp = k_dst + (std::size_t{p_i} * num_key_value_heads + kh) * hb;
                    auto* vp = v_dst + (std::size_t{p_i} * num_key_value_heads + kh) * hb;
                    std::memset(kp, 0, hb);
                    std::memset(vp, 0, hb);
                    for (std::uint32_t g = 0; g < head_dim / 32u; ++g) {
                        const Half sk = static_cast<Half>(0.02f + 0.01f * std::abs(rng.symmetric()));
                        const Half sv = static_cast<Half>(0.02f + 0.01f * std::abs(rng.symmetric()));
                        std::memcpy(kp + head_dim / 2u + g * 2u, &sk, 2);
                        std::memcpy(vp + head_dim / 2u + g * 2u, &sv, 2);
                        for (std::uint32_t e = 0; e < 32u; e += 2) {
                            kp[g * 16u + (e / 2u)] = static_cast<std::uint8_t>(rng.next() & 0xFFu);
                            vp[g * 16u + (e / 2u)] = static_cast<std::uint8_t>(rng.next() & 0xFFu);
                        }
                    }
                }
            }
            const auto gk = half_random(mem, rng, std::size_t{complete} * indexer_head_dim, 0.35f);
            std::memcpy(mapped<Half>(rt, state.group_keys), mapped<const Half>(rt, gk.buffer),
                        std::size_t{complete} * indexer_head_dim * sizeof(Half));
            const auto idx_q = half_random(mem, rng, std::size_t{T} * indexer_n_heads * indexer_head_dim, 0.35f);
            std::vector<std::int32_t> counts_v(kv_len + 1u, 1);
            counts_v[0] = 0;
            const auto counts = mem.put(std::span<const std::int32_t>(counts_v));
            const auto bounds = mem.elements<std::uint32_t>(4u * T);
            const auto scores_fast = mem.elements(std::size_t{T} * complete, true);
            const auto scores_ref = mem.elements(std::size_t{T} * complete, true);
            const auto sel = mem.elements<std::int32_t>(std::size_t{T} * indexer_max_selected);
            const auto q = half_random(mem, rng, std::size_t{T} * Q, 0.40f);
            const auto gate = half_random(mem, rng, std::size_t{T} * Q, 0.60f);
            const auto out_gqa = mem.elements<Half>(std::size_t{T} * Q);
            const auto out_ref = mem.elements<Half>(std::size_t{T} * Q);

            const QSAIndexerParams ip{1, T, kv_len, H, indexer_n_heads, 1u, indexer_head_dim, rotary_dim,
                                      indexer_compress_ratio, indexer_budget, complete, group_cap, 1u, 1u,
                                      rms_norm_eps, 1.0f / std::sqrt(static_cast<float>(indexer_head_dim))};
            const QSAParams qp{1, T, kv_len, cap, H, num_attention_heads, num_key_value_heads, head_dim, rotary_dim,
                               indexer_max_selected, rms_norm_eps, 1.0f / std::sqrt(static_cast<float>(head_dim))};
            {
                Batch batch(rt, "Part E QSA fast indexer + GQA8 sparse Q4KV");
                const auto count_arg = constant(rt, kv_len + 1u);
                const auto win_arg = constant(rt, std::array{0u, T});
                launch(rt, pipes.get<idx_bounds>(), ip, {1}, {1}, threads, {counts, count_arg, bounds});
                launch(rt, pipes.get_mpp<qsa_idx_score_fast>(), ip,
                       {ceil_div(complete, 64u), ceil_div(T, 32u), 1u}, tg128, groups,
                       {idx_q.buffer, state.group_keys, bounds, scores_fast, win_arg}, false);
                launch(rt, pipes.get<idx_score>(), ip, {ceil_div(complete, 8u), T, 1u}, tg256, groups,
                       {idx_q.buffer, state.group_keys, bounds, scores_ref, win_arg}, true);
                launch(rt, pipes.get<index_kernel>(), ip, {T, 1u}, tg256, groups,
                       {scores_fast, bounds, counts, count_arg, sel, win_arg});
                launch(rt, pipes.get<qsa_sparse_prefill_q4kv_gqa>(), qp, {num_key_value_heads, T, 1u}, tg128, groups,
                       {q.buffer, gate.buffer, state.keys, state.values, sel, out_gqa}, false);
                launch(rt, pipes.get<qsa_sparse_prefill_q4kv>(), qp, {num_attention_heads, T, 1u}, tg256, groups,
                       {q.buffer, gate.buffer, state.keys, state.values, sel, out_ref}, false);
                (void)batch.finish();
            }
            check.compare({mapped<const float>(rt, scores_ref), std::size_t{T} * complete},
                          mapped<float>(rt, scores_fast), 6);
            std::vector<float> ref_f(std::size_t{T} * Q);
            const auto* rh = mapped<const Half>(rt, out_ref);
            for (std::size_t i = 0; i < ref_f.size(); ++i) ref_f[i] = static_cast<float>(rh[i]);
            check.compare(ref_f, mapped<Half>(rt, out_gqa), 6);
        }
    });

    vr.test("Part E DeltaNet matrix and packed verifier widths 2 to 8 and rollback", [&](Comparison& check) {
        Arena mem(rt);
        Random matrix_rng{20261211};
        constexpr std::size_t history_size = std::size_t{DQKV} * C;
        constexpr std::size_t recurrent_size = std::size_t{DH} * DKD * DVD;
        constexpr auto rows = DQKV + DV + 2u * DH;
        const auto x = upload(mem, floats(matrix_rng, 8u * H, 0.30f));
        const auto qkv_w = affine_q4(mem, matrix_rng, DQKV, H, 64, 0x1p-10f).buffer;
        const auto z_w = affine_q4(mem, matrix_rng, DV, H, 64, 0x1p-10f).buffer;
        const auto a_w = affine_q4(mem, matrix_rng, DH, H, 64, 0x1p-10f).buffer;
        const auto b_w = affine_q4(mem, matrix_rng, DH, H, 64, 0x1p-10f).buffer;
        const auto conv_w = half_random(mem, matrix_rng, std::size_t{DQKV} * C, 0.2f).buffer;
        const auto history = half_random(mem, matrix_rng, history_size, 0.2f).buffer;
        const auto a_log = half_random(mem, matrix_rng, DH, 0.3f).buffer;
        const auto dt_bias = half_random(mem, matrix_rng, DH, 0.25f).buffer;
        const auto recurrent = upload(mem, floats(matrix_rng, recurrent_size, 0.12f));

        struct Outputs { BufferSlice history, backup, convolved, z, a, b, raw, recurrent; };
        auto allocate_outputs = [&]() -> Outputs {
            return {mem.elements<Half>(history_size), mem.elements<Half>(history_size), mem.elements(8u * DQKV),
                    mem.elements(8u * DV), mem.elements(8u * DH), mem.elements(8u * DH),
                    mem.elements<Half>(8u * DQKV), mem.elements(recurrent_size)};
        };
        const auto scalar = allocate_outputs();
        const auto matrix = allocate_outputs();
        const auto packed = allocate_outputs();
        const std::array weights{qkv_w, z_w, a_w, b_w};
        constexpr std::array widths{DQKV, DV, DH, DH};
        std::array<BufferSlice, 4> packed_weights{};
        for (std::size_t i = 0; i < widths.size(); ++i) {
            packed_weights[i] = mem.take(weights[i].size_bytes, "Packed DeltaNet fixture weights");
            pack_delta_projection(rt.map_shared(weights[i]).data(), rt.map_shared(packed_weights[i]).data(), widths[i]);
        }
        const auto fragments = mem.elements(8u * H);
        std::array<std::vector<std::byte>, 5> matrix_reference;
        for (const auto width : {8u, 2u, 3u, 4u, 5u, 6u, 7u}) {
            auto project = [&](const Outputs& out, bool use_matrix) {
                std::memcpy(mapped<Half>(rt, out.history), mapped<Half>(rt, history), history_size * sizeof(Half));
                // Unwritten outputs must fail even when an earlier run filled these buffers.
                for (const auto buf : {out.backup, out.convolved, out.z, out.a, out.b, out.raw})
                    std::memset(rt.map_shared(buf).data(), 0xff, buf.size_bytes);
                auto dp = delta_params(width);
                dp.reserved_tail = use_matrix;
                Batch batch(rt, "DeltaNet verifier projection comparison");
                launch(rt, pipes.get<dn_in_proj_conv_batch>(), dp,
                       {ceil_div(rows, use_matrix ? 32u : 8u), 1}, tg128, groups,
                       {x, qkv_w, z_w, a_w, b_w, out.history, out.backup, conv_w,
                        out.convolved, out.z, out.a, out.b, out.raw}, false);
                (void)batch.finish();
            };
            project(scalar, false);
            project(matrix, true);
            std::memcpy(mapped<Half>(rt, packed.history), mapped<Half>(rt, history), history_size * sizeof(Half));
            for (const auto buf : {packed.backup, packed.convolved, packed.z, packed.a, packed.b, packed.raw})
                std::memset(rt.map_shared(buf).data(), 0xff, buf.size_bytes);
            {
                Batch batch(rt, "Packed DeltaNet projection parity");
                const auto dp = delta_params(width);
                launch(rt, pipes.get<dn_pack_verify_fragments>(), dp, {1, H / 8u}, {32}, groups, {x, fragments});
                launch(rt, pipes.get<dn_in_proj_conv_packed>(), dp, {ceil_div(rows, 32u)}, tg128, groups,
                       {fragments, packed_weights[0], packed_weights[1], packed_weights[2], packed_weights[3],
                        packed.history, packed.backup, conv_w, packed.convolved, packed.z, packed.a, packed.b, packed.raw},
                       false);
                (void)batch.finish();
            }
            const auto exact = [&](BufferSlice expected, BufferSlice actual, std::uint64_t bytes) {
                return std::memcmp(rt.map_shared(expected).data(), rt.map_shared(actual).data(), bytes) == 0;
            };
            check.require(exact(matrix.history, packed.history, matrix.history.size_bytes) &&
                          exact(matrix.backup, packed.backup, matrix.backup.size_bytes),
                          "packing changed the DeltaNet convolution state");
            const std::array matrix_outputs{matrix.convolved, matrix.z, matrix.a, matrix.b, matrix.raw};
            const std::array packed_outputs{packed.convolved, packed.z, packed.a, packed.b, packed.raw};
            for (std::size_t i = 0; i < matrix_outputs.size(); ++i) {
                check.require(exact(matrix_outputs[i], packed_outputs[i], matrix_outputs[i].size_bytes / 8u * width),
                              "packing changed a DeltaNet projection or convolution output");
                const auto bytes = rt.map_shared(matrix_outputs[i]).first(matrix_outputs[i].size_bytes / 8u * width);
                if (width == 8u) matrix_reference[i].assign(bytes.begin(), bytes.end());
                check.require(std::equal(bytes.begin(), bytes.end(), matrix_reference[i].begin()),
                              "matrix projection changed the common prefix across verifier widths");
            }

            auto unchanged_backup = [&](const Outputs& out) {
                return std::memcmp(mapped<Half>(rt, history), mapped<Half>(rt, out.backup),
                                   history_size * sizeof(Half)) == 0;
            };
            auto compare = [&](std::string_view name, const auto* ref, const auto* got, std::size_t count,
                               double max_absolute, double max_relative_rms) {
                double maximum = 0, error_sq = 0, ref_sq = 0;
                for (std::size_t i = 0; i < count; ++i) {
                    const double expected = ref[i], error = double(got[i]) - expected;
                    maximum = std::max(maximum, std::abs(error));
                    error_sq += error * error;
                    ref_sq += expected * expected;
                }
                const double relative_rms = std::sqrt(error_sq / std::max(ref_sq, 1e-30));
                const auto label = std::string(name) + " M=" + std::to_string(width);
                check.require(maximum <= max_absolute && relative_rms <= max_relative_rms,
                              label + " max_abs=" + std::to_string(maximum) +
                              " relative_rms=" + std::to_string(relative_rms));
                if (check.metrics)
                    std::cerr << label << " max_abs=" << maximum << " relative_rms=" << relative_rms << '\n';
            };
            check.require(unchanged_backup(scalar) && unchanged_backup(matrix), "projection changed convolution backup");
            // Z/A/B are FP32 throughout. Raw QKV and convolution history cross an FP16 rounding boundary.
            compare("Z", mapped<float>(rt, scalar.z), mapped<float>(rt, matrix.z), width * DV, 2e-5, 4e-6);
            compare("A", mapped<float>(rt, scalar.a), mapped<float>(rt, matrix.a), width * DH, 2e-5, 4e-6);
            compare("B", mapped<float>(rt, scalar.b), mapped<float>(rt, matrix.b), width * DH, 2e-5, 4e-6);
            compare("raw QKV", mapped<Half>(rt, scalar.raw), mapped<Half>(rt, matrix.raw), width * DQKV, 1e-3, 1e-4);
            compare("convolution", mapped<float>(rt, scalar.convolved), mapped<float>(rt, matrix.convolved),
                    width * DQKV, 2e-4, 1e-4);
            compare("verified history", mapped<Half>(rt, scalar.history), mapped<Half>(rt, matrix.history),
                    history_size, 1e-3, 1e-4);
            for (const auto committed : {1u, width - 1u}) {
                auto rollback = [&](const Outputs& out) {
                    auto dp = delta_params(committed);
                    dp.reserved = width;
                    Batch batch(rt, "DeltaNet verifier partial rollback comparison");
                    launch(rt, pipes.get<dn_conv_rollback>(), dp, {ceil_div(DQKV, 256u), 1}, tg256, groups,
                           {out.backup, out.raw, out.history}, false);
                    launch(rt, pipes.get<dn_regtiled_commit>(), dp, {DH, 1}, Grid{512}, groups,
                           {out.convolved, out.a, out.b, a_log, dt_bias, recurrent, out.recurrent}, false);
                    (void)batch.finish();
                };
                rollback(scalar);
                rollback(matrix);
                rollback(packed);
                check.require(exact(matrix.history, packed.history, matrix.history.size_bytes) &&
                              exact(matrix.recurrent, packed.recurrent, matrix.recurrent.size_bytes),
                              "packing changed the DeltaNet rollback state");
                check.require(unchanged_backup(scalar) && unchanged_backup(matrix), "rollback changed convolution backup");
                compare("rolled-back history", mapped<Half>(rt, scalar.history), mapped<Half>(rt, matrix.history),
                        history_size, 1e-3, 1e-4);
                compare("rolled-back recurrent state", mapped<float>(rt, scalar.recurrent),
                        mapped<float>(rt, matrix.recurrent), recurrent_size, 1e-3, 3e-4);
            }
        }
    });

    // 2. Part E M=8 speculative verify + rollback parity (DeltaNet + QSA Q4KV + Q3/Q4 dedup MoE).
    vr.test("Part E M=8 speculative verify + rollback parity (DeltaNet + QSA Q4KV + Q3/Q4 dedup MoE)", [&](Comparison& check) {
        Arena mem(rt);
        constexpr std::uint32_t M = 8;

        // 2a: M=8 Q3_G64 and Q4_G128 dedup MoE with U > 40 unique experts (E=64, TopK=8 -> U=56!).
        {
            constexpr std::uint32_t ne = 64;
            const auto x_ref = floats(rng, M * H, 0.30f);
            const auto streams_init = floats(rng, M * SH, 0.20f);
            const auto inject_ref = floats(rng, M * S, 0.70f);
            const auto sg = affine_q4(mem, rng, SI, H, 64, 0x1p-12f);
            const auto su = affine_q4(mem, rng, SI, H, 64, 0x1p-12f);
            const auto sd = affine_q4(mem, rng, H, SI, 64, 0x1p-11f);
            const auto sw = affine_q4(mem, rng, 1, H, 64, 0x1p-12f);
            const auto gu_q3 = small_q3(mem, rng, ne * 2 * I, H, 0x1p-11f);
            const auto dn_q3 = small_q3(mem, rng, ne * H, I, 0x1p-10f);
            const auto gu_q4 = affine_q4(mem, rng, ne * 2 * I, H, 128, 0x1p-12f);
            const auto dn_q4 = affine_q4(mem, rng, ne * H, I, 128, 0x1p-11f);

            // Give consecutive tokens overlapping sets of eight winning experts.
            std::vector<float> rlogits_ref(M * ne, -4.0f);
            for (std::uint32_t m = 0; m < M; ++m) {
                for (std::uint32_t k = 0; k < TopK; ++k) {
                    const std::uint32_t eid = (m * 7u + k) % ne;
                    rlogits_ref[m * ne + eid] = 3.0f - 0.15f * float(k) + 0.03f * float(m);
                }
            }
            // Experts 3 and 35 share a SIMD lane and tie for token 4's last slot.
            rlogits_ref[4 * ne + 3] = rlogits_ref[4 * ne + 35];
            const auto input = upload(mem, x_ref);
            const auto rlogits = upload(mem, rlogits_ref);
            const auto inject = upload(mem, inject_ref);
            const auto topk_idx = mem.elements<std::int32_t>(M * TopK);
            const auto topk_w = mem.elements(M * TopK);
            const auto u_cnt = mem.elements<std::uint32_t>(1);
            const auto u_ids = mem.elements<std::uint32_t>(max_spec_unique_experts);
            const auto u_mask = mem.elements<std::uint32_t>(max_spec_unique_experts);
            const auto u_smap = mem.elements<std::int32_t>(max_spec_unique_experts * M);
            const auto ind_args = mem.elements<std::uint32_t>(3);
            const auto inter = mem.elements<Half>(M * (TopK + 1) * I);
            const auto sh_w = mem.elements(M);

            // Also verify moe_router_proj_batch at M=8!
            {
                const auto rw = half_random(mem, rng, ne * H, 0.08f);
                const auto rproj_out = mem.elements(M * ne);
                Batch batch(rt, "Part E M=8 router proj");
                launch(rt, pipes.get<moe_router_proj_batch>(), MoEParams{M, H, ne, TopK, I, SI, 1u, 0u},
                       {ceil_div(ne, 8u)}, tg128, groups, {input, rw.buffer, rproj_out}, false);
                (void)batch.finish();
                std::vector<float> rp_ref(M * ne);
                cpu_ref::matmul2d(x_ref, rw.ref, rp_ref, M, ne, H, H, H, ne, false, true);
                check.compare(rp_ref, mapped<float>(rt, rproj_out), 2);
            }

            for (const bool use_q3 : {true, false}) {
                const auto streams = upload(mem, streams_init);
                const auto sq_out = mem.elements(M * S, true);
                const MoEParams mp{M, H, ne, TopK, I, SI, 1u, 0u};
                auto mp_gu = mp;
                mp_gu.reserved = moe_flag_interleaved_gate_up;
                auto mp_dr = mp;
                mp_dr.reserved = moe_flag_fuse_hc_inject | moe_flag_accum_stream_sq;
                {
                    Batch batch(rt, use_q3 ? "Part E M=8 Q3 dedup MoE" : "Part E M=8 Q4 dedup MoE");
                    launch(rt, pipes.get<moe_dedup_plan>(), mp, {1}, tg256, groups,
                           {rlogits, topk_idx, topk_w, u_cnt, u_ids, u_mask, u_smap, ind_args});
                    launch(rt, use_q3 ? pipes.get<moe_q3_gu_dedup>() : pipes.get<moe_q4_gu_dedup>(), mp_gu,
                           {ceil_div(I, 16u), TopK * M + 1}, tg256, groups,
                           {input, u_cnt, u_ids, u_mask, u_smap, use_q3 ? gu_q3.buffer : gu_q4.buffer,
                            sg.buffer, su.buffer, sw.buffer, inter, sh_w});
                    launch(rt, use_q3 ? pipes.get<moe_q3_dr_dedup>() : pipes.get<moe_q4_dr_dedup>(), mp_dr,
                           {ceil_div(H, 4u)}, Grid{64}, groups,
                           {inter, u_cnt, u_ids, u_mask, u_smap, topk_w, sh_w,
                            use_q3 ? dn_q3.buffer : dn_q4.buffer, sd.buffer, streams, inject, sq_out}, false);
                    (void)batch.finish();
                }
                const std::uint32_t u_got = *mapped<const std::uint32_t>(rt, u_cnt);
                check.require(mapped<const std::int32_t>(rt, topk_idx)[4 * TopK + TopK - 1] == 3,
                              "batched router must prefer the lower expert ID when the cutoff scores tie");
                check.require(u_got > 40u && u_got <= max_spec_unique_experts,
                              "expected U > 40 for M=8 dedup MoE, got " + std::to_string(u_got));
                const auto& gu_ref = use_q3 ? gu_q3.ref : gu_q4.ref;
                const auto& dn_ref = use_q3 ? dn_q3.ref : dn_q4.ref;
                std::vector<float> y_all(M * H), row;
                const verify_detail::MoeReferenceWeights weights{gu_ref, dn_ref, sg.ref, su.ref, sd.ref, sw.ref};
                for (std::uint32_t m = 0; m < M; ++m) {
                    verify_detail::moe_reference_row(std::span(x_ref).subspan(m * H, H),
                        std::span(rlogits_ref).subspan(m * ne, ne), weights, true, row);
                    std::copy(row.begin(), row.end(), y_all.begin() + m * H);
                }
                auto s_ref = streams_init;
                cpu_ref::hyper_connection_inject(s_ref, y_all, inject_ref, M);
                std::vector<float> sq_ref(M * S, 0.0f);
                for (std::uint32_t m = 0; m < M; ++m)
                    for (std::uint32_t s = 0; s < S; ++s)
                        for (std::uint32_t j = 0; j < H; ++j)
                            sq_ref[m * S + s] += s_ref[(m * S + s) * H + j] * s_ref[(m * S + s) * H + j];
                check.compare(s_ref, mapped<float>(rt, streams), 4);
                check.compare(sq_ref, mapped<float>(rt, sq_out), 4);
            }
        }

        // 2b: M=8 DeltaNet verify + rollback (committed=5 & committed=1) vs sequential M=1 ground truth.
        {
            const auto x_v = floats(rng, M * H, 0.30f);
            const auto x_buf = upload(mem, x_v);
            const auto wqkv = affine_q4(mem, rng, DQKV, H, 64, 0x1p-12f);
            const auto wz = affine_q4(mem, rng, DV, H, 64, 0x1p-12f);
            const auto wa = affine_q4(mem, rng, DH, H, 64, 0x1p-12f);
            const auto wb = affine_q4(mem, rng, DH, H, 64, 0x1p-12f);
            const auto conv_w = half_random(mem, rng, std::size_t{DQKV} * C, 0.20f);
            const auto a_log = half_random(mem, rng, DH, 0.30f);
            const auto dt_bias = half_random(mem, rng, DH, 0.25f);
            const auto norm_w = half_random(mem, rng, DVD, 0.10f, 1.0f);
            const auto conv_init = half_random(mem, rng, std::size_t{DQKV} * C, 0.20f);
            const auto rec_init_v = floats(rng, std::size_t{DH} * DKD * DVD, 0.12f);

            const auto conv_m8 = mem.elements<Half>(std::size_t{DQKV} * C);
            const auto conv_bak = mem.elements<Half>(std::size_t{DQKV} * C);
            const auto rec_in = upload(mem, rec_init_v);
            const auto rec_out = mem.elements(std::size_t{DH} * DKD * DVD);
            const auto v_conv = mem.elements(std::size_t{M} * DQKV);
            const auto v_z = mem.elements(std::size_t{M} * DV);
            const auto v_a = mem.elements(std::size_t{M} * DH);
            const auto v_b = mem.elements(std::size_t{M} * DH);
            const auto v_raw = mem.elements<Half>(std::size_t{M} * DQKV);
            const auto out_m8 = mem.elements<Half>(std::size_t{M} * DV);
            std::memcpy(mapped<Half>(rt, conv_m8), mapped<const Half>(rt, conv_init.buffer), std::size_t{DQKV} * C * sizeof(Half));

            constexpr std::uint32_t total_proj_rows = DQKV + DV + 2 * DH;
            {
                Batch batch(rt, "Part E M=8 DeltaNet verify");
                const auto dp = delta_params(M);
                launch(rt, pipes.get<dn_in_proj_conv_batch>(), dp, {ceil_div(total_proj_rows, 8u), 1u}, tg128, groups,
                       {x_buf, wqkv.buffer, wz.buffer, wa.buffer, wb.buffer, conv_m8, conv_bak, conv_w.buffer,
                        v_conv, v_z, v_a, v_b, v_raw});
                launch(rt, pipes.get<dn_regtiled_verify>(), dp, {DH, 1u}, Grid{512}, groups,
                       {v_conv, v_z, v_a, v_b, a_log.buffer, dt_bias.buffer, norm_w.buffer, rec_in, rec_out, out_m8}, false);
                (void)batch.finish();
            }

            // Roll back to committed = 5 and compare against 5 sequential M=1 steps!
            constexpr std::uint32_t committed = 5;
            {
                auto dp_rb = delta_params(committed);
                dp_rb.reserved = M;
                Batch batch(rt, "Part E M=8 DeltaNet rollback");
                const auto dp_buf = constant(rt, dp_rb);
                launch(rt, pipes.get<dn_regtiled_commit>(), dp_buf, {DH, 1u}, Grid{512}, groups,
                       {v_conv, v_a, v_b, a_log.buffer, dt_bias.buffer, rec_in, rec_out}, false);
                launch(rt, pipes.get<dn_conv_rollback>(), dp_buf, {ceil_div(DQKV, 256u), 1u}, tg256, groups,
                       {conv_bak, v_raw, conv_m8}, false);
                (void)batch.finish();
            }
            const auto conv_m1 = mem.elements<Half>(std::size_t{DQKV} * C);
            std::memcpy(mapped<Half>(rt, conv_m1), mapped<const Half>(rt, conv_init.buffer), std::size_t{DQKV} * C * sizeof(Half));
            const auto rec_m1 = upload(mem, rec_init_v);
            const auto c1 = mem.elements(DQKV), z1 = mem.elements(DV), a1 = mem.elements(DH), b1 = mem.elements(DH);
            const auto out_m1 = mem.elements<Half>(DV);
            std::vector<float> out_m1_all(std::size_t{committed} * DV);
            for (std::uint32_t step = 0; step < committed; ++step) {
                Batch batch(rt, "Part E M=1 DeltaNet ref");
                const auto dp1 = delta_params(1);
                launch(rt, pipes.get<dn_in_proj_conv>(), dp1, {ceil_div(total_proj_rows, 8u), 1u}, tg128, groups,
                       {sub_slice(x_buf, std::uint64_t{step} * H * sizeof(float), H * sizeof(float)),
                        wqkv.buffer, wz.buffer, wa.buffer, wb.buffer, conv_m1, conv_w.buffer, c1, z1, a1, b1});
                launch(rt, pipes.get<dn_regtiled>(), dp1, {DH, 1u}, Grid{512}, groups,
                       {c1, z1, a1, b1, a_log.buffer, dt_bias.buffer, norm_w.buffer, rec_m1, out_m1}, false);
                (void)batch.finish();
                const auto* o1 = mapped<const Half>(rt, out_m1);
                for (std::uint32_t j = 0; j < DV; ++j) out_m1_all[step * DV + j] = static_cast<float>(o1[j]);
            }
            check.compare(out_m1_all, mapped<Half>(rt, out_m8), 4);
            std::vector<float> conv_m1_f(std::size_t{DQKV} * C);
            const auto* cm1 = mapped<const Half>(rt, conv_m1);
            for (std::size_t i = 0; i < conv_m1_f.size(); ++i) conv_m1_f[i] = static_cast<float>(cm1[i]);
            check.compare(conv_m1_f, mapped<Half>(rt, conv_m8), 1);
            check.compare({mapped<const float>(rt, rec_m1), std::size_t{DH} * DKD * DVD}, mapped<float>(rt, rec_out), 4);
        }

        // 2c: M=8 QSA Q4KV verify + ring rollback (pos=2098 -> kv_len=2106, crosses 2 groups; rollback to committed=3).
        {
            constexpr std::uint32_t pos = 2098, cap = 2200, committed = 3;
            constexpr std::uint32_t group_cap = ceil_div(cap, indexer_compress_ratio);
            constexpr std::uint32_t total_qsa_rows = 2 * Q + 2 * KV + indexer_qk_dim;
            constexpr std::uint64_t hb = qsa_q4_head_bytes(head_dim);
            auto st_m8 = qsa_state(mem, cap, true);
            auto st_m1 = qsa_state(mem, cap, true);
            st_m8.raw_keys_backup = mem.elements<Half>((indexer_compress_ratio + M) * qsa_raw_slot_elems, true);

            const auto wq = affine_q4(mem, rng, 2 * Q, H, 64, 0x1p-12f);
            const auto wk = affine_q4(mem, rng, KV, H, 64, 0x1p-12f);
            const auto wv = affine_q4(mem, rng, KV, H, 64, 0x1p-12f);
            const auto wiq = affine_q4(mem, rng, indexer_qk_dim, H, 64, 0x1p-12f);
            const auto qn = half_random(mem, rng, head_dim, 0.06f);
            const auto kn = half_random(mem, rng, head_dim, 0.06f);
            const auto iqn = half_random(mem, rng, indexer_head_dim, 0.07f);
            const auto ikn = half_random(mem, rng, indexer_head_dim, 0.07f);

            // Seed identical initial Q4KV + group_keys + 2-slot raw_keys tail (2098 % 4 == 2).
            for (std::uint32_t p_i = 0; p_i < pos; ++p_i) {
                for (std::uint32_t kh = 0; kh < num_key_value_heads; ++kh) {
                    const std::size_t off = (std::size_t{p_i} * num_key_value_heads + kh) * hb;
                    auto* kp = mapped<std::uint8_t>(rt, st_m8.keys) + off;
                    auto* vp = mapped<std::uint8_t>(rt, st_m8.values) + off;
                    for (std::uint32_t g = 0; g < head_dim / 32u; ++g) {
                        const Half s0 = static_cast<Half>(0.02f), s1 = static_cast<Half>(0.02f);
                        std::memcpy(kp + head_dim / 2u + g * 2u, &s0, 2);
                        std::memcpy(vp + head_dim / 2u + g * 2u, &s1, 2);
                        for (std::uint32_t e = 0; e < 16u; ++e) {
                            kp[g * 16u + e] = static_cast<std::uint8_t>(rng.next() & 0xFFu);
                            vp[g * 16u + e] = static_cast<std::uint8_t>(rng.next() & 0xFFu);
                        }
                    }
                }
            }
            const auto init_groups = pos / indexer_compress_ratio;
            for (std::size_t i = 0; i < std::size_t{init_groups} * indexer_head_dim; ++i)
                mapped<Half>(rt, st_m8.group_keys)[i] = static_cast<Half>(0.35f * rng.symmetric());
            for (std::size_t i = 0; i < 2u * qsa_raw_slot_elems; ++i)
                mapped<Half>(rt, st_m8.raw_keys)[i] = static_cast<Half>(0.30f * rng.symmetric());
            std::memcpy(rt.map_shared(st_m1.keys).data(), rt.map_shared(st_m8.keys).data(), st_m8.keys.size_bytes);
            std::memcpy(rt.map_shared(st_m1.values).data(), rt.map_shared(st_m8.values).data(), st_m8.values.size_bytes);
            std::memcpy(rt.map_shared(st_m1.group_keys).data(), rt.map_shared(st_m8.group_keys).data(), st_m8.group_keys.size_bytes);
            std::memcpy(rt.map_shared(st_m1.raw_keys).data(), rt.map_shared(st_m8.raw_keys).data(), st_m8.raw_keys.size_bytes);

            const auto x8_v = floats(rng, M * H, 0.30f);
            const auto x8 = upload(mem, x8_v);
            const auto st8_buf = mem.take(sizeof(DecodeStepState));
            *mapped<DecodeStepState>(rt, st8_buf) = make_decode_step_state(pos, cap, M);
            const auto qg8 = mem.elements(M * 2 * Q), k8 = mem.elements(M * KV), v8 = mem.elements(M * KV), iqk8 = mem.elements(M * indexer_qk_dim);
            const auto q8 = mem.elements<Half>(M * Q), g8 = mem.elements<Half>(M * Q), iq8 = mem.elements<Half>(M * indexer_n_heads * indexer_head_dim);
            const auto sc8 = mem.elements(M * group_cap), sel8 = mem.elements<std::int32_t>(M * indexer_max_selected);
            const auto po8 = mem.elements(std::uint64_t{M} * num_attention_heads * SpecVerifyPlan::qsa_partitions * head_dim);
            const auto pml8 = mem.elements(std::uint64_t{M} * num_attention_heads * SpecVerifyPlan::qsa_partitions * 2);
            const auto oh8 = mem.elements<Half>(M * Q);
            const QSAParams qp8{1, M, pos + M, cap, H, num_attention_heads, num_key_value_heads, head_dim, rotary_dim, 0,
                                rms_norm_eps, 1.0f / std::sqrt(static_cast<float>(head_dim))};
            // Compare raw FP32 projections before normalization and KV quantization.
            const auto packed = mem.elements(M * H);
            const auto qg_ref = mem.elements(M * 2 * Q), k_ref = mem.elements(M * KV);
            const auto v_ref = mem.elements(M * KV), iqk_ref = mem.elements(M * indexer_qk_dim);
            for (std::uint32_t rows = 2; rows <= M; ++rows) {
                auto shape = qp8;
                shape.query_len = rows;
                shape.kv_len = pos + rows;
                Batch batch(rt, "QSA packed projection parity");
                launch(rt, pipes.get<qsa_qkv_idx_proj_batch>(), shape, {ceil_div(total_qsa_rows, 16u)}, tg128, groups,
                       {x8, wq.buffer, wk.buffer, wv.buffer, wiq.buffer, qg_ref, k_ref, v_ref, iqk_ref});
                launch(rt, pipes.get<lm_head_pack_input>(), LmHeadParams{rows, H, 0, 0},
                       {H / 4u, rows}, tg256, threads, {x8, packed});
                launch(rt, pipes.get<qsa_qkv_idx_proj_packed>(), shape, {ceil_div(total_qsa_rows, 8u)}, tg128, groups,
                       {packed, wq.buffer, wk.buffer, wv.buffer, wiq.buffer, qg8, k8, v8, iqk8});
                (void)batch.finish();
                const auto matches = [&](BufferSlice expected, BufferSlice actual, std::size_t width) {
                    return std::memcmp(mapped<const float>(rt, expected), mapped<const float>(rt, actual),
                                       rows * width * sizeof(float)) == 0;
                };
                check.require(matches(qg_ref, qg8, 2 * Q) && matches(k_ref, k8, KV) &&
                              matches(v_ref, v8, KV) && matches(iqk_ref, iqk8, indexer_qk_dim),
                              "packed QSA projection changed a raw output");
            }
            {
                Batch batch(rt, "Part E M=8 QSA Q4KV verify + rollback");
                launch(rt, pipes.get<qsa_norm_rope_parallel_q4kv>(), st8_buf, {1u + 20u * M, 1u}, tg256, groups,
                       {qg8, k8, v8, iqk8, qn.buffer, kn.buffer, iqn.buffer, ikn.buffer,
                        q8, g8, st_m8.keys, st_m8.values, iq8, st_m8.raw_keys, st_m8.group_keys, st_m8.raw_keys_backup});
                launch(rt, pipes.get<qsa_idx_score_batch>(), st8_buf, {SpecVerifyPlan::idx_score_tgs, M, 1u}, tg256, groups,
                       {iq8, st_m8.group_keys, sc8});
                launch(rt, pipes.get<qsa_idx_topk_batch>(), st8_buf, {1, M}, tg256, groups, {sc8, sel8});
                launch(rt, pipes.get<qsa_sparse_flash_batch_q4kv>(), st8_buf, {4, SpecVerifyPlan::qsa_partitions, M}, tg256, groups,
                       {q8, st_m8.keys, st_m8.values, sel8, po8, pml8});
                launch(rt, pipes.get<qsa_sparse_combine_batch>(), st8_buf,
                       {num_attention_heads, M, 1u}, qsa_merge_group(SpecVerifyPlan::qsa_partitions), groups,
                       {po8, pml8, g8, oh8, constant(rt, SpecVerifyPlan::qsa_partitions)});
                launch(rt, pipes.get<qsa_ring_rollback>(), st8_buf, {1}, tg256, groups,
                       {st_m8.raw_keys_backup, st_m8.raw_keys, constant(rt, committed)}, false);
                (void)batch.finish();
            }
            // Run `committed` sequential M=1 steps on st_m1 and compare output & rolled-back raw_keys ring!
            const auto st1_buf = mem.take(sizeof(DecodeStepState));
            const auto oh1 = mem.elements<Half>(Q);
            std::vector<float> oh1_all(std::size_t{committed} * Q);
            for (std::uint32_t step = 0; step < committed; ++step) {
                *mapped<DecodeStepState>(rt, st1_buf) = make_decode_step_state(pos + step, cap, 1);
                const QSAParams qp1{1, 1, pos + step + 1, cap, H, num_attention_heads, num_key_value_heads, head_dim, rotary_dim, 0,
                                    rms_norm_eps, 1.0f / std::sqrt(static_cast<float>(head_dim))};
                Batch batch(rt, "Part E M=1 QSA Q4KV ref");
                launch(rt, pipes.get<qsa_qkv_idx_proj>(), qp1, {ceil_div(total_qsa_rows, 8u), 1u}, tg128, groups,
                       {sub_slice(x8, std::uint64_t{step} * H * sizeof(float), H * sizeof(float)),
                        wq.buffer, wk.buffer, wv.buffer, wiq.buffer, qg8, k8, v8, iqk8});
                launch(rt, pipes.get<qsa_norm_rope_fused_q4kv>(), st1_buf, {19, 1u}, tg256, groups,
                       {qg8, k8, v8, iqk8, qn.buffer, kn.buffer, iqn.buffer, ikn.buffer,
                        q8, g8, st_m1.keys, st_m1.values, iq8, st_m1.raw_keys, st_m1.group_keys});
                launch(rt, pipes.get<qsa_idx_score_decode>(), st1_buf, {FusedDecodePlan::idx_score_tgs, 1u}, tg256, groups,
                       {iq8, st_m1.group_keys, sc8});
                launch(rt, pipes.get<qsa_idx_topk_fast>(), st1_buf, {1}, tg256, groups, {sc8, sel8});
                launch(rt, pipes.get<qsa_sparse_flash_q4kv>(), st1_buf, {4, FusedDecodePlan::qsa_partitions, 1u}, tg256, groups,
                       {q8, st_m1.keys, st_m1.values, sel8, po8, pml8});
                launch(rt, pipes.get<qsa_sparse_combine>(), st1_buf,
                       {num_attention_heads, 1u}, qsa_merge_group(FusedDecodePlan::qsa_partitions), groups,
                       {po8, pml8, g8, oh1, constant(rt, FusedDecodePlan::qsa_partitions)}, false);
                (void)batch.finish();
                const auto* h1 = mapped<const Half>(rt, oh1);
                for (std::uint32_t j = 0; j < Q; ++j) oh1_all[step * Q + j] = static_cast<float>(h1[j]);
            }
            check.compare(oh1_all, mapped<Half>(rt, oh8), 4);
            // Active ring tail after pos+committed = 2101 has (2101 % 4) = 1 slot (slot 0)!
            const std::uint32_t tail_slots = (pos + committed) % indexer_compress_ratio;
            std::vector<float> ring_m1_f(std::size_t{tail_slots} * qsa_raw_slot_elems);
            const auto* r1 = mapped<const Half>(rt, st_m1.raw_keys);
            for (std::size_t i = 0; i < ring_m1_f.size(); ++i) ring_m1_f[i] = static_cast<float>(r1[i]);
            check.compare(ring_m1_f, mapped<Half>(rt, st_m8.raw_keys), 2);
        }

        // 2d: M=8 PLE batch + history rollback (committed=5) vs 5 sequential M=1 PLE steps.
        {
            constexpr std::uint32_t committed = 5;
            const auto s_init = floats(rng, M * SH, 0.20f);
            const auto k_v = floats(rng, M * SH, 0.25f);
            const auto v_v = floats(rng, M * H, 0.25f);
            const auto hist_init = floats(rng, std::size_t{SH} * ple_conv_history, 0.15f);
            const auto nk = half_random(mem, rng, SH, 0.08f);
            const auto nq = half_random(mem, rng, SH, 0.08f);
            const auto nc = half_random(mem, rng, SH, 0.08f);
            const auto cw = half_random(mem, rng, std::size_t{SH} * ple_conv_kernel_size, 0.15f);

            const auto s_m8 = upload(mem, s_init), k_buf = upload(mem, k_v), v_buf = upload(mem, v_v);
            const auto hist_m8 = upload(mem, hist_init);
            const auto hist_bak = mem.elements(std::size_t{SH} * ple_conv_history);
            const auto sq8 = mem.elements(M * S);
            {
                Batch batch(rt, "Part E M=8 PLE + rollback");
                launch(rt, pipes.get<ple_fp32_batch>(), ple_params(M), {S, 1u}, tg256, groups,
                       {s_m8, k_buf, v_buf, nk.buffer, nq.buffer, nc.buffer, cw.buffer, hist_m8, hist_bak, sq8});
                launch(rt, pipes.get<ple_history_rollback>(), ple_params(M), {ceil_div(SH, 256u)}, tg256, groups,
                       {hist_bak, hist_m8, constant(rt, committed)}, false);
                (void)batch.finish();
            }
            const auto s_m1 = upload(mem, s_init), hist_m1 = upload(mem, hist_init), sq1 = mem.elements(S);
            for (std::uint32_t step = 0; step < committed; ++step) {
                Batch batch(rt, "Part E M=1 PLE ref");
                launch(rt, pipes.get<ple_fp32>(), ple_params(1), {S, 1u}, tg256, groups,
                       {sub_slice(s_m1, std::uint64_t{step} * SH * sizeof(float), SH * sizeof(float)),
                        sub_slice(k_buf, std::uint64_t{step} * SH * sizeof(float), SH * sizeof(float)),
                        sub_slice(v_buf, std::uint64_t{step} * H * sizeof(float), H * sizeof(float)),
                        nk.buffer, nq.buffer, nc.buffer, cw.buffer, hist_m1, sq1}, false);
                (void)batch.finish();
            }
            check.compare({mapped<const float>(rt, s_m1), std::size_t{committed} * SH}, mapped<float>(rt, s_m8), 2);
            check.compare({mapped<const float>(rt, hist_m1), std::size_t{SH} * ple_conv_history}, mapped<float>(rt, hist_m8), 2);
        }
    });

    // 3. Part E DFlash2 5-layer draft + lm_head top-16 + CandidateSelector parity.
    vr.test("DFlash2 confidence truncates only a trailing draft suffix", [&](Comparison& check) {
        std::array<float, 4 * dflash2_selector_top_k> scores{};
        scores.fill(-100.0f);
        for (std::size_t pos = 0; pos < 4; ++pos) scores[pos * dflash2_selector_top_k] = 0.0f;
        check.require(dflash2_prefix_length(scores.data(), 4, 0.4f) == 4, "confident suffix dropped");
        std::fill_n(scores.begin() + 2 * dflash2_selector_top_k, dflash2_selector_top_k, 0.0f);
        check.require(dflash2_prefix_length(scores.data(), 4, 0.4f) == 2, "uncertain middle row retained");
        scores.fill(0.0f);
        check.require(dflash2_prefix_length(scores.data(), 4, 0.4f) == 1, "first proposal lost");

        // Tied logits give an exactly representable confidence of 1/256
        // after two rows. Equal confidence must keep the second proposal.
        std::array<Half, dflash2_selector_top_k * dflash2_selector_rank> table{};
        std::array<float, 4 * dflash2_selector_rank> query{};
        std::array<std::uint32_t, 4 * dflash2_selector_top_k> ids{};
        for (std::size_t i = 0; i < ids.size(); ++i) ids[i] = (i + 5) % dflash2_selector_top_k;
        SelectorCodebook pred(table.data(), 4), succ(table.data(), 4);
        constexpr float boundary = 1.0f / 256;
        for (float cutoff : {0.0f, std::nextafter(boundary, 0.0f), boundary,
                             std::nextafter(boundary, 1.0f), 0.45f}) {
            std::array<TokenId, 4> path;
            path.fill(UINT32_MAX);
            const auto count = dflash2_cpu_candidate_select(pred, succ, query.data(), scores.data(),
                                                            ids.data(), 0, 4, path.data(), nullptr, cutoff);
            const unsigned expected = cutoff == 0.0f ? 4 : (cutoff > boundary ? 1 : 2);
            check.require(count == expected && count == dflash2_prefix_length(scores.data(), 4, cutoff),
                          "greedy cutoff changed the verifier width");
            for (unsigned row = 0; row < path.size(); ++row)
                check.require(path[row] == (row < count ? 5u : UINT32_MAX),
                              "greedy cutoff changed a tie or emitted a rejected token");
        }
    });

    vr.test("DFlash2 projected K/V skips rejected rows at ring wrap", [&](Comparison& check) {
        Arena mem(rt);
        Random fixture{162251};
        DFlash2Cache df2{};
        Sequence compact(rt), strided(rt);
        constexpr auto dim = AneDraftContext::kv_dim;
        constexpr auto ring = dflash2_sliding_window * dim;
        constexpr auto columns = AneDraftContext::parts * dim;
        constexpr auto pos = dflash2_sliding_window - 2;
        for (std::uint32_t l = 0; l < dflash2_num_layers; ++l) {
            df2.layers[l].k_norm = {half_random(mem, fixture, dflash2_head_dim, 0.08f, 1.0f).buffer, DType::FP16};
            for (auto* seq : {&compact, &strided}) {
                seq->dflash2_k_cache[l] = seq->mtp_arena.elements(ring, true);
                seq->dflash2_v_cache[l] = seq->mtp_arena.elements(ring, true);
            }
        }
        for (const auto [projected, kept] : {std::pair{2u, 1u}, {8u, 3u}, {8u, 7u}, {8u, 8u}, {32u, 32u}}) {
            const auto values = floats(fixture, projected * columns, 0.25f);
            const auto padded = upload(mem, values);
            const auto dense = mem.elements(kept * columns);
            for (std::uint32_t part = 0; part < AneDraftContext::parts; ++part)
                std::copy_n(values.data() + part * projected * dim, kept * dim,
                            mapped<float>(rt, dense) + part * kept * dim);
            Batch batch(rt, "DFlash2 projection pitch parity", ResidencyGroup::mtp);
            encode_dflash2_projected_kv(rt, pipes, df2, compact, dense, kept, kept, pos, false);
            encode_dflash2_projected_kv(rt, pipes, df2, strided, padded, projected, kept, pos, false);
            (void)batch.finish();
            for (std::uint32_t l = 0; l < dflash2_num_layers; ++l) {
                for (const auto field : {&Sequence::dflash2_k_cache, &Sequence::dflash2_v_cache}) {
                    const auto* ref = mapped<float>(rt, (compact.*field)[l]);
                    const auto* got = mapped<float>(rt, (strided.*field)[l]);
                    check.require(std::memcmp(ref, got, ring * sizeof(float)) == 0,
                                  "projected K/V pitch changed the draft ring");
                }
            }
        }
    });
    vr.test("Part E DFlash2 5-layer draft + lm_head top-16 + CandidateSelector parity", [&](Comparison& check) {
        check.require(pipes.has_mpp, "M5 MPP matmul2d pipelines not available on this device");
        Arena mem(rt);

        // 3a: q4e_scatter_tap parity (M=8, 5 tap planes).
        {
            constexpr std::uint32_t M = 8;
            const auto taps_gpu = mem.elements(std::uint64_t{M} * dflash2_fc_in_dim, true);
            std::vector<std::vector<float>> planes(5);
            std::vector<BufferSlice> plane_bufs(5);
            for (std::uint32_t k = 0; k < 5u; ++k) {
                planes[k] = floats(rng, M * H, 0.50f);
                plane_bufs[k] = upload(mem, planes[k]);
            }
            {
                Batch batch(rt, "Part E scatter_tap");
                for (std::uint32_t k = 0; k < 5u; ++k) encode_scatter_tap(rt, pipes, plane_bufs[k], taps_gpu, M, k);
                (void)batch.finish();
            }
            std::vector<float> taps_ref(std::size_t{M} * dflash2_fc_in_dim);
            for (std::uint32_t m = 0; m < M; ++m)
                for (std::uint32_t k = 0; k < 5u; ++k)
                    std::copy_n(planes[k].data() + m * H, H, taps_ref.data() + (m * 5u + k) * H);
            check.compare(taps_ref, mapped<float>(rt, taps_gpu), 1);
        }

        // Multipliers on the per-element absolute + relative verification bound.
        constexpr float dflash_q4_forward_factor = 12, dflash_fp16_forward_factor = 4;
        // Short-context Q4 normalized hidden state vs FP32 after five layers:
        // measured peak required factor 12.064 at seed 3 (docs/RELEASE_CHECKS.md).
        constexpr float dflash_q4_short_hidden_factor = 12.25f;
        // 3b: DFlash2 5-layer forward parity (BOTH Q4_G64 and FP16 modes; prefill C=10, Split-KV wrap-around at pos=2048,
        //     and short-context C=0 single-dispatch!).
        constexpr std::uint32_t kv_dim = dflash2_num_kv_heads * dflash2_head_dim; // 256

        // Shared non-linear FP16 weights for 1 synthetic layer (bound across all 5 layers so verify stays snappy).
        const auto hidden_norm = half_random(mem, rng, H, 0.08f, 1.0f);
        const auto out_norm_w = half_random(mem, rng, H, 0.08f, 1.0f);
        const auto hid_proj = half_random(mem, rng, dflash2_selector_rank * H, 0.02f);
        const auto in_norm = half_random(mem, rng, H, 0.08f, 1.0f);
        const auto post_norm = half_random(mem, rng, H, 0.08f, 1.0f);
        const auto attn_base = half_random(mem, rng, 4u * H, 0.15f, 0.25f);
        const auto mlp_base = half_random(mem, rng, 4u * H, 0.15f, 0.25f);
        const auto q_norm = half_random(mem, rng, dflash2_head_dim, 0.08f, 1.0f);
        const auto k_norm = half_random(mem, rng, dflash2_head_dim, 0.08f, 1.0f);

        for (const bool is_q4 : {true, false}) {
            Arena sub_mem(rt);
            // Build 1-layer weight set in Q4_G64 or FP16.
            struct MatW { BufferSlice buf; std::vector<float> ref; DType dt; };
            auto make_w = [&](std::uint32_t rows, std::uint32_t cols, float amp) -> MatW {
                if (is_q4) {
                    auto q = affine_q4(sub_mem, rng, rows, cols, 64, amp);
                    return {q.buffer, std::move(q.ref), DType::Q4_G64};
                }
                auto h = half_random(sub_mem, rng, std::size_t{rows} * cols, amp * 32.0f);
                return {h.buffer, std::move(h.ref), DType::FP16};
            };
            const auto fc_w = make_w(H, dflash2_fc_in_dim, 0x1p-13f);
            const auto attn_kp = make_w(dflash2_conv_proj_out, H, 0x1p-12f);
            const auto q_w = make_w(H, H, 0x1p-12f);
            const auto k_w = make_w(kv_dim, H, 0x1p-12f);
            const auto v_w = make_w(kv_dim, H, 0x1p-12f);
            const auto o_w = make_w(H, H, 0x1p-12f);
            const auto mlp_kp = make_w(dflash2_conv_proj_out, H, 0x1p-12f);
            const auto gate_w = make_w(dflash2_intermediate_size, H, 0x1p-12f);
            const auto up_w = make_w(dflash2_intermediate_size, H, 0x1p-12f);
            const auto dn_w = make_w(H, dflash2_intermediate_size, 0x1p-12f);

            DFlash2Cache df2{};
            df2.fc = {fc_w.buf, fc_w.dt};
            df2.hidden_norm = {hidden_norm.buffer, DType::FP16};
            df2.norm = {out_norm_w.buffer, DType::FP16};
            df2.hidden_proj = {hid_proj.buffer, DType::FP16};
            df2.is_q4 = is_q4;
            df2.loaded = true;
            for (std::uint32_t l = 0; l < dflash2_num_layers; ++l) {
                auto& L = df2.layers[l];
                L.in_norm = {in_norm.buffer, DType::FP16};
                L.post_norm = {post_norm.buffer, DType::FP16};
                L.attn_base = {attn_base.buffer, DType::FP16};
                L.attn_kproj = {attn_kp.buf, attn_kp.dt};
                L.q_proj = {q_w.buf, q_w.dt};
                L.k_proj = {k_w.buf, k_w.dt};
                L.v_proj = {v_w.buf, v_w.dt};
                L.o_proj = {o_w.buf, o_w.dt};
                L.q_norm = {q_norm.buffer, DType::FP16};
                L.k_norm = {k_norm.buffer, DType::FP16};
                L.mlp_base = {mlp_base.buffer, DType::FP16};
                L.mlp_kproj = {mlp_kp.buf, mlp_kp.dt};
                L.gate_proj = {gate_w.buf, gate_w.dt};
                L.up_proj = {up_w.buf, up_w.dt};
                L.down_proj = {dn_w.buf, dn_w.dt};
            }

            // Build synthetic Q4_G64 LM head (V_test=4096) for Top-16 kernel test inside the same step!
            constexpr std::uint32_t V_test = 4096;
            const auto lm_q4_w = affine_q4(sub_mem, rng, V_test, H, 64, 0x1p-12f);
            ModelCache mc_fake{};
            mc_fake.pipes = pipes;
            mc_fake.lm_head = {pipes, {lm_q4_w.buffer, DType::Q4_G64}};

            Sequence seq(rt);
            constexpr std::uint64_t kv_elems = std::uint64_t{dflash2_sliding_window} * kv_dim;
            for (std::uint32_t l = 0; l < dflash2_num_layers; ++l) {
                seq.dflash2_k_cache[l] = seq.mtp_arena.elements(kv_elems, true);
                seq.dflash2_v_cache[l] = seq.mtp_arena.elements(kv_elems, true);
            }
            DFlash2Plan plan(rt);
            plan.target_proj = plan.arena.elements(16u * H);
            plan.h_buf = plan.arena.elements(dflash2_block_size * H);
            plan.h_norm = plan.arena.elements(dflash2_block_size * H);
            plan.h_conv = plan.arena.elements(dflash2_block_size * H);
            plan.dyn_buf = plan.arena.elements(dflash2_block_size * dflash2_conv_proj_out);
            plan.q_buf = plan.arena.elements(dflash2_block_size * H);
            plan.k_ctx = plan.arena.elements(16u * kv_dim);
            plan.v_ctx = plan.arena.elements(16u * kv_dim);
            plan.k_noise_f32 = plan.arena.elements(dflash2_block_size * kv_dim);
            plan.v_noise_f32 = plan.arena.elements(dflash2_block_size * kv_dim);
            plan.k_noise = plan.arena.elements(dflash2_block_size * kv_dim);
            plan.v_noise = plan.arena.elements(dflash2_block_size * kv_dim);
            plan.attn_out = plan.arena.elements(dflash2_block_size * H);
            plan.attn_partial_o = plan.arena.elements(std::uint64_t{DFlash2Plan::splitkv_parts} * dflash2_block_size * H);
            plan.attn_partial_ml = plan.arena.elements(std::uint64_t{DFlash2Plan::splitkv_parts} * dflash2_block_size * dflash2_num_q_heads * 2u);
            plan.o_out = plan.arena.elements(dflash2_block_size * H);
            plan.mlp_inter = plan.arena.elements(dflash2_block_size * dflash2_intermediate_size);
            plan.mlp_down = plan.arena.elements(dflash2_block_size * H);
            plan.out_norm = plan.arena.elements(dflash2_block_size * H);
            plan.proj_h = plan.arena.elements(7u * dflash2_selector_rank);
            plan.topk_partial_vals = plan.arena.elements(std::uint64_t{DFlash2Plan::topk_groups_full} * 7u * 16u);
            plan.topk_partial_ids = plan.arena.elements<std::uint32_t>(std::uint64_t{DFlash2Plan::topk_groups_full} * 7u * 16u);
            plan.topk_out_vals = plan.arena.elements(7u * 16u);
            plan.topk_out_ids = plan.arena.elements<std::uint32_t>(7u * 16u);
            plan.dummy = plan.arena.take(16, "df2 verify dummy", true);

            verify_detail::DFlashReference ref{
                .fc_w = fc_w.ref,
                .hidden_norm = hidden_norm.ref,
                .k_w = k_w.ref,
                .v_w = v_w.ref,
                .k_norm = k_norm.ref,
                .in_norm = in_norm.ref,
                .attn_kp = attn_kp.ref,
                .attn_base = attn_base.ref,
                .q_w = q_w.ref,
                .q_norm = q_norm.ref,
                .o_w = o_w.ref,
                .post_norm = post_norm.ref,
                .mlp_kp = mlp_kp.ref,
                .mlp_base = mlp_base.ref,
                .gate_w = gate_w.ref,
                .up_w = up_w.ref,
                .dn_w = dn_w.ref,
                .out_norm_w = out_norm_w.ref,
                .hid_proj = hid_proj.ref,
            };
            for (std::uint32_t l = 0; l < dflash2_num_layers; ++l) {
                ref.cpu_kc[l].assign(kv_elems, 0.0f);
                ref.cpu_vc[l].assign(kv_elems, 0.0f);
            }

            // Populate shortlist_ids with 512 valid IDs inside [0, V_test) so encode_dflash2_draft_step
            // exercises the FULL 1-CB pipeline (5 layers + sel_proj + lm_head top-16) without needing 248K weights!
            constexpr std::uint32_t sl_test = 512u;
            plan.shortlist_ids = plan.arena.elements<std::uint32_t>(sl_test);
            std::vector<std::uint32_t> sl_vec(sl_test);
            for (std::uint32_t i = 0; i < sl_test; ++i) sl_vec[i] = (i * 7u + 5u) % V_test;
            std::memcpy(mapped<std::uint32_t>(rt, plan.shortlist_ids), sl_vec.data(), sl_test * sizeof(std::uint32_t));

            // Case 1: Prefill C=10 (exercises df2_prefill_q4 / df2_prefill_f16!) at start_pos=0,
            //         then C=0, L=6 short-context draft step at pos=10 (exercises C==0 & single-dispatch df2_attn!).
            {
                const auto taps_pre = floats(rng, 10u * dflash2_fc_in_dim, 0.20f);
                const auto taps_pre_buf = upload(sub_mem, taps_pre);
                const auto noise_v = floats(rng, 6u * H, 0.25f);
                std::memcpy(mapped<float>(rt, plan.h_buf), noise_v.data(), noise_v.size() * sizeof(float));
                {
                    Batch batch(rt, "Part E DFlash2 prefill C=10 + C=0 short-ctx", ResidencyGroup::mtp);
                    encode_dflash2_prefill_kv_chunk(rt, pipes, df2, seq, taps_pre_buf,
                                                    plan.target_proj, plan.k_ctx, plan.v_ctx, 10u, 0u, true);
                    encode_dflash2_draft_step(rt, mc_fake, df2, seq, plan, plan.dummy, 0u, 6u, 10u, sl_test);
                    (void)batch.finish();
                }
                ref.cpu_project_ctx(taps_pre, 10u, 0u);
                std::vector<float> ref_h, ref_proj;
                ref.cpu_forward_5l({}, 0u, 10u, noise_v, 6u, ref_h, ref_proj);
                check.compare(ref_h, mapped<float>(rt, plan.out_norm), is_q4 ? dflash_q4_short_hidden_factor : dflash_fp16_forward_factor);
                check.compare(ref_proj, mapped<float>(rt, plan.proj_h), is_q4 ? dflash_q4_forward_factor : dflash_fp16_forward_factor);
            }

            // Case 2: Ring wrap-around + Split-KV (ctx_start_pos=2045, C=3 -> noise_start_pos=2048 >= 128, L=8)!
            {
                // Seed slots 1900..2044 into both GPU and CPU sliding-window ring caches.
                for (std::uint32_t l = 0; l < dflash2_num_layers; ++l) {
                    auto* gk = mapped<float>(rt, seq.dflash2_k_cache[l]);
                    auto* gv = mapped<float>(rt, seq.dflash2_v_cache[l]);
                    for (std::uint32_t p = 0; p < dflash2_sliding_window; ++p) {
                        for (std::uint32_t j = 0; j < kv_dim; ++j) {
                            const float vk = 0.20f * rng.symmetric();
                            const float vv = 0.20f * rng.symmetric();
                            const std::size_t idx = std::size_t{p} * kv_dim + j;
                            gk[idx] = vk; ref.cpu_kc[l][idx] = vk;
                            gv[idx] = vv; ref.cpu_vc[l][idx] = vv;
                        }
                    }
                }
                const auto taps_step = floats(rng, 3u * dflash2_fc_in_dim, 0.20f);
                const auto taps_step_buf = upload(sub_mem, taps_step);
                const auto noise_v = floats(rng, 8u * H, 0.25f);
                std::memcpy(mapped<float>(rt, plan.h_buf), noise_v.data(), noise_v.size() * sizeof(float));
                {
                    Batch batch(rt, "Part E DFlash2 Split-KV wrap-around 2048", ResidencyGroup::mtp);
                    encode_dflash2_draft_step(rt, mc_fake, df2, seq, plan, taps_step_buf, 3u, 8u, 2045u, sl_test);
                    (void)batch.finish();
                }
                std::vector<float> ref_h, ref_proj;
                ref.cpu_forward_5l(taps_step, 3u, 2045u, noise_v, 8u, ref_h, ref_proj);
                check.compare(ref_h, mapped<float>(rt, plan.out_norm), is_q4 ? dflash_q4_forward_factor : dflash_fp16_forward_factor);
                check.compare(ref_proj, mapped<float>(rt, plan.proj_h), is_q4 ? dflash_q4_forward_factor : dflash_fp16_forward_factor);

                // 3c: Verify BOTH full-vocab (V_test=4096) AND shortlist (512) LM Head Top-16 bit-exact!
                if (is_q4) {
                    const float* out_gpu_p = mapped<const float>(rt, plan.out_norm);
                    std::vector<float> hid7(7u * H);
                    std::copy_n(out_gpu_p + H, 7u * H, hid7.begin());
                    std::vector<float> full_logits(7u * V_test);
                    cpu_ref::matmul2d(hid7, lm_q4_w.ref, full_logits, 7u, V_test, H, H, H, V_test, false, true);

                    // Check shortlist Top-16 already produced inside the 1-CB draft step above!
                    const float* sl_v = mapped<const float>(rt, plan.topk_out_vals);
                    const std::uint32_t* sl_i = mapped<const std::uint32_t>(rt, plan.topk_out_ids);
                    for (std::uint32_t m = 0; m < 7u; ++m) {
                        std::vector<std::pair<float, std::uint32_t>> row(sl_test);
                        for (std::uint32_t s = 0; s < sl_test; ++s) row[s] = {full_logits[m * V_test + sl_vec[s]], sl_vec[s]};
                        std::partial_sort(row.begin(), row.begin() + 16, row.end(), [](auto a, auto b) {
                            return a.first > b.first || (a.first == b.first && a.second < b.second);
                        });
                        std::array<float, 16> rv{};
                        for (std::uint32_t k = 0; k < 16u; ++k) {
                            check.require(sl_i[m * 16u + k] == row[k].second, "DFlash2 shortlist top-16 ID mismatch");
                            rv[k] = row[k].first;
                        }
                        check.compare(rv, sl_v + m * 16u, 2);
                    }

                    // Check full-vocab Top-16 (shortlist_size=0, num_tgs=32) on V_test=4096!
                    constexpr std::uint32_t ntgs_full = 32u;
                    const DFlash2TopKParams tp_full{7u, H, V_test, 1u, 0u, ntgs_full, 0u, 0u};
                    {
                        Batch batch(rt, "Part E DFlash2 full Top-16", ResidencyGroup::mtp);
                        launch(rt, pipes.get<df2_topk16_s1>(), tp_full, {ntgs_full}, tg256, groups,
                               {plan.out_norm, lm_q4_w.buffer, plan.dummy, plan.topk_partial_vals, plan.topk_partial_ids});
                        launch(rt, pipes.get<df2_topk16_s2>(), tp_full, {7u}, tg256, groups,
                               {plan.topk_partial_vals, plan.topk_partial_ids, plan.topk_out_vals, plan.topk_out_ids}, false);
                        (void)batch.finish();
                    }
                    const float* fv = mapped<const float>(rt, plan.topk_out_vals);
                    const std::uint32_t* fi = mapped<const std::uint32_t>(rt, plan.topk_out_ids);
                    for (std::uint32_t m = 0; m < 7u; ++m) {
                        std::vector<std::pair<float, std::uint32_t>> row(V_test);
                        for (std::uint32_t v = 0; v < V_test; ++v) row[v] = {full_logits[m * V_test + v], v};
                        std::partial_sort(row.begin(), row.begin() + 16, row.end(), [](auto a, auto b) {
                            return a.first > b.first || (a.first == b.first && a.second < b.second);
                        });
                        std::array<float, 16> rv{};
                        for (std::uint32_t k = 0; k < 16u; ++k) {
                            check.require(fi[m * 16u + k] == row[k].second, "DFlash2 full top-16 ID mismatch");
                            rv[k] = row[k].first;
                        }
                        check.compare(rv, fv + m * 16u, 2);
                    }

                    // 3d: Verify CPU CandidateSelector::select parity against exact FP64 reference!
                    constexpr std::uint32_t cb_vocab = 256u;
                    std::vector<Half> pred_cb(cb_vocab * dflash2_selector_rank);
                    std::vector<Half> succ_cb(cb_vocab * dflash2_selector_rank);
                    for (auto& h : pred_cb) h = static_cast<Half>(0.35f * rng.symmetric());
                    for (auto& h : succ_cb) h = static_cast<Half>(0.35f * rng.symmetric());
                    std::vector<float> unary_v(7u * 16u);
                    std::vector<std::uint32_t> cand_v(7u * 16u);
                    for (std::uint32_t pos = 0; pos < 7u; ++pos) {
                        for (std::uint32_t k = 0; k < 16u; ++k) {
                            unary_v[pos * 16u + k] = 2.0f * rng.symmetric();
                            cand_v[pos * 16u + k] = (pos * 23u + k * 11u + 7u) % cb_vocab;
                        }
                    }
                    const std::uint32_t anchor = 19u;
                    std::array<TokenId, 7> got_path{};
                    std::array<float, 7 * 16> got_scores{};
                    SelectorCodebook pred_rows(pred_cb.data(), 4), succ_rows(succ_cb.data(), 16);
                    // The five rows map to the same four-way set. Touching
                    // token 7 protects it when token 71 displaces token 23.
                    const auto* hot = succ_rows.row(7);
                    const auto* cold = succ_rows.row(23);
                    (void)succ_rows.row(39);
                    (void)succ_rows.row(55);
                    check.require(succ_rows.row(7) == hot && succ_rows.row(71) == cold && succ_rows.row(7) == hot,
                                  "selector cache failed to retain the recently used row");
                    for (auto id : {7u, 23u, 39u, 55u, 71u, 7u}) {
                        const auto* source = succ_cb.data() + id * dflash2_selector_rank;
                        check.require(std::memcmp(succ_rows.row(id), source, dflash2_selector_rank * sizeof(Half)) == 0,
                                      "selector row cache returned the wrong token after a collision");
                    }
                    dflash2_cpu_candidate_select(pred_rows, succ_rows,
                                                 mapped<const float>(rt, plan.proj_h),
                                                 unary_v.data(), cand_v.data(), anchor, 7u,
                                                 got_path.data(), got_scores.data());
                    SelectorCodebook direct_pred(pred_cb.data(), 0), direct_succ(succ_cb.data(), 0);
                    std::array<TokenId, 7> direct_path{};
                    std::array<float, 7 * 16> direct_scores{};
                    dflash2_cpu_candidate_select(direct_pred, direct_succ, mapped<const float>(rt, plan.proj_h),
                                                 unary_v.data(), cand_v.data(), anchor, 7u,
                                                 direct_path.data(), direct_scores.data());
                    check.require(got_path == direct_path && got_scores == direct_scores,
                                  "selector row cache changed scores or draft tokens");
                    // Force all 16 candidates into one cache set, plus a
                    // duplicate and a masked tail, and compare every FP32 bit.
                    {
                        std::array<std::uint32_t, 16> ids;
                        for (unsigned i = 0; i < ids.size(); ++i) ids[i] = i * 4;
                        ids[12] = ids[2];
                        ids[15] = UINT32_MAX;
                        SelectorCodebook collision(succ_cb.data(), 4);
                        const auto* query = mapped<const float>(rt, plan.proj_h);
                        const auto got = collision.dots(query, ids.data());
                        for (unsigned k = 0; k < 15; ++k) {
                            float dot = 0.0f;
                            for (unsigned j = 0; j < dflash2_selector_rank; ++j)
                                dot += query[j] * float(succ_cb[ids[k] * dflash2_selector_rank + j]);
                            check.require(std::bit_cast<std::uint32_t>(dot) == std::bit_cast<std::uint32_t>(got[k]),
                                          "vector selector changed scalar score after eviction");
                        }
                    }
                    std::vector<float> ref_scores(7u * 16u);
                    std::uint32_t pred = anchor;
                    const float* ph = mapped<const float>(rt, plan.proj_h);
                    for (std::uint32_t pos = 0; pos < 7u; ++pos) {
                        double best_sc = -1e30;
                        std::uint32_t best_k = 0;
                        for (std::uint32_t k = 0; k < 16u; ++k) {
                            const std::uint32_t cid = cand_v[pos * 16u + k];
                            double dot = 0.0;
                            for (std::uint32_t r = 0; r < dflash2_selector_rank; ++r) {
                                dot += double(float(pred_cb[pred * dflash2_selector_rank + r])) *
                                       double(ph[pos * dflash2_selector_rank + r]) *
                                       double(float(succ_cb[cid * dflash2_selector_rank + r]));
                            }
                            const double sc = double(unary_v[pos * 16u + k]) + dot;
                            ref_scores[pos * 16u + k] = static_cast<float>(sc);
                            if (sc > best_sc) { best_sc = sc; best_k = k; }
                        }
                        pred = cand_v[pos * 16u + best_k];
                        check.require(got_path[pos] == pred, "DFlash2 CandidateSelector path mismatch at pos " + std::to_string(pos));
                    }
                    check.compare(ref_scores, got_scores.data(), 1);
                }
            }

            // Re-recording at each new position is the reference. Change the
            // position, live prefix and shortlist while reusing the same planes.
            auto fixture = rng;
            seq.dflash2_pending_taps = upload(sub_mem, floats(fixture, max_spec_m * dflash2_fc_in_dim, 0.1f));
            plan.ane_context_kv = upload(sub_mem, floats(fixture, max_spec_m * AneDraftContext::parts * kv_dim, 0.2f));
            struct DraftCase { std::uint32_t rows, pitch, length, pos, shortlist; };
            constexpr DraftCase steps[]{
                {0,0,6,10,512}, {0,0,6,11,512}, {3,0,8,2045,512}, {3,0,8,2046,512},
                {6,8,8,2046,512}, {2,8,8,2052,512}, {1,8,8,2054,256}, {3,8,5,2055,256},
                {2,8,5,125,256}, {2,8,5,126,256}
            };
            for (const auto [rows, pitch, length, pos, shortlist] : steps) {
                const auto input = floats(fixture, length * H, 0.25f);
                const auto init = [&] {
                    std::ranges::copy(input, mapped<float>(rt, plan.h_buf));
                    for (std::uint32_t l = 0; l < dflash2_num_layers; ++l) {
                        std::fill_n(mapped<float>(rt, seq.dflash2_k_cache[l]), kv_elems, -0.125f);
                        std::fill_n(mapped<float>(rt, seq.dflash2_v_cache[l]), kv_elems, 0.125f);
                    }
                };
                plan.shortlist_len = shortlist;
                init();
                {
                    Batch direct(rt, "One-shot DFlash2 draft", ResidencyGroup::mtp);
                    if (pitch)
                        encode_dflash2_projected_kv(rt, pipes, df2, seq, plan.ane_context_kv, pitch, rows, pos, true);
                    encode_dflash2_draft_step(rt, mc_fake, df2, seq, plan, seq.dflash2_pending_taps,
                                              pitch ? 0u : rows, length, pitch ? pos + rows : pos, shortlist);
                    (void)direct.finish();
                }
                const auto result = [&] {
                    std::vector<std::byte> bytes;
                    const auto append = [&](BufferSlice buffer, std::size_t count) {
                        const auto view = rt.map_shared(buffer).first(count);
                        bytes.insert(bytes.end(), view.begin(), view.end());
                    };
                    append(plan.out_norm, length * H * sizeof(float));
                    append(plan.proj_h, (length - 1u) * dflash2_selector_rank * sizeof(float));
                    append(plan.topk_out_vals, (length - 1u) * dflash2_selector_top_k * sizeof(float));
                    append(plan.topk_out_ids, (length - 1u) * dflash2_selector_top_k * sizeof(std::uint32_t));
                    return bytes;
                };
                const auto expected = result();
                init();
                const auto submit = [&] {
                    (void)rt.wait(submit_dflash2_draft(rt, mc_fake, df2, seq, plan, rows, pitch, length, pos, false));
                };
                submit();
                check.require(result() == expected, "DFlash2 replay changed hidden states, logits or candidates");
                if (pitch) {
                    const auto first_dead = ((pos + rows) % dflash2_sliding_window) * kv_dim;
                    for (std::uint32_t l = 0; l < dflash2_num_layers; ++l)
                        check.require(mapped<float>(rt, seq.dflash2_k_cache[l])[first_dead] == -0.125f &&
                                      mapped<float>(rt, seq.dflash2_v_cache[l])[first_dead] == 0.125f,
                                      "DFlash2 replay stored a rejected projection");
                }
            }
            plan.release_drafts();
        }
    });

    // 4. Part E Penalized Top-K LM Head (M=1, M=8, presence + repeat penalty + NaN) parity vs FP32 ref.
    vr.test("Part E Penalized Top-K LM Head (M=1, M=8, presence + repeat penalty + NaN) parity vs FP32 ref", [&](Comparison& check) {
        Arena mem(rt);
        constexpr std::uint32_t V_test = 4099u; // Non-multiple of 4 exercises both 4-row aligned and tail paths.
        constexpr std::uint32_t max_m = 8u;
        constexpr std::uint32_t ntgs = 64u;
        const auto lm_q4_w = affine_q4(mem, rng, V_test, H, 64, 0x1p-11f);
        const auto hid_vec = floats(rng, max_m * H, 0.35f);
        const auto hid_buf = upload(mem, hid_vec);
        const auto dummy_buf = mem.take(16, "topk verify dummy", true);

        std::vector<std::uint8_t> seen_vec(V_test, 0u);
        for (std::uint32_t v = 0; v < V_test; ++v) {
            if ((v % 7u) == 0u || (v % 13u) == 3u) seen_vec[v] = 1u;
        }
        const auto seen_buf = mem.put(std::span<const std::uint8_t>(seen_vec));

        const auto part_vals = mem.elements(std::uint64_t{ntgs} * max_m * max_gpu_top_k);
        const auto part_ids = mem.elements<std::uint32_t>(std::uint64_t{ntgs} * max_m * max_gpu_top_k);
        const auto part_nan = mem.elements<std::uint32_t>(std::uint64_t{ntgs} * max_m);
        const auto out_vals = mem.elements(std::uint64_t{max_m} * max_gpu_top_k);
        const auto out_ids = mem.elements<std::uint32_t>(std::uint64_t{max_m} * max_gpu_top_k);
        const auto out_nan = mem.elements<std::uint32_t>(max_m);

        std::vector<float> raw_logits(max_m * V_test);
        // A serial 2048-term FP32 sum can reverse adjacent logits even with
        // exactly representable Q4 weights. Round once for the strict rank oracle.
        for (std::size_t m = 0; m < max_m; ++m) {
            for (std::size_t v = 0; v < V_test; ++v) {
                double sum = 0;
                for (std::size_t i = 0; i < H; ++i)
                    sum += double(hid_vec[m * H + i]) * lm_q4_w.ref[v * H + i];
                raw_logits[m * V_test + v] = static_cast<float>(sum);
            }
        }

        const auto run_and_check = [&](std::uint32_t M, std::uint32_t top_k, float pres, float rep,
                                       std::span<const std::uint32_t> sl_ids, BufferSlice sl_buf,
                                       std::span<const std::uint8_t> row_masks = {}, BufferSlice mask_buf = {}) {
            const std::uint32_t sl_len = static_cast<std::uint32_t>(sl_ids.size());
            const auto mask_stride = row_masks.empty() ? 0u : V_test;
            const LmHeadTopKParams p{M, H, V_test, 0u, top_k, ntgs, pres, rep, sl_len, row_masks.empty() ? 0u : 1u, 0u, 0u};
            {
                Batch batch(rt, "Part E Penalized Top-K LM Head");
                launch(rt, pipes.get<lm_topk_penalized_batch>(), p, {ntgs}, tg128, groups,
                       {hid_buf, lm_q4_w.buffer, row_masks.empty() ? seen_buf : mask_buf, sl_len ? sl_buf : dummy_buf,
                        part_vals, part_ids, part_nan});
                launch(rt, pipes.get<lm_topk_merge_batch>(), p, {M}, tg256, groups,
                       {part_vals, part_ids, part_nan, out_vals, out_ids, out_nan}, false);
                (void)batch.finish();
            }
            const float* gv = mapped<const float>(rt, out_vals);
            const std::uint32_t* gi = mapped<const std::uint32_t>(rt, out_ids);
            const std::uint32_t* gn = mapped<const std::uint32_t>(rt, out_nan);
            for (std::uint32_t m = 0; m < M; ++m) {
                check.require(gn[m] == 0u, "unexpected NaN flag in finite Penalized Top-K LM Head");
                const auto* seen = row_masks.empty() ? seen_vec.data() : row_masks.data() + m * mask_stride;
                std::vector<std::pair<float, std::uint32_t>> ref_row;
                if (sl_len > 0u) {
                    ref_row.reserve(sl_len);
                    for (std::uint32_t id : sl_ids) {
                        const float v = apply_logit_penalty_cpu(raw_logits[m * V_test + id], seen[id] != 0u, pres, rep);
                        ref_row.emplace_back(v, id);
                    }
                } else {
                    ref_row.reserve(V_test);
                    for (std::uint32_t v = 0; v < V_test; ++v) {
                        const float lv = apply_logit_penalty_cpu(raw_logits[m * V_test + v], seen[v] != 0u, pres, rep);
                        ref_row.emplace_back(lv, v);
                    }
                }
                const auto expected_count = std::min<std::size_t>(top_k, ref_row.size());
                std::partial_sort(ref_row.begin(), ref_row.begin() + expected_count, ref_row.end(), [](auto a, auto b) {
                    return a.first > b.first || (a.first == b.first && a.second < b.second);
                });
                std::vector<float> rv(expected_count);
                for (std::uint32_t k = 0; k < expected_count; ++k) {
                    check.require(gi[m * top_k + k] == ref_row[k].second,
                                  "Penalized Top-K ID mismatch at m=" + std::to_string(m) + " k=" + std::to_string(k));
                    rv[k] = ref_row[k].first;
                }
                check.compare(rv, gv + m * top_k, 2);
                for (std::size_t k = expected_count; k < top_k; ++k) {
                    check.require(gi[m * top_k + k] == UINT32_MAX &&
                                  gv[m * top_k + k] == -std::numeric_limits<float>::infinity(),
                                  "Penalized Top-K missing-candidate sentinel mismatch");
                }
            }
        };

        // 4a: M=1, K=20 full vocab with presence + repeat penalties.
        run_and_check(1u, 20u, 1.0f, 1.25f, {}, dummy_buf);
        // 4b: M=8, K=64 full vocab with presence + repeat penalties.
        run_and_check(8u, 64u, 0.75f, 1.15f, {}, dummy_buf);
        // 4c: M=1, K=20 shortlist (513 entries, odd tail) with penalties.
        std::vector<std::uint32_t> sl_vec(513u);
        for (std::uint32_t s = 0; s < sl_vec.size(); ++s) sl_vec[s] = (s * 7u + 5u) % V_test;
        const auto sl_buf = mem.put(std::span<const std::uint32_t>(sl_vec));
        run_and_check(1u, 20u, 1.0f, 1.10f, sl_vec, sl_buf);
        for (const std::uint32_t k : {1u, 32u, 33u, 64u}) {
            run_and_check(1u, k, 1.0f, 1.10f, {}, dummy_buf);
            run_and_check(8u, k, 1.0f, 1.10f, sl_vec, sl_buf);
        }
        run_and_check(3u, 64u, 1.0f, 1.10f, std::span(sl_vec).first(7u), sl_buf);

        // Mark each row's raw winning token. K=1 must promote another candidate after the penalty.
        std::vector<std::uint8_t> row_masks(max_m * V_test);
        for (std::uint32_t m = 0; m < max_m; ++m) {
            const auto row = std::span(raw_logits).subspan(m * V_test, V_test);
            row_masks[m * V_test + (std::ranges::max_element(row) - row.begin())] = 1u;
        }
        std::vector<std::uint8_t> packed_mask(V_test);
        for (std::uint32_t m = 0; m < max_m; ++m)
            for (std::uint32_t i = 0; i < V_test; ++i)
                packed_mask[i] |= row_masks[m * V_test + i] << m;
        const auto mask_buf = mem.put(std::span<const std::uint8_t>(packed_mask));
        run_and_check(max_m, 20u, 10.0f, 1.0f, sl_vec, sl_buf, row_masks, mask_buf);
        run_and_check(max_m, 1u, 10.0f, 1.0f, {}, dummy_buf, row_masks, mask_buf);

        // Compare projected masks to the actual sequential tracker across duplicate tokens and evictions.
        const std::array<TokenId, 7> draft_ids{5u, 13u, 13u, 17u, 3u, 13u, 5u};
        std::vector<std::uint8_t> projected(V);
        for (const std::uint32_t window : {0u, 1u, 2u, 3u, 7u, 256u}) {
            SamplingTracker tracker(rt);
            tracker.opts.presence_penalty = 1.0f;
            tracker.opts.repeat_last_n = window;
            for (const TokenId id : {3u, 3u, 5u}) tracker.record_token(rt, id);
            const auto before = tracker.counts;
            const auto recent = tracker.recent;
            {
                VerifySeenMask mask(tracker, rt, draft_ids);
                std::copy_n(tracker.seen_ptr(rt), V, projected.begin());
            }
            check.require(tracker.counts == before && tracker.recent == recent,
                          "penalty projection changed committed counts or eviction order");
            for (std::size_t m = 0; m <= draft_ids.size(); ++m) {
                const auto* seen = tracker.seen_ptr(rt);
                bool match = true;
                for (std::size_t id = 0; id < V; ++id)
                    match &= seen[id] == ((projected[id] & (1u << m)) ? UINT8_MAX : 0u);
                check.require(match, "speculative history differs from sequential history");
                if (m < draft_ids.size()) tracker.record_token(rt, draft_ids[m]);
            }
        }

        // 4d: NaN detection parity (inject NaN only in row 2 of M=4 batch).
        auto hid_nan_vec = hid_vec;
        hid_nan_vec[2u * H + 17u] = std::numeric_limits<float>::quiet_NaN();
        const auto hid_nan_buf = upload(mem, hid_nan_vec);
        const LmHeadTopKParams p_nan{4u, H, V_test, 0u, 20u, ntgs, 1.0f, 1.05f, 0u, 0u, 0u, 0u};
        {
            Batch batch(rt, "Part E Penalized Top-K NaN check");
            launch(rt, pipes.get<lm_topk_penalized_batch>(), p_nan, {ntgs}, tg128, groups,
                   {hid_nan_buf, lm_q4_w.buffer, seen_buf, dummy_buf, part_vals, part_ids, part_nan});
            launch(rt, pipes.get<lm_topk_merge_batch>(), p_nan, {4u}, tg256, groups,
                   {part_vals, part_ids, part_nan, out_vals, out_ids, out_nan}, false);
            (void)batch.finish();
        }
        const std::uint32_t* gn = mapped<const std::uint32_t>(rt, out_nan);
        check.require(gn[0] == 0u && gn[1] == 0u && gn[2] == 1u && gn[3] == 0u,
                      "Penalized Top-K NaN flag mismatch (expected 0,0,1,0)");
    });
}
} // namespace qwen4::engine_detail
