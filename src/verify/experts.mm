#include "engine_checks.hpp"
#include "../engine_plans.hpp"
#include "indexer_cache_reference.hpp"
#include "moe_reference.hpp"
#include "matmul.hpp"
#include <numeric>
#include <cstdlib>
#include <iostream>

namespace qwen4::engine_detail {
using namespace verify_detail;

void verify_part_d(Metal4Runtime& rt, const PipelineCache& pipes, VerifyRun& vr, Random& rng) {
    auto pack_q4_kv_head = [](std::span<const float> src, std::uint8_t* dst, std::span<float> dequant) {
        const std::uint32_t d = static_cast<std::uint32_t>(src.size());
        const std::uint32_t groups_32 = d / 32u;
        std::memset(dst, 0, std::size_t{groups_32} * 18u);
        for (std::uint32_t g = 0; g < groups_32; ++g) {
            float amax = 0.0f;
            for (std::uint32_t e = 0; e < 32u; ++e) amax = std::max(amax, std::abs(src[g * 32u + e]));
            const Half scale_h = amax > 0.0f ? static_cast<Half>(std::min(amax / 7.0f, 65504.0f)) : static_cast<Half>(0.0f);
            const float sf = static_cast<float>(scale_h);
            const float inv = sf > 0.0f ? (1.0f / sf) : 0.0f;
            std::memcpy(dst + d / 2u + g * 2u, &scale_h, 2);
            for (std::uint32_t e = 0; e < 32u; ++e) {
                const float r = std::nearbyint(src[g * 32u + e] * inv);
                const int qi = std::clamp(static_cast<int>(r), -8, 7) + 8;
                dst[g * 16u + (e / 2u)] |= static_cast<std::uint8_t>((qi & 15) << ((e & 1u) * 4u));
                dequant[g * 32u + e] = static_cast<float>(qi - 8) * sf;
            }
        }
    };
    auto unpack_q4_kv_head = [](const std::uint8_t* src, std::uint32_t d, std::span<float> dst) {
        const std::uint32_t groups_32 = d / 32u;
        for (std::uint32_t g = 0; g < groups_32; ++g) {
            Half scale_h{};
            std::memcpy(&scale_h, src + d / 2u + g * 2u, 2);
            const float sf = static_cast<float>(scale_h);
            for (std::uint32_t e = 0; e < 32u; ++e) {
                const std::uint8_t b = src[g * 16u + (e / 2u)];
                const int qi = static_cast<int>((b >> ((e & 1u) * 4u)) & 15u);
                dst[g * 32u + e] = static_cast<float>(qi - 8) * sf;
            }
        }
    };
    auto ref_q4_sparse_attn = [&](std::span<const float> q_f32, std::span<const float> gate_f32,
                                  std::span<const float> k_deq, std::span<const float> v_deq,
                                  std::span<const std::int32_t> selected, std::uint32_t sel_w,
                                  std::uint32_t q_len, std::uint32_t kv_len, std::span<float> out_f32) {
        const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        constexpr std::uint32_t gqa = num_attention_heads / num_key_value_heads;
        for (std::uint32_t t = 0; t < q_len; ++t) {
            for (std::uint32_t qh = 0; qh < num_attention_heads; ++qh) {
                const std::uint32_t kh = qh / gqa;
                const auto qv = q_f32.subspan((std::size_t{t} * num_attention_heads + qh) * head_dim, head_dim);
                const auto gv = gate_f32.subspan((std::size_t{t} * num_attention_heads + qh) * head_dim, head_dim);
                float max_l = -std::numeric_limits<float>::infinity();
                std::vector<std::pair<int, float>> live;
                live.reserve(sel_w);
                for (std::uint32_t i = 0; i < sel_w; ++i) {
                    const int pos = selected[std::size_t{t} * sel_w + i];
                    if (pos < 0 || static_cast<std::uint32_t>(pos) >= kv_len || (i > 0 && pos == selected[std::size_t{t} * sel_w + i - 1]))
                        continue;
                    const auto kv = k_deq.subspan((static_cast<std::size_t>(pos) * num_key_value_heads + kh) * head_dim, head_dim);
                    float dot = 0.0f;
                    for (std::uint32_t d = 0; d < head_dim; ++d) dot += qv[d] * kv[d];
                    const float sc = dot * scale;
                    max_l = std::max(max_l, sc);
                    live.emplace_back(pos, sc);
                }
                std::vector<float> acc(head_dim, 0.0f);
                float denom = 0.0f;
                for (const auto& [pos, sc] : live) {
                    const float w = std::exp(sc - max_l);
                    denom += w;
                    const auto vv = v_deq.subspan((static_cast<std::size_t>(pos) * num_key_value_heads + kh) * head_dim, head_dim);
                    for (std::uint32_t d = 0; d < head_dim; ++d) acc[d] += w * vv[d];
                }
                auto dst = out_f32.subspan((std::size_t{t} * num_attention_heads + qh) * head_dim, head_dim);
                for (std::uint32_t d = 0; d < head_dim; ++d) {
                    const float att = denom > 0.0f ? acc[d] / denom : 0.0f;
                    dst[d] = att * sigmoid(gv[d]);
                }
            }
        }
    };

    // 1. Part D Q4_0 QSA KV cache parity (prefill + M=1 + M=4 + kv_len=2100).
    vr.test("Part D Q4_0 QSA KV cache parity (prefill + M=1 + M=4 + kv_len=2100)", [&](Comparison& check) {
        Arena mem(rt);
        constexpr std::uint32_t cap = 2200;
        constexpr std::uint32_t group_cap = ceil_div(cap, indexer_compress_ratio);
        constexpr std::uint64_t hb = qsa_q4_head_bytes(head_dim); // 144 B/head
        auto state = qsa_state(mem, cap, true);
        state.raw_keys_backup = mem.elements<Half>((indexer_compress_ratio + max_spec_m) * qsa_raw_slot_elems, true);

        const auto wq = affine_q4(mem, rng, 2 * Q, H, 64, 0x1p-12f);
        const auto wk = affine_q4(mem, rng, KV, H, 64, 0x1p-12f);
        const auto wv = affine_q4(mem, rng, KV, H, 64, 0x1p-12f);
        const auto wo = affine_q4(mem, rng, H, Q, 64, 0x1p-12f);
        const auto wiq = affine_q4(mem, rng, indexer_qk_dim, H, 64, 0x1p-12f);
        const auto qn = half_random(mem, rng, head_dim, 0.06f);
        const auto kn = half_random(mem, rng, head_dim, 0.06f);
        const auto iqn = half_random(mem, rng, indexer_head_dim, 0.07f);
        const auto ikn = half_random(mem, rng, indexer_head_dim, 0.07f);

        // 1a: Prefill (T = 6) with qsa_norm_rope_cache_q4kv_prefill_kernel + qsa_sparse_attn_q4kv_prefill_kernel.
        {
            constexpr std::uint32_t T = 6;
            const auto x_ref = floats(rng, T * H, 0.30f);
            const auto x_buf = upload(mem, x_ref);
            const auto out_buf = mem.elements(T * H);
            QsaWeights qw{{pipes, {wq.buffer, DType::Q4_G64}}, {pipes, {wk.buffer, DType::Q4_G64}},
                          {pipes, {wv.buffer, DType::Q4_G64}}, {pipes, {wiq.buffer, DType::Q4_G64}},
                          {pipes, {wo.buffer, DType::Q4_G64}}, {qn.buffer, DType::FP16},
                          {kn.buffer, DType::FP16}, {iqn.buffer, DType::FP16}, {ikn.buffer, DType::FP16}, {}};
            QsaWork qsa_work(mem, 0, T, cap, true);
            {
                Batch batch(rt, "Part D Q4KV prefill");
                (void)qsa_work.run(mem, pipes, x_buf, out_buf, state, qw);
                (void)batch.finish();
            }
            // Verify stored Q4_0 K/V match CPU norm+RoPE+Q4_0 quantization AND attended output matches FP32 ref!
            std::vector<float> k_deq(T * KV), v_deq(T * KV);
            const auto* k_bytes = mapped<const std::uint8_t>(rt, state.keys);
            const auto* v_bytes = mapped<const std::uint8_t>(rt, state.values);
            for (std::uint32_t t = 0; t < T; ++t) {
                for (std::uint32_t kh = 0; kh < num_key_value_heads; ++kh) {
                    const std::size_t off = (std::size_t{t} * num_key_value_heads + kh) * hb;
                    unpack_q4_kv_head(k_bytes + off, head_dim, std::span(k_deq).subspan((t * num_key_value_heads + kh) * head_dim, head_dim));
                    unpack_q4_kv_head(v_bytes + off, head_dim, std::span(v_deq).subspan((t * num_key_value_heads + kh) * head_dim, head_dim));
                }
            }
            // Also verify CPU-projected K/V after Q4_0 quant matches GPU dequantized K/V closely.
            std::vector<float> qg_ref(T * 2 * Q), k_proj(T * KV), v_proj(T * KV);
            cpu_ref::matmul2d(x_ref, wq.ref, qg_ref, T, 2 * Q, H, H, H, 2 * Q, false, true);
            cpu_ref::matmul2d(x_ref, wk.ref, k_proj, T, KV, H, H, H, KV, false, true);
            cpu_ref::matmul2d(x_ref, wv.ref, v_proj, T, KV, H, H, H, KV, false, true);
            std::vector<std::uint8_t> tmp_q4(hb);
            std::vector<float> v_cpu_deq(T * KV);
            for (std::uint32_t t = 0; t < T; ++t) {
                for (std::uint32_t kh = 0; kh < num_key_value_heads; ++kh) {
                    pack_q4_kv_head(std::span(v_proj).subspan((t * num_key_value_heads + kh) * head_dim, head_dim),
                                    tmp_q4.data(),
                                    std::span(v_cpu_deq).subspan((t * num_key_value_heads + kh) * head_dim, head_dim));
                }
            }
            // Compare GPU-written Q4_0 V against CPU Q4_0 V (exact up to 1 quant step from rounding boundary).
            float max_v_diff = 0.0f;
            for (std::size_t i = 0; i < v_deq.size(); ++i) max_v_diff = std::max(max_v_diff, std::abs(v_deq[i] - v_cpu_deq[i]));
            check.require(max_v_diff < 0.02f, "Q4KV prefill V quantization mismatch: " + std::to_string(max_v_diff));

            std::vector<float> q_got(T * Q), g_got(T * Q), att_ref(T * Q), out_ref(T * H);
            const auto* q_h = mapped<const Half>(rt, qsa_work.query);
            const auto* g_h = mapped<const Half>(rt, qsa_work.gate);
            for (std::size_t i = 0; i < T * Q; ++i) { q_got[i] = static_cast<float>(q_h[i]); g_got[i] = static_cast<float>(g_h[i]); }
            const auto* sel_ptr = mapped<const std::int32_t>(rt, qsa_work.selected);
            ref_q4_sparse_attn(q_got, g_got, k_deq, v_deq, {sel_ptr, T * qsa_work.width}, qsa_work.width, T, T, att_ref);
            cpu_ref::matmul2d(att_ref, wo.ref, out_ref, T, H, Q, Q, Q, H, false, true);
            check.compare(out_ref, mapped<float>(rt, out_buf), 4);
        }

        // 1b: Long-context kv_len = 2100 (M=1 fused decode at pos=2099 -> kv_len=2100, then M=4 verify at pos=2100 -> kv_len=2101..2104).
        {
            constexpr std::uint32_t init_kv = 2099; // 524 complete groups + 3 tail slots (2096, 2097, 2098)
            constexpr std::uint32_t init_groups = init_kv / indexer_compress_ratio;
            constexpr std::uint32_t M = 4;
            std::vector<float> k_deq(std::size_t{init_kv + 1 + M} * KV, 0.0f);
            std::vector<float> v_deq(std::size_t{init_kv + 1 + M} * KV, 0.0f);
            auto* k_dst = mapped<std::uint8_t>(rt, state.keys);
            auto* v_dst = mapped<std::uint8_t>(rt, state.values);
            std::vector<float> h_tmp(head_dim);
            for (std::uint32_t p_i = 0; p_i < init_kv; ++p_i) {
                for (std::uint32_t kh = 0; kh < num_key_value_heads; ++kh) {
                    const std::size_t byte_off = (std::size_t{p_i} * num_key_value_heads + kh) * hb;
                    const std::size_t flt_off = (std::size_t{p_i} * num_key_value_heads + kh) * head_dim;
                    for (std::uint32_t d = 0; d < head_dim; ++d) h_tmp[d] = 0.35f * rng.symmetric();
                    pack_q4_kv_head(h_tmp, k_dst + byte_off, std::span(k_deq).subspan(flt_off, head_dim));
                    for (std::uint32_t d = 0; d < head_dim; ++d) h_tmp[d] = 0.35f * rng.symmetric();
                    pack_q4_kv_head(h_tmp, v_dst + byte_off, std::span(v_deq).subspan(flt_off, head_dim));
                }
            }
            auto* gk_dst = mapped<Half>(rt, state.group_keys);
            for (std::size_t i = 0; i < std::size_t{init_groups} * indexer_head_dim; ++i)
                gk_dst[i] = static_cast<Half>(0.4f * rng.symmetric());
            auto* ring_dst = mapped<Half>(rt, state.raw_keys);
            for (std::uint32_t slot = 0; slot < 3; ++slot) {
                const std::int32_t p_tok = static_cast<std::int32_t>(init_groups * indexer_compress_ratio + slot);
                std::array<float, rotary_dim> cf{}, sf{};
                cpu_ref::rope_frequencies({&p_tok, 1}, {1, 1}, 1, cf, sf);
                const std::size_t base = slot * qsa_raw_slot_elems;
                for (std::uint32_t i = 0; i < indexer_head_dim; ++i) ring_dst[base + i] = static_cast<Half>(0.35f * rng.symmetric());
                for (std::uint32_t i = 0; i < rotary_dim; ++i) {
                    ring_dst[base + indexer_head_dim + i] = static_cast<Half>(cf[i]);
                    ring_dst[base + indexer_head_dim + rotary_dim + i] = static_cast<Half>(sf[i]);
                }
            }

            // M=1 fused Q4KV decode at pos=2099 (kv_len=2100 > 2048 -> triggers group 524 compress + Top-512 + Flash Q4KV!).
            const auto x1_ref = floats(rng, H, 0.30f);
            const auto x1_buf = upload(mem, x1_ref);
            const auto s1_init = floats(rng, SH, 0.16f);
            const auto inj1_ref = floats(rng, S, 0.70f);
            const auto s1_buf = upload(mem, s1_init), inj1_buf = upload(mem, inj1_ref), sq1_buf = mem.elements(S, true);
            const auto st1_buf = mem.take(sizeof(DecodeStepState));
            *mapped<DecodeStepState>(rt, st1_buf) = make_decode_step_state(init_kv, cap, 1);
            const auto qg1 = mem.elements(2 * Q), k1 = mem.elements(KV), v1 = mem.elements(KV), iqk1 = mem.elements(indexer_qk_dim);
            const auto q1 = mem.elements<Half>(Q), g1 = mem.elements<Half>(Q), iq1 = mem.elements<Half>(indexer_n_heads * indexer_head_dim);
            const auto sc1 = mem.elements(group_cap), sel1 = mem.elements<std::int32_t>(indexer_max_selected);
            const auto po1 = mem.elements(std::uint64_t{num_attention_heads} * FusedDecodePlan::qsa_partitions * head_dim);
            const auto pml1 = mem.elements(std::uint64_t{num_attention_heads} * FusedDecodePlan::qsa_partitions * 2);
            const auto oh1 = mem.elements<Half>(Q);
            const QSAParams qp1{1, 1, init_kv + 1, cap, H, num_attention_heads, num_key_value_heads, head_dim, rotary_dim, 0,
                                rms_norm_eps, 1.0f / std::sqrt(static_cast<float>(head_dim))};
            constexpr std::uint32_t total_qsa_rows = 2 * Q + 2 * KV + indexer_qk_dim;
            {
                Batch batch(rt, "Part D Q4KV M=1 kv_len=2100");
                launch(rt, pipes.get<qsa_qkv_idx_proj>(), qp1, {ceil_div(total_qsa_rows, 8u), 1}, tg128, groups,
                       {x1_buf, wq.buffer, wk.buffer, wv.buffer, wiq.buffer, qg1, k1, v1, iqk1});
                launch(rt, pipes.get<qsa_norm_rope_fused_q4kv>(), st1_buf, {19, 1}, tg256, groups,
                       {qg1, k1, v1, iqk1, qn.buffer, kn.buffer, iqn.buffer, ikn.buffer,
                        q1, g1, state.keys, state.values, iq1, state.raw_keys, state.group_keys});
                launch(rt, pipes.get<qsa_idx_score_decode>(), st1_buf, {FusedDecodePlan::idx_score_tgs, 1}, tg256, groups,
                       {iq1, state.group_keys, sc1});
                launch(rt, pipes.get<qsa_idx_topk_fast>(), st1_buf, {1}, tg256, groups, {sc1, sel1});
                launch(rt, pipes.get<qsa_sparse_flash_q4kv>(), st1_buf, {4, FusedDecodePlan::qsa_partitions, 1}, tg256, groups,
                       {q1, state.keys, state.values, sel1, po1, pml1});
                launch(rt, pipes.get<qsa_sparse_combine>(), st1_buf,
                       {num_attention_heads, 1}, qsa_merge_group(FusedDecodePlan::qsa_partitions), groups,
                       {po1, pml1, g1, oh1, constant(rt, FusedDecodePlan::qsa_partitions)});
                launch(rt, pipes.get<linear_q4_half_inject_sq>(), LmHeadParams{1, Q, H, 0}, {ceil_div(H, 8u), 1}, tg128, groups,
                       {oh1, wo.buffer, inj1_buf, s1_buf, sq1_buf}, false);
                (void)batch.finish();
            }
            for (std::uint32_t kh = 0; kh < num_key_value_heads; ++kh) {
                const std::size_t boff = (std::size_t{init_kv} * num_key_value_heads + kh) * hb;
                const std::size_t foff = (std::size_t{init_kv} * num_key_value_heads + kh) * head_dim;
                unpack_q4_kv_head(k_dst + boff, head_dim, std::span(k_deq).subspan(foff, head_dim));
                unpack_q4_kv_head(v_dst + boff, head_dim, std::span(v_deq).subspan(foff, head_dim));
            }
            std::vector<float> q1_f(Q), g1_f(Q), att1_ref(Q), o1_ref(H);
            const auto* q1_h = mapped<const Half>(rt, q1);
            const auto* g1_h = mapped<const Half>(rt, g1);
            for (std::uint32_t i = 0; i < Q; ++i) { q1_f[i] = static_cast<float>(q1_h[i]); g1_f[i] = static_cast<float>(g1_h[i]); }
            ref_q4_sparse_attn(q1_f, g1_f, k_deq, v_deq, {mapped<const std::int32_t>(rt, sel1), indexer_max_selected},
                               indexer_max_selected, 1, init_kv + 1, att1_ref);
            check.compare(att1_ref, mapped<Half>(rt, oh1), 4);
            cpu_ref::matmul2d(att1_ref, wo.ref, o1_ref, 1, H, Q, Q, Q, H, false, true);
            auto s1_ref = s1_init;
            cpu_ref::hyper_connection_inject(s1_ref, o1_ref, inj1_ref, 1);
            check.compare(s1_ref, mapped<float>(rt, s1_buf), 4);

            // M=4 batched Q4KV verify at pos=2100 (kv_len=2101..2104 > 2048 -> batch Q4KV norm/cache + Flash batch Q4KV!).
            constexpr std::uint32_t pos4 = init_kv + 1; // 2100
            const auto x4_ref = floats(rng, M * H, 0.30f);
            const auto x4_buf = upload(mem, x4_ref);
            const auto s4_init = floats(rng, M * SH, 0.16f);
            const auto inj4_ref = floats(rng, M * S, 0.70f);
            const auto s4_buf = upload(mem, s4_init), inj4_buf = upload(mem, inj4_ref), sq4_buf = mem.elements(M * S, true);
            const auto st4_buf = mem.take(sizeof(DecodeStepState));
            *mapped<DecodeStepState>(rt, st4_buf) = make_decode_step_state(pos4, cap, M);
            const auto qg4 = mem.elements(M * 2 * Q), k4 = mem.elements(M * KV), v4 = mem.elements(M * KV), iqk4 = mem.elements(M * indexer_qk_dim);
            const auto q4 = mem.elements<Half>(M * Q), g4 = mem.elements<Half>(M * Q), iq4 = mem.elements<Half>(M * indexer_n_heads * indexer_head_dim);
            const auto sc4 = mem.elements(M * group_cap), sel4 = mem.elements<std::int32_t>(M * indexer_max_selected);
            const auto po4 = mem.elements(std::uint64_t{M} * num_attention_heads * SpecVerifyPlan::qsa_partitions * head_dim);
            const auto pml4 = mem.elements(std::uint64_t{M} * num_attention_heads * SpecVerifyPlan::qsa_partitions * 2);
            const auto oh4 = mem.elements<Half>(M * Q);
            const QSAParams qp4{1, M, pos4 + M, cap, H, num_attention_heads, num_key_value_heads, head_dim, rotary_dim, 0,
                                rms_norm_eps, 1.0f / std::sqrt(static_cast<float>(head_dim))};
            {
                Batch batch(rt, "Part D Q4KV M=4 kv_len=2101..2104");
                launch(rt, pipes.get<qsa_qkv_idx_proj_batch>(), qp4, {ceil_div(total_qsa_rows, 16u), 1}, tg128, groups,
                       {x4_buf, wq.buffer, wk.buffer, wv.buffer, wiq.buffer, qg4, k4, v4, iqk4});
                launch(rt, pipes.get<qsa_norm_rope_batch_q4kv>(), st4_buf, {19, 1}, tg256, groups,
                       {qg4, k4, v4, iqk4, qn.buffer, kn.buffer, iqn.buffer, ikn.buffer,
                        q4, g4, state.keys, state.values, iq4, state.raw_keys, state.group_keys, state.raw_keys_backup});
                launch(rt, pipes.get<qsa_idx_score_batch>(), st4_buf, {SpecVerifyPlan::idx_score_tgs, M, 1}, tg256, groups,
                       {iq4, state.group_keys, sc4});
                launch(rt, pipes.get<qsa_idx_topk_batch>(), st4_buf, {1, M}, tg256, groups, {sc4, sel4});
                launch(rt, pipes.get<qsa_sparse_flash_batch_q4kv>(), st4_buf, {4, SpecVerifyPlan::qsa_partitions, M}, tg256, groups,
                       {q4, state.keys, state.values, sel4, po4, pml4});
                launch(rt, pipes.get<qsa_sparse_combine_batch>(), st4_buf,
                       {num_attention_heads, M, 1}, qsa_merge_group(SpecVerifyPlan::qsa_partitions), groups,
                       {po4, pml4, g4, oh4, constant(rt, SpecVerifyPlan::qsa_partitions)});
                launch(rt, pipes.get<linear_q4_half_inject_sq_batch>(), LmHeadParams{M, Q, H, 0}, {ceil_div(H, 8u)}, tg128, groups,
                       {oh4, wo.buffer, inj4_buf, s4_buf, sq4_buf}, false);
                (void)batch.finish();
            }
            for (std::uint32_t m = 0; m < M; ++m) {
                for (std::uint32_t kh = 0; kh < num_key_value_heads; ++kh) {
                    const std::size_t boff = (std::size_t{pos4 + m} * num_key_value_heads + kh) * hb;
                    const std::size_t foff = (std::size_t{pos4 + m} * num_key_value_heads + kh) * head_dim;
                    unpack_q4_kv_head(k_dst + boff, head_dim, std::span(k_deq).subspan(foff, head_dim));
                    unpack_q4_kv_head(v_dst + boff, head_dim, std::span(v_deq).subspan(foff, head_dim));
                }
            }
            std::vector<float> q4_f(M * Q), g4_f(M * Q), att4_ref(M * Q), o4_ref(M * H);
            const auto* q4_h = mapped<const Half>(rt, q4);
            const auto* g4_h = mapped<const Half>(rt, g4);
            for (std::size_t i = 0; i < M * Q; ++i) { q4_f[i] = static_cast<float>(q4_h[i]); g4_f[i] = static_cast<float>(g4_h[i]); }
            const auto* sel4_p = mapped<const std::int32_t>(rt, sel4);
            for (std::uint32_t m = 0; m < M; ++m) {
                ref_q4_sparse_attn(std::span(q4_f).subspan(m * Q, Q), std::span(g4_f).subspan(m * Q, Q),
                                   k_deq, v_deq, {sel4_p + m * indexer_max_selected, indexer_max_selected},
                                   indexer_max_selected, 1, pos4 + m + 1, std::span(att4_ref).subspan(m * Q, Q));
            }
            check.compare(att4_ref, mapped<Half>(rt, oh4), 4);
            cpu_ref::matmul2d(att4_ref, wo.ref, o4_ref, M, H, Q, Q, Q, H, false, true);
            auto s4_ref = s4_init;
            cpu_ref::hyper_connection_inject(s4_ref, o4_ref, inj4_ref, M);
            check.compare(s4_ref, mapped<float>(rt, s4_buf), 4);
        }
    });

    // 2. Part D Q3_G64 MoE v2 (M=1) + dedup (M=4) parity vs FP32 ref.
    vr.test("Part D Q3_G64 MoE v2 (M=1) + dedup (M=4) parity vs FP32 ref", [&](Comparison& check) {
        Arena mem(rt);
        constexpr std::uint32_t ne = 16;
        // Build interleaved Q3_G64 gate_up [E, I, 2, H] + Q3_G64 down [E, H, I] + Q4_G64 shared expert!
        const auto gu = small_q3(mem, rng, ne * 2 * I, H, 0x1p-11f);
        const auto down = small_q3(mem, rng, ne * H, I, 0x1p-10f);
        const auto sg = affine_q4(mem, rng, SI, H, 64, 0x1p-12f);
        const auto su = affine_q4(mem, rng, SI, H, 64, 0x1p-12f);
        const auto sd = affine_q4(mem, rng, H, SI, 64, 0x1p-11f);
        const auto sw = affine_q4(mem, rng, 1, H, 64, 0x1p-12f);
        const auto r_w = half_random(mem, rng, ne * H, 0.08f);

        const verify_detail::MoeReferenceWeights weights{gu.ref, down.ref, sg.ref, su.ref, sd.ref, sw.ref};
        // 2a: M=1 Q3_G64 MoE v2 (interleaved + fused router + HC inject + stream_sq).
        {
            const auto x_ref = floats(rng, H, 0.35f);
            const auto streams_init = floats(rng, SH, 0.2f);
            const auto inject_ref = floats(rng, S, 0.8f);
            const auto rlogits_ref = floats(rng, ne, 1.5f);
            const auto input = upload(mem, x_ref), rlogits = upload(mem, rlogits_ref);
            const auto streams = upload(mem, streams_init), inject = upload(mem, inject_ref);
            const auto ids = mem.elements<std::int32_t>(TopK), probs = mem.elements(TopK);
            const auto inter = mem.elements<Half>((TopK + 1) * I), sh_w = mem.elements(1), sq_out = mem.elements(S, true);
            const std::array w{gu.buffer, down.buffer, sg.buffer, su.buffer, sd.buffer, sw.buffer};
            {
                Batch batch(rt, "Part D Q3_G64 MoE v2");
                moe_gate_up_q3_v2(rt, pipes, {1, H, ne, TopK, I, SI, 1u, moe_flag_interleaved_gate_up | moe_flag_fuse_router_topk},
                                  input, rlogits, ids, probs, w, inter, sh_w);
                moe_down_q3_v2(rt, pipes, {1, H, ne, TopK, I, SI, 1u, moe_flag_fuse_hc_inject | moe_flag_accum_stream_sq},
                               inter, ids, probs, sh_w, w, streams, inject, sq_out, false);
                (void)batch.finish();
            }
            std::vector<float> y_ref;
            verify_detail::moe_reference_row(x_ref, rlogits_ref, weights, false, y_ref);
            auto s_ref = streams_init;
            cpu_ref::hyper_connection_inject(s_ref, y_ref, inject_ref, 1);
            std::array<float, S> sq_ref{};
            for (std::uint32_t s = 0; s < S; ++s)
                for (std::uint32_t j = 0; j < H; ++j) sq_ref[s] += s_ref[s * H + j] * s_ref[s * H + j];
            check.compare(s_ref, mapped<float>(rt, streams), 3);
            check.compare(sq_ref, mapped<float>(rt, sq_out), 3);
        }

        // 2b: M=4 Q3_G64 Dedup MoE (shared experts across batch, interleaved, HC inject + stream_sq).
        {
            constexpr std::uint32_t M = 4;
            const auto x_ref = floats(rng, M * H, 0.35f);
            const auto streams_init = floats(rng, M * SH, 0.2f);
            const auto inject_ref = floats(rng, M * S, 0.75f);
            const auto input = upload(mem, x_ref);
            const auto streams = upload(mem, streams_init), inject = upload(mem, inject_ref);
            const auto sq_out = mem.elements(M * S, true);
            const auto rlogits = mem.elements(M * ne);
            const auto topk_idx = mem.elements<std::int32_t>(M * TopK), topk_w = mem.elements(M * TopK);
            const auto u_cnt = mem.elements<std::uint32_t>(1), u_ids = mem.elements<std::uint32_t>(40);
            const auto u_mask = mem.elements<std::uint32_t>(40), u_smap = mem.elements<std::int32_t>(40 * max_spec_m);
            const auto ind_args = mem.elements<std::uint32_t>(3);
            const auto inter = mem.elements<Half>(M * (TopK + 1) * I), sh_w = mem.elements(M);
            const MoEParams mp{M, H, ne, TopK, I, SI, 1u, 0u};
            auto mp_gu = mp;
            mp_gu.reserved = moe_flag_interleaved_gate_up;
            auto mp_dr = mp;
            mp_dr.reserved = moe_flag_fuse_hc_inject | moe_flag_accum_stream_sq;
            {
                Batch batch(rt, "Part D Q3_G64 MoE dedup M=4");
                launch(rt, pipes.get<moe_router_proj_batch>(), mp, {ceil_div(ne, 8u)}, tg128, groups,
                       {input, r_w.buffer, rlogits});
                launch(rt, pipes.get<moe_dedup_plan>(), mp, {1}, tg256, groups,
                       {rlogits, topk_idx, topk_w, u_cnt, u_ids, u_mask, u_smap, ind_args});
                launch(rt, pipes.get<moe_q3_gu_dedup>(), mp_gu, {ceil_div(I, 16u), TopK * M + 1}, tg256, groups,
                       {input, u_cnt, u_ids, u_mask, u_smap, gu.buffer, sg.buffer, su.buffer, sw.buffer, inter, sh_w});
                launch(rt, pipes.get<moe_q3_dr_dedup>(), mp_dr, {ceil_div(H, 4u)}, Grid{64}, groups,
                       {inter, u_cnt, u_ids, u_mask, u_smap, topk_w, sh_w, down.buffer, sd.buffer,
                        streams, inject, sq_out}, false);
                (void)batch.finish();
            }
            // Replay the same routed expert on the same input at two sharing widths.
            // A change in batch width can add another token to an expert's route mask.
            constexpr std::size_t row_bytes = (TopK + 1u) * I * sizeof(Half);
            const auto expert_count = mem.elements<std::uint32_t>(1);
            const auto expert_id = mem.elements<std::uint32_t>(1);
            const auto one_route = mem.elements<std::uint32_t>(1);
            const auto all_routes = mem.elements<std::uint32_t>(1);
            const auto slots = mem.elements<std::int32_t>(M);
            const auto one = mem.elements<Half>((TopK + 1u) * I);
            const auto all = mem.elements<Half>(M * (TopK + 1u) * I);
            *mapped<std::uint32_t>(rt, expert_count) = 1;
            *mapped<std::uint32_t>(rt, expert_id) = 0;
            *mapped<std::uint32_t>(rt, one_route) = 1;
            *mapped<std::uint32_t>(rt, all_routes) = (1u << M) - 1u;
            std::fill_n(mapped<std::int32_t>(rt, slots), M, 0);
            const auto native_rows = mem.elements<Half>(M * (TopK + 1u) * I);
            const auto gate_up = [&](std::uint32_t rows, BufferSlice x, BufferSlice routes, BufferSlice y,
                                     bool native = false) {
                auto params = mp_gu;
                params.rows = rows;
                const auto& pipeline = native ? pipes.get<moe_q3_gu_native>() : pipes.get<moe_q3_gu_dedup>();
                launch(rt, pipeline, params, {ceil_div(I, 16u), 2u}, tg256, groups,
                       {x, expert_count, expert_id, routes, slots, gu.buffer, sg.buffer, su.buffer, sw.buffer, y, sh_w});
            };
            {
                for (auto buffer : {all, native_rows})
                    std::fill_n(mapped<Half>(rt, buffer), M * (TopK + 1u) * I, Half(-123.0f));
                Batch batch(rt, "Shared Q3 expert projection");
                gate_up(M, input, all_routes, all);
                gate_up(M, input, all_routes, native_rows, true);
                (void)batch.finish();
                check.require(std::memcmp(mapped<const Half>(rt, all), mapped<const Half>(rt, native_rows),
                                          M * row_bytes) == 0, "native Q3 gate/up changed all routes");
            }
            for (std::uint32_t m = 0; m < M; ++m) {
                const auto activation = sub_slice(input, std::uint64_t{m} * H * sizeof(float), H * sizeof(float));
                Batch batch(rt, "Single Q3 expert projection");
                gate_up(1u, activation, one_route, one);
                (void)batch.finish();
                const auto expected = sub_slice(all, m * row_bytes, I * sizeof(Half));
                check.require(std::memcmp(mapped<const Half>(rt, expected), mapped<const Half>(rt, one),
                                          I * sizeof(Half)) == 0, "Q3 expert arithmetic changed with route multiplicity");
            }

            static_assert(M == 4);
            constexpr std::array<std::int32_t, M> sparse_slots{-1, 6, -1, 3};
            const auto sparse = mem.elements<Half>(M * (TopK + 1u) * I);
            auto* sparse_data = mapped<Half>(rt, sparse);
            constexpr Half sentinel = -123.0f;
            std::fill_n(sparse_data, M * (TopK + 1u) * I, sentinel);
            std::fill_n(mapped<Half>(rt, native_rows), M * (TopK + 1u) * I, sentinel);
            std::ranges::copy(sparse_slots, mapped<std::int32_t>(rt, slots));
            *mapped<std::uint32_t>(rt, all_routes) = (1u << 1u) | (1u << 3u);
            {
                Batch batch(rt, "Nonconsecutive Q3 expert routes");
                gate_up(M, input, all_routes, sparse);
                gate_up(M, input, all_routes, native_rows, true);
                (void)batch.finish();
                check.require(std::memcmp(mapped<const Half>(rt, sparse), mapped<const Half>(rt, native_rows),
                                          M * row_bytes) == 0, "native Q3 gate/up changed sparse routes");
            }
            const auto* all_data = mapped<const Half>(rt, all);
            for (std::uint32_t m = 0; m < M; ++m) {
                for (std::uint32_t slot = 0; slot < TopK; ++slot) {
                    const auto* output = sparse_data + (m * (TopK + 1u) + slot) * I;
                    if (std::int32_t(slot) == sparse_slots[m]) {
                        const auto* expected = all_data + m * (TopK + 1u) * I;
                        check.require(std::memcmp(output, expected, I * sizeof(Half)) == 0,
                                      "Q3 sparse route returned the wrong activation");
                    } else {
                        const auto range = std::span(output, I);
                        check.require(std::ranges::all_of(range, [](Half x) { return x == sentinel; }),
                                      "Q3 sparse route wrote an unassigned slot");
                    }
                }
            }

            std::vector<float> rlogits_ref(M * ne);
            cpu_ref::matmul2d(x_ref, r_w.ref, rlogits_ref, M, ne, H, H, H, ne, false, true);
            std::vector<float> y_all(M * H);
            for (std::uint32_t m = 0; m < M; ++m) {
                std::vector<float> ym;
                verify_detail::moe_reference_row(std::span(x_ref).subspan(m * H, H), std::span(rlogits_ref).subspan(m * ne, ne), weights, false, ym);
                std::copy(ym.begin(), ym.end(), y_all.begin() + m * H);
            }
            auto s_ref = streams_init;
            cpu_ref::hyper_connection_inject(s_ref, y_all, inject_ref, M);
            std::vector<float> sq_ref(M * S, 0.0f);
            for (std::uint32_t m = 0; m < M; ++m)
                for (std::uint32_t s = 0; s < S; ++s)
                    for (std::uint32_t j = 0; j < H; ++j)
                        sq_ref[m * S + s] += s_ref[(m * S + s) * H + j] * s_ref[(m * S + s) * H + j];
            check.compare(s_ref, mapped<float>(rt, streams), 3);
            check.compare(sq_ref, mapped<float>(rt, sq_out), 3);
        }
    });

    vr.test("Q2_G64 deduplicated and paired MoE widths 1..8 vs FP32", [&](Comparison& check) {
        Arena mem(rt);
        auto fixture_rng = rng;
        constexpr std::uint32_t experts = 16;
        static_assert(max_spec_m == 8 && TopK == 8 && I == SI && I == 512);
        const auto gu = affine_q2(mem, fixture_rng, experts * 2 * I, H, 0x1p-8f);
        const auto down = affine_q2(mem, fixture_rng, experts * H, I, 0x1p-7f);
        const auto sg = affine_q4(mem, fixture_rng, SI, H, 64, 0x1p-11f);
        const auto su = affine_q4(mem, fixture_rng, SI, H, 64, 0x1p-11f);
        const auto sd = affine_q4(mem, fixture_rng, H, SI, 64, 0x1p-10f);
        const auto sw = affine_q4(mem, fixture_rng, 1, H, 64, 0x1p-11f);
        const MoeReferenceWeights weights{gu.ref, down.ref, sg.ref, su.ref, sd.ref, sw.ref};
        const auto hidden = floats(fixture_rng, max_spec_m * H, 0.5f);
        const auto injection = floats(fixture_rng, max_spec_m * S, 0.9f);
        const auto initial = floats(fixture_rng, max_spec_m * SH, 0.05f);
        std::vector<float> router(max_spec_m * experts, -5.f), expected(max_spec_m * H);
        std::array<std::int32_t, max_spec_m * TopK> selected{};
        for (std::uint32_t row = 0; row < max_spec_m; ++row) {
            // Expert zero covers every row. Each other pair splits the rows at
            // a different boundary, exercising all eight sharing counts.
            auto scores = std::span(router).subspan(row * experts, experts);
            for (std::uint32_t j = 0; j < TopK; ++j) {
                const auto expert = j == 0 || row < j ? j : j + TopK;
                const auto slot = (j + 3 * row) % TopK;
                scores[expert] = 1.f - 0.25f * slot;
                selected[row * TopK + slot] = expert;
            }
            std::vector<float> y;
            moe_reference_row(std::span(hidden).subspan(row * H, H), scores, weights, false, y);
            std::copy(y.begin(), y.end(), expected.begin() + row * H);
        }
        auto result = initial;
        cpu_ref::hyper_connection_inject(result, expected, injection, max_spec_m);
        const auto x = upload(mem, hidden), logits = upload(mem, router), inject = upload(mem, injection);
        const auto output = mem.elements(max_spec_m * SH), sq = mem.elements(max_spec_m * S);
        const auto ids = mem.elements<std::int32_t>(max_spec_m * TopK), probs = mem.elements(max_spec_m * TopK);
        const auto count = mem.elements<std::uint32_t>(1), unique = mem.elements<std::uint32_t>(experts);
        const auto masks = mem.elements<std::uint32_t>(experts), slots = mem.elements<std::int32_t>(experts * max_spec_m);
        const auto indirect = mem.elements<std::uint32_t>(3), shared = mem.elements(max_spec_m);
        const auto inter = mem.elements<Half>(max_spec_m * (TopK + 1) * I);
        const auto paired = mem.elements((max_spec_m + 1) * SH);
        constexpr auto sums_per_row = TopK * (I / 64u);
        const auto sums = mem.elements((max_spec_m + 1u) * sums_per_row);
        constexpr auto gate_elements = max_spec_m * (TopK + 1) * I;
        const auto control = mem.elements<Half>(gate_elements), control_shared = mem.elements(max_spec_m);
        const auto check_gate = [&] {
            check.require(std::memcmp(mapped<const Half>(rt, control), mapped<const Half>(rt, inter),
                                      gate_elements * sizeof(Half)) == 0, "native Q2 gate/up changed output bytes");
            check.require(std::memcmp(mapped<const float>(rt, control_shared), mapped<const float>(rt, shared),
                                      max_spec_m * sizeof(float)) == 0, "native Q2 shared gate changed");
        };
        const auto project = [&](MoEParams mp) {
            std::copy(initial.begin(), initial.end(), mapped<float>(rt, paired));
            std::fill_n(mapped<float>(rt, paired) + max_spec_m * SH, SH, -123.f);
            std::fill_n(mapped<float>(rt, sums), (max_spec_m + 1) * sums_per_row, -123.f);
            mp.reserved = moe_flag_interleaved_gate_up;
            for (auto buf : {inter, control}) std::fill_n(mapped<Half>(rt, buf), gate_elements, Half(-123.f));
            for (auto buf : {shared, control_shared}) std::fill_n(mapped<float>(rt, buf), max_spec_m, -123.f);
            launch(rt, pipes.get<moe_q2_gu_dedup>(), mp, {I / 16u, TopK * mp.rows + 1u}, tg256, groups,
                   {x, count, unique, masks, slots, gu.buffer, sg.buffer, su.buffer, sw.buffer, control, control_shared});
            launch(rt, pipes.get<moe_q2_gu_native>(), mp, {I / 16u + 1u, TopK * mp.rows + 1u}, tg256, groups,
                   {x, count, unique, masks, slots, gu.buffer, sg.buffer, su.buffer, sw.buffer, inter, shared});
            mp.reserved = moe_flag_fuse_hc_inject;
            launch(rt, pipes.get<moe_q2_dr_dedup>(), mp, {H / 4u}, Grid{64}, groups,
                   {inter, count, unique, masks, slots, probs, shared, down.buffer, sd.buffer, output, inject, sq}, false);
            // Oversized launches exercise the odd-row tail and column bounds.
            launch(rt, pipes.get<moe_q3_dr_sums>(), mp, {mp.rows + 1u}, Grid{64}, groups, {inter, sums});
            launch(rt, pipes.get<moe_q2_dr_paired>(), mp, {H / 16u + 1u, ceil_div(mp.rows, 2u) + 1u}, tg128, groups,
                   {inter, count, unique, masks, slots, probs, shared, down.buffer, sd.buffer, paired, inject, sums}, false);
        };
        for (std::uint32_t rows = 1; rows <= max_spec_m; ++rows) {
            std::copy(initial.begin(), initial.end(), mapped<float>(rt, output));
            const MoEParams mp{rows, H, experts, TopK, I, SI, 1u, 0u};
            Batch batch(rt, "Q2_G64 deduplicated gate, shared expert and down");
            launch(rt, pipes.get<moe_dedup_plan>(), mp, {1}, tg256, groups,
                   {logits, ids, probs, count, unique, masks, slots, indirect});
            project(mp);
            (void)batch.finish();
            check_gate();
            check.require(std::equal(selected.begin(), selected.begin() + rows * TopK, mapped<const std::int32_t>(rt, ids)),
                          "Q2 deduplicated route mismatch");
            check.compare(std::span(result).first(rows * SH), mapped<const float>(rt, output));
            check.require(std::equal(initial.begin() + rows * SH, initial.end(), mapped<const float>(rt, output) + rows * SH),
                          "Q2 down wrote beyond live rows");
            const auto* actual = mapped<const float>(rt, paired);
            check.compare(std::span(result).first(rows * SH), actual);
            check.compare(std::span(mapped<const float>(rt, output), rows * SH), actual);
            check.require(std::equal(initial.begin() + rows * SH, initial.end(), actual + rows * SH),
                          "Q2 paired down wrote beyond live rows");
            const auto guard = [](float v) { return v == -123.f; };
            const auto* tail = mapped<const float>(rt, sums) + rows * sums_per_row;
            check.require(std::all_of(tail, tail + sums_per_row, guard) &&
                          std::all_of(actual + max_spec_m * SH, actual + (max_spec_m + 1) * SH, guard),
                          "Q2 paired down overwrote guard rows");
        }

        // No valid routed experts. Compare against a shared-only dispatch.
        // The invalid expert and slot still fit the backing allocations.
        constexpr std::uint32_t rows = 3;
        const MoEParams mp{rows, H, experts - 1, TopK, I, SI, 1u, 0u};
        const auto activations = std::span(mapped<Half>(rt, inter), max_spec_m * (TopK + 1) * I);
        const auto run = [&](std::uint32_t n) {
            *mapped<std::uint32_t>(rt, count) = n;
            std::copy(initial.begin(), initial.end(), mapped<float>(rt, output));
            Batch batch(rt, "Q2_G64 invalid routes");
            project(mp);
            (void)batch.finish();
            check_gate();
        };
        run(0);
        const std::vector<Half> guard(activations.begin(), activations.end());
        const auto* values = mapped<const float>(rt, output);
        const std::vector<float> shared_only(values, values + rows * SH);
        check.compare(shared_only, mapped<const float>(rt, paired));
        auto* route = mapped<std::int32_t>(rt, slots);
        std::fill_n(route, 2 * rows, 0);
        route[0] = TopK + 1;
        mapped<std::uint32_t>(rt, unique)[0] = 0;
        mapped<std::uint32_t>(rt, unique)[1] = experts - 1;
        mapped<std::uint32_t>(rt, masks)[0] = 1u | (1u << rows);
        mapped<std::uint32_t>(rt, masks)[1] = 2u;
        run(2);
        check.require(std::equal(guard.begin(), guard.end(), activations.begin()), "Q2 gate accepted invalid route");
        check.require(std::equal(shared_only.begin(), shared_only.end(), values), "Q2 down accepted invalid route");
        check.compare(shared_only, mapped<const float>(rt, paired));
    });

    vr.test("FWHT-512 routed and grouped MoE vs CPU with shared and padding guards", [&](Comparison& check) {
        Arena mem(rt);
        auto fixture_rng = rng;
        for (const bool grouped : {false, true}) {
            const auto rows = grouped ? 13u : max_spec_m;
            const auto stride = (TopK + (grouped ? 0u : 1u)) * I;
            auto inter = half_random(mem, fixture_rng, (rows + 1) * stride, 0.5f);
            const MoEParams mp{rows, H, E, TopK, I, grouped ? 0u : SI, 1u, moe_flag_fwht_down};
            Batch batch(rt, "FWHT-512 padded dispatch");
            launch(rt, pipes.get<moe_fwht512_inter>(), mp, {TopK + 1, rows + 1}, tg256, groups, {inter.buffer}, false);
            (void)batch.finish();
            const auto* actual = mapped<const Half>(rt, inter.buffer);
            for (std::uint32_t row = 0; row < rows; ++row) {
                for (std::uint32_t slot = 0; slot < TopK; ++slot) {
                    auto x = std::span(inter.ref).subspan(row * stride + slot * I, I);
                    cpu_ref::fwht_512_normalized(x);
                    for (auto& value : x) value = static_cast<Half>(value);
                }
                if (!grouped) {
                    const auto shared = row * stride + TopK * I;
                    check.require(std::equal(inter.ref.begin() + shared, inter.ref.begin() + shared + SI, actual + shared),
                                  "FWHT changed shared expert");
                }
            }
            check.require(std::equal(inter.ref.begin() + rows * stride, inter.ref.end(), actual + rows * stride),
                          "FWHT wrote beyond live rows");
            check.compare(inter.ref, actual);
        }
    });

    vr.test("Padded verifier grids leave output guards intact", [&](Comparison& check) {
        Arena mem(rt);
        constexpr auto padded = 10u * H;
        const auto input = mem.elements(padded);
        const auto head = mem.elements(padded);
        const auto fragments = mem.elements(padded);
        for (std::uint32_t i = 0; i < padded; ++i) mapped<float>(rt, input)[i] = float(i + 1u);
        for (const auto dst : {head, fragments}) std::fill_n(mapped<float>(rt, dst), padded, -1.0f);

        struct ScreenParams { std::uint32_t rows, vocab, partitions, picks; };
        const auto bias = mem.elements(128, true);
        const auto vocab = mem.elements<std::uint32_t>(128);
        const auto picks = mem.elements<std::uint32_t>(32);
        const auto invalid = mem.elements<std::uint32_t>(32);
        for (std::uint32_t i = 0; i < 128; ++i) mapped<std::uint32_t>(rt, vocab)[i] = i;
        for (const auto dst : {picks, invalid}) std::fill_n(mapped<std::uint32_t>(rt, dst), 32, UINT32_MAX);
        Batch batch(rt, "Padded verifier grids");
        launch(rt, pipes.get<lm_head_pack_input>(), LmHeadParams{2, H, 0, 0},
               {H / 4u + 32u, 3u}, tg256, threads, {input, head});
        launch(rt, pipes.get<dn_pack_verify_fragments>(), delta_params(2u),
               {2, H / 8u + 1u}, {32}, groups, {input, fragments});
        for (const auto kept : {4u, 5u})
            launch(rt, pipes.get<df2_screen_pick>(), ScreenParams{1, 64, 2, kept}, {3, 2}, {32}, groups,
                   {input, bias, input, vocab, kept == 4u ? picks : invalid});
        (void)batch.finish();
        const auto check_pack = [&](BufferSlice buf, std::size_t size) {
            const auto out = std::span(mapped<const float>(rt, buf), padded);
            check.require(std::ranges::all_of(out.first(size), [](float v) { return v > 0; }) &&
                          std::ranges::all_of(out.subspan(size), [](float v) { return v == -1; }),
                          "padded packing dispatch wrote outside its output or left a hole");
        };
        check_pack(head, 2u * H);
        check_pack(fragments, 8u * H);
        for (std::uint32_t i = 0; i < 32; ++i) {
            const auto expected = i < 8 ? 32u * (i / 4u + 1u) - i % 4u - 1u : UINT32_MAX;
            check.require(mapped<const std::uint32_t>(rt, picks)[i] == expected &&
                          mapped<const std::uint32_t>(rt, invalid)[i] == UINT32_MAX,
                          "padded or invalid screen dispatch changed candidate storage");
        }
    });

    vr.test("Native Q3 gate/up matches all route counts at widths two through eight", [&](Comparison& check) {
        Arena mem(rt);
        auto fixture_rng = rng;
        const auto gu = small_q3(mem, fixture_rng, 2 * I, H, 0x1p-11f);
        const auto sg = affine_q4(mem, fixture_rng, SI, H, 64, 0x1p-12f);
        const auto su = affine_q4(mem, fixture_rng, SI, H, 64, 0x1p-12f);
        const auto sw = affine_q4(mem, fixture_rng, 1, H, 64, 0x1p-12f);
        const auto input = upload(mem, floats(fixture_rng, max_spec_m * H, 0.35f));
        const auto count = mem.elements<std::uint32_t>(1);
        const auto id = mem.elements<std::uint32_t>(1);
        const auto mask = mem.elements<std::uint32_t>(1);
        const auto slots = mem.elements<std::int32_t>(max_spec_m);
        *mapped<std::uint32_t>(rt, count) = 1u;
        *mapped<std::uint32_t>(rt, id) = 0u;

        // Include one unwritten guard row and leave every unselected slot marked.
        constexpr auto capacity = max_spec_m + 1u;
        constexpr auto elements = capacity * (TopK + 1u) * I;
        const auto reference = mem.elements<Half>(elements), native = mem.elements<Half>(elements);
        const auto ref_weights = mem.elements(capacity), native_weights = mem.elements(capacity);
        for (std::uint32_t rows = 2; rows <= max_spec_m; ++rows) {
            const MoEParams params{rows, H, TopK, TopK, I, SI, 1u, moe_flag_interleaved_gate_up};
            for (std::uint32_t active = 1; active <= rows; ++active) {
                // Select from the last row backwards, exercising bit seven even at count one.
                *mapped<std::uint32_t>(rt, mask) = ((1u << active) - 1u) << (rows - active);
                for (std::uint32_t row = 0; row < rows; ++row)
                    mapped<std::int32_t>(rt, slots)[row] = row < rows - active ? -1 : int((3u * row + 1u) % TopK);
                for (auto b : {reference, native}) std::fill_n(mapped<Half>(rt, b), elements, Half(-123.0f));
                for (auto b : {ref_weights, native_weights}) std::fill_n(mapped<float>(rt, b), capacity, -123.0f);
                Batch batch(rt, "Native Q3 gate/up widths");
                const auto run = [&](const PipelineInfo& pipe, BufferSlice y, BufferSlice weights) {
                    launch(rt, pipe, params, {I / 16u, TopK * rows + 1u}, tg256, groups,
                           {input, count, id, mask, slots, gu.buffer, sg.buffer, su.buffer, sw.buffer, y, weights});
                };
                run(pipes.get<moe_q3_gu_dedup>(), reference, ref_weights);
                run(pipes.get<moe_q3_gu_native>(), native, native_weights);
                (void)batch.finish();
                check.require(std::memcmp(mapped<const Half>(rt, reference), mapped<const Half>(rt, native),
                                          elements * sizeof(Half)) == 0, "native Q3 gate/up changed output bytes");
                check.require(std::memcmp(mapped<const float>(rt, ref_weights), mapped<const float>(rt, native_weights),
                                          capacity * sizeof(float)) == 0, "native Q3 shared gate changed");
            }
        }
    });

    vr.test("Paired Q3 exact and Q2 numerical down parity with missing routes", [&](Comparison& check) {
        Arena mem(rt);
        auto fixture_rng = rng;
        // Timing is opt-in. The sweep uses identical routed IDs for all three
        // paths and includes the sums dispatch in both paired measurements.
        const bool timing = std::getenv("QWEN4_Q2_PAIR_BENCH") != nullptr;
        const std::uint32_t experts = timing ? 40u : 25u;
        const auto routed = small_q3(mem, fixture_rng, experts * H, I);
        const auto shared = affine_q4(mem, fixture_rng, H, SI, 64, 0.02f);
        const auto inter = half_random(mem, fixture_rng, max_spec_m * (TopK + 1) * I, 0.4f);
        const auto shared_weights = upload(mem, floats(fixture_rng, max_spec_m, 0.2f));
        const auto injection = upload(mem, floats(fixture_rng, max_spec_m * S, 0.4f));
        const auto initial = floats(fixture_rng, max_spec_m * SH, 0.5f);
        const auto reference = mem.elements(max_spec_m * SH);
        const auto paired = mem.elements(max_spec_m * SH);
        const auto unused_squares = mem.elements(max_spec_m * S, true);
        const std::array<BufferSlice, 6> packed{{{}, routed.buffer, {}, {}, shared.buffer, {}}};
        const auto q2 = affine_q2(mem, fixture_rng, experts * H, I, 0x1p-7f);
        const std::array<BufferSlice, 6> q2_weights{{{}, q2.buffer, {}, {}, shared.buffer, {}}};
        const auto zero_shared = mem.elements(max_spec_m, true);
        constexpr auto sums_per_row = TopK * (I / 64u);
        const auto sums = mem.elements((max_spec_m + 1u) * sums_per_row);
        // Time gate/up on exactly the same expert sets as the paired down sweep.
        BufferSlice gate, gate_input, shared_gate, shared_up, shared_proj, gate_output, gate_coeff;
        if (timing) {
            gate = affine_q2(mem, fixture_rng, experts * 2u * I, H, 0x1p-8f).buffer;
            gate_input = upload(mem, floats(fixture_rng, max_spec_m * H, 0.5f));
            shared_gate = affine_q4(mem, fixture_rng, SI, H, 64, 0x1p-11f).buffer;
            shared_up = affine_q4(mem, fixture_rng, SI, H, 64, 0x1p-11f).buffer;
            shared_proj = affine_q4(mem, fixture_rng, 1u, H, 64, 0x1p-11f).buffer;
            gate_output = mem.elements<Half>(max_spec_m * (TopK + 1u) * I);
            gate_coeff = mem.elements(max_spec_m);
        }
        for (std::uint32_t rows = 2u; rows <= max_spec_m; ++rows) {
            for (const bool missing : {false, true}) {
                std::vector<std::int32_t> ids(rows * TopK, -1);
                std::vector<float> weights(rows * TopK);
                for (std::uint32_t row = 0; row < rows; ++row) {
                    for (std::uint32_t slot = 0; slot < TopK; ++slot) {
                        if (missing && (row == 1u || (row % 3u == 2u && slot % 3u == 0u))) continue;
                        // Four shared experts per pair, up to 36 distinct IDs at M=8.
                        ids[row * TopK + slot] = static_cast<std::int32_t>(
                            timing && !missing ? slot + 4u * row : (3u * slot + 5u * row) % experts);
                        weights[row * TopK + slot] = 0.07f + 0.012f * float(slot);
                    }
                }
                std::vector<std::uint32_t> unique, masks;
                std::vector<std::int32_t> slots;
                for (std::uint32_t expert = 0; expert < experts; ++expert) {
                    std::uint32_t mask = 0u;
                    std::array<std::int32_t, max_spec_m> row_slots;
                    row_slots.fill(-1);
                    for (std::uint32_t row = 0; row < rows; ++row) {
                        const auto row_ids = std::span(ids).subspan(row * TopK, TopK);
                        const auto it = std::ranges::find(row_ids, static_cast<std::int32_t>(expert));
                        if (it == row_ids.end()) continue;
                        mask |= 1u << row;
                        row_slots[row] = static_cast<std::int32_t>(it - row_ids.begin());
                    }
                    if (!mask) continue;
                    unique.push_back(expert);
                    masks.push_back(mask);
                    slots.insert(slots.end(), row_slots.begin(), row_slots.begin() + rows);
                }
                const auto top_ids = mem.put(std::span<const std::int32_t>(ids));
                const auto top_weights = upload(mem, weights);
                const auto count = mem.elements<std::uint32_t>(1);
                *mapped<std::uint32_t>(rt, count) = static_cast<std::uint32_t>(unique.size());
                const auto experts_buf = mem.put(std::span<const std::uint32_t>(unique));
                const auto masks_buf = mem.put(std::span<const std::uint32_t>(masks));
                const auto slots_buf = mem.put(std::span<const std::int32_t>(slots));
                std::ranges::copy(initial, mapped<float>(rt, reference));
                std::ranges::copy(initial, mapped<float>(rt, paired));
                const MoEParams mp{rows, H, experts, TopK, I, SI, 1u, moe_flag_fuse_hc_inject};
                auto* guard = mapped<float>(rt, sums) + rows * sums_per_row;
                std::fill_n(guard, sums_per_row, -123.0f);
                Batch batch(rt, "Paired Q3 expert parity");
                moe_down_q3_v2(rt, pipes, mp, inter.buffer, top_ids, top_weights, shared_weights,
                               packed, reference, injection, unused_squares, false);
                launch(rt, pipes.get<moe_q3_dr_sums>(), mp, {rows + 1u}, Grid{64}, groups, {inter.buffer, sums});
                launch(rt, pipes.get<moe_q3_dr_paired>(), mp, {H / 16u + 1u, ceil_div(rows, 2u) + 1u}, tg128, groups,
                       {inter.buffer, count, experts_buf, masks_buf, slots_buf, top_weights, shared_weights,
                        routed.buffer, shared.buffer, paired, injection, sums}, false);
                (void)batch.finish();
                check.require(std::all_of(guard, guard + sums_per_row, [](float v) { return v == -123.0f; }),
                              "Q3 input sums wrote past the last row");
                check.require(std::memcmp(mapped<const float>(rt, reference), mapped<const float>(rt, paired),
                                          initial.size() * sizeof(float)) == 0,
                              "paired expert injection changed the FP32 stream or wrote past the last row");

                const auto dispatch = [&](unsigned mode, BufferSlice out, BufferSlice coeff) {
                    if (mode == 0) {
                        launch(rt, pipes.get<moe_q2_dr_dedup>(), mp, {H / 4u}, Grid{64}, groups,
                               {inter.buffer, count, experts_buf, masks_buf, slots_buf, top_weights, coeff,
                                q2.buffer, shared.buffer, out, injection, unused_squares});
                        return;
                    }
                    launch(rt, pipes.get<moe_q3_dr_sums>(), mp, {rows}, Grid{64}, groups, {inter.buffer, sums});
                    launch(rt, mode == 1 ? pipes.get<moe_q2_dr_paired>() : pipes.get<moe_q3_dr_paired>(),
                           mp, {H / 16u, ceil_div(rows, 2u)}, tg128, groups,
                           {inter.buffer, count, experts_buf, masks_buf, slots_buf, top_weights, coeff,
                            mode == 1 ? q2.buffer : routed.buffer, shared.buffer, out, injection, sums});
                };
                // The full-union kernel rounds shared Q4 weights to half. The paired
                // and single-token paths use FP32 affine corrections. Compare routed
                // terms alone with the union, and the full output with single-token math.
                for (const bool routed_only : {false, true}) {
                    for (auto slice : {reference, paired}) std::ranges::copy(initial, mapped<float>(rt, slice));
                    Batch comparison(rt, "Q2 paired down parity");
                    if (routed_only) dispatch(0, reference, zero_shared);
                    else moe_down_q2_v2(rt, pipes, mp, inter.buffer, top_ids, top_weights, shared_weights,
                                        q2_weights, reference, injection, unused_squares, false);
                    dispatch(1, paired, routed_only ? zero_shared : shared_weights);
                    (void)comparison.finish();
                    check.compare(std::span(mapped<const float>(rt, reference), initial.size()), mapped<const float>(rt, paired));
                }
                if (timing && !missing) {
                    constexpr unsigned loops = 16, repeats = 9, warmup = 3;
                    std::array<std::array<double, repeats>, 2> gate_times{};
                    auto gate_params = mp;
                    gate_params.reserved = moe_flag_interleaved_gate_up;
                    for (unsigned pass = 0; pass < repeats + warmup; ++pass) {
                        for (unsigned order = 0; order < 2; ++order) {
                            const auto mode = (pass + order) % 2;
                            const auto& pipe = mode ? pipes.get<moe_q2_gu_native>() : pipes.get<moe_q2_gu_dedup>();
                            Batch run(rt, "Q2 matched routed gate/up");
                            for (unsigned rep = 0; rep < loops; ++rep)
                                launch(rt, pipe, gate_params, {I / 16u, TopK * rows + 1u}, tg256, groups,
                                       {gate_input, count, experts_buf, masks_buf, slots_buf, gate, shared_gate,
                                        shared_up, shared_proj, gate_output, gate_coeff});
                            const auto elapsed = run.finish().gpu_ms;
                            if (!elapsed) throw std::runtime_error("missing Metal timestamp");
                            if (pass >= warmup) gate_times[mode][pass - warmup] = *elapsed * 1000.0 / loops;
                        }
                    }
                    for (auto& t : gate_times) std::ranges::sort(t);
                    std::cerr << "moe_gate M=" << rows << " unique=" << unique.size()
                              << " q2_generic_us=" << gate_times[0][repeats / 2]
                              << " q2_native_us=" << gate_times[1][repeats / 2] << '\n';
                    std::array<std::array<double, repeats>, 3> timings{};
                    for (unsigned pass = 0; pass < repeats + warmup; ++pass) {
                        for (unsigned order = 0; order < 3; ++order) {
                            const auto mode = (pass + order) % 3;
                            std::ranges::copy(initial, mapped<float>(rt, paired));
                            Batch run(rt, "Q2/Q3 matched routed down");
                            for (unsigned rep = 0; rep < loops; ++rep) dispatch(mode, paired, shared_weights);
                            const auto elapsed = run.finish().gpu_ms;
                            if (!elapsed) throw std::runtime_error("missing Metal timestamp");
                            if (pass >= warmup) timings[mode][pass - warmup] = *elapsed * 1000.0 / loops;
                        }
                    }
                    for (auto& t : timings) std::ranges::sort(t);
                    std::cerr << "moe_down M=" << rows << " unique=" << unique.size()
                              << " q2_unpaired_us=" << timings[0][repeats / 2]
                              << " q2_paired_us=" << timings[1][repeats / 2]
                              << " q3_paired_us=" << timings[2][repeats / 2] << '\n';
                }
            }
        }
    });

    vr.test("Q2_G64 grouped prefill gate/up and down vs FP32 at MPP tile boundaries", [&](Comparison& check) {
        check.require(pipes.has_mpp, "M5 MPP matmul2d pipelines not available on this device");
        auto fixture_rng = rng;
        // Include the empty expert, every short kernel, first matrix path,
        // and partial tiles on both sides of the 16- and 32-row boundaries.
        constexpr std::array<std::uint32_t, 16> counts{0, 1, 2, 3, 4, 5, 16, 17, 31, 32, 33, 36, 36, 36, 34, 34};
        constexpr std::uint32_t ne = counts.size(), rows = 40, pairs = rows * TopK;
        static_assert(std::accumulate(counts.begin(), counts.end(), 0u) == pairs);
        std::array<std::uint32_t, ne + 1> offsets{};
        std::partial_sum(counts.begin(), counts.end(), offsets.begin() + 1);
        const auto run = [&](std::uint32_t h, std::uint32_t mid, bool interleaved) {
            Arena mem(rt);
            const auto index = mem.put(std::span<const std::uint32_t>(offsets));
            const auto x = half_random(mem, fixture_rng, pairs * h, 0.35f);
            const auto gu = affine_q2(mem, fixture_rng, ne * 2 * mid, h, 0x1p-8f);
            const auto down = affine_q2(mem, fixture_rng, ne * h, mid, 0x1p-7f);
            const auto inter = mem.elements<Half>((pairs + 1) * mid);
            const auto output = mem.elements((pairs + 1) * h);
            auto* activations = mapped<Half>(rt, inter);
            auto* actual = mapped<float>(rt, output);
            std::fill_n(activations, (pairs + 1) * mid, Half(-123.f));
            std::fill_n(actual, (pairs + 1) * h, -123.f);
            MoEParams mp{rows, h, ne, TopK, mid, SI, 1u, 0u};
            if (interleaved) mp.reserved = moe_flag_interleaved_gate_up;
            {
                Batch batch(rt, "Grouped Q2 prefill");
                launch(rt, pipes.get_mpp<moe_prefill_q2_gu>(), mp, {ceil_div(mid, 32u), ne}, tg128, groups,
                       {x.buffer, index, gu.buffer, inter});
                mp.reserved = 0;
                launch(rt, pipes.get_mpp<moe_prefill_q2_dn>(), mp, {ceil_div(h, 32u), ne}, tg128, groups,
                       {inter, index, down.buffer, output}, false);
                (void)batch.finish();
            }
            std::vector<float> projected(2 * mid), hidden(mid), expected(h);
            for (std::uint32_t e = 0; e < ne; ++e) {
                const auto gw = std::span(gu.ref).subspan(e * 2 * mid * h, 2 * mid * h);
                const auto dw = std::span(down.ref).subspan(e * h * mid, h * mid);
                for (auto r = offsets[e]; r < offsets[e + 1]; ++r) {
                    const auto input = std::span(x.ref).subspan(r * h, h);
                    cpu_ref::matmul2d(input, gw, projected, 1, 2 * mid, h, h, h, 2 * mid, false, true);
                    for (std::uint32_t j = 0; j < mid; ++j) {
                        const float g = projected[interleaved ? 2 * j : j];
                        const float u = projected[interleaved ? 2 * j + 1 : mid + j];
                        hidden[j] = static_cast<Half>(g * sigmoid(g) * u);
                    }
                    check.compare(hidden, activations + r * mid);
                    cpu_ref::matmul2d(hidden, dw, expected, 1, h, mid, mid, mid, h, false, true);
                    check.compare(expected, actual + r * h);
                }
            }
            const auto untouched = [](float x) { return x == -123.f; };
            check.require(std::all_of(activations + pairs * mid, activations + (pairs + 1) * mid, untouched) &&
                          std::all_of(actual + pairs * h, actual + (pairs + 1) * h, untouched),
                          "Q2 grouped prefill wrote beyond active rows");
        };
        run(H, I, true);
        run(320, 192, false);
    });

    // 3. Part D M5 Neural Accelerator MPP dense + grouped MoE prefill (T=64) parity vs FP32 ref.
    vr.test("Part D M5 Neural Accelerator MPP dense + grouped MoE prefill (T=64) parity vs FP32 ref", [&](Comparison& check) {
        check.require(pipes.has_mpp, "M5 MPP matmul2d pipelines not available on this device");
        Arena mem(rt);
        constexpr std::uint32_t T = 64, ne = 16;

        // 3a: Dense Q4_G64 MPP prefill (Option A 64x64 + Option B zero-scratch + 32x32 edge shape).
        {
            constexpr std::uint32_t N = 512, K = 2048;
            const auto x_ref = floats(rng, T * K, 0.30f);
            const auto w = affine_q4(mem, rng, N, K, 64, 0x1p-12f);
            const auto x_buf = upload(mem, x_ref);
            const auto x_half = mem.elements<Half>(T * K);
            const auto w_half = mem.elements<Half>(N * K);
            const auto y_opt_a = mem.elements(T * N);
            const auto y_opt_b = mem.elements(T * N);
            const LmHeadParams lp{T, K, N, 0};
            const MatMul2dParams mp{T, N, K, matmul_transpose_b, K, K, N, 0};
            {
                Batch batch(rt, "Part D MPP dense prefill T=64");
                launch(rt, pipes.get<cast_f32_to_f16>(), lp, {ceil_div(T * K, 1024u)}, tg256, groups, {x_buf, x_half}, false);
                launch(rt, pipes.get<q4_dequant_half>(), lp, {ceil_div(N, 8u)}, tg256, groups, {w.buffer, w_half}, true);
                launch(rt, pipes.get_mpp<mm_half_64>(), mp, {ceil_div(N, 64u), ceil_div(T, 64u)}, tg128, groups,
                       {x_half, w_half, y_opt_a}, false);
                launch(rt, pipes.get_mpp<linear_q4_mpp>(), lp, {ceil_div(N, 64u), ceil_div(T, 64u)}, tg128, groups,
                       {x_buf, w.buffer, y_opt_b}, false);
                (void)batch.finish();
            }
            std::vector<float> y_ref(T * N);
            cpu_ref::matmul2d(x_ref, w.ref, y_ref, T, N, K, K, K, N, false, true);
            check.compare(y_ref, mapped<float>(rt, y_opt_a), 5);
            check.compare(y_ref, mapped<float>(rt, y_opt_b), 5);
        }

        // 3b: 4-stage GPU grouped MoE prefill (T=64) for BOTH Q3_G64 and Q4_G128 (exercises rows=0, 1..4, and >=5 MPP!).
        {
            const auto x_ref = floats(rng, T * H, 0.25f);
            const auto streams_init = floats(rng, T * SH, 0.15f);
            const auto inject_ref = floats(rng, T * S, 0.70f);
            const auto sh_out_ref = floats(rng, T * H, 0.20f);
            const auto sh_w_ref = floats(rng, T, 0.5f);
            std::vector<float> sh_w_sig(T);
            for (std::uint32_t t = 0; t < T; ++t) sh_w_sig[t] = sigmoid(sh_w_ref[t]);

            // Construct controlled Top-8 routing so expert 15 has 0 tokens, experts 13..14 have 1..4 tokens,
            // and experts 0..12 have 5..64 tokens (hitting ALL grouped MoE code paths in one test!).
            std::vector<std::int32_t> ids_ref(T * TopK);
            std::vector<float> probs_ref(T * TopK);
            for (std::uint32_t t = 0; t < T; ++t) {
                float wsum = 0.0f;
                for (std::uint32_t s = 0; s < TopK; ++s) {
                    std::int32_t e = static_cast<std::int32_t>((t + s) % 13u);
                    if (t < 2 && s == 7) e = 13;       // 2 rows -> small micro-kernel (<=4)
                    else if (t < 4 && s == 7) e = 14;  // 2 rows -> small micro-kernel (<=4)
                    ids_ref[t * TopK + s] = e;
                    const float wv = 0.1f + 0.05f * static_cast<float>((t + s) % 5u);
                    probs_ref[t * TopK + s] = wv;
                    wsum += wv;
                }
                for (std::uint32_t s = 0; s < TopK; ++s) probs_ref[t * TopK + s] /= wsum;
            }

            const auto x_buf = upload(mem, x_ref);
            const auto ids_buf = mem.put(std::span<const std::int32_t>(ids_ref));
            const auto probs_buf = upload(mem, probs_ref);
            const auto sh_out_buf = upload(mem, sh_out_ref);
            const auto sh_w_buf = upload(mem, sh_w_sig);
            const auto inject_buf = upload(mem, inject_ref);
            const auto dummy = mem.take(16, {}, true);

            const auto offsets = mem.elements<std::uint32_t>(ne + 1);
            const auto pair_tok = mem.elements<std::uint32_t>(T * TopK);
            const auto pair_w = mem.elements(T * TopK);
            const auto slot_pair = mem.elements<std::uint32_t>(T * TopK);
            const auto act_exp = mem.elements<std::uint32_t>(ne);
            const auto act_cnt = mem.elements<std::uint32_t>(1);
            const auto max_rows = mem.elements<std::uint32_t>(1);
            const auto grp_in = mem.elements<Half>(std::uint64_t{T} * TopK * H);
            const auto grp_inter = mem.elements<Half>(std::uint64_t{T} * TopK * I);
            const auto grp_down = mem.elements(std::uint64_t{T} * TopK * H);

            const auto gu_q3 = small_q3(mem, rng, ne * 2 * I, H, 0x1p-11f);
            const auto dn_q3 = small_q3(mem, rng, ne * H, I, 0x1p-10f);
            const auto gu_q4 = affine_q4(mem, rng, ne * 2 * I, H, 128, 0x1p-12f);
            const auto dn_q4 = affine_q4(mem, rng, ne * H, I, 128, 0x1p-11f);

            const MoEParams mp{T, H, ne, TopK, I, SI, 1u, 0u};
            auto mp_gu = mp;
            mp_gu.reserved = moe_flag_interleaved_gate_up;
            auto mp_sc = mp;
            mp_sc.reserved = moe_flag_fuse_hc_inject;

            for (const bool is_q3 : {true, false}) {
                const auto streams = upload(mem, streams_init);
                const auto& gu_buf = is_q3 ? gu_q3.buffer : gu_q4.buffer;
                const auto& dn_buf = is_q3 ? dn_q3.buffer : dn_q4.buffer;
                const auto& gu_ref = is_q3 ? gu_q3.ref : gu_q4.ref;
                const auto& dn_ref = is_q3 ? dn_q3.ref : dn_q4.ref;
                {
                    Batch batch(rt, is_q3 ? "Part D grouped MoE Q3 T=64" : "Part D grouped MoE Q4 T=64");
                    launch(rt, pipes.get<moe_prefill_plan>(), mp, {1}, tg256, groups,
                           {ids_buf, probs_buf, offsets, pair_tok, pair_w, slot_pair, act_exp, act_cnt, max_rows});
                    launch(rt, pipes.get<moe_prefill_gather>(), mp, {T * TopK}, tg256, groups,
                           {x_buf, offsets, pair_tok, grp_in});
                    launch(rt, is_q3 ? pipes.get_mpp<moe_prefill_q3_gu>() : pipes.get_mpp<moe_prefill_q4_gu>(),
                           mp_gu, {ceil_div(I, 32u), ne}, tg128, groups, {grp_in, offsets, gu_buf, grp_inter});
                    launch(rt, is_q3 ? pipes.get_mpp<moe_prefill_q3_dn>() : pipes.get_mpp<moe_prefill_q4_dn>(),
                           mp, {ceil_div(H, 32u), ne}, tg128, groups, {grp_inter, offsets, dn_buf, grp_down});
                    launch(rt, pipes.get<moe_prefill_scatter>(), mp_sc, {ceil_div(H, 256u), T}, tg256, groups,
                           {grp_down, slot_pair, probs_buf, sh_out_buf, sh_w_buf, streams, inject_buf, dummy}, false);
                    (void)batch.finish();
                }
                std::vector<float> y_all(T * H, 0.0f);
                std::vector<float> inter_f(I), tmp(H);
                for (std::uint32_t t = 0; t < T; ++t) {
                    const auto x_row = std::span(x_ref).subspan(t * H, H);
                    for (std::uint32_t j = 0; j < H; ++j)
                        y_all[t * H + j] = sh_w_sig[t] * sh_out_ref[t * H + j];
                    for (std::uint32_t s = 0; s < TopK; ++s) {
                        const std::size_t e = static_cast<std::size_t>(ids_ref[t * TopK + s]);
                        const float pw = probs_ref[t * TopK + s];
                        for (std::uint32_t j = 0; j < I; ++j) {
                            const auto gw = std::span(gu_ref).subspan((e * 2 * I + 2 * j) * H, H);
                            const auto uw = std::span(gu_ref).subspan((e * 2 * I + 2 * j + 1) * H, H);
                            const float g = std::inner_product(x_row.begin(), x_row.end(), gw.begin(), 0.0f);
                            const float u = std::inner_product(x_row.begin(), x_row.end(), uw.begin(), 0.0f);
                            inter_f[j] = static_cast<Half>(g * sigmoid(g) * u);
                        }
                        const auto dw = std::span(dn_ref).subspan(e * H * I, H * I);
                        cpu_ref::matmul2d(inter_f, dw, tmp, 1, H, I, I, I, H, false, true);
                        for (std::uint32_t j = 0; j < H; ++j) y_all[t * H + j] += pw * tmp[j];
                    }
                }
                auto s_ref = streams_init;
                cpu_ref::hyper_connection_inject(s_ref, y_all, inject_ref, T);
                check.compare(s_ref, mapped<float>(rt, streams), 8);
            }
        }
    });
}
} // namespace qwen4::engine_detail
