#include "engine_checks.hpp"
#include "../engine_plans.hpp"
#include "indexer_cache_reference.hpp"
#include "matmul.hpp"
#include <numeric>
#include <thread>

namespace qwen4::engine_detail {
using namespace verify_detail;

void verify_wave2c_fused(Metal4Runtime& rt, const PipelineCache& pipes, VerifyRun& vr, Random& rng) {
    // 1. P2.1: stream_sq_init + hc_mix_down_fused + hc_mix_up_repacked + linear_q4_g64(_half)_hc_inject_sq ping-pong.
    vr.test("Wave 2C fused HC + repacked mix_up + stream_sq ping-pong", [&](Comparison& check) {
        Arena mem(rt);
        constexpr std::uint32_t rows = 1;
        const auto s0 = floats(rng, SH, 0.25f);
        const auto sub_f32 = floats(rng, H, 0.35f);
        const auto sub_f16 = half_random(mem, rng, Q, 0.25f);
        const auto norm0 = half_random(mem, rng, SH, 0.05f);
        const auto norm1 = half_random(mem, rng, SH, 0.05f);
        const auto d0 = affine_q4(mem, rng, R, SH, 64, 0x1p-12f);
        const auto u0 = affine_q4(mem, rng, SH, R);
        const auto iw0 = affine_q4(mem, rng, S, SH, 64, 0x1p-12f);
        const auto d1 = affine_q4(mem, rng, R, SH, 64, 0x1p-12f);
        const auto u1 = affine_q4(mem, rng, SH, R);
        const auto w_f32 = affine_q4(mem, rng, H, H);
        const auto w_f16 = affine_q4(mem, rng, H, Q);

        const auto u0_rep = mem.take(hc_repacked_up_bytes);
        const auto u1_rep = mem.take(hc_repacked_up_bytes);
        repack_hc_mix_up(rt.map_shared(u0.buffer).data(), rt.map_shared(u0_rep).data());
        repack_hc_mix_up(rt.map_shared(u1.buffer).data(), rt.map_shared(u1_rep).data());

        const auto streams = upload(mem, s0), sub_in = upload(mem, sub_f32);
        const auto sq_buf = mem.take(512, {}, true);
        const auto sq0 = sub_slice(sq_buf, 0, S * sizeof(float));
        const auto sq1 = sub_slice(sq_buf, 256, S * sizeof(float));
        const auto low = mem.elements(R), inject = mem.elements(S), mixed0 = mem.elements(H), mixed1 = mem.elements(H);
        const auto dummy = mem.take(16, {}, true);

        // Reference chain: HC0 -> f32 inject -> HC1 (inject) -> f16 inject -> HC2 (final).
        std::vector<float> mr0(H), ir0(S), proj0(H), mr1(H), ir1(S), proj1(H), mr2(H);
        auto res = s0;
        cpu_ref::hyper_connection_mix(res, {norm0.ref, d0.ref, u0.ref, iw0.ref}, mr0, ir0, rows);
        cpu_ref::matmul2d(sub_f32, w_f32.ref, proj0, 1, H, H, H, H, H, false, true);
        cpu_ref::hyper_connection_inject(res, proj0, ir0, rows);
        std::array<float, S> sq_ref1{};
        for (std::uint32_t s = 0; s < S; ++s)
            for (std::uint32_t j = 0; j < H; ++j) sq_ref1[s] += res[s * H + j] * res[s * H + j];
        cpu_ref::hyper_connection_mix(res, {norm0.ref, d0.ref, u0.ref, iw0.ref}, mr1, ir1, rows);
        cpu_ref::matmul2d(sub_f16.ref, w_f16.ref, proj1, 1, H, Q, Q, Q, H, false, true);
        cpu_ref::hyper_connection_inject(res, proj1, ir1, rows);
        std::array<float, S> sq_ref2{};
        for (std::uint32_t s = 0; s < S; ++s)
            for (std::uint32_t j = 0; j < H; ++j) sq_ref2[s] += res[s * H + j] * res[s * H + j];
        cpu_ref::hyper_connection_mix(res, {norm1.ref, d1.ref, u1.ref, {}}, mr2, {}, rows);

        const HyperConnParams hp_inj{1, H, S, R, rms_norm_eps, 1, {hc_flag_stream_sq_norm | hc_flag_repacked_mix_up, 0}};
        const HyperConnParams hp_fin{1, H, S, R, rms_norm_eps, 0, {hc_flag_stream_sq_norm | hc_flag_repacked_mix_up, 0}};
        {
            Batch batch(rt, "fused HC step 1");
            launch(rt, pipes.get<stream_sq_init>(), hp_inj, {S, 1}, tg256, groups, {streams, sq0});
            launch(rt, pipes.get<hc_q4_down_fused>(), hp_inj, {ceil_div(R + S, 2u), 1}, tg128, groups,
                   {streams, norm0.buffer, sq0, d0.buffer, iw0.buffer, low, inject});
            launch(rt, pipes.get<hc_q4_up_repacked>(), hp_inj, {ceil_div(H, 16u), 1}, tg256, groups,
                   {streams, norm0.buffer, sq0, low, u0_rep, sq1, mixed0});
            launch(rt, pipes.get<linear_q4_inject_sq>(), LmHeadParams{1, H, H, 0}, {ceil_div(H, 16u), 1}, tg256, groups,
                   {sub_in, w_f32.buffer, inject, streams, sq1});
            (void)batch.finish();
        }
        check.compare(mr0, mapped<float>(rt, mixed0));
        check.compare(ir0, mapped<float>(rt, inject));
        check.compare(sq_ref1, mapped<float>(rt, sq1), 2);
        {
            Batch batch(rt, "fused HC step 2");
            launch(rt, pipes.get<hc_q4_down_fused>(), hp_inj, {ceil_div(R + S, 2u), 1}, tg128, groups,
                   {streams, norm0.buffer, sq1, d0.buffer, iw0.buffer, low, inject});
            launch(rt, pipes.get<hc_q4_up_repacked>(), hp_inj, {ceil_div(H, 16u), 1}, tg256, groups,
                   {streams, norm0.buffer, sq1, low, u0_rep, sq0, mixed0});
            launch(rt, pipes.get<linear_q4_half_inject_sq>(), LmHeadParams{1, Q, H, 0}, {ceil_div(H, 16u), 1}, tg256, groups,
                   {sub_f16.buffer, w_f16.buffer, inject, streams, sq0});
            launch(rt, pipes.get<hc_q4_down_fused>(), hp_fin, {ceil_div(R, 2u), 1}, tg128, groups,
                   {streams, norm1.buffer, sq0, d1.buffer, dummy, low, dummy});
            launch(rt, pipes.get<hc_q4_up_repacked>(), hp_fin, {ceil_div(H, 16u), 1}, tg256, groups,
                   {streams, norm1.buffer, sq0, low, u1_rep, sq1, mixed1});
            (void)batch.finish();
        }
        check.compare(mr1, mapped<float>(rt, mixed0));
        check.compare(sq_ref2, mapped<float>(rt, sq0), 2);
        check.compare(res, mapped<float>(rt, streams), 2);
        check.compare(mr2, mapped<float>(rt, mixed1), 2);
    });

    // 2. P2.2 + P2.5 + C9: MoE v2 (interleaved + fused router Top-8 + 4-expert pipelined down + stream_sq).
    vr.test("Wave 2C MoE v2 (interleaved, fused router, 4-expert pipeline, stream_sq)", [&](Comparison& check) {
        Arena mem(rt);
        constexpr std::uint32_t ne = 16; // Full H=2048, I=512, SI=512, TopK=8 fast path!
        const auto x_ref = floats(rng, H, 0.35f);
        const auto streams_init = floats(rng, SH, 0.2f);
        const auto inject_ref = floats(rng, S, 0.8f);
        const auto rlogits_ref = floats(rng, ne, 1.5f);
        const auto gu = affine_q4(mem, rng, ne * 2 * I, H, 128, 0x1p-12f);
        const auto down = affine_q4(mem, rng, ne * H, I, 128, 0x1p-11f);
        const auto sg = affine_q4(mem, rng, SI, H, 64, 0x1p-12f);
        const auto su = affine_q4(mem, rng, SI, H, 64, 0x1p-12f);
        const auto sd = affine_q4(mem, rng, H, SI, 64, 0x1p-11f);
        const auto sw = affine_q4(mem, rng, 1, H, 64, 0x1p-12f);

        // Interleave [E, 2*I, H] -> [E, I, 2, H]
        constexpr std::size_t gu_row_bytes = format::q4_g128_row_bytes(H);
        const auto gu_inter = mem.take(std::uint64_t{ne} * 2 * I * gu_row_bytes);
        const auto* gu_src = rt.map_shared(gu.buffer).data();
        auto* gu_dst = rt.map_shared(gu_inter).data();
        for (std::uint32_t e = 0; e < ne; ++e) {
            const auto* e_src = gu_src + std::size_t{e} * 2 * I * gu_row_bytes;
            auto* e_dst = gu_dst + std::size_t{e} * 2 * I * gu_row_bytes;
            for (std::uint32_t j = 0; j < I; ++j) {
                std::memcpy(e_dst + (2 * j) * gu_row_bytes, e_src + j * gu_row_bytes, gu_row_bytes);
                std::memcpy(e_dst + (2 * j + 1) * gu_row_bytes, e_src + (I + j) * gu_row_bytes, gu_row_bytes);
            }
        }

        const auto input = upload(mem, x_ref);
        const auto rlogits = upload(mem, rlogits_ref);
        const auto inject = upload(mem, inject_ref);
        const auto ids = mem.elements<std::int32_t>(TopK);
        const auto probs = mem.elements(TopK);
        const auto inter = mem.elements<Half>((TopK + 1) * I);
        const auto shared_w = mem.elements(1);

        for (const bool interleaved : {false, true}) {
            for (const bool norm : {false, true}) {
                const auto streams = upload(mem, streams_init);
                const auto sq_out = mem.elements(S, true);
                const std::array w{interleaved ? gu_inter : gu.buffer, down.buffer,
                                   sg.buffer, su.buffer, sd.buffer, sw.buffer};
                MoEParams p_gu{1, H, ne, TopK, I, SI, std::uint32_t(norm),
                               moe_flag_fuse_router_topk | (interleaved ? moe_flag_interleaved_gate_up : 0u)};
                MoEParams p_dr{1, H, ne, TopK, I, SI, std::uint32_t(norm),
                               moe_flag_fuse_hc_inject | moe_flag_accum_stream_sq};
                Batch batch(rt, "MoE v2 parity");
                moe_gate_up_q4_v2(rt, pipes, p_gu, input, rlogits, ids, probs, w, inter, shared_w);
                moe_down_q4_v2(rt, pipes, p_dr, inter, ids, probs, shared_w, w, streams, inject, sq_out);
                (void)batch.finish();

                // CPU reference Top-8
                std::array<std::int32_t, ne> order{};
                std::iota(order.begin(), order.end(), 0);
                std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) { return rlogits_ref[a] > rlogits_ref[b]; });
                std::array<std::int32_t, TopK> ref_ids{};
                std::array<float, TopK> ref_probs{};
                float denom = 0.0f;
                const float max_l = rlogits_ref[order[0]];
                if (norm) {
                    for (std::uint32_t i = 0; i < TopK; ++i) denom += std::exp(rlogits_ref[order[i]] - max_l);
                } else {
                    for (std::uint32_t i = 0; i < ne; ++i) denom += std::exp(rlogits_ref[i] - max_l);
                }
                for (std::uint32_t i = 0; i < TopK; ++i) {
                    ref_ids[i] = order[i];
                    ref_probs[i] = std::exp(rlogits_ref[order[i]] - max_l) / denom;
                }
                check.require(std::ranges::equal(ref_ids, std::span(mapped<std::int32_t>(rt, ids), TopK)),
                              "MoE v2 fused router IDs mismatch");
                check.compare(ref_probs, mapped<float>(rt, probs));

                std::vector<float> expected_y(H, 0.0f);
                std::vector<float> inter_ref((TopK + 1) * I);
                for (std::uint32_t slot = 0; slot <= TopK; ++slot) {
                    const bool is_sh = slot == TopK;
                    const auto g_w = is_sh ? std::span(sg.ref) : std::span(gu.ref).subspan(ref_ids[slot] * 2 * I * H, I * H);
                    const auto u_w = is_sh ? std::span(su.ref) : std::span(gu.ref).subspan((ref_ids[slot] * 2 + 1) * I * H, I * H);
                    auto dst = std::span(inter_ref).subspan(slot * I, I);
                    std::vector<float> ups(I);
                    cpu_ref::matmul2d(x_ref, g_w, dst, 1, I, H, H, H, I, false, true);
                    cpu_ref::matmul2d(x_ref, u_w, ups, 1, I, H, H, H, I, false, true);
                    for (std::uint32_t j = 0; j < I; ++j) dst[j] = static_cast<Half>(dst[j] * sigmoid(dst[j]) * ups[j]);
                }
                const float sh_coeff = sigmoid(std::inner_product(x_ref.begin(), x_ref.end(), sw.ref.begin(), 0.0f));
                std::vector<float> tmp(H);
                for (std::uint32_t slot = 0; slot <= TopK; ++slot) {
                    const bool is_sh = slot == TopK;
                    const auto act = std::span(inter_ref).subspan(slot * I, I);
                    const auto dw = is_sh ? std::span(sd.ref) : std::span(down.ref).subspan(ref_ids[slot] * H * I, H * I);
                    const float c = is_sh ? sh_coeff : ref_probs[slot];
                    cpu_ref::matmul2d(act, dw, tmp, 1, H, I, I, I, H, false, true);
                    for (std::uint32_t j = 0; j < H; ++j) expected_y[j] += c * tmp[j];
                }
                auto res = streams_init;
                cpu_ref::hyper_connection_inject(res, expected_y, inject_ref, 1);
                std::array<float, S> sq_ref{};
                for (std::uint32_t s = 0; s < S; ++s)
                    for (std::uint32_t j = 0; j < H; ++j) sq_ref[s] += res[s * H + j] * res[s * H + j];
                check.compare(res, mapped<float>(rt, streams), 3);
                check.compare(sq_ref, mapped<float>(rt, sq_out), 3);
            }
        }
        // Also verify full 256-expert 8-chunk inline router merge in moe_q4_gate_up_swiglu_v2_kernel!
        {
            Arena small_mem(rt);
            constexpr std::uint32_t sh = 128, smid = 64;
            const auto rx = floats(rng, sh, 0.4f);
            const auto rw = half_random(small_mem, rng, E * H, 0.03f);
            const auto x2048 = floats(rng, H, 0.35f);
            const auto rlog = small_mem.elements(E);
            const auto gu256 = affine_q4(small_mem, rng, E * 2 * smid, sh, 128, 0x1p-12f);
            const auto sg256 = affine_q4(small_mem, rng, smid, sh, 64, 0x1p-12f);
            const auto su256 = affine_q4(small_mem, rng, smid, sh, 64, 0x1p-12f);
            const auto sw256 = affine_q4(small_mem, rng, 1, sh, 64, 0x1p-12f);
            const auto ids256 = small_mem.elements<std::int32_t>(TopK);
            const auto probs256 = small_mem.elements(TopK);
            const auto inter256 = small_mem.elements<Half>((TopK + 1) * smid);
            const auto shw256 = small_mem.elements(1);
            const LinearWeight router_w{pipes, {rw.buffer, DType::FP16}};
            const std::array w256{gu256.buffer, gu256.buffer, sg256.buffer, su256.buffer, sg256.buffer, sw256.buffer};
            std::vector<float> ref_l(E), ref_p(TopK);
            std::vector<std::int32_t> ref_i(TopK);
            cpu_ref::moe_top8(x2048, rw.ref, 1, true, ref_l, ref_p, ref_i);
            Batch batch(rt, "MoE v2 256-expert inline router");
            route_logits_only(rt, pipes, {1, H, E, TopK, I, SI, 1, 0}, upload(small_mem, x2048), router_w, rlog);
            moe_gate_up_q4_v2(rt, pipes, {1, sh, E, TopK, smid, smid, 1, moe_flag_fuse_router_topk},
                              upload(small_mem, rx), rlog, ids256, probs256, w256, inter256, shw256);
            (void)batch.finish();
            check.require(std::ranges::equal(ref_i, std::span(mapped<std::int32_t>(rt, ids256), TopK)),
                          "256-expert inline router IDs mismatch");
            check.compare(ref_p, mapped<float>(rt, probs256));
        }
    });

    // 3. P2.3: deltanet_in_proj_conv1d_q4_g64 + deltanet_decode_regtiled + linear_q4_g64_half_hc_inject_sq.
    vr.test("Wave 2C fused DeltaNet (in_proj+conv1d -> regtiled -> half out_proj+sq)", [&](Comparison& check) {
        Arena mem(rt);
        const auto dp = delta_params(1);
        const auto x_ref = floats(rng, H, 0.35f);
        const auto streams_init = floats(rng, SH, 0.2f);
        const auto inject_ref = floats(rng, S, 0.7f);
        const auto w_qkv = affine_q4(mem, rng, DQKV, H, 64, 0x1p-12f);
        const auto w_z = affine_q4(mem, rng, DV, H, 64, 0x1p-12f);
        const auto w_a = affine_q4(mem, rng, DH, H, 64, 0x1p-12f);
        const auto w_b = affine_q4(mem, rng, DH, H, 64, 0x1p-12f);
        const auto w_out = affine_q4(mem, rng, H, DV, 64, 0x1p-12f);
        const auto conv_w = half_random(mem, rng, DQKV * C, 0.2f);
        auto conv_hist = half_random(mem, rng, DQKV * C, 0.1f);
        const auto a_log = half_random(mem, rng, DH, 0.2f, -2.0f);
        const auto dt_bias = half_random(mem, rng, DH, 0.2f);
        const auto norm_w = half_random(mem, rng, DVD, 0.1f, 1.0f);
        auto rec_ref = floats(rng, DH * DKD * DVD, 0.05f);

        const auto input = upload(mem, x_ref);
        const auto rec_buf = upload(mem, rec_ref);
        const auto streams = upload(mem, streams_init);
        const auto inject = upload(mem, inject_ref);
        const auto sq_out = mem.elements(S, true);
        const auto convolved = mem.elements(DQKV), z_out = mem.elements(DV);
        const auto a_out = mem.elements(DH), b_out = mem.elements(DH), out_half = mem.elements<Half>(DV);

        constexpr std::uint32_t total_rows = DQKV + DV + 2 * DH;
        {
            Batch batch(rt, "fused DeltaNet parity");
            launch(rt, pipes.get<dn_in_proj_conv>(), dp, {ceil_div(total_rows, 8u), 1}, tg128, groups,
                   {input, w_qkv.buffer, w_z.buffer, w_a.buffer, w_b.buffer,
                    conv_hist.buffer, conv_w.buffer, convolved, z_out, a_out, b_out});
            launch(rt, pipes.get<dn_regtiled>(), dp, {DH, 1}, Grid{512}, groups,
                   {convolved, z_out, a_out, b_out, a_log.buffer, dt_bias.buffer, norm_w.buffer, rec_buf, out_half});
            launch(rt, pipes.get<linear_q4_half_inject_sq>(), LmHeadParams{1, DV, H, 0}, {ceil_div(H, 16u), 1}, tg256, groups,
                   {out_half, w_out.buffer, inject, streams, sq_out});
            (void)batch.finish();
        }

        // Exact FP32 reference
        std::vector<float> qkv_r(DQKV), z_r(DV), a_r(DH), b_r(DH);
        cpu_ref::matmul2d(x_ref, w_qkv.ref, qkv_r, 1, DQKV, H, H, H, DQKV, false, true);
        cpu_ref::matmul2d(x_ref, w_z.ref, z_r, 1, DV, H, H, H, DV, false, true);
        cpu_ref::matmul2d(x_ref, w_a.ref, a_r, 1, DH, H, H, H, DH, false, true);
        cpu_ref::matmul2d(x_ref, w_b.ref, b_r, 1, DH, H, H, H, DH, false, true);
        constexpr std::uint32_t kdim = linear_key_dim;
        std::vector<float> q_r(kdim), k_r(kdim), v_r(DV), decay_r(DH), beta_r(DH);
        for (std::uint32_t c = 0; c < DQKV; ++c) {
            auto* old = conv_hist.ref.data() + c * C;
            float acc = 0.0f;
            for (std::uint32_t j = 0; j + 1 < C; ++j) acc += old[j + 1] * conv_w.ref[c * C + j];
            acc += qkv_r[c] * conv_w.ref[c * C + C - 1];
            std::move(old + 1, old + C, old);
            old[C - 1] = static_cast<float>(static_cast<Half>(qkv_r[c]));
            acc *= sigmoid(acc);
            if (c < kdim) q_r[c] = acc;
            else if (c < 2 * kdim) k_r[c - kdim] = acc;
            else v_r[c - 2 * kdim] = acc;
        }
        for (std::uint32_t h = 0; h < DH; ++h) {
            decay_r[h] = -std::exp(a_log.ref[h]) * std::log1p(std::exp(a_r[h] + dt_bias.ref[h]));
            beta_r[h] = sigmoid(b_r[h]);
        }
        std::vector<float> core(DV), normed_out(DV), projected(H);
        cpu_ref::gated_delta_recurrent({q_r, k_r, v_r, decay_r, beta_r}, {{1, 1}, linear_num_key_heads, DKD, DH, DVD},
                                       rec_ref, core);
        cpu_ref::rms_norm_gated(core, norm_w.ref, z_r, normed_out, DH, DVD);
        check.compare(normed_out, mapped<Half>(rt, out_half), 2);
        check.compare(rec_ref, mapped<float>(rt, rec_buf), 2);
        check.compare(conv_hist.ref, mapped<Half>(rt, conv_hist.buffer), 2);
        for (auto& v : normed_out) v = static_cast<float>(static_cast<Half>(v));
        cpu_ref::matmul2d(normed_out, w_out.ref, projected, 1, H, DV, DV, DV, H, false, true);
        auto res = streams_init;
        cpu_ref::hyper_connection_inject(res, projected, inject_ref, 1);
        std::array<float, S> sq_ref{};
        for (std::uint32_t s = 0; s < S; ++s)
            for (std::uint32_t j = 0; j < H; ++j) sq_ref[s] += res[s * H + j] * res[s * H + j];
        check.compare(res, mapped<float>(rt, streams), 3);
        check.compare(sq_ref, mapped<float>(rt, sq_out), 3);
    });

    // 4. C6(a): ple_engram_inject_fp32_kernel (seq_len=1 and seq_len=3, direct FP32 streams + stream_sq_out).
    vr.test(ple_fp32, [&](Comparison& check) {
        Arena mem(rt);
        const auto kn = half_random(mem, rng, SH, 0.03f), qn = half_random(mem, rng, SH, 0.04f);
        const auto cn = half_random(mem, rng, SH, 0.05f), conv = half_random(mem, rng, SH * ple_conv_kernel_size, 0.3f);
        const auto kw = affine_q4(mem, rng, SH, ple_embed_dim, 64, 0x1p-12f);
        const auto vw = affine_q4(mem, rng, H, ple_embed_dim, 64, 0x1p-12f);
        for (const auto t : {1u, 3u}) {
            const auto emb_ref = floats(rng, t * ple_embed_dim, 0.25f);
            const auto s_init = floats(rng, t * SH, 0.2f);
            const auto hist_init = floats(rng, SH * ple_conv_history, 0.02f);
            auto hist_ref = hist_init;
            std::vector<float> key_ref(t * SH), val_ref(t * H), ple_delta(t * SH);
            cpu_ref::matmul2d(emb_ref, kw.ref, key_ref, t, SH, ple_embed_dim, ple_embed_dim, ple_embed_dim, SH, false, true);
            cpu_ref::matmul2d(emb_ref, vw.ref, val_ref, t, H, ple_embed_dim, ple_embed_dim, ple_embed_dim, H, false, true);
            cpu_ref::ple(s_init, emb_ref, {kw.ref, vw.ref, kn.ref, qn.ref, cn.ref, conv.ref}, {1, t}, {}, hist_ref, ple_delta);
            std::vector<float> expected = s_init;
            for (std::size_t i = 0; i < expected.size(); ++i) expected[i] += ple_delta[i];
            std::vector<float> sq_ref(t * S, 0.0f);
            for (std::uint32_t row = 0; row < t; ++row)
                for (std::uint32_t s = 0; s < S; ++s)
                    for (std::uint32_t j = 0; j < H; ++j) {
                        const float v = expected[(row * S + s) * H + j];
                        sq_ref[row * S + s] += v * v;
                    }
            const auto streams = upload(mem, s_init), keys = upload(mem, key_ref), vals = upload(mem, val_ref);
            const auto hist = upload(mem, hist_init);
            const auto sq_out = mem.elements(t * S);
            Batch batch(rt, ple_fp32);
            launch(rt, pipes.get<ple_fp32>(), ple_params(t, ngram_heads * format::engram_row_q4_g64_bytes, DType::Q4_G64),
                   {S, 1}, tg256, groups,
                   {streams, keys, vals, kn.buffer, qn.buffer, cn.buffer, conv.buffer, hist, sq_out});
            (void)batch.finish();
            check.compare(expected, mapped<float>(rt, streams), 2);
            check.compare(hist_ref, mapped<float>(rt, hist), 2);
            check.compare(sq_ref, mapped<float>(rt, sq_out), 2);
        }
    });

    // 5. P2.6 + C6(b): lm_head_q4_g64_argmax_kernel + argmax_stage2_safe_kernel (including NaN detection!).
    vr.test("Wave 2C persistent LM head + NaN-safe argmax", [&](Comparison& check) {
        Arena mem(rt);
        constexpr std::uint32_t vocab = 5003, num_groups = 1024;
        const auto x_ref = floats(rng, H, 0.45f);
        auto w = affine_q4(mem, rng, vocab, H, 64, 0x1p-11f);
        // Force a deterministic cross-partition tie (rows 17 and 4999 identical) so smaller index 17 must win!
        const std::size_t row_bytes = format::q4_g64_row_bytes(H);
        auto* wbytes = rt.map_shared(w.buffer).data();
        std::memcpy(wbytes + std::size_t{4999} * row_bytes, wbytes + std::size_t{17} * row_bytes, row_bytes);
        std::copy_n(w.ref.begin() + std::size_t{17} * H, H, w.ref.begin() + std::size_t{4999} * H);
        // Make rows 17 & 4999 strictly largest by giving them a positive bias bump.
        auto* meta17 = reinterpret_cast<Half*>(wbytes + std::size_t{17} * row_bytes + H / 2);
        auto* meta4999 = reinterpret_cast<Half*>(wbytes + std::size_t{4999} * row_bytes + H / 2);
        const Half bump = static_cast<Half>(2.0f);
        const float delta17 = static_cast<float>(bump) - static_cast<float>(meta17[1]);
        meta17[1] = meta4999[1] = bump;
        for (std::uint32_t j = 0; j < 64; ++j) {
            w.ref[std::size_t{17} * H + j] += delta17;
            w.ref[std::size_t{4999} * H + j] += delta17;
        }
        std::vector<float> ref_logits(vocab);
        cpu_ref::matmul2d(x_ref, w.ref, ref_logits, 1, vocab, H, H, H, vocab, false, true);
        const auto expected_best = static_cast<std::uint32_t>(std::ranges::max_element(ref_logits) - ref_logits.begin());

        const auto input = upload(mem, x_ref);
        const auto pvals = mem.elements(num_groups), pidxs = mem.elements<std::uint32_t>(num_groups);
        const auto pnan = mem.elements<std::uint32_t>(num_groups), out2 = mem.elements<std::uint32_t>(2);
        {
            Batch batch(rt, "persistent lm_head argmax");
            launch(rt, pipes.get<lm_q4_g64_argmax>(), LmHeadParams{1, H, vocab, 0}, {num_groups, 1}, tg256, groups,
                   {input, w.buffer, pvals, pidxs, pnan});
            launch(rt, pipes.get<argmax2_safe>(), num_groups, {1}, tg256, groups, {pvals, pidxs, pnan, out2}, false);
            (void)batch.finish();
        }
        const auto* res = mapped<const std::uint32_t>(rt, out2);
        check.require(res[1] == 0u, "unexpected NaN flag on finite logits");
        check.require(res[0] == expected_best, "wrong argmax index (expected " + std::to_string(expected_best) +
                                               ", got " + std::to_string(res[0]) + ")");

        // C6(b) Partial-NaN test: poison ONLY one vocab row (row 3123) with an FP16 NaN bias while all others are finite!
        std::uint16_t nan_fp16 = 0x7e00u;
        std::memcpy(wbytes + std::size_t{3123} * row_bytes + H / 2 + 2, &nan_fp16, sizeof(nan_fp16));
        {
            Batch batch(rt, "persistent lm_head NaN detection");
            launch(rt, pipes.get<lm_q4_g64_argmax>(), LmHeadParams{1, H, vocab, 0}, {num_groups, 1}, tg256, groups,
                   {input, w.buffer, pvals, pidxs, pnan});
            launch(rt, pipes.get<argmax2_safe>(), num_groups, {1}, tg256, groups, {pvals, pidxs, pnan, out2}, false);
            (void)batch.finish();
        }
        check.require(res[1] == 1u, "partial-NaN logit was masked instead of flagged (C6(b) regression)");
    });

    vr.test("QSA partition merge with empty splits", [&](Comparison& check) {
        Arena mem(rt);
        constexpr std::uint32_t rows = 2, splits = 8, heads = rows * num_attention_heads;
        std::vector<float> partial(std::size_t{heads} * splits * head_dim,
                                   std::numeric_limits<float>::quiet_NaN());
        std::vector<float> ml(heads * splits * 2), expected(heads * head_dim);
        for (std::uint32_t h = 0; h < heads; ++h) {
            std::uint32_t count = 0;
            for (std::uint32_t p = 0; p < splits; ++p) {
                const bool active = h % 4 == 3 || (h % 4 == 2 && (p == 1 || p == 7)) ||
                                    (h % 4 == 1 && p == h % splits);
                const auto split = h * splits + p;
                ml[2 * split] = active ? 3.0f : -std::numeric_limits<float>::infinity();
                ml[2 * split + 1] = active ? 1.0f : 0.0f;
                if (!active) continue;
                ++count;
                for (std::uint32_t i = 0; i < head_dim; ++i) {
                    const float value = float((i + h) % 31 + p) - 15.0f;
                    partial[split * head_dim + i] = value;
                    expected[h * head_dim + i] += value;
                }
            }
            if (count)
                for (auto& x : std::span(expected).subspan(h * head_dim, head_dim))
                    x /= 2 * count; // sigmoid(0) = 1/2
        }
        const auto po = upload(mem, partial), masses = upload(mem, ml);
        const auto gate = mem.elements<Half>(heads * head_dim, true);
        for (bool batched : {false, true}) {
            const auto out = mem.elements<Half>(heads * head_dim);
            std::fill_n(mapped<Half>(rt, out), heads * head_dim, Half(100));
            auto step = make_decode_step_state(0, rows);
            step.query_tokens = batched ? rows : 1;
            Batch batch(rt, "QSA empty partition merge");
            launch(rt, batched ? pipes.get<qsa_sparse_combine_batch>() : pipes.get<qsa_sparse_combine>(),
                   step, {num_attention_heads, rows, 1}, qsa_merge_group(splits), groups,
                   {po, masses, gate, out, constant(rt, splits)});
            (void)batch.finish();
            check.compare(expected, mapped<Half>(rt, out), 0);
        }
    });

    // 6. C2 + C3 + P2.4: End-to-end fused QSA decode parity at kv_len = 2100 & 2101 (> 2048!) + tie-break stress.
    vr.test("Wave 2C fused QSA long-context decode (kv_len=2100,2101 > 2048)", [&](Comparison& check) {
        Arena mem(rt);
        constexpr std::uint32_t cap = 2200, init_kv = 2099; // 524 complete groups + 3 tail tokens!
        constexpr std::uint32_t init_groups = init_kv / indexer_compress_ratio; // 524
        constexpr std::uint32_t group_cap = ceil_div(cap, indexer_compress_ratio);
        const auto state = qsa_state(mem, cap);

        const auto wq = affine_q4(mem, rng, 2 * Q, H, 64, 0x1p-12f);
        const auto wk = affine_q4(mem, rng, KV, H, 64, 0x1p-12f);
        const auto wv = affine_q4(mem, rng, KV, H, 64, 0x1p-12f);
        const auto wo = affine_q4(mem, rng, H, Q, 64, 0x1p-12f);
        const auto wiq = affine_q4(mem, rng, indexer_qk_dim, H, 64, 0x1p-12f);
        const auto qn = half_random(mem, rng, head_dim, 0.07f);
        const auto kn = half_random(mem, rng, head_dim, 0.06f);
        const auto iqn = half_random(mem, rng, indexer_head_dim, 0.08f);
        const auto ikn = half_random(mem, rng, indexer_head_dim, 0.09f);

        // Seed KV cache [0..2098], compressed group keys [0..523], and 4-slot raw ring [0..2] (tokens 2096..2098).
        cpu_ref::QSAState oracle;
        oracle.kv_len = init_kv;
        oracle.keys.resize(std::size_t{init_kv} * KV);
        oracle.values.resize(std::size_t{init_kv} * KV);
        auto* k_dst = mapped<Half>(rt, state.keys);
        auto* v_dst = mapped<Half>(rt, state.values);
        for (std::size_t i = 0; i < oracle.keys.size(); ++i) {
            const Half kh = static_cast<Half>(0.35f * rng.symmetric());
            const Half vh = static_cast<Half>(0.35f * rng.symmetric());
            k_dst[i] = kh; oracle.keys[i] = static_cast<float>(kh);
            v_dst[i] = vh; oracle.values[i] = static_cast<float>(vh);
        }
        oracle.indexer.group_slots = init_groups;
        oracle.indexer.keys.resize(std::size_t{init_groups} * indexer_head_dim);
        auto* gk_dst = mapped<Half>(rt, state.group_keys);
        for (std::size_t i = 0; i < oracle.indexer.keys.size(); ++i) {
            const Half gh = static_cast<Half>(0.45f * rng.symmetric());
            gk_dst[i] = gh; oracle.indexer.keys[i] = static_cast<float>(gh);
        }
        oracle.indexer.tail.assign(indexer_compress_ratio * qsa_raw_slot_elems, 0.0f);
        auto* ring_dst = mapped<Half>(rt, state.raw_keys);
        for (std::uint32_t slot = 0; slot < 3; ++slot) {
            const std::int32_t p_tok = static_cast<std::int32_t>(init_groups * indexer_compress_ratio + slot);
            std::array<float, rotary_dim> cf{}, sf{};
            cpu_ref::rope_frequencies({&p_tok, 1}, {1, 1}, 1, cf, sf);
            const std::size_t base = slot * qsa_raw_slot_elems;
            for (std::uint32_t i = 0; i < indexer_head_dim; ++i) {
                const Half rh = static_cast<Half>(0.4f * rng.symmetric());
                ring_dst[base + i] = rh;
                oracle.indexer.tail[base + i] = static_cast<float>(rh);
            }
            for (std::uint32_t i = 0; i < rotary_dim; ++i) {
                const Half ch = static_cast<Half>(cf[i]), sh = static_cast<Half>(sf[i]);
                ring_dst[base + indexer_head_dim + i] = ch;
                ring_dst[base + indexer_head_dim + rotary_dim + i] = sh;
                oracle.indexer.tail[base + indexer_head_dim + i] = static_cast<float>(ch);
                oracle.indexer.tail[base + indexer_head_dim + rotary_dim + i] = static_cast<float>(sh);
            }
        }

        const cpu_ref::QSAWeights ref_w{wq.ref, wk.ref, wv.ref, wo.ref, qn.ref, kn.ref,
                                        {wiq.ref, iqn.ref, ikn.ref}};
        const auto step_buf = mem.take(sizeof(DecodeStepState));
        const auto qg = mem.elements(2 * Q), kf = mem.elements(KV), vf = mem.elements(KV), iqk = mem.elements(indexer_qk_dim);
        const auto query = mem.elements<Half>(Q), gate = mem.elements<Half>(Q), idx_q = mem.elements<Half>(indexer_n_heads * indexer_head_dim);
        const auto scores = mem.elements(group_cap), selected = mem.elements<std::int32_t>(indexer_max_selected);
        const auto part_o = mem.elements(std::uint64_t{num_attention_heads} * FusedDecodePlan::qsa_partitions * head_dim);
        const auto part_ml = mem.elements(std::uint64_t{num_attention_heads} * FusedDecodePlan::qsa_partitions * 2);
        const auto out_half = mem.elements<Half>(Q);

        // Step A: pos = 2099 (kv_len = 2100 -> completes group 524 inline from 4-slot ring; 525 groups > 512!)
        // Step B: pos = 2100 (kv_len = 2101 -> 525 complete groups > 512 + 1 tail token = 2100!)
        for (const std::uint32_t pos : {2099u, 2100u}) {
            const auto x_ref = floats(rng, H, 0.35f);
            const auto streams_init = floats(rng, SH, 0.18f);
            const auto inject_ref = floats(rng, S, 0.75f);
            const auto input = upload(mem, x_ref);
            const auto streams = upload(mem, streams_init);
            const auto inject = upload(mem, inject_ref);
            const auto sq_out = mem.elements(S, true);
            *mapped<DecodeStepState>(rt, step_buf) = make_decode_step_state(pos, cap);

            const QSAParams qp{1, 1, pos + 1, cap, H, num_attention_heads, num_key_value_heads, head_dim, rotary_dim, 0,
                               rms_norm_eps, 1.0f / std::sqrt(static_cast<float>(head_dim))};
            constexpr std::uint32_t total_qsa_rows = 2 * Q + 2 * KV + indexer_qk_dim;
            {
                Batch batch(rt, "fused QSA long-ctx");
                launch(rt, pipes.get<qsa_qkv_idx_proj>(), qp, {ceil_div(total_qsa_rows, 8u), 1}, tg128, groups,
                       {input, wq.buffer, wk.buffer, wv.buffer, wiq.buffer, qg, kf, vf, iqk});
                launch(rt, pipes.get<qsa_norm_rope_fused>(), step_buf, {19, 1}, tg256, groups,
                       {qg, kf, vf, iqk, qn.buffer, kn.buffer, iqn.buffer, ikn.buffer,
                        query, gate, state.keys, state.values, idx_q, state.raw_keys, state.group_keys});
                launch(rt, pipes.get<qsa_idx_score_decode>(), step_buf, {FusedDecodePlan::idx_score_tgs, 1}, tg256, groups,
                       {idx_q, state.group_keys, scores});
                launch(rt, pipes.get<qsa_idx_topk_fast>(), step_buf, {1}, tg256, groups, {scores, selected});
                launch(rt, pipes.get<qsa_sparse_flash>(), step_buf, {4, FusedDecodePlan::qsa_partitions, 1}, tg256, groups,
                       {query, state.keys, state.values, selected, part_o, part_ml});
                launch(rt, pipes.get<qsa_sparse_combine>(), step_buf,
                       {num_attention_heads, 1}, qsa_merge_group(FusedDecodePlan::qsa_partitions), groups,
                       {part_o, part_ml, gate, out_half, constant(rt, FusedDecodePlan::qsa_partitions)});
                launch(rt, pipes.get<linear_q4_half_inject_sq>(), LmHeadParams{1, Q, H, 0}, {ceil_div(H, 16u), 1}, tg256, groups,
                       {out_half, wo.buffer, inject, streams, sq_out});
                (void)batch.finish();
            }

            // CPU oracle at kv_len = pos + 1
            const std::int32_t pos_i = static_cast<std::int32_t>(pos);
            std::array<float, rotary_dim> cos{}, sin{};
            cpu_ref::rope_frequencies({&pos_i, 1}, {1, 1}, 1, cos, sin);
            std::vector<std::int32_t> counts(pos + 2);
            std::iota(counts.begin(), counts.end(), 0);
            std::vector<float> expected_out(H);
            cpu_ref::qsa(x_ref, cos, sin, ref_w, {1, 1}, {counts, pos + 2, false}, oracle, expected_out);

            // Check newly compressed group 524 on pos == 2099
            if (pos == 2099u) {
                check.compare(std::span(oracle.indexer.keys).subspan(524 * indexer_head_dim, indexer_head_dim),
                              mapped<Half>(rt, state.group_keys) + 524 * indexer_head_dim, 4);
            }
            // Check tail inclusion on pos == 2100 (kv_len = 2101)
            const auto* sel_ptr = mapped<const std::int32_t>(rt, selected);
            if (pos == 2100u) {
                check.require(sel_ptr[indexer_budget] == 2100 && sel_ptr[indexer_budget + 1] == -1 &&
                              sel_ptr[indexer_budget + 2] == -1, "long-ctx tail selection mismatch at kv_len=2101");
            } else {
                check.require(sel_ptr[indexer_budget] == -1 && sel_ptr[indexer_budget + 1] == -1 &&
                              sel_ptr[indexer_budget + 2] == -1, "long-ctx empty tail mismatch at kv_len=2100");
            }
            auto res = streams_init;
            cpu_ref::hyper_connection_inject(res, expected_out, inject_ref, 1);
            std::array<float, S> sq_ref{};
            for (std::uint32_t s = 0; s < S; ++s)
                for (std::uint32_t j = 0; j < H; ++j) sq_ref[s] += res[s * H + j] * res[s * H + j];
            check.compare(res, mapped<float>(rt, streams), 4);
            check.compare(sq_ref, mapped<float>(rt, sq_out), 4);
        }

        // Excess-ties stress test on qsa_indexer_topk_fast_kernel (600 groups, many tied at threshold!).
        {
            constexpr std::uint32_t g_total = 600, kv_n = g_total * indexer_compress_ratio + 2;
            std::vector<float> tie_scores(g_total);
            for (std::uint32_t g = 0; g < g_total; ++g) {
                if (g % 3 == 0) tie_scores[g] = 5.0f;       // 200 strictly greater
                else if (g % 3 == 1) tie_scores[g] = 2.0f;  // 200 tied high
                else tie_scores[g] = 1.0f;                  // 200 tied AT the Top-512 threshold (need 112 smallest!)
            }
            auto st = make_decode_step_state(kv_n - 1, kv_n + 16);
            st.group_capacity = g_total;
            const auto st_buf = mem.put(std::span<const DecodeStepState>(&st, 1));
            const auto sc_buf = upload(mem, tie_scores);
            const auto sel_buf = mem.elements<std::int32_t>(indexer_max_selected);
            Batch batch(rt, "topk fast tie-break");
            launch(rt, pipes.get<qsa_idx_topk_fast>(), st_buf, {1}, tg256, groups, {sc_buf, sel_buf}, false);
            (void)batch.finish();

            std::vector<std::uint32_t> order(g_total);
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) { return tie_scores[a] > tie_scores[b]; });
            const auto* got = mapped<const std::int32_t>(rt, sel_buf);
            for (std::uint32_t i = 0; i < indexer_budget; ++i) {
                const int want = static_cast<int>(order[i / indexer_compress_ratio] * indexer_compress_ratio + (i % indexer_compress_ratio));
                if (got[i] != want) {
                    check.require(false, "topk_fast tie-break mismatch at slot " + std::to_string(i));
                    break;
                }
            }
            check.require(got[indexer_budget] == static_cast<int>(g_total * indexer_compress_ratio) &&
                          got[indexer_budget + 1] == static_cast<int>(g_total * indexer_compress_ratio + 1) &&
                          got[indexer_budget + 2] == -1, "topk_fast tail mismatch in tie test");
        }
    });

    // 7. P1.1 + P1.2: Reusable Metal 4 Indirect Batch + MTLSharedEvent cross-thread signaling.
    vr.test("Wave 2C Metal 4 reusable batch + MTLSharedEvent overlap", [&](Comparison& check) {
        Arena mem(rt);
        const auto norm = half_random(mem, rng, SH, 0.05f);
        const auto d = affine_q4(mem, rng, R, SH, 64, 0x1p-12f);
        const auto u = affine_q4(mem, rng, SH, R);
        const auto iw = affine_q4(mem, rng, S, SH, 64, 0x1p-12f);
        const auto u_rep = mem.take(hc_repacked_up_bytes);
        repack_hc_mix_up(rt.map_shared(u.buffer).data(), rt.map_shared(u_rep).data());

        const auto streams = mem.elements(SH);
        const auto sq_buf = mem.take(512, {}, true);
        const auto sq0 = sub_slice(sq_buf, 0, S * sizeof(float));
        const auto sq1 = sub_slice(sq_buf, 256, S * sizeof(float));
        const auto low = mem.elements(R), inject = mem.elements(S), mixed = mem.elements(H);

        const HyperConnParams hp{1, H, S, R, rms_norm_eps, 1, {hc_flag_stream_sq_norm | hc_flag_repacked_mix_up, 0}};
        EventHandle ev = rt.create_shared_event("verify reusable event");
        ReusableBatchHandle rb{};
        try {
            rt.begin_reusable_batch("verify reusable HC");
            launch(rt, pipes.get<stream_sq_init>(), hp, {S, 1}, tg256, groups, {streams, sq0});
            launch(rt, pipes.get<hc_q4_down_fused>(), hp, {ceil_div(R + S, 2u), 1}, tg128, groups,
                   {streams, norm.buffer, sq0, d.buffer, iw.buffer, low, inject});
            launch(rt, pipes.get<hc_q4_up_repacked>(), hp, {ceil_div(H, 16u), 1}, tg256, groups,
                   {streams, norm.buffer, sq0, low, u_rep, sq1, mixed}, false);
            rb = rt.finish_reusable_batch();

            for (std::uint64_t iter = 1; iter <= 3; ++iter) {
                const auto s_host = floats(rng, SH, 0.25f);
                std::memcpy(rt.map_shared(streams).data(), s_host.data(), s_host.size() * sizeof(float));
                std::vector<float> mr(H), ir(S);
                cpu_ref::hyper_connection_mix(s_host, {norm.ref, d.ref, u.ref, iw.ref}, mr, ir, 1);

                std::thread signaler;
                Submission sub{};
                if (iter >= 2) {
                    sub = rt.submit_reusable(rb, std::pair{ev, iter});
                    signaler = std::thread([&rt, ev, iter] { rt.signal_shared_event(ev, iter); });
                } else {
                    sub = rt.submit_reusable(rb);
                }
                (void)rt.wait(sub);
                if (signaler.joinable()) signaler.join();
                check.compare(mr, mapped<float>(rt, mixed));
                check.compare(ir, mapped<float>(rt, inject));
            }
            rt.release_reusable_batch(rb);
            rt.release_shared_event(ev);
        } catch (...) {
            if (rb.id) { try { rt.release_reusable_batch(rb); } catch (...) {} }
            if (ev.id) { try { rt.release_shared_event(ev); } catch (...) {} }
            throw;
        }
    });
}
} // namespace qwen4::engine_detail
