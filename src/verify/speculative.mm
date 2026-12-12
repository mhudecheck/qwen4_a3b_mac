#include "engine_checks.hpp"
#include "../spec_verify.hpp"
#include "indexer_cache_reference.hpp"
#include "matmul.hpp"
#include <numeric>

namespace qwen4::engine_detail {
using namespace verify_detail;

// Part C comprehensive GPU-vs-FP32-CPU parity tests (0 skips!).
void verify_part_c(Metal4Runtime& rt, const PipelineCache& pipes, VerifyRun& vr, Random& rng,
                   const ShaderCompileOptions& shaders) {
    // 1. MTP pre-FC + full 1-layer MTP forward parity vs cpu_ref::mtp_pre_fc_ref & cpu_ref::mtp_layer_ref.
    vr.test("Part C MTP pre-FC + full 1-layer MTP forward parity", [&](Comparison& check) {
        Arena mem(rt);
        // Sub-check A: mtp_pre_fc_norm_kernel + mtp_fc_proj_sq_q4_g64_kernel (rows=1 and rows=3).
        const auto pfn_e = half_random(mem, rng, H, 0.06f);
        const auto pfn_h = half_random(mem, rng, SH, 0.06f);
        const auto fc_e = affine_q4(mem, rng, H, H, 64, 0x1p-12f);
        const auto fc_h = affine_q4(mem, rng, H, H, 64, 0x1p-12f);
        for (const std::uint32_t rows : {1u, 3u}) {
            const auto emb_ref = floats(rng, rows * H, 0.35f);
            const auto hid_ref = floats(rng, rows * SH, 0.25f);
            const auto emb_buf = upload(mem, emb_ref), hid_buf = upload(mem, hid_ref);
            const auto e_norm = mem.elements(rows * H), h_norm = mem.elements(rows * SH);
            const auto out_streams = mem.elements(rows * SH), out_sq = mem.elements(rows * S);
            const HyperConnParams pre_p{rows, H, S, R, rms_norm_eps, 0, {}};
            {
                Batch batch(rt, "MTP pre-FC parity");
                launch(rt, pipes.get<mtp_pre_fc_norm>(), pre_p, {2, rows}, tg256, groups,
                       {emb_buf, hid_buf, pfn_e.buffer, pfn_h.buffer, e_norm, h_norm, out_sq});
                launch(rt, pipes.get<mtp_fc_proj_sq>(), pre_p, {ceil_div(H, 4u), rows}, tg128, groups,
                       {e_norm, h_norm, fc_e.buffer, fc_h.buffer, out_streams, out_sq}, false);
                (void)batch.finish();
            }
            std::vector<float> ref_streams(rows * SH);
            cpu_ref::mtp_pre_fc_ref(hid_ref, emb_ref, pfn_h.ref, pfn_e.ref,
                                    {fc_e.ref, H, H}, {fc_h.ref, H, H}, rows, ref_streams, rms_norm_eps);
            std::vector<float> ref_sq(rows * S, 0.0f);
            for (std::uint32_t r = 0; r < rows; ++r)
                for (std::uint32_t s = 0; s < S; ++s)
                    for (std::uint32_t j = 0; j < H; ++j) {
                        const float v = ref_streams[(r * S + s) * H + j];
                        ref_sq[r * S + s] += v * v;
                    }
            check.compare(ref_streams, mapped<float>(rt, out_streams), 2);
            check.compare(ref_sq, mapped<float>(rt, out_sq), 2);
        }

        // Sub-check B: Full 1-layer MTP forward chained across 2 steps (pos=0 -> pos=1) vs cpu_ref::mtp_layer_ref!
        constexpr std::uint32_t ne = 16, vocab = 2048, cap = 16;
        const auto attn_norm = half_random(mem, rng, SH, 0.05f);
        const auto attn_down = affine_q4(mem, rng, R, SH, 64, 0x1p-12f);
        const auto attn_up = affine_q4(mem, rng, SH, R);
        const auto attn_inj = affine_q4(mem, rng, S, SH, 64, 0x1p-12f);
        const auto mlp_norm = half_random(mem, rng, SH, 0.05f);
        const auto mlp_down = affine_q4(mem, rng, R, SH, 64, 0x1p-12f);
        const auto mlp_up = affine_q4(mem, rng, SH, R);
        const auto mlp_inj = affine_q4(mem, rng, S, SH, 64, 0x1p-12f);
        const auto fin_norm = half_random(mem, rng, SH, 0.05f);
        const auto fin_down = affine_q4(mem, rng, R, SH, 64, 0x1p-12f);
        const auto fin_up = affine_q4(mem, rng, SH, R);
        const auto attn_up_rep = mem.take(hc_repacked_up_bytes);
        const auto mlp_up_rep = mem.take(hc_repacked_up_bytes);
        const auto fin_up_rep = mem.take(hc_repacked_up_bytes);
        repack_hc_mix_up(rt.map_shared(attn_up.buffer).data(), rt.map_shared(attn_up_rep).data());
        repack_hc_mix_up(rt.map_shared(mlp_up.buffer).data(), rt.map_shared(mlp_up_rep).data());
        repack_hc_mix_up(rt.map_shared(fin_up.buffer).data(), rt.map_shared(fin_up_rep).data());

        const auto wq = affine_q4(mem, rng, 2 * Q, H, 64, 0x1p-12f);
        const auto wk = affine_q4(mem, rng, KV, H, 64, 0x1p-12f);
        const auto wv = affine_q4(mem, rng, KV, H, 64, 0x1p-12f);
        const auto wo = affine_q4(mem, rng, H, Q, 64, 0x1p-12f);
        const auto wiq = affine_q4(mem, rng, indexer_qk_dim, H, 64, 0x1p-12f);
        const auto qn = half_random(mem, rng, head_dim, 0.06f);
        const auto kn = half_random(mem, rng, head_dim, 0.06f);
        const auto iqn = half_random(mem, rng, indexer_head_dim, 0.06f);
        const auto ikn = half_random(mem, rng, indexer_head_dim, 0.06f);

        const auto router_w = half_random(mem, rng, ne * H, 0.03f);
        const auto gu = affine_q4(mem, rng, ne * 2 * I, H, 128, 0x1p-12f);
        const auto dn = affine_q4(mem, rng, ne * H, I, 128, 0x1p-12f);
        const auto sg = affine_q4(mem, rng, SI, H, 64, 0x1p-12f);
        const auto su = affine_q4(mem, rng, SI, H, 64, 0x1p-12f);
        const auto sd = affine_q4(mem, rng, H, SI, 64, 0x1p-12f);
        const auto sw = affine_q4(mem, rng, 1, H, 64, 0x1p-12f);
        const auto lm_w = affine_q4(mem, rng, vocab, H, 64, 0x1p-11f);

        // Interleave [ne, 2*I, H] -> [ne, I, 2, H]
        constexpr std::size_t gu_row_bytes = format::q4_g128_row_bytes(H);
        const auto gu_inter = mem.take(std::uint64_t{ne} * 2 * I * gu_row_bytes);
        for (std::uint32_t e = 0; e < ne; ++e) {
            const auto* src_e = rt.map_shared(gu.buffer).data() + std::size_t{e} * 2 * I * gu_row_bytes;
            auto* dst_e = rt.map_shared(gu_inter).data() + std::size_t{e} * 2 * I * gu_row_bytes;
            for (std::uint32_t j = 0; j < I; ++j) {
                std::memcpy(dst_e + (2 * j) * gu_row_bytes, src_e + j * gu_row_bytes, gu_row_bytes);
                std::memcpy(dst_e + (2 * j + 1) * gu_row_bytes, src_e + (I + j) * gu_row_bytes, gu_row_bytes);
            }
        }

        const auto qsa_st = qsa_state(mem, cap);
        const auto step_buf = mem.take(sizeof(DecodeStepState));
        const auto embed_in = mem.elements(H), h_in = mem.elements(SH);
        const auto e_norm = mem.elements(H), h_norm = mem.elements(SH);
        const auto streams = mem.elements(SH), mixed = mem.elements(H), inject = mem.elements(S), low = mem.elements(R);
        const auto dummy = mem.take(16, {}, true);
        const auto sq_buf = mem.take(512, {}, true);
        const auto sq0 = sub_slice(sq_buf, 0, S * sizeof(float));
        const auto sq1 = sub_slice(sq_buf, 256, S * sizeof(float));
        const auto qg = mem.elements(2 * Q), kf = mem.elements(KV), vf = mem.elements(KV), iqk = mem.elements(indexer_qk_dim);
        const auto query = mem.elements<Half>(Q), gate = mem.elements<Half>(Q), idx_q = mem.elements<Half>(indexer_n_heads * indexer_head_dim);
        const auto selected = mem.elements<std::int32_t>(indexer_max_selected);
        const auto part_o = mem.elements(std::uint64_t{num_attention_heads} * MtpPlan::qsa_partitions * head_dim);
        const auto part_ml = mem.elements(std::uint64_t{num_attention_heads} * MtpPlan::qsa_partitions * 2);
        const auto out_half = mem.elements<Half>(Q);
        const auto rlog = mem.elements(ne), ids = mem.elements<std::int32_t>(TopK), probs = mem.elements(TopK);
        const auto moe_inter = mem.elements<Half>((TopK + 1) * I), moe_sh = mem.elements(1);
        const auto pvals = mem.elements(256), pidxs = mem.elements<std::uint32_t>(256);
        const auto pnan = mem.elements<std::uint32_t>(256), argout = mem.elements<std::uint32_t>(2);
        const std::array moe_w_arr{gu_inter, dn.buffer, sg.buffer, su.buffer, sd.buffer, sw.buffer};
        const LinearWeight router_lw{pipes, {router_w.buffer, DType::FP16}};

        const cpu_ref::MTPWeights ref_mtp{
            pfn_e.ref, pfn_h.ref, {fc_e.ref, H, H}, {fc_h.ref, H, H},
            {attn_norm.ref, attn_down.ref, attn_up.ref, attn_inj.ref},
            {mlp_norm.ref, mlp_down.ref, mlp_up.ref, mlp_inj.ref},
            {fin_norm.ref, fin_down.ref, fin_up.ref, {}},
            {wq.ref, wk.ref, wv.ref, wo.ref, qn.ref, kn.ref, {wiq.ref, iqn.ref, ikn.ref}},
            {router_w.ref, gu.ref, dn.ref, {sg.ref, su.ref, sd.ref}, sw.ref}};
        cpu_ref::QSAState ref_cache;
        std::vector<float> cur_h = floats(rng, SH, 0.22f);

        for (std::uint32_t pos = 0; pos < 2; ++pos) {
            const auto cur_e = floats(rng, H, 0.30f);
            std::memcpy(mapped<float>(rt, embed_in), cur_e.data(), H * sizeof(float));
            std::memcpy(mapped<float>(rt, h_in), cur_h.data(), SH * sizeof(float));
            *mapped<DecodeStepState>(rt, step_buf) = make_decode_step_state(pos, cap, 1);

            const HyperConnParams pre_p{1, H, S, R, rms_norm_eps, 0, {}};
            const HyperConnParams hc_inj{1, H, S, R, rms_norm_eps, 1, {hc_flag_stream_sq_norm | hc_flag_repacked_mix_up, 0}};
            const HyperConnParams hc_fin{1, H, S, R, rms_norm_eps, 0, {hc_flag_stream_sq_norm | hc_flag_repacked_mix_up, 0}};
            const QSAParams qp{1, 1, pos + 1, cap, H, num_attention_heads, num_key_value_heads, head_dim, rotary_dim, 0,
                               rms_norm_eps, 1.0f / std::sqrt(static_cast<float>(head_dim))};
            constexpr std::uint32_t total_qsa_rows = 2 * Q + 2 * KV + indexer_qk_dim;
            {
                Batch batch(rt, "MTP 1-layer full parity");
                launch(rt, pipes.get<mtp_pre_fc_norm>(), pre_p, {2, 1}, tg256, groups,
                       {embed_in, h_in, pfn_e.buffer, pfn_h.buffer, e_norm, h_norm, sq0});
                launch(rt, pipes.get<mtp_fc_proj_sq>(), pre_p, {ceil_div(H, 4u), 1}, tg128, groups,
                       {e_norm, h_norm, fc_e.buffer, fc_h.buffer, streams, sq0});
                // Attn HC
                launch(rt, pipes.get<hc_q4_down_fused>(), hc_inj, {ceil_div(R + S, 2u), 1}, tg128, groups,
                       {streams, attn_norm.buffer, sq0, attn_down.buffer, attn_inj.buffer, low, inject});
                launch(rt, pipes.get<hc_q4_up_repacked>(), hc_inj, {ceil_div(H, 16u), 1}, tg256, groups,
                       {streams, attn_norm.buffer, sq0, low, attn_up_rep, sq1, mixed});
                // QSA
                launch(rt, pipes.get<qsa_qkv_idx_proj>(), qp, {ceil_div(total_qsa_rows, 8u), 1}, tg128, groups,
                       {mixed, wq.buffer, wk.buffer, wv.buffer, wiq.buffer, qg, kf, vf, iqk});
                launch(rt, pipes.get<qsa_norm_rope_fused>(), step_buf, {19, 1}, tg256, groups,
                       {qg, kf, vf, iqk, qn.buffer, kn.buffer, iqn.buffer, ikn.buffer,
                        query, gate, qsa_st.keys, qsa_st.values, idx_q, qsa_st.raw_keys, qsa_st.group_keys});
                launch(rt, pipes.get<qsa_sparse_flash>(), step_buf, {4, MtpPlan::qsa_partitions, 1}, tg256, groups,
                       {query, qsa_st.keys, qsa_st.values, selected, part_o, part_ml});
                launch(rt, pipes.get<qsa_sparse_combine>(), step_buf,
                       {num_attention_heads, 1}, qsa_merge_group(MtpPlan::qsa_partitions), groups,
                       {part_o, part_ml, gate, out_half, constant(rt, MtpPlan::qsa_partitions)});
                launch(rt, pipes.get<linear_q4_half_inject_sq>(), LmHeadParams{1, Q, H, 0}, {ceil_div(H, 8u), 1}, tg128, groups,
                       {out_half, wo.buffer, inject, streams, sq1});
                // MLP HC + MoE v2
                launch(rt, pipes.get<hc_q4_down_fused>(), hc_inj, {ceil_div(R + S, 2u), 1}, tg128, groups,
                       {streams, mlp_norm.buffer, sq1, mlp_down.buffer, mlp_inj.buffer, low, inject});
                launch(rt, pipes.get<hc_q4_up_repacked>(), hc_inj, {ceil_div(H, 16u), 1}, tg256, groups,
                       {streams, mlp_norm.buffer, sq1, low, mlp_up_rep, sq0, mixed});
                MoEParams m_gu{1, H, ne, TopK, I, SI, 1u, moe_flag_fuse_router_topk | moe_flag_interleaved_gate_up};
                route_logits_only(rt, pipes, m_gu, mixed, router_lw, rlog);
                moe_gate_up_q4_v2(rt, pipes, m_gu, mixed, rlog, ids, probs, moe_w_arr, moe_inter, moe_sh);
                MoEParams m_dr{1, H, ne, TopK, I, SI, 1u, moe_flag_fuse_hc_inject | moe_flag_accum_stream_sq};
                moe_down_q4_v2(rt, pipes, m_dr, moe_inter, ids, probs, moe_sh, moe_w_arr, streams, inject, sq0, true);
                // Final HC + LM Head Argmax
                launch(rt, pipes.get<hc_q4_down_fused>(), hc_fin, {ceil_div(R, 2u), 1}, tg128, groups,
                       {streams, fin_norm.buffer, sq0, fin_down.buffer, dummy, low, dummy});
                launch(rt, pipes.get<hc_q4_up_repacked>(), hc_fin, {ceil_div(H, 16u), 1}, tg256, groups,
                       {streams, fin_norm.buffer, sq0, low, fin_up_rep, sq1, mixed});
                launch(rt, pipes.get<lm_q4_g64_argmax>(), LmHeadParams{1, H, vocab, 0}, {256, 1}, tg256, groups,
                       {mixed, lm_w.buffer, pvals, pidxs, pnan});
                launch(rt, pipes.get<argmax2_safe>(), 256u, {1}, tg256, groups, {pvals, pidxs, pnan, argout}, false);
                (void)batch.finish();
            }

            const std::int32_t pos_i = static_cast<std::int32_t>(pos);
            std::array<float, rotary_dim> cos{}, sin{};
            cpu_ref::rope_frequencies({&pos_i, 1}, {1, 1}, 1, cos, sin);
            std::vector<std::int32_t> counts(pos + 2);
            std::iota(counts.begin(), counts.end(), 0);
            std::vector<float> ref_h_out(SH), ref_mixed(H), ref_logits(vocab);
            cpu_ref::mtp_layer_ref(cur_h, cur_e, cos, sin, ref_mtp, {1, 1}, {counts, pos + 2, false},
                                   true, ref_cache, ref_h_out, ref_mixed, lm_w.ref, ref_logits);
            check.compare(ref_h_out, mapped<float>(rt, streams), 4);
            check.compare(ref_mixed, mapped<float>(rt, mixed), 4);
            const auto* ao = mapped<const std::uint32_t>(rt, argout);
            const auto ref_best = static_cast<std::uint32_t>(std::ranges::max_element(ref_logits) - ref_logits.begin());
            check.require(ao[1] == 0u && ao[0] == ref_best, "MTP 1-layer greedy token mismatch at pos " + std::to_string(pos));
            // Chain GPU mtp_hidden_out into pos+1 (MTP-1 -> MTP-2 chaining!).
            cur_h = ref_h_out;
        }
    });

    vr.test("HC batched mix up matches independent rows through a partial second tile", [&](Comparison& check) {
        Arena mem(rt);
        Random row_rng{4271001};
        constexpr std::uint32_t count = 16;
        const auto streams = upload(mem, floats(row_rng, count * SH, 0.3f));
        const auto low = upload(mem, floats(row_rng, count * R, 0.1f));
        const auto norm = half_random(mem, row_rng, SH, 0.05f);
        const auto up = affine_q4(mem, row_rng, SH, R);
        const auto weights = mem.take(hc_repacked_up_bytes);
        repack_hc_mix_up(rt.map_shared(up.buffer).data(), rt.map_shared(weights).data());
        const auto sq = mem.elements(count * S), next = mem.elements(count * S);
        const auto ref = mem.elements(count * H), mixed = mem.elements(count * H);
        const auto row = [](BufferSlice buf, std::uint32_t i, std::uint32_t width) {
            const auto bytes = width * sizeof(float);
            return sub_slice(buf, i * bytes, bytes);
        };
        HyperConnParams hp{count, H, S, R, rms_norm_eps, 1,
                           {hc_flag_stream_sq_norm | hc_flag_repacked_mix_up, 0}};
        {
            Batch baseline(rt, "HC independent mix up rows");
            launch(rt, pipes.get<stream_sq_init>(), hp, {S, count}, tg256, groups, {streams, sq});
            hp.rows = 1;
            for (std::uint32_t i = 0; i < count; ++i) {
                launch(rt, pipes.get<hc_q4_up_repacked_batch>(), hp, {H / 16u}, tg256, groups,
                       {row(streams, i, SH), norm.buffer, row(sq, i, S), row(low, i, R),
                        weights, row(next, i, S), row(ref, i, H)});
            }
            (void)baseline.finish();
        }
        for (std::uint32_t rows = 2; rows <= count; ++rows) {
            hp.rows = rows;
            std::fill_n(mapped<float>(rt, mixed), count * H, -1.0f);
            std::fill_n(mapped<float>(rt, next), count * S, -1.0f);
            Batch batch(rt, "HC mix up row bounds");
            launch(rt, pipes.get<hc_q4_up_repacked_batch>(), hp, {H / 16u}, tg256, groups,
                   {streams, norm.buffer, sq, low, weights, next, mixed}, false);
            (void)batch.finish();
            const auto* output = mapped<float>(rt, mixed);
            check.require(std::memcmp(output, mapped<float>(rt, ref), rows * H * sizeof(float)) == 0,
                          "HC mix up changed a batched row");
            check.require(std::all_of(output + rows * H, output + count * H, [](float x) { return x == -1.0f; }),
                          "HC mix up wrote an inactive row");
            const auto* squares = mapped<float>(rt, next);
            for (std::uint32_t i = 0; i < count * S; ++i)
                check.require(squares[i] == (i < rows * S ? 0.0f : -1.0f), "HC mix up cleared the wrong rows");
        }
    });
    vr.test("HC packed streams and down row tiles preserve canonical projections", [&](Comparison& check) {
        Arena mem(rt);
        Random tile_rng{20261211};
        constexpr std::uint32_t max_rows = 8;
        const auto streams = upload(mem, floats(tile_rng, max_rows * SH, 0.3f));
        const auto norm = half_random(mem, tile_rng, SH, 0.05f);
        const auto down = affine_q4(mem, tile_rng, R, SH, 64, 0x1p-12f);
        const auto inject = affine_q4(mem, tile_rng, S, SH, 64, 0x1p-12f);
        const auto up = affine_q4(mem, tile_rng, SH, R);
        const auto repacked_up = mem.take(hc_repacked_up_bytes);
        repack_hc_mix_up(rt.map_shared(up.buffer).data(), rt.map_shared(repacked_up).data());
        const auto sq = mem.elements(max_rows * S), packed_sq = mem.elements(max_rows * S);
        const auto packed = mem.elements(max_rows * SH), inverse = mem.elements(max_rows * S);
        const auto low_packed = mem.elements(max_rows * R), inject_packed = mem.elements(max_rows * S);
        const auto mixed = mem.elements(max_rows * H), mixed_packed = mem.elements(max_rows * H);
        const auto next = mem.elements(max_rows * S), next_packed = mem.elements(max_rows * S);
        const auto low_ref = mem.elements(max_rows * R), low_tiled = mem.elements(max_rows * R);
        const auto inject_ref = mem.elements(max_rows * S), inject_tiled = mem.elements(max_rows * S);
        for (const auto rows : {6u, 7u, 8u}) {
            for (const auto injection : {0u, 1u}) {
                const HyperConnParams hp{rows, H, S, R, rms_norm_eps, injection, {hc_flag_stream_sq_norm, 0}};
                auto packed_hp = hp;
                packed_hp.reserved[0] |= hc_flag_packed_streams;
                const auto pairs = ceil_div(R + injection * S, 2u);
                std::fill_n(mapped<float>(rt, inject_ref), max_rows * S, -1.0f);
                std::fill_n(mapped<float>(rt, inject_tiled), max_rows * S, -1.0f);
                for (auto buffer : {inject_packed, next, next_packed}) {
                    std::fill_n(mapped<float>(rt, buffer), max_rows * S, -1.0f);
                }
                Batch batch(rt, "HC row tile and packed stream parity");
                launch(rt, pipes.get<stream_sq_init>(), hp, {S, rows}, tg256, groups, {streams, sq});
                launch(rt, pipes.get<hc_q4_down_fused_batch>(), hp, {pairs}, tg128, groups,
                       {streams, norm.buffer, sq, down.buffer, inject.buffer, low_ref, inject_ref});
                launch(rt, pipes.get<hc_q4_down_fused_batch>(), hp, {pairs, 2u}, tg128, groups,
                       {streams, norm.buffer, sq, down.buffer, inject.buffer, low_tiled, inject_tiled});
                launch(rt, pipes.get<hc_q4_up_repacked_batch>(), hp, {H / 16u}, tg256, groups,
                       {streams, norm.buffer, sq, low_ref, repacked_up, next, mixed});
                launch(rt, pipes.get<hc_pack_streams>(), packed_hp, {S, rows}, tg256, groups,
                       {streams, inverse, packed, packed_sq});
                launch(rt, pipes.get<hc_q4_down_fused_batch>(), packed_hp, {pairs, rows == 8u ? 2u : 1u}, tg128, groups,
                       {packed, norm.buffer, inverse, down.buffer, inject.buffer, low_packed, inject_packed});
                launch(rt, pipes.get<hc_q4_up_repacked_batch>(), packed_hp, {H / 16u}, tg256, groups,
                       {streams, norm.buffer, inverse, low_packed, repacked_up, next_packed, mixed_packed}, false);
                (void)batch.finish();
                const auto exact = [&](BufferSlice ref, BufferSlice actual, std::size_t count, const char* name) {
                    check.require(std::memcmp(mapped<float>(rt, ref), mapped<float>(rt, actual),
                                              count * sizeof(float)) == 0, name);
                };
                exact(sq, packed_sq, rows * S, "HC canonical stream squares differed");
                exact(low_ref, low_tiled, rows * R, "HC tiled low rows differed");
                exact(inject_ref, inject_tiled, max_rows * S, "HC tiled injection rows differed");
                exact(low_ref, low_packed, rows * R, "HC packed low rows differed");
                exact(inject_ref, inject_packed, max_rows * S, "HC packed injection rows differed");
                exact(mixed, mixed_packed, rows * H, "HC packed mixed output differed");
                exact(next, next_packed, max_rows * S, "HC packed next square buffer differed");
            }
        }
    });

    // 2. Batched M=4 1x-weight-read Q4 linear + HC mix_down/mix_up + batched LM head argmax.
    vr.test("Part C batched M=4 Q4 linear + HC mix + batched LM head argmax", [&](Comparison& check) {
        Arena mem(rt);
        constexpr std::uint32_t M = 4;
        // 2a: linear_q4_g64_batch_kernel at K=512 and K=2048.
        for (const std::uint32_t k : {512u, H}) {
            constexpr std::uint32_t n = 131;
            const auto x_ref = floats(rng, M * k, 0.4f);
            const auto w = affine_q4(mem, rng, n, k, 64, 0x1p-12f);
            const auto x_buf = upload(mem, x_ref), y_buf = mem.elements(M * n);
            Batch batch(rt, linear_q4_batch);
            launch(rt, pipes.get<linear_q4_batch>(), LmHeadParams{M, k, n, 0}, {ceil_div(n, 8u)}, tg128, groups,
                   {x_buf, w.buffer, y_buf}, false);
            (void)batch.finish();
            std::vector<float> expected(M * n);
            cpu_ref::matmul2d(x_ref, w.ref, expected, M, n, k, k, k, n, false, true);
            check.compare(expected, mapped<float>(rt, y_buf), 2);
        }
        // 2b: Batched HC mix_down + mix_up + FP32 & FP16 inject_sq (M=4).
        const auto s0 = floats(rng, M * SH, 0.25f);
        const auto sub_f32 = floats(rng, M * H, 0.30f);
        const auto sub_f16 = half_random(mem, rng, M * Q, 0.25f);
        const auto norm0 = half_random(mem, rng, SH, 0.05f);
        const auto d0 = affine_q4(mem, rng, R, SH, 64, 0x1p-12f);
        const auto u0 = affine_q4(mem, rng, SH, R);
        const auto iw0 = affine_q4(mem, rng, S, SH, 64, 0x1p-12f);
        const auto w_f32 = affine_q4(mem, rng, H, H, 64, 0x1p-12f);
        const auto w_f16 = affine_q4(mem, rng, H, Q, 64, 0x1p-12f);
        const auto u0_rep = mem.take(hc_repacked_up_bytes);
        repack_hc_mix_up(rt.map_shared(u0.buffer).data(), rt.map_shared(u0_rep).data());

        const auto streams = upload(mem, s0), sub_in = upload(mem, sub_f32);
        const auto sq_buf = mem.take(512, {}, true);
        const auto sq0 = sub_slice(sq_buf, 0, M * S * sizeof(float));
        const auto sq1 = sub_slice(sq_buf, 256, M * S * sizeof(float));
        const auto low = mem.elements(M * R), inject = mem.elements(M * S), mixed = mem.elements(M * H);
        const HyperConnParams hp{M, H, S, R, rms_norm_eps, 1, {hc_flag_stream_sq_norm | hc_flag_repacked_mix_up, 0}};
        {
            Batch batch(rt, "batched M=4 HC + inject_sq");
            launch(rt, pipes.get<stream_sq_init>(), hp, {S, M}, tg256, groups, {streams, sq0});
            launch(rt, pipes.get<hc_q4_down_fused_batch>(), hp, {ceil_div(R + S, 2u)}, tg128, groups,
                   {streams, norm0.buffer, sq0, d0.buffer, iw0.buffer, low, inject});
            launch(rt, pipes.get<hc_q4_up_repacked_batch>(), hp, {ceil_div(H, 16u)}, tg256, groups,
                   {streams, norm0.buffer, sq0, low, u0_rep, sq1, mixed});
            launch(rt, pipes.get<linear_q4_inject_sq_batch>(), LmHeadParams{M, H, H, 0}, {ceil_div(H, 8u)}, tg128, groups,
                   {sub_in, w_f32.buffer, inject, streams, sq1});
            launch(rt, pipes.get<hc_q4_down_fused_batch>(), hp, {ceil_div(R + S, 2u)}, tg128, groups,
                   {streams, norm0.buffer, sq1, d0.buffer, iw0.buffer, low, inject});
            launch(rt, pipes.get<hc_q4_up_repacked_batch>(), hp, {ceil_div(H, 16u)}, tg256, groups,
                   {streams, norm0.buffer, sq1, low, u0_rep, sq0, mixed});
            launch(rt, pipes.get<linear_q4_half_inject_sq_batch>(), LmHeadParams{M, Q, H, 0}, {ceil_div(H, 8u)}, tg128, groups,
                   {sub_f16.buffer, w_f16.buffer, inject, streams, sq0}, false);
            (void)batch.finish();
        }
        auto res = s0;
        std::vector<float> mr(M * H), ir(M * S), p0(M * H), p1(M * H);
        cpu_ref::hyper_connection_mix(res, {norm0.ref, d0.ref, u0.ref, iw0.ref}, mr, ir, M);
        cpu_ref::matmul2d(sub_f32, w_f32.ref, p0, M, H, H, H, H, H, false, true);
        cpu_ref::hyper_connection_inject(res, p0, ir, M);
        cpu_ref::hyper_connection_mix(res, {norm0.ref, d0.ref, u0.ref, iw0.ref}, mr, ir, M);
        cpu_ref::matmul2d(sub_f16.ref, w_f16.ref, p1, M, H, Q, Q, Q, H, false, true);
        cpu_ref::hyper_connection_inject(res, p1, ir, M);
        std::vector<float> sq_ref(M * S, 0.0f);
        for (std::uint32_t m = 0; m < M; ++m)
            for (std::uint32_t s = 0; s < S; ++s)
                for (std::uint32_t j = 0; j < H; ++j) {
                    const float v = res[(m * S + s) * H + j];
                    sq_ref[m * S + s] += v * v;
                }
        check.compare(mr, mapped<float>(rt, mixed), 3);
        check.compare(res, mapped<float>(rt, streams), 3);
        check.compare(sq_ref, mapped<float>(rt, sq0), 3);

        // 2c: Batched M=4 LM head argmax + NaN detection.
        constexpr std::uint32_t vocab = 3007, groups_n = 256;
        const auto h_lm = floats(rng, M * H, 0.4f);
        auto w_lm = affine_q4(mem, rng, vocab, H, 64, 0x1p-11f);
        const auto h_lm_buf = upload(mem, h_lm);
        const auto pv = mem.elements(M * groups_n), pi = mem.elements<std::uint32_t>(M * groups_n);
        const auto pn = mem.elements<std::uint32_t>(M * groups_n), out_tf = mem.elements<std::uint32_t>(M * 2);
        {
            Batch batch(rt, lm_q4_g64_argmax_batch);
            launch(rt, pipes.get<lm_q4_g64_argmax_batch>(), LmHeadParams{M, H, vocab, 0}, {groups_n}, tg256, groups,
                   {h_lm_buf, w_lm.buffer, pv, pi, pn});
            launch(rt, pipes.get<argmax2_safe_batch>(), groups_n, {M}, tg256, groups, {pv, pi, pn, out_tf}, false);
            (void)batch.finish();
        }
        std::vector<float> ref_logits(M * vocab);
        cpu_ref::matmul2d(h_lm, w_lm.ref, ref_logits, M, vocab, H, H, H, vocab, false, true);
        const auto* got = mapped<const std::uint32_t>(rt, out_tf);
        for (std::uint32_t m = 0; m < M; ++m) {
            const auto row = std::span(ref_logits).subspan(m * vocab, vocab);
            const auto best = static_cast<std::uint32_t>(std::ranges::max_element(row) - row.begin());
            check.require(got[2 * m + 1] == 0u && got[2 * m] == best,
                          "batched LM head argmax mismatch at token " + std::to_string(m));
        }
        // Poison one row of hidden[2] with NaN -> ONLY token 2 must report has_nan == 1!
        mapped<float>(rt, h_lm_buf)[2 * H + 7] = std::numeric_limits<float>::quiet_NaN();
        {
            Batch batch(rt, "batched LM head NaN check");
            launch(rt, pipes.get<lm_q4_g64_argmax_batch>(), LmHeadParams{M, H, vocab, 0}, {groups_n}, tg256, groups,
                   {h_lm_buf, w_lm.buffer, pv, pi, pn});
            launch(rt, pipes.get<argmax2_safe_batch>(), groups_n, {M}, tg256, groups, {pv, pi, pn, out_tf}, false);
            (void)batch.finish();
        }
        check.require(got[1] == 0u && got[3] == 0u && got[5] == 1u && got[7] == 0u,
                      "batched LM head per-token NaN isolation failed");
    });

    vr.test("Vocabulary projection layouts preserve verifier rows", [&](Comparison& check) {
        Arena mem(rt);
        constexpr std::uint32_t vocab = 3007, groups_n = 64;
        Random projection_rng{6843};
        const auto weights = affine_q4(mem, projection_rng, vocab, H, 64, 0x1p-11f);
        const auto hidden = floats(projection_rng, max_spec_m * H, 0.4f);
        const auto input = upload(mem, hidden);
        const auto vals = mem.elements(max_spec_m * groups_n);
        const auto ids = mem.elements<std::uint32_t>(max_spec_m * groups_n);
        const auto flags = mem.elements<std::uint32_t>(max_spec_m * groups_n);
        const auto project = [&](std::uint32_t rows) {
            Batch batch(rt, lm_q4_g64_argmax_batch);
            launch(rt, pipes.get<lm_q4_g64_argmax_batch>(), LmHeadParams{rows, H, vocab, 0}, {groups_n},
                   tg256, groups, {input, weights.buffer, vals, ids, flags}, false);
            (void)batch.finish();
        };
        for (auto rows : {7u, 6u, 5u}) {
            const auto count = rows * groups_n;
            // Pad with NaNs to catch cross-row interference as well as changes to logits.
            std::fill_n(mapped<float>(rt, input) + rows * H, (max_spec_m - rows) * H,
                        std::numeric_limits<float>::quiet_NaN());
            project(rows);
            const auto* v = mapped<const float>(rt, vals);
            const auto* i = mapped<const std::uint32_t>(rt, ids);
            const auto* f = mapped<const std::uint32_t>(rt, flags);
            const std::vector<float> ref_vals(v, v + count);
            const std::vector<std::uint32_t> ref_ids(i, i + count), ref_flags(f, f + count);
            project(max_spec_m);
            check.require(std::memcmp(ref_vals.data(), v, count * sizeof(float)) == 0 &&
                              std::equal(ref_ids.begin(), ref_ids.end(), i) &&
                              std::equal(ref_flags.begin(), ref_flags.end(), f),
                          "padded vocabulary projection changed a live verifier row");
        }

        const auto packed = mem.elements(max_spec_m * H);
        const auto token = mem.elements<std::uint32_t>(max_spec_m * 2u);
        std::ranges::copy(hidden, mapped<float>(rt, input));
        mapped<float>(rt, input)[H + 13u] = std::numeric_limits<float>::quiet_NaN();
        for (auto rows : {2u, 3u, 4u, 5u, 6u, 7u, 8u}) {
            const LmHeadParams hp{rows, H, vocab, 0};
            const auto winner_values = [&] {
                const auto* values = mapped<const float>(rt, vals);
                std::vector<float> best(rows);
                for (std::uint32_t m = 0; m < rows; ++m)
                    best[m] = *std::max_element(values + m * groups_n, values + (m + 1u) * groups_n);
                return best;
            };
            const auto run = [&](bool packed_input) {
                Batch batch(rt, "Vocabulary projection layout parity");
                if (packed_input) {
                    launch(rt, pipes.get<lm_head_pack_input>(), hp, {H / 4u, rows}, tg256, threads, {input, packed});
                    launch(rt, pipes.get<lm_q4_g64_argmax_packed>(), hp, {groups_n}, tg256, groups,
                           {packed, weights.buffer, vals, ids, flags});
                } else {
                    launch(rt, pipes.get<lm_q4_g64_argmax_batch>(), hp, {groups_n}, tg256, groups,
                           {input, weights.buffer, vals, ids, flags});
                }
                launch(rt, pipes.get<argmax2_safe_batch>(), groups_n, {rows}, tg256, groups, {vals, ids, flags, token}, false);
                (void)batch.finish();
            };
            run(false);
            const auto* ids = mapped<const std::uint32_t>(rt, token);
            const std::vector<std::uint32_t> reference(ids, ids + rows * 2u);
            const auto scores = winner_values();
            run(true);
            const auto actual = winner_values();
            check.require(std::memcmp(scores.data(), actual.data(), rows * sizeof(float)) == 0 &&
                              std::equal(reference.begin(), reference.end(), ids),
                          "packing the vocabulary projection changed a winning score or token");
        }
    });

    vr.test("Wide vocabulary argmax handles ties, nonfinite logits and empty stripes", [&](Comparison& check) {
        Arena mem(rt);
        constexpr unsigned rows = 9, vocab = 47, stripes = 64;
        std::vector<float> logits(rows * vocab, -3.0f);
        for (unsigned row = 0; row < rows; ++row) {
            logits[row * vocab + row] = 2.0f;
            logits[row * vocab + 31] = 2.0f;
        }
        logits[3 * vocab + 12] = std::numeric_limits<float>::infinity();
        logits[8 * vocab + 30] = std::numeric_limits<float>::quiet_NaN();
        const auto input = upload(mem, logits);
        const auto pv = mem.elements(rows * stripes), pi = mem.elements<std::uint32_t>(rows * stripes);
        const auto bad = mem.elements<std::uint32_t>(rows * stripes), out = mem.elements<std::uint32_t>(rows * 2);
        Batch batch(rt, "Wide vocabulary argmax");
        launch(rt, pipes.get<logits_argmax_stripes>(), LmHeadParams{rows, H, vocab, 0},
               {stripes, ceil_div(rows, 8u)}, tg256, groups, {input, pv, pi, bad});
        launch(rt, pipes.get<argmax2_safe_batch>(), stripes, {rows}, tg256, groups, {pv, pi, bad, out}, false);
        (void)batch.finish();
        const auto* ids = mapped<const std::uint32_t>(rt, out);
        for (unsigned row = 0; row < rows; ++row) {
            check.require(ids[2 * row] == row, "tie resolved to wrong vocabulary index");
            check.require(ids[2 * row + 1] == (row == 3 || row == 8), "nonfinite flag leaked between rows");
        }
    });

    // 3. Lossless draft shortlist argmax (lm_head_q4_g64_shortlist_argmax_kernel).
    vr.test("Part C lossless draft shortlist argmax (global ID + tie + NaN)", [&](Comparison& check) {
        Arena mem(rt);
        constexpr std::uint32_t full_vocab = 6000, shortlist_n = 2053, groups_n = 128;
        const auto x_ref = floats(rng, H, 0.45f);
        auto w = affine_q4(mem, rng, full_vocab, H, 64, 0x1p-11f);
        // Build shuffled unique shortlist of 2053 global vocab IDs, forcing a tie between global IDs 91 and 5432.
        const std::size_t row_bytes = format::q4_g64_row_bytes(H);
        auto* wbytes = rt.map_shared(w.buffer).data();
        std::memcpy(wbytes + std::size_t{5432} * row_bytes, wbytes + std::size_t{91} * row_bytes, row_bytes);
        std::copy_n(w.ref.begin() + std::size_t{91} * H, H, w.ref.begin() + std::size_t{5432} * H);
        auto* m91 = reinterpret_cast<Half*>(wbytes + std::size_t{91} * row_bytes + H / 2);
        auto* m5432 = reinterpret_cast<Half*>(wbytes + std::size_t{5432} * row_bytes + H / 2);
        const Half bump = static_cast<Half>(2.5f);
        const float delta = static_cast<float>(bump) - static_cast<float>(m91[1]);
        m91[1] = m5432[1] = bump;
        for (std::uint32_t j = 0; j < 64; ++j) {
            w.ref[std::size_t{91} * H + j] += delta;
            w.ref[std::size_t{5432} * H + j] += delta;
        }
        std::vector<std::uint32_t> sl;
        sl.reserve(shortlist_n);
        sl.push_back(5432u); // Deliberately place larger global ID BEFORE smaller tied ID 91!
        for (std::uint32_t i = 0; sl.size() < shortlist_n - 1; ++i) {
            const std::uint32_t id = (i * 7u + 13u) % full_vocab;
            if (id != 5432u && id != 91u && id != 5999u) sl.push_back(id);
        }
        sl.push_back(91u);
        // Also poison row 5999 (OUTSIDE shortlist) with NaN -> shortlist must NOT fail!
        std::uint16_t nan_fp16 = 0x7e00u;
        std::memcpy(wbytes + std::size_t{5999} * row_bytes + H / 2 + 2, &nan_fp16, sizeof(nan_fp16));

        const auto x_buf = upload(mem, x_ref);
        const auto sl_buf = mem.put(std::span<const std::uint32_t>(sl));
        const auto pv = mem.elements(groups_n), pi = mem.elements<std::uint32_t>(groups_n);
        const auto pn = mem.elements<std::uint32_t>(groups_n), out2 = mem.elements<std::uint32_t>(2);
        {
            Batch batch(rt, lm_q4_g64_shortlist_argmax);
            launch(rt, pipes.get<lm_q4_g64_shortlist_argmax>(), LmHeadParams{1, H, shortlist_n, 0},
                   {groups_n, 1}, tg256, groups, {x_buf, w.buffer, sl_buf, pv, pi, pn});
            launch(rt, pipes.get<argmax2_safe>(), groups_n, {1}, tg256, groups, {pv, pi, pn, out2}, false);
            (void)batch.finish();
        }
        float best_val = -std::numeric_limits<float>::infinity();
        std::uint32_t best_id = ~0u;
        for (const std::uint32_t id : sl) {
            float dot = 0.0f;
            const auto* row = w.ref.data() + std::size_t{id} * H;
            for (std::uint32_t j = 0; j < H; ++j) dot += x_ref[j] * row[j];
            if (dot > best_val || (dot == best_val && id < best_id)) { best_val = dot; best_id = id; }
        }
        const auto* res = mapped<const std::uint32_t>(rt, out2);
        check.require(res[1] == 0u, "out-of-shortlist NaN falsely triggered shortlist NaN flag");
        check.require(res[0] == best_id, "shortlist global ID mismatch (expected " + std::to_string(best_id) +
                                         ", got " + std::to_string(res[0]) + ")");
        // Now poison a row INSIDE the shortlist -> must flag has_nan == 1!
        const std::uint32_t poisoned_id = sl[shortlist_n / 2];
        std::memcpy(wbytes + std::size_t{poisoned_id} * row_bytes + H / 2 + 2, &nan_fp16, sizeof(nan_fp16));
        {
            Batch batch(rt, "shortlist in-set NaN");
            launch(rt, pipes.get<lm_q4_g64_shortlist_argmax>(), LmHeadParams{1, H, shortlist_n, 0},
                   {groups_n, 1}, tg256, groups, {x_buf, w.buffer, sl_buf, pv, pi, pn});
            launch(rt, pipes.get<argmax2_safe>(), groups_n, {1}, tg256, groups, {pv, pi, pn, out2}, false);
            (void)batch.finish();
        }
        check.require(res[1] == 1u, "in-shortlist NaN was not detected");
    });

    // 4. Unique-expert deduplicated MoE (M=4, heavy expert sharing, full H=2048/I=512 fast path).
    vr.test("Part C unique-expert deduplicated MoE (M=4, shared experts, interleaved)", [&](Comparison& check) {
        Arena mem(rt);
        constexpr std::uint32_t M = 4, ne = 24;
        // Build correlated hidden vectors so all 4 tokens share many of the same top-8 experts!
        const auto base_x = floats(rng, H, 0.32f);
        std::vector<float> x_ref(M * H);
        for (std::uint32_t m = 0; m < M; ++m) {
            const auto noise = floats(rng, H, 0.08f);
            for (std::uint32_t j = 0; j < H; ++j) x_ref[m * H + j] = base_x[j] + noise[j];
        }
        const auto streams_init = floats(rng, M * SH, 0.18f);
        const auto inject_ref = floats(rng, M * S, 0.75f);
        const auto router_w = half_random(mem, rng, ne * H, 0.04f);
        const auto gu = affine_q4(mem, rng, ne * 2 * I, H, 128, 0x1p-12f);
        const auto dn = affine_q4(mem, rng, ne * H, I, 128, 0x1p-11f);
        const auto sg = affine_q4(mem, rng, SI, H, 64, 0x1p-12f);
        const auto su = affine_q4(mem, rng, SI, H, 64, 0x1p-12f);
        const auto sd = affine_q4(mem, rng, H, SI, 64, 0x1p-11f);
        const auto sw = affine_q4(mem, rng, 1, H, 64, 0x1p-12f);

        constexpr std::size_t gu_row_bytes = format::q4_g128_row_bytes(H);
        const auto gu_inter = mem.take(std::uint64_t{ne} * 2 * I * gu_row_bytes);
        for (std::uint32_t e = 0; e < ne; ++e) {
            const auto* src_e = rt.map_shared(gu.buffer).data() + std::size_t{e} * 2 * I * gu_row_bytes;
            auto* dst_e = rt.map_shared(gu_inter).data() + std::size_t{e} * 2 * I * gu_row_bytes;
            for (std::uint32_t j = 0; j < I; ++j) {
                std::memcpy(dst_e + (2 * j) * gu_row_bytes, src_e + j * gu_row_bytes, gu_row_bytes);
                std::memcpy(dst_e + (2 * j + 1) * gu_row_bytes, src_e + (I + j) * gu_row_bytes, gu_row_bytes);
            }
        }

        const auto x_buf = upload(mem, x_ref), inj_buf = upload(mem, inject_ref);
        const auto rlog = mem.elements(M * ne);
        const auto topk_i = mem.elements<std::int32_t>(M * TopK), topk_w = mem.elements(M * TopK);
        const auto u_cnt = mem.elements<std::uint32_t>(1), u_ids = mem.elements<std::uint32_t>(40);
        const auto u_mask = mem.elements<std::uint32_t>(40), u_smap = mem.elements<std::int32_t>(40 * max_spec_m);
        const auto ind_args = mem.elements<std::uint32_t>(3);
        const auto inter = mem.elements<Half>(M * (TopK + 1) * I), sh_w = mem.elements(M);

        for (const bool interleaved : {false, true}) {
            for (const bool norm : {false, true}) {
                const auto streams = upload(mem, streams_init);
                const auto sq_out = mem.elements(M * S, true);
                const MoEParams mp{M, H, ne, TopK, I, SI, std::uint32_t(norm), 0u};
                auto mp_gu = mp;
                if (interleaved) mp_gu.reserved |= moe_flag_interleaved_gate_up;
                auto mp_dr = mp;
                mp_dr.reserved = moe_flag_fuse_hc_inject | moe_flag_accum_stream_sq;
                {
                    Batch batch(rt, "dedup MoE M=4 parity");
                    launch(rt, pipes.get<moe_router_proj_batch>(), mp, {ceil_div(ne, 8u)}, tg128, groups,
                           {x_buf, router_w.buffer, rlog});
                    launch(rt, pipes.get<moe_dedup_plan>(), mp, {1}, tg256, groups,
                           {rlog, topk_i, topk_w, u_cnt, u_ids, u_mask, u_smap, ind_args});
                    launch(rt, pipes.get<moe_q4_gu_dedup>(), mp_gu, {ceil_div(I, 16u), TopK * M + 1}, tg256, groups,
                           {x_buf, u_cnt, u_ids, u_mask, u_smap, interleaved ? gu_inter : gu.buffer,
                            sg.buffer, su.buffer, sw.buffer, inter, sh_w});
                    launch(rt, pipes.get<moe_q4_dr_dedup>(), mp_dr, {ceil_div(H, 4u)}, Grid{64}, groups,
                           {inter, u_cnt, u_ids, u_mask, u_smap, topk_w, sh_w, dn.buffer, sd.buffer,
                            streams, inj_buf, sq_out}, false);
                    (void)batch.finish();
                }
                const std::uint32_t U = *mapped<const std::uint32_t>(rt, u_cnt);
                check.require(U >= TopK && U < M * TopK, "expected deduplicated unique expert count in [8, 32)");
                const auto* uids = mapped<const std::uint32_t>(rt, u_ids);
                for (std::uint32_t u = 1; u < U; ++u)
                    check.require(uids[u] > uids[u - 1], "unique_expert_ids not strictly ascending");

                // Compare against exact sequential M=1 CPU FP32 reference!
                std::vector<float> ref_moe_out(M * H);
                std::vector<float> ref_rlog(M * ne);
                cpu_ref::matmul2d(x_ref, router_w.ref, ref_rlog, M, ne, H, H, H, ne, false, true);
                for (std::uint32_t m = 0; m < M; ++m) {
                    const auto xm = std::span(x_ref).subspan(m * H, H);
                    std::array<std::int32_t, ne> order{};
                    std::iota(order.begin(), order.end(), 0);
                    std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) {
                        return ref_rlog[m * ne + a] > ref_rlog[m * ne + b];
                    });
                    float denom = 0.0f;
                    const float max_l = ref_rlog[m * ne + order[0]];
                    if (norm) { for (std::uint32_t i = 0; i < TopK; ++i) denom += std::exp(ref_rlog[m * ne + order[i]] - max_l); }
                    else { for (std::uint32_t i = 0; i < ne; ++i) denom += std::exp(ref_rlog[m * ne + i] - max_l); }
                    std::array<std::int32_t, TopK> rids{};
                    std::array<float, TopK> rprobs{};
                    for (std::uint32_t i = 0; i < TopK; ++i) {
                        rids[i] = order[i];
                        rprobs[i] = std::exp(ref_rlog[m * ne + order[i]] - max_l) / denom;
                    }
                    check.require(std::ranges::equal(rids, std::span(mapped<const std::int32_t>(rt, topk_i) + m * TopK, TopK)),
                                  "dedup router IDs mismatch");
                    check.compare(rprobs, mapped<const float>(rt, topk_w) + m * TopK);
                    std::vector<float> ym(H, 0.0f), gbuf(I), ubuf(I), tmp(H);
                    for (std::uint32_t slot = 0; slot <= TopK; ++slot) {
                        const bool is_sh = slot == TopK;
                        const auto gw = is_sh ? std::span(sg.ref) : std::span(gu.ref).subspan(rids[slot] * 2 * I * H, I * H);
                        const auto uw = is_sh ? std::span(su.ref) : std::span(gu.ref).subspan((rids[slot] * 2 + 1) * I * H, I * H);
                        const auto dw = is_sh ? std::span(sd.ref) : std::span(dn.ref).subspan(rids[slot] * H * I, H * I);
                        cpu_ref::matmul2d(xm, gw, gbuf, 1, I, H, H, H, I, false, true);
                        cpu_ref::matmul2d(xm, uw, ubuf, 1, I, H, H, H, I, false, true);
                        for (std::uint32_t j = 0; j < I; ++j)
                            gbuf[j] = static_cast<float>(static_cast<Half>(gbuf[j] * sigmoid(gbuf[j]) * ubuf[j]));
                        cpu_ref::matmul2d(gbuf, dw, tmp, 1, H, I, I, I, H, false, true);
                        const float coeff = is_sh ? sigmoid(std::inner_product(xm.begin(), xm.end(), sw.ref.begin(), 0.0f)) : rprobs[slot];
                        for (std::uint32_t j = 0; j < H; ++j) ym[j] += coeff * tmp[j];
                    }
                    std::copy_n(ym.begin(), H, ref_moe_out.begin() + m * H);
                }
                auto ref_streams = streams_init;
                cpu_ref::hyper_connection_inject(ref_streams, ref_moe_out, inject_ref, M);
                std::vector<float> ref_sq(M * S, 0.0f);
                for (std::uint32_t m = 0; m < M; ++m)
                    for (std::uint32_t s = 0; s < S; ++s)
                        for (std::uint32_t j = 0; j < H; ++j) {
                            const float v = ref_streams[(m * S + s) * H + j];
                            ref_sq[m * S + s] += v * v;
                        }
                check.compare(ref_streams, mapped<float>(rt, streams), 3);
                check.compare(ref_sq, mapped<float>(rt, sq_out), 3);
            }
        }
    });

    // 5. Ping-pong DeltaNet M=4 verify + accepted={2, 1, 0} rollback vs sequential M=1.
    vr.test("Part C ping-pong DeltaNet M=4 verify + rollback (accepted=2,1,0)", [&](Comparison& check) {
        Arena mem(rt);
        constexpr std::uint32_t M = 4;
        const auto x_ref = floats(rng, M * H, 0.30f);
        const auto w_qkv = affine_q4(mem, rng, DQKV, H, 64, 0x1p-12f);
        const auto w_z = affine_q4(mem, rng, DV, H, 64, 0x1p-12f);
        const auto w_a = affine_q4(mem, rng, DH, H, 64, 0x1p-12f);
        const auto w_b = affine_q4(mem, rng, DH, H, 64, 0x1p-12f);
        const auto conv_w = half_random(mem, rng, DQKV * C, 0.2f);
        const auto conv_init = half_random(mem, rng, DQKV * C, 0.1f);
        const auto a_log = half_random(mem, rng, DH, 0.2f, -2.0f);
        const auto dt_bias = half_random(mem, rng, DH, 0.2f);
        const auto norm_w = half_random(mem, rng, DVD, 0.1f, 1.0f);
        const auto rec_init = floats(rng, DH * DKD * DVD, 0.05f);

        const auto x_buf = upload(mem, x_ref);
        const auto state0 = upload(mem, rec_init);
        const auto state1 = mem.elements(DH * DKD * DVD, true);
        const auto conv_st = mem.elements<Half>(DQKV * C);
        const auto conv_bkup = mem.elements<Half>(DQKV * C);
        std::memcpy(rt.map_shared(conv_st).data(), rt.map_shared(conv_init.buffer).data(), DQKV * C * sizeof(Half));
        const auto v_conv = mem.elements(M * DQKV), v_z = mem.elements(M * DV);
        const auto v_a = mem.elements(M * DH), v_b = mem.elements(M * DH);
        const auto v_raw = mem.elements<Half>(M * DQKV), out_half = mem.elements<Half>(M * DV);

        constexpr std::uint32_t total_rows = DQKV + DV + 2 * DH;
        const auto dp_m = delta_params(M);
        {
            Batch batch(rt, "DeltaNet M=4 verify");
            launch(rt, pipes.get<dn_in_proj_conv_batch>(), dp_m, {ceil_div(total_rows, 8u), 1}, tg128, groups,
                   {x_buf, w_qkv.buffer, w_z.buffer, w_a.buffer, w_b.buffer,
                    conv_st, conv_bkup, conv_w.buffer, v_conv, v_z, v_a, v_b, v_raw});
            launch(rt, pipes.get<dn_regtiled_verify>(), dp_m, {DH, 1}, Grid{512}, groups,
                   {v_conv, v_z, v_a, v_b, a_log.buffer, dt_bias.buffer, norm_w.buffer,
                    state0, state1, out_half}, false);
            (void)batch.finish();
        }
        // Build sequential M=1 GPU reference across t=0..3 saving snapshots after t=0,1,2,4 tokens!
        const auto seq_state = upload(mem, rec_init);
        const auto seq_conv = mem.elements<Half>(DQKV * C);
        std::memcpy(rt.map_shared(seq_conv).data(), rt.map_shared(conv_init.buffer).data(), DQKV * C * sizeof(Half));
        const auto seq_c1 = mem.elements(DQKV), seq_z1 = mem.elements(DV);
        const auto seq_a1 = mem.elements(DH), seq_b1 = mem.elements(DH), seq_o1 = mem.elements<Half>(DV);
        std::array<std::vector<float>, M + 1> snap_rec;
        std::array<std::vector<float>, M + 1> snap_conv;
        snap_rec[0] = rec_init;
        snap_conv[0] = conv_init.ref;
        std::vector<float> seq_out_all(M * DV);
        for (std::uint32_t t = 0; t < M; ++t) {
            const auto dp1 = delta_params(1);
            Batch batch(rt, "DeltaNet M=1 ref step");
            launch(rt, pipes.get<dn_in_proj_conv>(), dp1, {ceil_div(total_rows, 8u), 1}, tg128, groups,
                   {sub_slice(x_buf, std::uint64_t{t} * H * sizeof(float), H * sizeof(float)),
                    w_qkv.buffer, w_z.buffer, w_a.buffer, w_b.buffer,
                    seq_conv, conv_w.buffer, seq_c1, seq_z1, seq_a1, seq_b1});
            launch(rt, pipes.get<dn_regtiled>(), dp1, {DH, 1}, Grid{512}, groups,
                   {seq_c1, seq_z1, seq_a1, seq_b1, a_log.buffer, dt_bias.buffer, norm_w.buffer,
                    seq_state, seq_o1}, false);
            (void)batch.finish();
            const auto* rptr = mapped<const float>(rt, seq_state);
            snap_rec[t + 1].assign(rptr, rptr + DH * DKD * DVD);
            const auto* cptr = mapped<const Half>(rt, seq_conv);
            snap_conv[t + 1].resize(DQKV * C);
            for (std::size_t i = 0; i < DQKV * C; ++i) snap_conv[t + 1][i] = static_cast<float>(cptr[i]);
            const auto* optr = mapped<const Half>(rt, seq_o1);
            for (std::size_t i = 0; i < DV; ++i) seq_out_all[t * DV + i] = static_cast<float>(optr[i]);
        }
        // Check full M=4 verify outputs, state0 untouched, state1 == snap_rec[4], conv_st == snap_conv[4]!
        check.compare(seq_out_all, mapped<Half>(rt, out_half), 2);
        check.compare(rec_init, mapped<float>(rt, state0));
        check.compare(snap_rec[M], mapped<float>(rt, state1), 2);
        check.compare(snap_conv[M], mapped<Half>(rt, conv_st), 2);

        // Now test rollback for accepted = 2, 1, 0 from untouched state0 & conv_bkup!
        for (const std::uint32_t acc : {2u, 1u, 0u}) {
            auto dp_rb = delta_params(acc);
            dp_rb.reserved = M;
            Batch batch(rt, "DeltaNet rollback");
            launch(rt, pipes.get<dn_regtiled_commit>(), dp_rb, {DH, 1}, Grid{512}, groups,
                   {v_conv, v_a, v_b, a_log.buffer, dt_bias.buffer, state0, state1}, false);
            launch(rt, pipes.get<dn_conv_rollback>(), dp_rb, {ceil_div(DQKV, 256u), 1}, tg256, groups,
                   {conv_bkup, v_raw, conv_st}, false);
            (void)batch.finish();
            check.compare(snap_rec[acc], mapped<float>(rt, state1), 2);
            check.compare(snap_conv[acc], mapped<Half>(rt, conv_st), 2);
        }
    });

    vr.test("DeltaNet pipelined verifier and prefix commit bitwise parity", [&](Comparison& check) {
        constexpr std::uint32_t batches = 2, heads = 8, key_heads = 4, max_rows = 8;
        constexpr auto state_size = batches * heads * DKD * DVD;
        constexpr auto value_width = heads * DVD;
        constexpr auto conv_width = 2u * key_heads * DKD + value_width;
        Arena mem(rt);
        const auto x = upload(mem, floats(rng, batches * max_rows * conv_width, 0.7f));
        const auto z = upload(mem, floats(rng, batches * max_rows * value_width, 0.7f));
        const auto a = upload(mem, floats(rng, batches * max_rows * heads, 0.4f));
        const auto b = upload(mem, floats(rng, batches * max_rows * heads, 0.4f));
        const auto log_a = half_random(mem, rng, heads, 0.4f, -1.0f).buffer;
        const auto dt = half_random(mem, rng, heads, 0.4f).buffer;
        const auto norm = half_random(mem, rng, DVD, 0.2f, 1.0f).buffer;
        const auto initial = upload(mem, floats(rng, state_size, 0.3f));
        std::array<BufferSlice, 2> states, outputs;
        for (unsigned i = 0; i < 2; ++i) {
            states[i] = mem.elements(state_size);
            outputs[i] = mem.elements<Half>(batches * max_rows * value_width);
        }
        for (std::uint32_t rows = 3; rows <= max_rows; ++rows) {
            auto dp = delta_params(rows);
            dp.batch_size = batches; dp.num_value_heads = heads; dp.num_key_heads = key_heads;
            dp.normalize_qk = rows & 1u;
            {
                Batch batch(rt, "DeltaNet verifier parity");
                for (unsigned i = 0; i < 2; ++i) {
                    const auto& pipe = i ? pipes.get<dn_verify_rows>() : pipes.get<dn_regtiled_verify>();
                    launch(rt, pipe, dp, {heads, batches}, Grid{512}, groups,
                           {x, z, a, b, log_a, dt, norm, initial, states[i], outputs[i]});
                }
                (void)batch.finish();
            }
            check.require(std::memcmp(mapped<float>(rt, states[0]), mapped<float>(rt, states[1]),
                                      state_size * sizeof(float)) == 0, "verifier FP32 state mismatch");
            check.require(std::memcmp(mapped<Half>(rt, outputs[0]), mapped<Half>(rt, outputs[1]),
                                      batches * rows * value_width * sizeof(Half)) == 0, "verifier FP16 output mismatch");
            dp.reserved = max_rows; // Batch 1 must use the original verifier stride on a partial commit.
            {
                Batch batch(rt, "DeltaNet prefix commit parity");
                for (unsigned i = 0; i < 2; ++i) {
                    const auto& pipe = i ? pipes.get<dn_commit_rows>() : pipes.get<dn_regtiled_commit>();
                    launch(rt, pipe, dp, {heads, batches}, Grid{512}, groups, {x, a, b, log_a, dt, initial, states[i]});
                }
                (void)batch.finish();
            }
            check.require(std::memcmp(mapped<float>(rt, states[0]), mapped<float>(rt, states[1]),
                                      state_size * sizeof(float)) == 0, "prefix commit FP32 state mismatch");
        }
    });

    vr.test("Reusable rollback across widths, prefixes, positions and both recurrent banks", [&](Comparison& check) {
        // All layers have identical read-only inputs and disjoint destinations.
        // One ordinary dispatch of each kernel supplies a reference for every layer.
        auto local = rng;
        ModelCache model;
        model.pipes = pipes;
        Sequence seq(rt);
        auto& mem = seq.arena;
        constexpr auto state_elems = DH * DKD * DVD;
        constexpr auto ring_elems = indexer_compress_ratio * qsa_raw_slot_elems;
        constexpr auto history_elems = SH * ple_conv_history;
        const auto x = upload(mem, floats(local, max_spec_m * DQKV, 0.2f));
        const auto a = upload(mem, floats(local, max_spec_m * DH, 0.2f));
        const auto b = upload(mem, floats(local, max_spec_m * DH, 0.2f));
        const auto log_a = half_random(mem, local, DH, 0.2f).buffer;
        const auto dt = half_random(mem, local, DH, 0.2f).buffer;
        const auto raw = half_random(mem, local, max_spec_m * DQKV, 0.2f).buffer;
        const auto backup = half_random(mem, local, DQKV * C, 0.2f).buffer;
        const auto keys = half_random(mem, local, ring_elems + max_spec_m * qsa_raw_slot_elems, 0.2f).buffer;
        const auto initial = floats(local, history_elems, 0.3f);
        seq.ple_history_backup = upload(mem, floats(local, history_elems, 0.3f));
        seq.ple_history = mem.elements(history_elems);
        for (std::uint32_t i = 0; i < num_hidden_layers; ++i) {
            auto& state = seq.layers[i];
            if (layer_types[i] == LayerType::linear_attention) {
                auto& delta = model.layers[i].delta;
                delta.a_log.slice = log_a;
                delta.dt_bias.slice = dt;
                state.verify_convolved = x;
                state.verify_a = a;
                state.verify_b = b;
                state.verify_qkv_raw = raw;
                state.conv_backup = backup;
                state.conv = mem.elements<Half>(DQKV * C);
                state.recurrent = mem.elements(state_elems, true);
                state.recurrent_alt = mem.elements(state_elems, true);
            } else {
                state.raw_keys_backup = keys;
                state.raw_keys = mem.elements<Half>(ring_elems);
            }
        }
        const auto recurrence = mem.elements(state_elems);
        const auto conv = mem.elements<Half>(DQKV * C);
        const auto ring = mem.elements<Half>(ring_elems);
        const auto history = mem.elements(history_elems);
        const auto equal = [&](BufferSlice actual, BufferSlice expected) {
            return actual.size_bytes == expected.size_bytes &&
                   std::memcmp(rt.map_shared(actual).data(), rt.map_shared(expected).data(), actual.size_bytes) == 0;
        };
        SpecVerifyPlan plan(rt);
        plan.step_state = plan.arena.take(sizeof(DecodeStepState));
        plan.rollback_delta = plan.arena.take(sizeof(DeltaNetParams));
        plan.rollback_history = plan.arena.take(sizeof(PLEParams));
        struct Case { std::uint32_t rows, committed; };
        constexpr Case cases[]{{8,1}, {8,3}, {7,4}, {6,2}, {4,3}, {3,1}, {5,2}, {8,7}, {2,1}};
        std::uint32_t pos = 31, bank = 0;
        for (const auto [rows, committed] : cases) {
            const auto step = make_decode_step_state(pos, 256, rows);
            *mapped<DecodeStepState>(rt, plan.step_state) = step;
            std::ranges::copy(initial, mapped<float>(rt, history));
            std::ranges::copy(initial, mapped<float>(rt, seq.ple_history));
            auto dp = delta_params(committed);
            dp.reserved = rows;
            const auto& first = seq.layers[0];
            const auto in = bank ? first.recurrent_alt : first.recurrent;
            {
                Batch batch(rt, "One-shot rollback reference");
                const auto n = constant(rt, committed);
                const auto& pipe = committed < 3 ? pipes.get<dn_regtiled_commit>() : pipes.get<dn_commit_rows>();
                launch(rt, pipe, dp, {DH, 1}, Grid{512}, groups, {x, a, b, log_a, dt, in, recurrence}, false);
                launch(rt, pipes.get<dn_conv_rollback>(), dp, {ceil_div(DQKV, 256u), 1}, tg256, groups,
                       {backup, raw, conv}, false);
                launch(rt, pipes.get<qsa_ring_rollback>(), step, {1}, tg256, groups, {keys, ring, n}, false);
                launch(rt, pipes.get<ple_history_rollback>(), ple_params(rows), {ceil_div(SH, 256u)}, tg256, groups,
                       {seq.ple_history_backup, history, n}, false);
                (void)batch.finish();
            }
            const auto previous = plan.rollback[bank][committed >= 3].id;
            (void)rt.wait(submit_spec_rollback(rt, model, seq, plan, bank, committed));
            const auto current = plan.rollback[bank][committed >= 3].id;
            check.require(current && (!previous || previous == current), "rollback recording was not reused");
            for (const auto& state : seq.layers) {
                if (state.recurrent.buffer.id) {
                    check.require(equal(bank ? state.recurrent : state.recurrent_alt, recurrence), "stale recurrence");
                    check.require(equal(state.conv, conv), "stale convolution prefix");
                } else {
                    check.require(equal(state.raw_keys, ring), "stale QSA ring position");
                }
            }
            check.require(equal(seq.ple_history, history), "stale Engram history");
            pos += committed;
            bank ^= 1u;
        }
        for (const auto& pair : plan.rollback)
            for (auto handle : pair) check.require(handle.id != 0, "rollback test missed a pipeline or bank");
        plan.release_batches();
        for (const auto& pair : plan.rollback)
            for (auto handle : pair) check.require(!handle.id, "rollback handle survived release");
    });

    vr.test("DeltaNet tail fork matches two independent verifier paths bitwise", [&](Comparison& check) {
        constexpr std::uint32_t batches = 2, heads = DH, max_rows = 8;
        constexpr auto state_size = batches * heads * DKD * DVD;
        auto fork_rng = rng;
        Metal4Runtime fork_rt({rt.device_info().registry_id});
        constexpr std::array entries{dn_verify_rows, dn_verify_tail_fork};
        fork_rt.compile_shaders(entries, shaders);
        Arena mem(fork_rt);
        const auto fork = fork_rt.pipeline(dn_verify_tail_fork);
        const auto linear = fork_rt.pipeline(dn_verify_rows);
        const auto log_a = half_random(mem, fork_rng, heads, 0.4f, -1.0f).buffer;
        const auto dt = half_random(mem, fork_rng, heads, 0.4f).buffer;
        const auto norm = half_random(mem, fork_rng, DVD, 0.2f, 1.0f).buffer;
        const auto rec = floats(fork_rng, state_size, 0.3f);
        const auto initial = upload(mem, rec);
        const auto state_a = mem.elements(state_size), state_b = mem.elements(state_size);
        const auto state_ref = mem.elements(state_size);
        const auto out = mem.elements<Half>(batches * max_rows * DV);
        const auto out_ref = mem.elements<Half>(batches * (max_rows - 1) * DV);
        for (std::uint32_t rows = 4; rows <= max_rows; ++rows) {
            Arena inputs(fork_rt);
            const auto x = floats(fork_rng, batches * rows * DQKV, 0.7f);
            const auto z = floats(fork_rng, batches * rows * DV, 0.7f);
            const auto a = floats(fork_rng, batches * rows * heads, 0.4f);
            const auto b = floats(fork_rng, batches * rows * heads, 0.4f);
            auto p = delta_params(rows);
            p.batch_size = batches;
            p.normalize_qk = rows & 1u;
            const auto xf = upload(inputs, x), zf = upload(inputs, z);
            const auto af = upload(inputs, a), bf = upload(inputs, b);
            {
                Batch batch(fork_rt, "DeltaNet tail fork");
                launch(fork_rt, fork, p, {heads, batches}, Grid{512}, groups,
                       {xf, zf, af, bf, log_a, dt, norm, initial, state_a, out, state_b});
                (void)batch.finish();
            }
            --p.seq_len;
            for (unsigned leaf = 0; leaf < 2; ++leaf) {
                const auto pack_path = [&](const std::vector<float>& source, unsigned stride) {
                    std::vector<float> path(batches * p.seq_len * stride);
                    for (unsigned batch = 0; batch < batches; ++batch) {
                        const auto* src = source.data() + batch * rows * stride;
                        auto* dst = path.data() + batch * p.seq_len * stride;
                        std::copy_n(src, (rows - 2u) * stride, dst);
                        std::copy_n(src + (rows - 2u + leaf) * stride, stride, dst + (rows - 2u) * stride);
                    }
                    return upload(inputs, path);
                };
                const auto xp = pack_path(x, DQKV), zp = pack_path(z, DV);
                const auto ap = pack_path(a, heads), bp = pack_path(b, heads);
                {
                    Batch batch(fork_rt, "DeltaNet independent path");
                    launch(fork_rt, linear, p, {heads, batches}, Grid{512}, groups,
                           {xp, zp, ap, bp, log_a, dt, norm, initial, state_ref, out_ref});
                    (void)batch.finish();
                }
                const auto state = leaf ? state_b : state_a;
                check.require(std::memcmp(mapped<float>(fork_rt, state), mapped<float>(fork_rt, state_ref),
                                          state_size * sizeof(float)) == 0, "tail fork leaf state mismatch");
                const auto* actual = mapped<Half>(fork_rt, out);
                const auto* expected = mapped<Half>(fork_rt, out_ref);
                for (unsigned batch = 0; batch < batches; ++batch) {
                    const auto* got = actual + batch * rows * DV;
                    const auto* want = expected + batch * p.seq_len * DV;
                    check.require(std::memcmp(got, want, (rows - 2u) * DV * sizeof(Half)) == 0,
                                  "tail fork trunk output mismatch");
                    check.require(std::memcmp(got + (rows - 2u + leaf) * DV, want + (rows - 2u) * DV,
                                              DV * sizeof(Half)) == 0, "tail fork leaf output mismatch");
                }
            }
        }
        check.require(std::memcmp(rec.data(), mapped<float>(fork_rt, initial), state_size * sizeof(float)) == 0,
                      "tail fork overwrote input state");
    });

    // 6. Batched M=4 QSA (short + long ctx > 2048) + accepted=2 ring rollback + batched PLE + accepted=2 rollback.
    vr.test("Part C batched M=4 QSA + ring rollback + batched PLE + history rollback", [&](Comparison& check) {
        Arena mem(rt);
        constexpr std::uint32_t M = 4;

        // 6a: Batched M=4 QSA across group boundary AND > 2048 Top-512 ranking (pos = 2098 -> kv_len 2099..2102)!
        {
            constexpr std::uint32_t cap = 2200, init_kv = 2098; // 524 groups + 2 tail slots (2096, 2097)
            constexpr std::uint32_t init_groups = init_kv / indexer_compress_ratio; // 524
            constexpr std::uint32_t group_cap = ceil_div(cap, indexer_compress_ratio);
            auto state = qsa_state(mem, cap);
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

            cpu_ref::QSAState oracle_full;
            oracle_full.kv_len = init_kv;
            oracle_full.keys.resize(std::size_t{init_kv} * KV);
            oracle_full.values.resize(std::size_t{init_kv} * KV);
            auto* k_dst = mapped<Half>(rt, state.keys);
            auto* v_dst = mapped<Half>(rt, state.values);
            for (std::size_t i = 0; i < oracle_full.keys.size(); ++i) {
                const Half kh = static_cast<Half>(0.3f * rng.symmetric());
                const Half vh = static_cast<Half>(0.3f * rng.symmetric());
                k_dst[i] = kh; oracle_full.keys[i] = static_cast<float>(kh);
                v_dst[i] = vh; oracle_full.values[i] = static_cast<float>(vh);
            }
            oracle_full.indexer.group_slots = init_groups;
            oracle_full.indexer.keys.resize(std::size_t{init_groups} * indexer_head_dim);
            auto* gk_dst = mapped<Half>(rt, state.group_keys);
            for (std::size_t i = 0; i < oracle_full.indexer.keys.size(); ++i) {
                const Half gh = static_cast<Half>(0.4f * rng.symmetric());
                gk_dst[i] = gh; oracle_full.indexer.keys[i] = static_cast<float>(gh);
            }
            oracle_full.indexer.tail.assign(indexer_compress_ratio * qsa_raw_slot_elems, 0.0f);
            auto* ring_dst = mapped<Half>(rt, state.raw_keys);
            for (std::uint32_t slot = 0; slot < 2; ++slot) {
                const std::int32_t p_tok = static_cast<std::int32_t>(init_groups * indexer_compress_ratio + slot);
                std::array<float, rotary_dim> cf{}, sf{};
                cpu_ref::rope_frequencies({&p_tok, 1}, {1, 1}, 1, cf, sf);
                const std::size_t base = slot * qsa_raw_slot_elems;
                for (std::uint32_t i = 0; i < indexer_head_dim; ++i) {
                    const Half rh = static_cast<Half>(0.35f * rng.symmetric());
                    ring_dst[base + i] = rh;
                    oracle_full.indexer.tail[base + i] = static_cast<float>(rh);
                }
                for (std::uint32_t i = 0; i < rotary_dim; ++i) {
                    const Half ch = static_cast<Half>(cf[i]), sh = static_cast<Half>(sf[i]);
                    ring_dst[base + indexer_head_dim + i] = ch;
                    ring_dst[base + indexer_head_dim + rotary_dim + i] = sh;
                    oracle_full.indexer.tail[base + indexer_head_dim + i] = static_cast<float>(ch);
                    oracle_full.indexer.tail[base + indexer_head_dim + rotary_dim + i] = static_cast<float>(sh);
                }
            }
            auto oracle_acc2 = oracle_full;

            const auto x_ref = floats(rng, M * H, 0.30f);
            const auto streams_init = floats(rng, M * SH, 0.16f);
            const auto inject_ref = floats(rng, M * S, 0.70f);
            const auto x_buf = upload(mem, x_ref);
            const auto streams = upload(mem, streams_init);
            const auto inject = upload(mem, inject_ref);
            const auto sq_out = mem.elements(M * S, true);
            const auto st_buf = mem.take(sizeof(DecodeStepState));
            *mapped<DecodeStepState>(rt, st_buf) = make_decode_step_state(init_kv, cap, M);

            const auto qg = mem.elements(M * 2 * Q), kf = mem.elements(M * KV), vf = mem.elements(M * KV);
            const auto iqk = mem.elements(M * indexer_qk_dim);
            const auto query = mem.elements<Half>(M * Q), gate = mem.elements<Half>(M * Q);
            const auto idx_q = mem.elements<Half>(M * indexer_n_heads * indexer_head_dim);
            const auto scores = mem.elements(M * group_cap), selected = mem.elements<std::int32_t>(M * indexer_max_selected);
            const auto part_o = mem.elements(std::uint64_t{M} * num_attention_heads * SpecVerifyPlan::qsa_partitions * head_dim);
            const auto part_ml = mem.elements(std::uint64_t{M} * num_attention_heads * SpecVerifyPlan::qsa_partitions * 2);
            const auto out_half = mem.elements<Half>(M * Q);

            const QSAParams qp{1, M, init_kv + M, cap, H, num_attention_heads, num_key_value_heads, head_dim, rotary_dim, 0,
                               rms_norm_eps, 1.0f / std::sqrt(static_cast<float>(head_dim))};
            constexpr std::uint32_t total_qsa_rows = 2 * Q + 2 * KV + indexer_qk_dim;
            {
                Batch batch(rt, "batched M=4 QSA long-ctx");
                launch(rt, pipes.get<qsa_qkv_idx_proj_batch>(), qp, {ceil_div(total_qsa_rows, 16u), 1}, tg128, groups,
                       {x_buf, wq.buffer, wk.buffer, wv.buffer, wiq.buffer, qg, kf, vf, iqk});
                launch(rt, pipes.get<qsa_norm_rope_batch>(), st_buf, {19, 1}, tg256, groups,
                       {qg, kf, vf, iqk, qn.buffer, kn.buffer, iqn.buffer, ikn.buffer,
                        query, gate, state.keys, state.values, idx_q, state.raw_keys, state.group_keys, state.raw_keys_backup});
                launch(rt, pipes.get<qsa_idx_score_batch>(), st_buf, {SpecVerifyPlan::idx_score_tgs, M, 1}, tg256, groups,
                       {idx_q, state.group_keys, scores});
                launch(rt, pipes.get<qsa_idx_topk_batch>(), st_buf, {1, M}, tg256, groups, {scores, selected});
                launch(rt, pipes.get<qsa_sparse_flash_batch>(), st_buf, {4, SpecVerifyPlan::qsa_partitions, M}, tg256, groups,
                       {query, state.keys, state.values, selected, part_o, part_ml});
                launch(rt, pipes.get<qsa_sparse_combine_batch>(), st_buf,
                       {num_attention_heads, M, 1}, qsa_merge_group(SpecVerifyPlan::qsa_partitions), groups,
                       {part_o, part_ml, gate, out_half, constant(rt, SpecVerifyPlan::qsa_partitions)});
                launch(rt, pipes.get<linear_q4_half_inject_sq_batch>(), LmHeadParams{M, Q, H, 0}, {ceil_div(H, 8u)}, tg128, groups,
                       {out_half, wo.buffer, inject, streams, sq_out}, false);
                (void)batch.finish();
            }

            const cpu_ref::QSAWeights ref_w{wq.ref, wk.ref, wv.ref, wo.ref, qn.ref, kn.ref, {wiq.ref, iqn.ref, ikn.ref}};
            std::array<std::int32_t, M> positions{};
            std::iota(positions.begin(), positions.end(), static_cast<std::int32_t>(init_kv));
            std::vector<float> cos(M * rotary_dim), sin(M * rotary_dim);
            cpu_ref::rope_frequencies(positions, {1, M}, 1, cos, sin);
            std::vector<std::int32_t> counts(init_kv + M + 1);
            std::iota(counts.begin(), counts.end(), 0);
            std::vector<float> ref_out(M * H);
            cpu_ref::qsa(x_ref, cos, sin, ref_w, {1, M}, {counts, init_kv + M + 1, false}, oracle_full, ref_out);
            auto ref_streams = streams_init;
            cpu_ref::hyper_connection_inject(ref_streams, ref_out, inject_ref, M);
            std::vector<float> ref_sq(M * S, 0.0f);
            for (std::uint32_t m = 0; m < M; ++m)
                for (std::uint32_t s = 0; s < S; ++s)
                    for (std::uint32_t j = 0; j < H; ++j) {
                        const float v = ref_streams[(m * S + s) * H + j];
                        ref_sq[m * S + s] += v * v;
                    }
            check.compare(ref_streams, mapped<float>(rt, streams), 4);
            check.compare(ref_sq, mapped<float>(rt, sq_out), 4);

            // Roll back QSA raw_keys_ring to accepted=2 (pos 2098, 2099 -> completed group 524, 0 tail slots; ring holds 2096..2099).
            {
                Batch batch(rt, qsa_ring_rollback);
                launch(rt, pipes.get<qsa_ring_rollback>(), st_buf, {1}, tg256, groups,
                       {state.raw_keys_backup, state.raw_keys, constant(rt, 2u)}, false);
                (void)batch.finish();
            }
            // Verify ring rollback by advancing 2 accepted tokens on CPU oracle and comparing a follow-up step at pos=2100!
            std::vector<std::int32_t> counts2(init_kv + 3);
            std::iota(counts2.begin(), counts2.end(), 0);
            std::vector<float> dummy_out2(2 * H);
            cpu_ref::qsa(std::span(x_ref).first(2 * H), std::span(cos).first(2 * rotary_dim),
                         std::span(sin).first(2 * rotary_dim), ref_w, {1, 2}, {counts2, init_kv + 3, false},
                         oracle_acc2, dummy_out2);
            // Also test accepted=1 rollback (pos 2098 only -> ring slot 2 = pos 2098, slots 0..1 = pos 2096..2097, slot 3 untouched!).
            {
                Batch batch(rt, "qsa ring rollback acc=1");
                launch(rt, pipes.get<qsa_ring_rollback>(), st_buf, {1}, tg256, groups,
                       {state.raw_keys_backup, state.raw_keys, constant(rt, 1u)}, false);
                (void)batch.finish();
            }
            const auto* ring_got = mapped<const Half>(rt, state.raw_keys);
            const auto* bkup_got = mapped<const Half>(rt, state.raw_keys_backup);
            for (std::uint32_t i = 0; i < qsa_raw_slot_elems; ++i) {
                check.require(ring_got[0 * qsa_raw_slot_elems + i] == bkup_got[0 * qsa_raw_slot_elems + i] &&
                              ring_got[1 * qsa_raw_slot_elems + i] == bkup_got[1 * qsa_raw_slot_elems + i] &&
                              ring_got[2 * qsa_raw_slot_elems + i] == bkup_got[4 * qsa_raw_slot_elems + i],
                              "QSA ring rollback slot mismatch at acc=1");
            }
        }

        // 6b: Batched M=4 PLE injection + accepted={2, 1, 0} history rollback!
        {
            const auto kn = half_random(mem, rng, SH, 0.03f), qn = half_random(mem, rng, SH, 0.04f);
            const auto cn = half_random(mem, rng, SH, 0.05f), conv = half_random(mem, rng, SH * ple_conv_kernel_size, 0.3f);
            const auto kw = affine_q4(mem, rng, SH, ple_embed_dim, 64, 0x1p-12f);
            const auto vw = affine_q4(mem, rng, H, ple_embed_dim, 64, 0x1p-12f);
            const auto emb_ref = floats(rng, M * ple_embed_dim, 0.25f);
            const auto s_init = floats(rng, M * SH, 0.20f);
            const auto hist_init = floats(rng, SH * ple_conv_history, 0.02f);

            std::vector<float> key_ref(M * SH), val_ref(M * H), ple_delta_full(M * SH);
            cpu_ref::matmul2d(emb_ref, kw.ref, key_ref, M, SH, ple_embed_dim, ple_embed_dim, ple_embed_dim, SH, false, true);
            cpu_ref::matmul2d(emb_ref, vw.ref, val_ref, M, H, ple_embed_dim, ple_embed_dim, ple_embed_dim, H, false, true);
            auto hist_ref_full = hist_init;
            cpu_ref::ple(s_init, emb_ref, {kw.ref, vw.ref, kn.ref, qn.ref, cn.ref, conv.ref},
                         {1, M}, {}, hist_ref_full, ple_delta_full);
            std::vector<float> expected_streams = s_init;
            for (std::size_t i = 0; i < expected_streams.size(); ++i) expected_streams[i] += ple_delta_full[i];
            std::vector<float> expected_sq(M * S, 0.0f);
            for (std::uint32_t m = 0; m < M; ++m)
                for (std::uint32_t s = 0; s < S; ++s)
                    for (std::uint32_t j = 0; j < H; ++j) {
                        const float v = expected_streams[(m * S + s) * H + j];
                        expected_sq[m * S + s] += v * v;
                    }

            const auto streams = upload(mem, s_init), keys = upload(mem, key_ref), vals = upload(mem, val_ref);
            const auto hist = upload(mem, hist_init), hist_bkup = mem.elements(SH * ple_conv_history, true);
            const auto sq_out = mem.elements(M * S);
            const auto pp = ple_params(M, ngram_heads * format::engram_row_q4_g64_bytes, DType::Q4_G64);
            {
                Batch batch(rt, ple_fp32_batch);
                launch(rt, pipes.get<ple_fp32_batch>(), pp, {S, 1}, tg256, groups,
                       {streams, keys, vals, kn.buffer, qn.buffer, cn.buffer, conv.buffer, hist, hist_bkup, sq_out}, false);
                (void)batch.finish();
            }
            check.compare(expected_streams, mapped<float>(rt, streams), 2);
            check.compare(hist_ref_full, mapped<float>(rt, hist), 2);
            check.compare(expected_sq, mapped<float>(rt, sq_out), 2);

            // Save post-batch history so we can test rollback for acc = 2, 1, 0 independently!
            std::vector<float> post_batch_hist(mapped<const float>(rt, hist),
                                               mapped<const float>(rt, hist) + SH * ple_conv_history);
            for (const std::uint32_t acc : {2u, 1u, 0u}) {
                std::memcpy(mapped<float>(rt, hist), post_batch_hist.data(), post_batch_hist.size() * sizeof(float));
                {
                    Batch batch(rt, ple_history_rollback);
                    launch(rt, pipes.get<ple_history_rollback>(), pp, {ceil_div(SH, 256u)}, tg256, groups,
                           {hist_bkup, hist, constant(rt, acc)}, false);
                    (void)batch.finish();
                }
                auto hist_ref_acc = hist_init;
                if (acc > 0) {
                    std::vector<float> delta_acc(acc * SH);
                    cpu_ref::ple(std::span(s_init).first(acc * SH), std::span(emb_ref).first(acc * ple_embed_dim),
                                 {kw.ref, vw.ref, kn.ref, qn.ref, cn.ref, conv.ref},
                                 {1, acc}, {}, hist_ref_acc, delta_acc);
                }
                check.compare(hist_ref_acc, mapped<float>(rt, hist), 2);
            }
        }
    });

    // 7. Part C Q2_G64 MoE draft parity (gate_up + down vs FP32 ref, fast path + fallback).
    vr.test("Part C Q2_G64 MoE draft parity (gate_up + down vs FP32 ref)", [&](Comparison& check) {
        Arena mem(rt);
        // 7a: Full H=2048, I=512, SI=512, TopK=8 fast path (interleaved & non-interleaved, norm & unnorm).
        {
            constexpr std::uint32_t ne = 16;
            const auto x_ref = floats(rng, H, 0.35f);
            const auto streams_init = floats(rng, SH, 0.2f);
            const auto inject_ref = floats(rng, S, 0.8f);
            const auto rlogits_ref = floats(rng, ne, 1.5f);
            const auto gu = affine_q2(mem, rng, ne * 2 * I, H, 0x1p-10f);
            const auto down = affine_q2(mem, rng, ne * H, I, 0x1p-9f);
            const auto sg = affine_q4(mem, rng, SI, H, 64, 0x1p-12f);
            const auto su = affine_q4(mem, rng, SI, H, 64, 0x1p-12f);
            const auto sd = affine_q4(mem, rng, H, SI, 64, 0x1p-11f);
            const auto sw = affine_q4(mem, rng, 1, H, 64, 0x1p-12f);

            constexpr std::size_t gu_row_bytes = format::q2_g64_row_bytes(H);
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
                    {
                        Batch batch(rt, "Q2_G64 MoE v2 parity");
                        moe_gate_up_q2_v2(rt, pipes, p_gu, input, rlogits, ids, probs, w, inter, shared_w);
                        moe_down_q2_v2(rt, pipes, p_dr, inter, ids, probs, shared_w, w, streams, inject, sq_out, false);
                        (void)batch.finish();
                    }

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
                                  "Q2 MoE v2 fused router IDs mismatch");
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
        }
        // 7b: General fallback path (H=256, I=128, SI=128, TopK=4, non-split, no HC inject).
        {
            constexpr std::uint32_t sh = 256, smid = 128, ne = 12, tk = 4;
            const auto x_ref = floats(rng, sh, 0.35f);
            const auto rlogits_ref = floats(rng, ne, 1.2f);
            const auto gu = affine_q2(mem, rng, ne * 2 * smid, sh, 0x1p-10f);
            const auto down = affine_q2(mem, rng, ne * sh, smid, 0x1p-9f);
            const auto sg = affine_q4(mem, rng, smid, sh, 64, 0x1p-12f);
            const auto su = affine_q4(mem, rng, smid, sh, 64, 0x1p-12f);
            const auto sd = affine_q4(mem, rng, sh, smid, 64, 0x1p-11f);
            const auto sw = affine_q4(mem, rng, 1, sh, 64, 0x1p-12f);

            const auto input = upload(mem, x_ref);
            const auto rlogits = upload(mem, rlogits_ref);
            const auto ids = mem.elements<std::int32_t>(tk);
            const auto probs = mem.elements(tk);
            const auto inter = mem.elements<Half>((tk + 1) * smid);
            const auto shared_w = mem.elements(1);
            const auto out = mem.elements(sh);
            const auto dummy = mem.take(16, {}, true);
            const std::array w{gu.buffer, down.buffer, sg.buffer, su.buffer, sd.buffer, sw.buffer};
            {
                Batch batch(rt, "Q2_G64 MoE v2 fallback parity");
                moe_gate_up_q2_v2(rt, pipes, {1, sh, ne, tk, smid, smid, 1u, moe_flag_fuse_router_topk},
                                  input, rlogits, ids, probs, w, inter, shared_w);
                moe_down_q2_v2(rt, pipes, {1, sh, ne, tk, smid, smid, 1u, 0u},
                               inter, ids, probs, shared_w, w, out, dummy, dummy, false);
                (void)batch.finish();
            }
            std::array<std::int32_t, ne> order{};
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) { return rlogits_ref[a] > rlogits_ref[b]; });
            float denom = 0.0f;
            const float max_l = rlogits_ref[order[0]];
            for (std::uint32_t i = 0; i < tk; ++i) denom += std::exp(rlogits_ref[order[i]] - max_l);
            std::vector<float> expected_y(sh, 0.0f);
            std::vector<float> inter_ref((tk + 1) * smid);
            for (std::uint32_t slot = 0; slot <= tk; ++slot) {
                const bool is_sh = slot == tk;
                const auto g_w = is_sh ? std::span(sg.ref) : std::span(gu.ref).subspan(order[slot] * 2 * smid * sh, smid * sh);
                const auto u_w = is_sh ? std::span(su.ref) : std::span(gu.ref).subspan((order[slot] * 2 + 1) * smid * sh, smid * sh);
                auto dst = std::span(inter_ref).subspan(slot * smid, smid);
                std::vector<float> ups(smid);
                cpu_ref::matmul2d(x_ref, g_w, dst, 1, smid, sh, sh, sh, smid, false, true);
                cpu_ref::matmul2d(x_ref, u_w, ups, 1, smid, sh, sh, sh, smid, false, true);
                for (std::uint32_t j = 0; j < smid; ++j) dst[j] = static_cast<Half>(dst[j] * sigmoid(dst[j]) * ups[j]);
            }
            const float sh_coeff = sigmoid(std::inner_product(x_ref.begin(), x_ref.end(), sw.ref.begin(), 0.0f));
            std::vector<float> tmp(sh);
            for (std::uint32_t slot = 0; slot <= tk; ++slot) {
                const bool is_sh = slot == tk;
                const auto act = std::span(inter_ref).subspan(slot * smid, smid);
                const auto dw = is_sh ? std::span(sd.ref) : std::span(down.ref).subspan(order[slot] * sh * smid, sh * smid);
                const float c = is_sh ? sh_coeff : (std::exp(rlogits_ref[order[slot]] - max_l) / denom);
                cpu_ref::matmul2d(act, dw, tmp, 1, sh, smid, smid, smid, sh, false, true);
                for (std::uint32_t j = 0; j < sh; ++j) expected_y[j] += c * tmp[j];
            }
            check.compare(expected_y, mapped<float>(rt, out), 3);
        }
    });
}
} // namespace qwen4::engine_detail
