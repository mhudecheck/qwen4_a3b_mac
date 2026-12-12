// Compare the actual attention inputs produced by the regular pack kernels
// and the direct HC epilogue. All tensors are synthetic. No model is loaded.
#include "engine_pipelines.hpp"
#include "hc_norm.hpp"
#include "verify/fixtures.hpp"
#include <bit>
#include <cmath>
#include <iostream>

using namespace qwen4::engine_detail;
using namespace qwen4::verify_detail;

int main(int argc, char** argv) try {
    const std::string_view mode_arg = argc > 1 ? argv[1] : "--verify";
    const bool stream = mode_arg == "--stream";
    const bool bench = stream || mode_arg == "--bench";
    if (!bench && mode_arg != "--verify") throw std::runtime_error("expected --verify, --bench or --stream");
    const uint64_t seed = argc > 2 ? std::stoull(argv[2]) : 20261211ull;
    const std::string_view variant = argc > 3 ? argv[3] : "direct";
    const bool coalesced = variant != "direct";
    const bool attention = variant == "direct" || variant == "both";
    const bool final = variant == "final";
    if (!attention && !final && variant != "mlp") throw std::runtime_error("expected direct, both, mlp or final");
    Metal4Runtime rt;
    const std::array entries{stream_sq_init, hc_pack_streams, hc_q4_down_fused_batch, hc_q4_up_repacked_batch,
                             hc_q4_up_attention, hc_q4_down_coalesced, dn_pack_verify_fragments, lm_head_pack_input};
    rt.compile_shaders(entries);
    Random rng{seed};
    Arena mem(rt);
    const auto streams = upload(mem, floats(rng, 8u * SH, .3f));
    const auto norm = half_random(mem, rng, SH, .05f);
    const auto packed_norm = mem.elements<Half>(SH);
    pack_hc_down_norm(mapped<const Half>(rt, norm.buffer), mapped<Half>(rt, packed_norm));
    const auto down = affine_q4(mem, rng, R, SH, 64, 0x1p-12f);
    const auto inject = affine_q4(mem, rng, S, SH, 64, 0x1p-12f);
    const auto up = affine_q4(mem, rng, SH, R, 64, 0x1p-11f);
    // Rotate across 32 distinct allocations, 72 MiB in total, in streaming mode.
    // All copies have identical content so both arms see exactly the same data.
    constexpr unsigned repeats = 32;
    const auto copies = [&](BufferSlice weight) {
        std::array<BufferSlice, repeats> buffers;
        buffers.fill(weight);
        if (stream) for (unsigned i = 1; i < repeats; ++i) {
            buffers[i] = mem.take(weight.size_bytes);
            std::memcpy(rt.map_shared(buffers[i]).data(), rt.map_shared(weight).data(), weight.size_bytes);
        }
        return buffers;
    };
    const auto down_w = copies(down.buffer), up_w = copies(up.buffer);
    const auto squares = mem.elements(8 * S);
    const auto scratch = mem.elements(8 * SH + 8 * S);
    const BufferSlice packed{scratch.buffer, 0, 8 * SH * sizeof(float)};
    const BufferSlice inverse{scratch.buffer, packed.size_bytes, 8 * S * sizeof(float)};
    const auto low = mem.elements(9 * R), gates = mem.elements(9 * S), mixed = mem.elements(9 * H), next = mem.elements(9 * S);
    const auto output = mem.elements(9 * H), taps = mem.elements(9 * H * 5);
    enum Output { Low, Gates, Next, Projection, Taps, Mixed, Count };
    const std::array out{low, gates, next, output, taps, mixed};
    const std::array cols{R, S, S, H, 5 * H, H};
    constexpr auto sentinel = -123.0f;
    for (uint rows = 2; rows <= 8; ++rows) for (bool qsa : {false, true}) {
        if (qsa && !attention) continue;
        const auto run = [&](bool trial, unsigned loops, unsigned tap = 0u) {
            const bool direct = trial && attention;
            const bool use_norm = trial && coalesced;
            HyperConnParams hp{rows, H, S, R, rms_norm_eps, unsigned(!final), {hc_flag_stream_sq_norm | hc_flag_repacked_mix_up, 0}};
            if (rows >= 6u) hp.reserved[0] |= hc_flag_packed_streams;
            auto attn = hp;
            if (qsa) attn.reserved[0] |= hc_flag_qsa_projection;
            attn.reserved[1] = tap;
            DeltaNetParams dp{};
            dp.seq_len = rows;
            dp.hidden_size = H;
            // The timed paths use the same scratch alias as the live verifier.
            // Parity checks also exercise disjoint output storage for guard tests.
            const auto destination = (loops > 1 || tap == 5) ? packed : output;
            Batch batch(rt, "HC direct");
            for (unsigned i = 0; i < loops; ++i) {
                if (rows >= 6u)
                    launch(rt, rt.pipeline(hc_pack_streams), hp, {S, rows}, tg256, groups, {streams, inverse, packed, squares});
                else
                    launch(rt, rt.pipeline(stream_sq_init), hp, {S, rows}, tg256, groups, {streams, squares});
                const auto sq = rows >= 6u ? inverse : squares;
                launch(rt, rt.pipeline(use_norm ? hc_q4_down_coalesced : hc_q4_down_fused_batch), hp,
                       {(R + (final ? 0u : S)) / 2, rows == 8 ? 2u : 1u}, tg128, groups,
                       {rows >= 6u ? packed : streams, use_norm ? packed_norm : norm.buffer,
                        sq, down_w[i], inject.buffer, low, gates});
                if (direct) {
                    launch(rt, rt.pipeline(hc_q4_up_attention), attn, {H / 16}, tg256, groups,
                           {streams, norm.buffer, sq, low, up_w[i], next, destination, taps});
                } else {
                    launch(rt, rt.pipeline(hc_q4_up_repacked_batch), hp, {H / 16}, tg256, groups,
                           {streams, norm.buffer, sq, low, up_w[i], next, mixed});
                    if (!attention) continue;
                    if (qsa)
                        launch(rt, rt.pipeline(lm_head_pack_input), LmHeadParams{rows, H, 0, 0}, {H / 4u, rows}, tg256, threads,
                               {mixed, destination});
                    else
                        launch(rt, rt.pipeline(dn_pack_verify_fragments), dp, {1, H / 8u}, {32}, groups, {mixed, destination});
                }
            }
            const auto gpu_ms = batch.finish().gpu_ms;
            if (!gpu_ms) throw std::runtime_error("missing GPU timestamps");
            return *gpu_ms * 1000 / loops;
        };
        std::array<std::vector<float>, Count> baseline;
        for (int mode = -1; mode <= (attention ? 5 : 0); ++mode) {
            for (unsigned i = 0; i < out.size(); ++i) std::fill_n(mapped<float>(rt, out[i]), 9 * cols[i], sentinel);
            run(mode >= 0, 1, mode < 0 ? 0 : mode);
            for (unsigned i = 0; i < out.size(); ++i) {
                const bool aliased = mode == 5 && i == Projection;
                const auto* actual = mapped<const float>(rt, aliased ? packed : out[i]);
                if (mode < 0) baseline[i].assign(actual, actual + 9 * cols[i]);
                for (uint j = 0; j < 9 * cols[i]; ++j) {
                    const uint row = j / cols[i];
                    bool live = row < ((i == Projection && !qsa) ? 8u : rows);
                    if (aliased && !live) continue; // the down input occupies the rest of this buffer
                    float expected = baseline[i][j];
                    if (i == Taps) {
                        live &= mode > 0 && (j / H) % 5u == unsigned(mode - 1);
                        if (live) expected = baseline[Mixed][row * H + j % H];
                    }
                    if (i == Mixed && mode >= 0 && attention) live = false;
                    if (i == Projection && !attention) live = false;
                    if ((i == Gates || i == Next) && final) live = false;
                    if (i == Next) expected = 0.0f;
                    if (!live) expected = sentinel;
                    if (!std::isfinite(actual[j]) || (live && actual[j] == sentinel) ||
                        std::bit_cast<uint>(actual[j]) != std::bit_cast<uint>(expected)) {
                        std::cerr << "Mismatch rows=" << rows << " qsa=" << qsa << " tap=" << mode
                                  << " tensor=" << i << " idx=" << j << " expected=" << expected
                                  << " actual=" << actual[j] << '\n';
                        return 1;
                    }
                }
            }
        }
        if (!bench) continue;
        constexpr unsigned rounds = 15, warmups = 3;
        std::array<std::array<double, rounds>, 2> times{};
        for (unsigned r = 0; r < rounds + warmups; ++r) for (unsigned j = 0; j < 2; ++j) {
            const auto mode = (r + j + seed) % 2;
            const double t = run(mode, repeats);
            if (r >= warmups) times[mode][r - warmups] = t;
        }
        for (auto& samples : times) std::ranges::sort(samples);
        std::cout << (stream ? "stream" : "warm") << ',' << seed << ',' << rows << ',' << (attention ? (qsa ? "qsa" : "delta") : variant) << ','
                  << times[0][rounds / 2] << ',' << times[1][rounds / 2] << std::endl;
    }
    std::cerr << "Bitwise parity including padding, taps and guards, seed " << seed << '\n';
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 2;
}
