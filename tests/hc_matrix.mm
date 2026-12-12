// Isolated synthetic benchmark. Mode 0 uses the packed production mixer,
// 1 replaces down, 2 replaces up, and 3 replaces both. GPU time includes
// normalization, projection, and the final four-stream reduction.
#include "engine_pipelines.hpp"
#include "verify/fixtures.hpp"
#include <iostream>
#include <cmath>

using namespace qwen4::engine_detail;
using namespace qwen4::verify_detail;

int main(int argc, char** argv) try {
    Metal4Runtime rt;
    const std::array entries{stream_sq_init, hc_pack_streams, hc_q4_down_fused_batch, hc_q4_up_repacked_batch,
                             hc_matrix_down, hc_matrix_up};
    rt.compile_shaders(entries);
    Random rng{argc > 1 ? std::stoull(argv[1]) : 20261211ull};
    Arena mem(rt);
    const auto streams = upload(mem, floats(rng, 8u * SH, .3f));
    const auto norm = half_random(mem, rng, SH, .05f);
    const auto down = affine_q4(mem, rng, R, SH, 64, 0x1p-12f);
    const auto inject = affine_q4(mem, rng, S, SH, 64, 0x1p-12f);
    const auto up = affine_q4(mem, rng, SH, R, 64, 0x1p-11f);
    const auto squares = mem.elements(8*S), inverse = mem.elements(8*S), packed = mem.elements(8*SH);
    const auto low = mem.elements(9*R), gates = mem.elements(9*S), mixed = mem.elements(9*H), next = mem.elements(9*S);
    const std::array out{low,gates,mixed,next};
    const std::array cols{R,S,H,S};
    bool ok = true;
    for (uint rows : {6u,7u,8u}) for (uint inj : {0u,1u}) {
        const auto run = [&](unsigned mode, unsigned loops) {
            const bool dn_mat = mode & 1u, up_mat = mode & 2u;
            HyperConnParams hp{rows,H,S,R,rms_norm_eps,inj,{hc_flag_stream_sq_norm | hc_flag_repacked_mix_up,0}};
            if (!dn_mat) hp.reserved[0] |= hc_flag_packed_streams;
            const auto projections = R + inj * S;
            Batch batch(rt,"HC matrix");
            for (unsigned i = 0; i < loops; ++i) {
                if (dn_mat) {
                    launch(rt,rt.pipeline(stream_sq_init),hp,{S,rows},tg256,groups,{streams,squares});
                    launch(rt,rt.pipeline(hc_matrix_down),hp,{ceil_div(projections,8u)},Grid{512},groups,
                           {streams,norm.buffer,squares,down.buffer,inject.buffer,low,gates});
                } else {
                    launch(rt,rt.pipeline(hc_pack_streams),hp,{S,rows},tg256,groups,{streams,inverse,packed,squares});
                    launch(rt,rt.pipeline(hc_q4_down_fused_batch),hp,{projections/2,rows==8 ? 2u : 1u},tg128,groups,
                           {packed,norm.buffer,inverse,down.buffer,inject.buffer,low,gates});
                }
                launch(rt,rt.pipeline(up_mat ? hc_matrix_up : hc_q4_up_repacked_batch),hp,{H/16},tg256,groups,
                       {streams,norm.buffer,dn_mat ? squares : inverse,low,up.buffer,next,mixed});
            }
            const auto gpu_ms = batch.finish().gpu_ms;
            if (!gpu_ms) throw std::runtime_error("missing GPU timestamps");
            return *gpu_ms * 1000 / loops;
        };
        constexpr unsigned cases = 4;
        std::array<std::vector<float>,4> baseline;
        std::array<std::array<float,4>,cases> max_abs{};
        for (unsigned mode = 0; mode < cases; ++mode) {
            for (unsigned i = 0; i < 4; ++i) std::fill_n(mapped<float>(rt,out[i]),9*cols[i],-123.0f);
            run(mode,1);
            for (unsigned i = 0; i < 4; ++i) {
                const auto* actual = mapped<const float>(rt,out[i]);
                if (!mode) baseline[i].assign(actual,actual + 9*cols[i]);
                for (uint j = 0; j < 9*cols[i]; ++j) {
                    const auto e = std::abs(actual[j] - baseline[i][j]);
                    const bool guard = j >= rows*cols[i] || (!inj && (i == 1 || i == 3));
                    if (!std::isfinite(actual[j]) ||
                        (guard ? actual[j] != -123.f : (actual[j] == -123.f || e > 1e-4f))) ok = false;
                    max_abs[mode][i] = std::max(max_abs[mode][i],e);
                }
            }
        }
        constexpr unsigned rounds = 11, warmups = 3;
        std::array<std::array<double,rounds>,cases> times{};
        for (unsigned r = 0; r < rounds + warmups; ++r) for (unsigned j = 0; j < cases; ++j) {
            const auto mode = (r+j)%cases;
            const double t = run(mode,32);
            if (r >= warmups) times[mode][r-warmups] = t;
        }
        for (unsigned mode = 0; mode < cases; ++mode) {
            auto& v = times[mode];
            std::ranges::sort(v);
            std::cout << "M=" << rows << " inj=" << inj << " mode=" << mode << " us=" << v[rounds/2]
                      << " error low=" << max_abs[mode][0] << " injection=" << max_abs[mode][1]
                      << " mixed=" << max_abs[mode][2] << " next=" << max_abs[mode][3] << std::endl;
        }
    }
    if (!ok) std::cerr << "Nonfinite output, guard overwrite, missing write or parity mismatch\n";
    return ok ? 0 : 1;
} catch(const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 2;
}
