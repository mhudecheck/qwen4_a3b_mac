#include "bench_internal.hpp"
#include "../engram_lease.hpp"
#include "../verify/matmul_work.hpp"
#include <iostream>
namespace qwen4 {
namespace {
using namespace gpu_detail;
constexpr auto page_bytes_per_token = config::ngram_heads * format::engram_page_bytes;
using verify_detail::MatmulWork;
void bench_matmul(Metal4Runtime &rt, MatmulWork &w, std::string_view label) {
    constexpr unsigned warmups = 2, repeats = 4;
    double gpu = 0, wall = 0;
    unsigned gpu_samples = 0;
    for (unsigned i = 0; i < warmups + repeats; ++i) {
        const auto start = Clock::now();
        Batch batch(rt, label);
        w.encode();
        const auto timing = batch.finish();
        if (i < warmups)
            continue;
        wall += ms_since(start);
        if (timing.gpu_ms && *timing.gpu_ms > 0) {
            gpu += *timing.gpu_ms;
            ++gpu_samples;
        }
    }
    const auto dt = gpu_samples == repeats ? gpu / repeats : wall / repeats;
    const auto flops = 2.0 * w.m * w.n * w.k;
    const auto bytes =
        static_cast<double>(w.a.size_bytes + w.c.size_bytes +
                            (w.int4 ? std::uint64_t{w.n} * w.k / 2 + w.scales.size_bytes : w.b.size_bytes));
    std::cout << label << ' ' << w.m << 'x' << w.n << 'x' << w.k << " ms=" << dt
              << (gpu_samples == repeats ? " (GPU)" : " (wall)") << " TFLOP/s=" << flops / dt / 1e9
              << " effective_GB/s=" << bytes / dt / 1e6 << " FLOP/byte=" << flops / bytes << '\n';
}

void bench_overlap(Metal4Runtime &rt, MatmulWork &w, const std::filesystem::path &file,
                   std::span<const engram::HeadRows> rows, const engram::StreamerOptions &opts) {
    engram::EngramStreamer streamer(rt, file, opts);
    auto prefetch = [&](std::span<const engram::HeadRows> request) {
        auto ticket = streamer.prefetch(request);
        if (!ticket)
            throw std::runtime_error("no Engram slot for benchmark");
        return *ticket;
    };
    constexpr std::size_t sample = 16;
    const auto start = Clock::now();
    {
        TicketLease serial{&streamer, prefetch(rows.first(sample))};
        (void)streamer.wait(serial.ticket);
    }
    const auto serial_ms = ms_since(start);
    Batch batch(rt, "overlap independent MPP workload");
    w.encode();
    const auto dual = Clock::now();
    TicketLease lease{&streamer, prefetch(rows.subspan(sample, sample))};
    const auto gpu = batch.finish();
    const auto before_wait = Clock::now();
    (void)streamer.wait(lease.ticket);
    const auto stall = ms_since(before_wait);
    std::cout << "Engram " << (opts.no_cache ? "F_NOCACHE" : "buffered")
              << " pread_bytes=" << sample * page_bytes_per_token << " serial_ms=" << serial_ms
              << " overlap_wall_ms=" << ms_since(dual) << " residual_wait_ms=" << stall;
    if (gpu.gpu_ms)
        std::cout << " independent_gpu_ms=" << *gpu.gpu_ms;
    std::cout << '\n';
}

} // namespace
void bench_detail::run_microbench(const EngineOptions &opts, std::uint64_t weight_bytes,
                                  const std::filesystem::path &file, std::span<const engram::HeadRows> rows) {
    Metal4Runtime rt(opts.runtime);
    std::cout << "Metal device: " << rt.device_info().name
              << " recommended_working_set_bytes=" << rt.device_info().recommended_working_set_bytes << '\n';
    prepare_micro(rt, opts, weight_bytes);
    bench_bandwidth(rt);
    MatmulWork half(rt, 1024, 1024, 1024, false, 91, false);
    bench_matmul(rt, half, "MPP FP16");
    {
        MatmulWork larger(rt, 2048, 2048, 2048, false, 91, false);
        bench_matmul(rt, larger, "MPP FP16");
    }
    if (rt.device_info().supports_int4_tensor_views) {
        for (const auto size : {1024u, 2048u}) {
            MatmulWork quant(rt, size, size, size, true, 91, false);
            bench_matmul(rt, quant, "MPP FP16 x INT4");
        }
    } else {
        std::cout << "SKIP MPP INT4: SDK/device doesn't expose usable int4 tensor views\n";
    }
    bench_expert_splits(rt);
    bench_overlap(rt, half, file, rows, opts.engram);
    print_memory("microbench", rt);
}

} // namespace qwen4
