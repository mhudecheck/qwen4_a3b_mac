#include "bench_internal.hpp"
#include <unistd.h>
#include <iomanip>
#include <iostream>
namespace qwen4 {
namespace {
struct TempEngram {
    std::filesystem::path dir, file;
    TempEngram() {
        auto s = (std::filesystem::temp_directory_path() / "qwen4-engram-XXXXXX").string();
        if (!mkdtemp(s.data()))
            throw std::runtime_error("cannot create Engram benchmark directory");
        dir = s;
        file = dir / "bench.engram";
    }
    ~TempEngram() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

std::vector<engram::HeadRows> hash_tokens(std::span<const TokenId> ids, std::uint64_t seed) {
    const auto primes = engram::build_prime_vocab_table().prime_sizes;
    const auto multipliers = engram::build_layer_multipliers(seed);
    std::vector<engram::HeadRows> result;
    for (std::size_t i = 0; i < ids.size(); ++i)
        result.push_back(engram::ngram_rows(engram::shift_ignore_eos(ids[i], ids.first(i)), primes, multipliers));
    return result;
}

} // namespace
void run_benchmarks(bool full_footprint, bool engram_nocache) {
    EngineOptions opts;
    opts.max_context_tokens = 64;
    opts.prefill_chunk_tokens = 8;
    opts.engram.tokens_per_slot = 16;
    opts.engram.no_cache = engram_nocache;
    const SyntheticMode mode = full_footprint ? SyntheticMode::full_footprint : SyntheticMode::dram_benchmark;
    const auto weight_bytes = bench_detail::weight_bytes(mode);
    std::cout << std::fixed << std::setprecision(3);
    TempEngram temp;
    std::vector<TokenId> ids(46);
    for (std::uint32_t i = 0; i < ids.size(); ++i)
        ids[i] = (i * 1931u + 1723u) % config::vocab_size;
    const auto rows = hash_tokens(ids, 0);
    // The second prefill starts with an empty history; materialize that working set too.
    auto materialized = rows;
    auto second = hash_tokens(std::span(ids).subspan(38, 8), 0);
    materialized.insert(materialized.end(), second.begin(), second.end());
    engram::generate_synthetic_engram(temp.file, 0, materialized);
    bench_detail::run_microbench(opts, weight_bytes, temp.file, std::span(rows).subspan(6));
    Qwen4Engine engine(opts);
    std::cout << "Loading " << weight_bytes << " synthetic weight bytes\n" << std::flush;
    engine.load_synthetic({mode, 0, temp.file});
    bench_detail::print_memory("full stack loaded", engine);
    const auto report = [](std::string_view label, const DecodeResult &r, std::uint32_t count) {
        std::cout << label << " new_tokens=" << count << " wall_ms=" << r.wall_ms
                  << " tokens/s=" << 1000 * count / r.wall_ms << " engram_encode_stall_ms=" << r.stats.engram_stall_ms;
        if (r.gpu_ms)
            std::cout << " gpu_ms=" << *r.gpu_ms;
        std::cout << '\n' << std::flush;
    };
    report("40-layer prefill M=4 (base, not MTP)", engine.prefill(std::span(ids).first(4)), 4);
    (void)engine.decode_step(ids[4]); // Warm caches; still use materialized pages.
    report("40-layer decode M=1", engine.decode_step(ids[5]), 1);
    std::cout << "SKIP MTP speculative verification: draft forward contract unavailable\n";
    report("40-layer prefill M=8", engine.prefill(std::span(ids).subspan(38, 8)), 8);
    bench_detail::print_memory("full stack benchmark", engine);
}

} // namespace qwen4
