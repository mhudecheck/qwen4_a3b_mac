#pragma once
#include "qwen4/engine.hpp"
namespace qwen4 {
namespace bench_detail {
std::uint64_t weight_bytes(SyntheticMode);
void print_memory(std::string_view, const metal4::Metal4Runtime&);
void print_memory(std::string_view, const Qwen4Engine&);
void prepare_micro(metal4::Metal4Runtime &, const EngineOptions &, std::uint64_t weight_bytes);
void bench_bandwidth(metal4::Metal4Runtime &);
void bench_expert_splits(metal4::Metal4Runtime &);
void run_microbench(const EngineOptions &, std::uint64_t, const std::filesystem::path &,
                    std::span<const engram::HeadRows>);
} // namespace bench_detail
} // namespace qwen4
