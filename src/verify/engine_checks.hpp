#pragma once
#include "../engine_pipelines.hpp"
#include "comparison.hpp"
#include "fixtures.hpp"
#include <cmath>

namespace qwen4::engine_detail {
using verify_detail::VerifyRun;
inline float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

void verify_common(Metal4Runtime& rt, const PipelineCache& pipes, VerifyRun& vr, Random& rng);
void verify_q4_common(Metal4Runtime& rt, const PipelineCache& pipes, VerifyRun& vr, Random& rng);
void verify_linears_q3(Metal4Runtime& rt, VerifyRun& vr, Random& rng);
void verify_moe(Metal4Runtime& rt, VerifyRun& vr, Random& rng);
void verify_moe_q3(Metal4Runtime& rt, VerifyRun& vr, Random& rng);
void verify_moe_q4(Metal4Runtime& rt, const PipelineCache& pipes, VerifyRun& vr, Random& rng);
void verify_delta(Metal4Runtime& rt, const PipelineCache& pipes, VerifyRun& vr, Random& rng, bool fast_only = false);
void verify_ple(Metal4Runtime& rt, VerifyRun& vr, Random& rng, bool compact = false);
void verify_ple_affine(Metal4Runtime& rt, const PipelineCache& pipes, VerifyRun& vr, Random& rng, DType type);
void verify_qsa(Metal4Runtime& rt, const PipelineCache& pipes, VerifyRun& vr, Random& rng);
void verify_qsa_quant(Metal4Runtime& rt, const PipelineCache& pipes, VerifyRun& vr, Random& rng, DType dtype);
void verify_wave2c_fused(Metal4Runtime& rt, const PipelineCache& pipes, VerifyRun& vr, Random& rng);
void verify_part_c(Metal4Runtime& rt, const PipelineCache& pipes, VerifyRun& vr, Random& rng,
                   const ShaderCompileOptions& shaders);
void verify_part_d(Metal4Runtime& rt, const PipelineCache& pipes, VerifyRun& vr, Random& rng);
void verify_part_e(Metal4Runtime& rt, const PipelineCache& pipes, VerifyRun& vr, Random& rng);
} // namespace qwen4::engine_detail
