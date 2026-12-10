#pragma once
#include "qwen4/cpu_ref.hpp"

namespace qwen4::verify_detail {
// Oracle for the unpadded, single-sequence compression kernel fixture. Input
// projections come from the CPU, never the GPU under test. The storage boundary
// (half raw keys) precedes pooling; all arithmetic after it remains FP32.
struct IndexerCacheReference {
    void append(cpu_ref::In projected_qk, cpu_ref::In cos, cpu_ref::In sin, cpu_ref::In k_norm);
    std::vector<float> keys;

  private:
    std::vector<float> pending, first_cos, first_sin;
};
} // namespace qwen4::verify_detail
