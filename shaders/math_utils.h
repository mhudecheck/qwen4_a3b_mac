#pragma once
#include <metal_stdlib>

namespace {
using namespace metal;
// The direct reciprocal and reflected paths round differently in FP32.
// Preserve the trained paths' normal-range rounding but always bound exp.
template <bool Reciprocal = false>
inline float qwen_sigmoid(float x) {
    if (Reciprocal && x >= -80.0f) return 1.0f / (1.0f + exp(-x));
    const float t = exp(-abs(x));
    return (x < 0.0f ? t : 1.0f) / (1.0f + t);
}
} // namespace
