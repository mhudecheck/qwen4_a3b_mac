#pragma once
#include "../gpu_support.hpp"
namespace qwen4::verify_detail {
using namespace gpu_detail;
std::vector<float> floats(Random &rng, std::size_t n, float amplitude);
struct HalfData {
    BufferSlice buffer;
    std::vector<float> ref;
};
HalfData half_random(Arena &arena, Random &rng, std::size_t count, float amplitude, float mean = 0.0f);
BufferSlice upload(Arena &mem, const std::vector<float> &v);
struct QuantData {
    BufferSlice buffer;
    std::vector<float> ref;
};
QuantData small_q4(Arena &mem, Random &rng, std::uint32_t rows, std::uint32_t k);
QuantData small_q3(Arena &mem, Random &rng, std::uint32_t rows, std::uint32_t k, float unit = 0x1p-9f);
QuantData affine_q4(Arena &mem, Random &rng, std::uint32_t rows, std::uint32_t k, std::uint32_t group = 64,
                    float unit = 0x1p-11f);
QuantData affine_q2(Arena &mem, Random &rng, std::uint32_t rows, std::uint32_t k, float unit = 0x1p-11f);
} // namespace qwen4::verify_detail
