#pragma once
#include <span>
#include <vector>
namespace qwen4::verify_detail {
struct MoeReferenceWeights {
    std::span<const float> gu, down, sg, su, sd, sw;
};
void moe_reference_row(std::span<const float> x_row, std::span<const float> rlogits, const MoeReferenceWeights &w,
                       bool shared_first, std::vector<float> &y_out);
} // namespace qwen4::verify_detail
