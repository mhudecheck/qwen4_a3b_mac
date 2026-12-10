#include "moe_reference.hpp"
#include "qwen4/config.hpp"
#include "qwen4/cpu_ref.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>
namespace qwen4::verify_detail {
namespace {
using namespace config;
constexpr auto H = hidden_size, I = moe_intermediate_size, SI = shared_expert_intermediate_size,
               TopK = num_experts_per_tok;
using Half = _Float16;
float sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}
} // namespace
void moe_reference_row(std::span<const float> x_row, std::span<const float> rlogits, const MoeReferenceWeights &w,
                       bool shared_first, std::vector<float> &y_out) {
    std::vector<std::int32_t> order(rlogits.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) { return rlogits[a] > rlogits[b]; });
    const float max_l = rlogits[order[0]];
    float denom = 0.0f;
    for (std::uint32_t i = 0; i < TopK; ++i)
        denom += std::exp(rlogits[order[i]] - max_l);
    y_out.assign(H, 0.0f);
    std::vector<float> inter(I), tmp(H);
    for (std::uint32_t slot = 0; slot <= TopK; ++slot) {
        const bool is_sh = shared_first ? slot == 0 : slot == TopK;
        if (is_sh) {
            std::vector<float> gv(SI), uv(SI);
            cpu_ref::matmul2d(x_row, w.sg, gv, 1, SI, H, H, H, SI, false, true);
            cpu_ref::matmul2d(x_row, w.su, uv, 1, SI, H, H, H, SI, false, true);
            for (std::uint32_t j = 0; j < SI; ++j)
                inter[j] = static_cast<Half>(gv[j] * sigmoid(gv[j]) * uv[j]);
            const float sh_c = sigmoid(std::inner_product(x_row.begin(), x_row.end(), w.sw.begin(), 0.0f));
            cpu_ref::matmul2d(inter, w.sd, tmp, 1, H, SI, SI, SI, H, false, true);
            for (std::uint32_t j = 0; j < H; ++j)
                y_out[j] += sh_c * tmp[j];
        } else {
            const std::size_t e = static_cast<std::size_t>(order[shared_first ? slot - 1 : slot]);
            for (std::uint32_t j = 0; j < I; ++j) {
                const auto gw = std::span(w.gu).subspan((e * 2 * I + 2 * j) * H, H);
                const auto uw = std::span(w.gu).subspan((e * 2 * I + 2 * j + 1) * H, H);
                const float g = std::inner_product(x_row.begin(), x_row.end(), gw.begin(), 0.0f);
                const float u = std::inner_product(x_row.begin(), x_row.end(), uw.begin(), 0.0f);
                inter[j] = static_cast<Half>(g * sigmoid(g) * u);
            }
            const float c = std::exp(rlogits[order[shared_first ? slot - 1 : slot]] - max_l) / denom;
            const auto dw = std::span(w.down).subspan(e * H * I, H * I);
            cpu_ref::matmul2d(inter, dw, tmp, 1, H, I, I, I, H, false, true);
            for (std::uint32_t j = 0; j < H; ++j)
                y_out[j] += c * tmp[j];
        }
    }
}
} // namespace qwen4::verify_detail
