#pragma once
#include "../dflash_shape.hpp"
#include <array>
#include <vector>
namespace qwen4::verify_detail {
struct DFlashReference {
    // Non-owning references to the synthetic layer weights; caches persist across calls.
    const std::vector<float> &fc_w;
    const std::vector<float> &hidden_norm;
    const std::vector<float> &k_w;
    const std::vector<float> &v_w;
    const std::vector<float> &k_norm;
    const std::vector<float> &in_norm;
    const std::vector<float> &attn_kp;
    const std::vector<float> &attn_base;
    const std::vector<float> &q_w;
    const std::vector<float> &q_norm;
    const std::vector<float> &o_w;
    const std::vector<float> &post_norm;
    const std::vector<float> &mlp_kp;
    const std::vector<float> &mlp_base;
    const std::vector<float> &gate_w;
    const std::vector<float> &up_w;
    const std::vector<float> &dn_w;
    const std::vector<float> &out_norm_w;
    const std::vector<float> &hid_proj;
    std::array<std::vector<float>, dflash_shape::dflash2_num_layers> cpu_kc{}, cpu_vc{};
    void cpu_project_ctx(const std::vector<float> &taps, std::uint32_t C_cnt, std::uint32_t start_pos);
    void cpu_forward_5l(const std::vector<float> &taps, std::uint32_t C_cnt, std::uint32_t ctx_start,
                        const std::vector<float> &noise_in, std::uint32_t Llen, std::vector<float> &out_h,
                        std::vector<float> &out_proj);
};
} // namespace qwen4::verify_detail
