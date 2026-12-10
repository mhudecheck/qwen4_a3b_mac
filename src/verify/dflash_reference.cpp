#include "dflash_reference.hpp"
#include "qwen4/cpu_ref.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
namespace qwen4::verify_detail {
using namespace dflash_shape;
namespace {
constexpr auto H = config::hidden_size, kv_dim = dflash2_num_kv_heads * dflash2_head_dim;
float sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}
void cpu_qwen3_rmsnorm(const float *x, const std::vector<float> &w, float *out, std::uint32_t rows,
                       std::uint32_t width) {
    for (std::uint32_t r = 0; r < rows; ++r) {
        const float *xr = x + std::size_t{r} * width;
        float *yr = out + std::size_t{r} * width;
        double sq = 0.0;
        for (std::uint32_t i = 0; i < width; ++i)
            sq += double(xr[i]) * double(xr[i]);
        const float inv = 1.0f / std::sqrt(static_cast<float>(sq / double(width)) + 1e-6f);
        for (std::uint32_t i = 0; i < width; ++i)
            yr[i] = (xr[i] * inv) * w[i];
    }
}
void cpu_neox_rope_head(float *v, std::uint32_t pos) {
    constexpr std::uint32_t d = dflash2_head_dim, half_d = d / 2u;
    for (std::uint32_t i = 0; i < half_d; ++i) {
        const double freq = 1.0 / std::pow(1e7, double(2u * i) / double(d));
        const double ang = double(pos) * freq;
        const float c = static_cast<float>(std::cos(ang));
        const float s = static_cast<float>(std::sin(ang));
        const float a = v[i], b = v[i + half_d];
        v[i] = a * c - b * s;
        v[i + half_d] = b * c + a * s;
    }
}
void cpu_dynconv(const std::vector<float> &x, const std::vector<float> &dyn, const std::vector<float> &base,
                 const std::vector<float> *res, std::vector<float> &out, std::uint32_t Llen, std::uint32_t stage) {
    constexpr std::uint32_t gs = dflash2_conv_group_size, ng = H / gs;
    out.resize(std::size_t{Llen} * H);
    for (std::uint32_t t = 0; t < Llen; ++t) {
        const float *d0 = dyn.data() + (t * 4u + stage * 2u) * ng;
        const float *d1 = d0 + ng;
        const float *b0 = base.data() + (stage * 2u) * H;
        const float *b1 = b0 + H;
        for (std::uint32_t c = 0; c < H; ++c) {
            const std::uint32_t g = c / gs;
            float acc = (b0[c] + d0[g]) * x[t * H + c];
            if (t > 0u)
                acc += (b1[c] + d1[g]) * x[(t - 1u) * H + c];
            if (res)
                acc += (*res)[t * H + c];
            out[t * H + c] = acc;
        }
    }
}
} // namespace
void DFlashReference::cpu_project_ctx(const std::vector<float> &taps, std::uint32_t C_cnt, std::uint32_t start_pos) {
    if (!C_cnt)
        return;
    std::vector<float> tproj(std::size_t{C_cnt} * H);
    cpu_ref::matmul2d(taps, fc_w, tproj, C_cnt, H, dflash2_fc_in_dim, dflash2_fc_in_dim, dflash2_fc_in_dim, H, false,
                      true);
    cpu_qwen3_rmsnorm(tproj.data(), hidden_norm, tproj.data(), C_cnt, H);
    std::vector<float> kc(std::size_t{C_cnt} * kv_dim), vc(std::size_t{C_cnt} * kv_dim);
    cpu_ref::matmul2d(tproj, k_w, kc, C_cnt, kv_dim, H, H, H, kv_dim, false, true);
    cpu_ref::matmul2d(tproj, v_w, vc, C_cnt, kv_dim, H, H, H, kv_dim, false, true);
    for (std::uint32_t i = 0; i < C_cnt; ++i) {
        const std::uint32_t p_abs = start_pos + i;
        const std::uint32_t slot = p_abs % dflash2_sliding_window;
        for (std::uint32_t h = 0; h < dflash2_num_kv_heads; ++h) {
            float *k_ptr = kc.data() + (i * dflash2_num_kv_heads + h) * dflash2_head_dim;
            cpu_qwen3_rmsnorm(k_ptr, k_norm, k_ptr, 1u, dflash2_head_dim);
            cpu_neox_rope_head(k_ptr, p_abs);
            for (std::uint32_t l = 0; l < dflash2_num_layers; ++l) {
                std::copy_n(k_ptr, dflash2_head_dim,
                            cpu_kc[l].data() + (slot * dflash2_num_kv_heads + h) * dflash2_head_dim);
                std::copy_n(vc.data() + (i * dflash2_num_kv_heads + h) * dflash2_head_dim, dflash2_head_dim,
                            cpu_vc[l].data() + (slot * dflash2_num_kv_heads + h) * dflash2_head_dim);
            }
        }
    }
}
void DFlashReference::cpu_forward_5l(const std::vector<float> &taps, std::uint32_t C_cnt, std::uint32_t ctx_start,
                                     const std::vector<float> &noise_in, std::uint32_t Llen, std::vector<float> &out_h,
                                     std::vector<float> &out_proj) {
    cpu_project_ctx(taps, C_cnt, ctx_start);
    const std::uint32_t noise_start = ctx_start + C_cnt;
    std::vector<float> h = noise_in, hn(Llen * H), dyn(Llen * dflash2_conv_proj_out), hc;
    std::vector<float> q(Llen * H), kn(Llen * kv_dim), vn(Llen * kv_dim), att(Llen * H), o(Llen * H);
    std::vector<float> mg(Llen * dflash2_intermediate_size), mu(Llen * dflash2_intermediate_size), md(Llen * H);
    const float inv_sqrt_d = 1.0f / std::sqrt(float(dflash2_head_dim));
    for (std::uint32_t l = 0; l < dflash2_num_layers; ++l) {
        cpu_qwen3_rmsnorm(h.data(), in_norm, hn.data(), Llen, H);
        cpu_ref::matmul2d(hn, attn_kp, dyn, Llen, dflash2_conv_proj_out, H, H, H, dflash2_conv_proj_out, false, true);
        cpu_dynconv(hn, dyn, attn_base, nullptr, hc, Llen, 0u);
        cpu_ref::matmul2d(hc, q_w, q, Llen, H, H, H, H, H, false, true);
        cpu_ref::matmul2d(hc, k_w, kn, Llen, kv_dim, H, H, H, kv_dim, false, true);
        cpu_ref::matmul2d(hc, v_w, vn, Llen, kv_dim, H, H, H, kv_dim, false, true);
        for (std::uint32_t t = 0; t < Llen; ++t) {
            for (std::uint32_t qh = 0; qh < dflash2_num_q_heads; ++qh) {
                float *qp = q.data() + (t * dflash2_num_q_heads + qh) * dflash2_head_dim;
                cpu_qwen3_rmsnorm(qp, q_norm, qp, 1u, dflash2_head_dim);
                cpu_neox_rope_head(qp, noise_start + t);
            }
            for (std::uint32_t kh = 0; kh < dflash2_num_kv_heads; ++kh) {
                float *kp = kn.data() + (t * dflash2_num_kv_heads + kh) * dflash2_head_dim;
                cpu_qwen3_rmsnorm(kp, k_norm, kp, 1u, dflash2_head_dim);
                cpu_neox_rope_head(kp, noise_start + t);
            }
        }
        // Sliding-window causal GQA attention
        constexpr std::uint32_t gqa = dflash2_num_q_heads / dflash2_num_kv_heads;
        for (std::uint32_t t = 0; t < Llen; ++t) {
            const std::uint32_t pq = noise_start + t;
            const std::uint32_t p_min = pq >= dflash2_sliding_window ? (pq - dflash2_sliding_window + 1u) : 0u;
            for (std::uint32_t qh = 0; qh < dflash2_num_q_heads; ++qh) {
                const std::uint32_t kh = qh / gqa;
                const float *qp = q.data() + (t * dflash2_num_q_heads + qh) * dflash2_head_dim;
                float m_acc = -std::numeric_limits<float>::infinity();
                std::vector<float> scores;
                scores.reserve((noise_start > p_min ? noise_start - p_min : 0u) + t + 1u);
                for (std::uint32_t pk = p_min; pk < noise_start; ++pk) {
                    const std::uint32_t sl = pk % dflash2_sliding_window;
                    const float *kp = cpu_kc[l].data() + (sl * dflash2_num_kv_heads + kh) * dflash2_head_dim;
                    float d = 0.0f;
                    for (std::uint32_t i = 0; i < dflash2_head_dim; ++i)
                        d += qp[i] * kp[i];
                    d *= inv_sqrt_d;
                    m_acc = std::max(m_acc, d);
                    scores.push_back(d);
                }
                for (std::uint32_t nt = 0; nt <= t; ++nt) {
                    const float *kp = kn.data() + (nt * dflash2_num_kv_heads + kh) * dflash2_head_dim;
                    float d = 0.0f;
                    for (std::uint32_t i = 0; i < dflash2_head_dim; ++i)
                        d += qp[i] * kp[i];
                    d *= inv_sqrt_d;
                    m_acc = std::max(m_acc, d);
                    scores.push_back(d);
                }
                float denom = 0.0f;
                float *ap = att.data() + (t * dflash2_num_q_heads + qh) * dflash2_head_dim;
                std::fill_n(ap, dflash2_head_dim, 0.0f);
                std::size_t idx = 0;
                for (std::uint32_t pk = p_min; pk < noise_start; ++pk) {
                    const float w = std::exp(scores[idx++] - m_acc);
                    denom += w;
                    const std::uint32_t sl = pk % dflash2_sliding_window;
                    const float *vp = cpu_vc[l].data() + (sl * dflash2_num_kv_heads + kh) * dflash2_head_dim;
                    for (std::uint32_t i = 0; i < dflash2_head_dim; ++i)
                        ap[i] += w * vp[i];
                }
                for (std::uint32_t nt = 0; nt <= t; ++nt) {
                    const float w = std::exp(scores[idx++] - m_acc);
                    denom += w;
                    const float *vp = vn.data() + (nt * dflash2_num_kv_heads + kh) * dflash2_head_dim;
                    for (std::uint32_t i = 0; i < dflash2_head_dim; ++i)
                        ap[i] += w * vp[i];
                }
                const float inv_l = denom > 0.0f ? (1.0f / denom) : 0.0f;
                for (std::uint32_t i = 0; i < dflash2_head_dim; ++i)
                    ap[i] *= inv_l;
            }
        }
        cpu_ref::matmul2d(att, o_w, o, Llen, H, H, H, H, H, false, true);
        cpu_dynconv(o, dyn, attn_base, &h, hn, Llen, 1u);
        h.swap(hn);
        cpu_qwen3_rmsnorm(h.data(), post_norm, hn.data(), Llen, H);
        cpu_ref::matmul2d(hn, mlp_kp, dyn, Llen, dflash2_conv_proj_out, H, H, H, dflash2_conv_proj_out, false, true);
        cpu_dynconv(hn, dyn, mlp_base, nullptr, hc, Llen, 0u);
        cpu_ref::matmul2d(hc, gate_w, mg, Llen, dflash2_intermediate_size, H, H, H, dflash2_intermediate_size, false,
                          true);
        cpu_ref::matmul2d(hc, up_w, mu, Llen, dflash2_intermediate_size, H, H, H, dflash2_intermediate_size, false,
                          true);
        for (std::size_t i = 0; i < mg.size(); ++i)
            mg[i] = mg[i] * sigmoid(mg[i]) * mu[i];
        cpu_ref::matmul2d(mg, dn_w, md, Llen, H, dflash2_intermediate_size, dflash2_intermediate_size,
                          dflash2_intermediate_size, H, false, true);
        cpu_dynconv(md, dyn, mlp_base, &h, hn, Llen, 1u);
        h.swap(hn);
    }
    out_h.resize(std::size_t{Llen} * H);
    cpu_qwen3_rmsnorm(h.data(), out_norm_w, out_h.data(), Llen, H);
    out_proj.resize(std::size_t{Llen - 1u} * dflash2_selector_rank);
    cpu_ref::matmul2d(std::span(out_h).subspan(H), hid_proj, out_proj, Llen - 1u, dflash2_selector_rank, H, H, H,
                      dflash2_selector_rank, false, true);
}
} // namespace qwen4::verify_detail
