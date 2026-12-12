#pragma once
#include "../gpu_support.hpp"
#include "../shared_kernels.hpp"
namespace qwen4::verify_detail {
using engine_detail::mm_half, engine_detail::mm_int4;
using namespace gpu_detail;
using namespace shader;
struct TensorViews {
    Metal4Runtime &rt;
    TensorHandle a{}, b{};
    ~TensorViews() {
        for (auto h : {b, a})
            if (h.id) {
                try {
                    rt.release_tensor(h);
                } catch (...) {
                }
            }
    }
};

struct MatmulWork {
    Arena mem;
    TensorViews views;
    const std::uint32_t m, n, k, b_stride;
    const bool int4;
    BufferSlice a, b, scales{}, c;
    std::vector<float> reference_a, reference_b;

    MatmulWork(Metal4Runtime &rt, std::uint32_t m_, std::uint32_t n_, std::uint32_t k_, bool quantized,
               std::uint64_t seed, bool reference)
        : mem(rt), views{rt}, m(m_), n(n_), k(k_), b_stride(quantized ? 256 * ceil_div(k, 256) : k), int4(quantized) {
        if (k % 32 || !m || !n)
            throw std::invalid_argument("matmul benchmark requires positive dims and K % 32 == 0");
        Random rng{seed};
        a = mem.elements<Half>(std::uint64_t{m} * k);
        b = int4 ? mem.take(std::uint64_t{n} * b_stride / 2, "MPP int4 tensor data", true)
                 : mem.elements<Half>(std::uint64_t{n} * k);
        c = mem.elements(std::uint64_t{m} * n);
        auto *xa = mapped<Half>(rt, a);
        for (std::uint64_t i = 0; i < std::uint64_t{m} * k; ++i)
            xa[i] = static_cast<Half>(rng.symmetric() * 0.25f);
        if (reference) {
            reference_a.assign(xa, xa + std::uint64_t{m} * k);
            reference_b.resize(std::uint64_t{n} * k);
        }
        if (!int4) {
            auto *xb = mapped<Half>(rt, b);
            for (std::uint64_t i = 0; i < std::uint64_t{n} * k; ++i)
                xb[i] = static_cast<Half>(rng.symmetric() * 0.25f);
            if (reference)
                reference_b.assign(xb, xb + std::uint64_t{n} * k);
        } else {
            scales = mem.elements<Half>(std::uint64_t{n} * (k / 32));
            auto *qs = mapped<Half>(rt, scales);
            auto *packed = mapped<std::uint8_t>(rt, b);
            for (std::uint32_t j = 0; j < n; ++j) {
                for (std::uint32_t l = 0; l < k; l += 2) {
                    const std::uint64_t si = std::uint64_t{j} * (k / 32) + l / 32;
                    if (!(l % 32))
                        qs[si] = static_cast<Half>(0.015625f * (1 + rng.next() % 3));
                    const auto nibble = static_cast<std::uint8_t>(rng.next());
                    packed[(std::uint64_t{j} * b_stride + l) / 2] = nibble;
                    if (reference) {
                        const auto dequant = [&](int q) { return float((q ^ 8) - 8) * float(qs[si]); };
                        reference_b[std::uint64_t{j} * k + l] = dequant(nibble & 15);
                        reference_b[std::uint64_t{j} * k + l + 1] = dequant(nibble >> 4);
                    }
                }
            }
            views.a = rt.make_tensor_view(a, {TensorElement::fp16, {k, m}, {1, k}});
            views.b = rt.make_tensor_view(b, {TensorElement::int4, {k, n}, {1, b_stride}});
        }
    }
    void encode(bool accumulate = false) {
        auto &rt = mem.rt;
        const MatMul2dParams params{m, n,        k, matmul_transpose_b | (accumulate ? matmul_accumulate : 0u),
                                    k, b_stride, n, 0};
        const Grid grid{ceil_div(n, 32), ceil_div(m, 32)};
        if (!int4) {
            launch(rt, mm_half, params, grid, tg128, groups, {a, b, c});
        } else {
            const std::array buffers{BufferBinding{0, constant(rt, params)}, BufferBinding{3, scales},
                                     BufferBinding{4, c}};
            const std::array tensors{TensorBinding{1, views.a}, TensorBinding{2, views.b}};
            rt.dispatch({rt.pipeline(mm_int4).handle, grid, tg128, groups, buffers, tensors});
            rt.barrier();
        }
    }
};

} // namespace qwen4::verify_detail
