#include "matmul.hpp"
#include "matmul_work.hpp"
#include "qwen4/cpu_ref.hpp"
namespace qwen4::verify_detail {
using namespace metal4;
constexpr std::array mpp_kernels{mm_half, mm_int4};
void verify_matmul(Metal4Runtime &rt, VerifyRun &vr, const ShaderCompileOptions &sh) {
    const bool int4 = rt.device_info().supports_int4_tensor_views;
    if (!int4)
        vr.skip(mm_int4, "device/runtime has no int4 tensor views");
    try {
        rt.compile_shaders(std::span(mpp_kernels).first(int4 ? 2 : 1), sh);
    } catch (const std::exception &err) {
        vr.test(mm_half, [&](Comparison &) { throw std::runtime_error(err.what()); });
        if (int4)
            vr.test(mm_int4, [&](Comparison &) { throw std::runtime_error(err.what()); });
        return;
    }
    for (const auto quant : {false, true}) {
        if (quant && !int4)
            continue;
        vr.test(quant ? mm_int4 : mm_half, [&](Comparison &check) {
            constexpr std::uint32_t m = 37, n = 43, k = 256;
            MatmulWork w(rt, m, n, k, quant, vr.options.seed, true);
            Batch batch(rt, "MPP parity");
            w.encode();
            w.encode(true);
            (void)batch.finish();
            std::vector<float> expected(m * n);
            cpu_ref::matmul2d(w.reference_a, w.reference_b, expected, m, n, k, k, k, n, false, true);
            for (auto &v : expected)
                v *= 2;
            check.compare(expected, mapped<float>(rt, w.c));
        });
    }
}

} // namespace qwen4::verify_detail
