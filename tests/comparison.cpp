#include "../src/verify/comparison.hpp"

int main() {
    qwen4::VerifyOptions options;
    qwen4::VerifyCase result{"boundary", qwen4::VerifyStatus::passed, 0, 0, {}};
    qwen4::verify_detail::Comparison cmp{result, options};
    const float expected[]{0.0f}, inside[]{options.abs_tolerance};
    cmp.compare(expected, inside);
    if (result.status != qwen4::VerifyStatus::passed)
        return 1;
    const float outside[]{std::nextafter(options.abs_tolerance, 1.0f)};
    cmp.compare(expected, outside);
    return result.status == qwen4::VerifyStatus::failed ? 0 : 1;
}
