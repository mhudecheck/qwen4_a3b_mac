#pragma once
#include <string_view>
namespace qwen4::verify_detail {
using namespace std::string_view_literals;
inline constexpr auto mm_half = "mpp_matmul2d_half_kernel"sv;
inline constexpr auto mm_int4 = "mpp_matmul2d_int4_kernel"sv;
} // namespace qwen4::verify_detail
