#pragma once
#include <string_view>
namespace qwen4::verify_detail {
using namespace std::string_view_literals;
constexpr auto mm_half = "mpp_matmul2d_half_kernel"sv;
constexpr auto mm_int4 = "mpp_matmul2d_int4_kernel"sv;
}
