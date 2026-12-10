#pragma once
#include "comparison.hpp"
namespace qwen4::verify_detail {
void verify_matmul(metal4::Metal4Runtime &, VerifyRun &, const metal4::ShaderCompileOptions &);
}
