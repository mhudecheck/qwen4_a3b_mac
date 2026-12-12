// Exercise compiler failures and publication on a real Metal device.
#include "qwen4/metal4_runtime.hpp"

#include <array>
#include <cmath>
#include <cstring>
#include <unistd.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {
using namespace std::string_view_literals;
namespace fs = std::filesystem;
struct TestSources {
    fs::path dir;
    TestSources() {
        auto path = (fs::temp_directory_path() / "qwen4-compile.XXXXXX").string();
        if (!mkdtemp(path.data())) throw std::runtime_error("cannot create shader fixture directory");
        dir = path;
    }
    ~TestSources() {
        std::error_code ignored;
        fs::remove_all(dir, ignored);
    }
    void write(const char* name, const char* source) const {
        std::ofstream out(dir / name);
        out.exceptions(std::ios::failbit | std::ios::badbit);
        out << "#include <metal_stdlib>\nusing namespace metal;\n" << source << '\n';
    }
};

void expect_failure(std::string_view fragment, auto operation) {
    try { operation(); }
    catch (const std::runtime_error& ex) {
        if (std::string_view(ex.what()).find(fragment) != std::string_view::npos) return;
        throw;
    }
    throw std::runtime_error("expected an error containing " + std::string(fragment));
}

void check() {
    using namespace qwen4::metal4;
    TestSources fixture;
    ShaderCompileOptions opts;
    opts.source_dir = fixture.dir;
    Metal4Runtime rt;
    fixture.write("a.metal", "kernel void alpha(device uint* out [[buffer(0)]]) { out[0] = 1; }");
    rt.compile_shaders(std::array{"alpha"sv}, opts);

    const std::array more{"gamma"sv, "beta"sv};
    fixture.write("b.metal", "#error first compiler failure");
    fixture.write("c.metal", "#error second compiler failure");
    expect_failure("b.metal", [&] { rt.compile_shaders(more, opts); });
    fixture.write("b.metal", "kernel void beta(device uint* out [[buffer(0)]]) { out[0] = 2; }");
    fixture.write("c.metal", "kernel void beta(device uint* out [[buffer(0)]]) { out[0] = 3; }");
    expect_failure("duplicate shader entry", [&] { rt.compile_shaders(more, opts); });
    fs::remove(fixture.dir / "c.metal");
    expect_failure("missing compute entry", [&] { rt.compile_shaders(more, opts); });
    expect_failure("unknown compute pipeline", [&] { (void)rt.pipeline("beta"); });
    fixture.write("c.metal", "kernel void gamma(device uint* out [[buffer(0)]]) { out[0] = 4; }");
    rt.compile_shaders(more, opts);
    if (rt.pipeline("alpha").handle.id != 1 || rt.pipeline("beta").handle.id != 2 ||
        rt.pipeline("gamma").handle.id != 3)
        throw std::runtime_error("failed or out-of-order compilation changed pipeline handles");
    // Two kernels in one source must be able to use different math modes.
    fixture.write("mixed.metal", R"msl(
#ifdef __FAST_MATH__
constant uint mode = 1u;
#else
constant uint mode = 0u;
#endif
kernel void ranking(device uint* out [[buffer(0)]]) { out[0] = mode; }
kernel void projection(device uint* out [[buffer(0)]]) { out[1] = mode; }
)msl");
    const std::array mixed{"ranking"sv, "projection"sv};
    const std::array fast{"projection"sv};
    expect_failure("unrequested fast", [&] { rt.compile_shaders(mixed, opts, std::array{"beta"sv}); });
    expect_failure("duplicate fast", [&] { rt.compile_shaders(mixed, opts, std::array{fast[0], fast[0]}); });
    opts.fast_math = true;
    expect_failure("global fast", [&] { rt.compile_shaders(mixed, opts, fast); });
    opts.fast_math = false;
    rt.compile_shaders(mixed, opts, fast);
    {
        std::array<std::uint32_t, 2> modes{99, 99};
        const auto buffer = rt.allocate_buffer(sizeof(modes));
        const std::array args{BufferBinding{0, {buffer, 0, sizeof(modes)}}};
        std::memcpy(rt.map_shared(args.front().slice).data(), modes.data(), sizeof(modes));
        rt.begin_batch("Selective fast math");
        for (auto name : mixed)
            rt.dispatch({rt.pipeline(name).handle, {1}, {1}, DispatchMode::threadgroups, args});
        (void)rt.wait(rt.submit());
        std::memcpy(modes.data(), rt.map_shared(args.front().slice).data(), sizeof(modes));
        rt.release_buffer(buffer);
        if (modes[0] != 0 || modes[1] != 1)
            throw std::runtime_error("fast math escaped its selected kernel or was never enabled");
    }
    opts.project_include_dir = "shaders";
    fixture.write("helpers.metal", R"msl(
#include "math_utils.h"
#include "q4_decode.h"
kernel void helpers(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    uint packed = i == 0 ? 0x76543210u : 0xfedcba98u;
    half4 a, b, c, d;
    q4_decode_word_f16(packed, 0.25h, 1.0h, a, b);
    q4_decode_word_f16<false>(packed, 0.25h, -1.0h, c, d);
    for (uint j = 0; j < 4; ++j) {
        out[i * 8 + j] = a[j]; out[i * 8 + 4 + j] = b[j];
        out[16 + i * 8 + j] = c[j]; out[20 + i * 8 + j] = d[j];
    }
    const float sign = i == 0 ? -1.0f : 1.0f;
    out[32 + i] = qwen_sigmoid(sign * 1000.0f);
    out[34 + i] = qwen_sigmoid<true>(sign * 1000.0f);
    out[36 + i] = qwen_sigmoid(sign * 0.0f);
    out[38 + i] = qwen_sigmoid<true>(sign * INFINITY);
    out[40 + i] = qwen_sigmoid(sign * NAN);
}
)msl");
    rt.compile_shaders(std::array{"helpers"sv}, opts);
    std::array<float, 42> output{};
    const auto buffer = rt.allocate_buffer(sizeof(output));
    const std::array args{BufferBinding{0, {buffer, 0, sizeof(output)}}};
    rt.begin_batch("Math and Q4 contracts");
    rt.dispatch({rt.pipeline("helpers").handle, {2}, {1}, DispatchMode::threadgroups, args});
    (void)rt.wait(rt.submit());
    std::memcpy(output.data(), rt.map_shared(args.front().slice).data(), sizeof(output));
    rt.release_buffer(buffer);
    for (unsigned i = 0; i < 32; ++i)
        if (output[i] != float(i % 16) * 0.25f - 1.0f)
            throw std::runtime_error("Q4 centering or nibble order changed");
    for (unsigned i = 0; i < 2; ++i)
        if (output[32 + i] != i || output[34 + i] != i || output[36 + i] != 0.5f ||
            output[38 + i] != i || !std::isnan(output[40 + i]))
            throw std::runtime_error("sigmoid edge cases changed");

    // Compile the production MoE source, including both dedup specializations,
    // without allocating model weights or dispatching inference.
    TestSources moe;
    fs::create_symlink(fs::absolute("shaders/moe_kernels.metal"), moe.dir / "moe.metal");
    opts.source_dir = moe.dir;
    opts.project_include_dir = "include";
    rt.compile_shaders(std::array{"moe_q2_gate_up_dedup_kernel"sv, "moe_q2_down_dedup_kernel"sv,
                                  "moe_q2_gate_up_native_kernel"sv, "moe_q2_down_paired_kernel"sv,
                                  "moe_q4_gate_up_dedup_kernel"sv, "moe_q4_down_dedup_kernel"sv,
                                  "moe_q3_down_paired_kernel"sv, "moe_fwht512_inter_kernel"sv}, opts);
}
} // namespace

int main() {
    try { check(); }
    catch (const std::exception& ex) { std::cerr << ex.what() << '\n'; return 1; }
    std::cout << "PASS Metal compilation errors, deterministic handles, recovery, selective math, Q4 decode, sigmoid and MoE pipelines\n";
}
