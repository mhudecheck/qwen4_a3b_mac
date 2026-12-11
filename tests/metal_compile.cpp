// Exercise compiler failures and publication on a real Metal device.
#include "qwen4/metal4_runtime.hpp"

#include <array>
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
}
} // namespace

int main() {
    try { check(); }
    catch (const std::exception& ex) { std::cerr << ex.what() << '\n'; return 1; }
    std::cout << "PASS Metal compilation errors, deterministic handles and recovery\n";
}
