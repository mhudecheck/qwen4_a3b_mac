// Standalone verifier comparison. Build from the repository root as in docs/BENCHMARKS.md.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "qwen4/config.hpp"
#include "qwen4/shader_types.h"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>

namespace {
using namespace qwen4::shader;
using Buffer = id<MTLBuffer>;
using Pipeline = id<MTLComputePipelineState>;

NSString* read_source(NSString* path) {
    NSError* error = nil;
    auto text = [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:&error];
    if (!text) {
        NSLog(@"%@", error);
        std::exit(1);
    }
    return [text stringByReplacingOccurrencesOfString:@"#pragma once" withString:@""];
}

int compare() {
    NSError* error = nil;
    auto dev = MTLCreateSystemDefaultDevice();
    auto queue = [dev newCommandQueue];
    if (!queue) return 1;
    auto opt = [MTLCompileOptions new];
    opt.languageVersion = MTLLanguageVersion4_0;
    opt.mathMode = MTLMathModeSafe;
    opt.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
    auto src = read_source(@"shaders/qsa_kernels.metal");
    src = [src stringByReplacingOccurrencesOfString:@"#include \"qwen4/shader_types.h\""
                                         withString:read_source(@"include/qwen4/shader_types.h")];
    src = [src stringByReplacingOccurrencesOfString:@"#include \"math_utils.h\""
                                         withString:read_source(@"shaders/math_utils.h")];
    auto lib = [dev newLibraryWithSource:src options:opt error:&error];
    if (!lib) {
        NSLog(@"%@", error);
        return 1;
    }
    auto kernel = [&](NSString* name) {
        auto p = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&error];
        if (!p) {
            NSLog(@"%@", error);
            std::exit(2);
        }
        return p;
    };
    std::array<Pipeline, 2> pipelines{kernel(@"qsa_norm_rope_cache_batch_q4kv_kernel"),
                                      kernel(@"qsa_norm_rope_cache_parallel_q4kv_kernel")};
    auto make = [&](size_t bytes) {
        return [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    };
    constexpr unsigned cap = 4112, max_m = 8;
    // Bindings 1..8 hold four FP32 projections followed by four FP16 norm vectors.
    std::array<Buffer, 8> inputs{make(max_m * 8192 * 4), make(max_m * 512 * 4), make(max_m * 512 * 4),
                                 make(max_m * 640 * 4), make(256 * 2), make(256 * 2), make(128 * 2), make(128 * 2)};
    // Bindings 9..16 hold Q, gate, Q4 K/V, index queries, ring, group keys and rollback.
    constexpr std::array<size_t, 8> sizes{max_m * 4096 * 2, max_m * 4096 * 2, cap * 288, cap * 288,
                                          max_m * 512 * 2, 4 * 256 * 2, cap / 4 * 128 * 2, 12 * 256 * 2};
    std::array<Buffer, 8> outputs[2];
    for (auto& arm : outputs)
        for (unsigned i = 0; i < arm.size(); ++i) arm[i] = make(sizes[i] + 64);
    std::mt19937 rng(47);
    auto rnd = [&]() { return std::normal_distribution<float>(0.f, 0.25f)(rng); };
    unsigned cases = 0;
    std::puts("pos,rows,batch_us,parallel_us");
    for (unsigned base : {0u, 2048u, 4100u}) {
        const float scale = base == 0 ? 1.f : base == 2048 ? 10.f : 0.00012f;
        for (unsigned i = 0; i < inputs.size(); ++i) {
            auto b = inputs[i];
            if (i < 4) {
                for (unsigned j = 0; j < b.length / 4; ++j) static_cast<float*>(b.contents)[j] = rnd() * scale;
            } else {
                for (unsigned j = 0; j < b.length / 2; ++j) static_cast<_Float16*>(b.contents)[j] = rnd();
            }
        }
        for (unsigned m = 1; m <= max_m; ++m) for (unsigned pos = base; pos < base + 4; ++pos) {
            DecodeStepState st{pos, pos + m, (pos + m) / 4, (pos + m) % 4, m, 0, 4, 2048, 1.e7f, 1.e-6f,
                               .0625f, .08838835f, 64, 256, cap, cap / 4, {}};
            for (auto& arm : outputs)
                for (auto b : arm) std::memset(b.contents, 0x89, b.length);
            for (unsigned j = 0; j < 4 * 256; ++j) {
                const auto x = static_cast<_Float16>(rnd());
                for (auto& arm : outputs) static_cast<_Float16*>(arm[5].contents)[j] = x;
            }
            const auto run = [&](unsigned arm, unsigned count, bool pad) {
                @autoreleasepool {
                    auto cb = [queue commandBuffer];
                    auto encoder = [cb computeCommandEncoder];
                    [encoder setComputePipelineState:pipelines[arm]];
                    [encoder setBytes:&st length:sizeof(st) atIndex:0];
                    for (unsigned i = 0; i < inputs.size(); ++i) {
                        [encoder setBuffer:inputs[i] offset:0 atIndex:i + 1];
                        [encoder setBuffer:outputs[arm][i] offset:0 atIndex:i + 9];
                    }
                    const auto grid = MTLSizeMake(arm ? 1 + m * 20 + pad : 19, 1, 1);
                    for (unsigned i = 0; i < count; ++i) {
                        [encoder dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        if (i + 1 < count) [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    }
                    [encoder endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    if (!cb || cb.error) {
                        NSLog(@"%@", cb.error);
                        std::exit(3);
                    }
                    return 1e6 * (cb.GPUEndTime - cb.GPUStartTime) / count;
                }
            };
            // Pad by one group for parity to exercise the bounds check. Compare
            // entire buffers including untouched cache slots and trailing guards.
            run(0, 1, false);
            run(1, 1, true);
            for (unsigned i = 0; i < sizes.size(); ++i) {
                auto a = static_cast<uint8_t*>(outputs[0][i].contents);
                auto b = static_cast<uint8_t*>(outputs[1][i].contents);
                const size_t size = outputs[0][i].length;
                if (std::memcmp(a, b, size)) {
                    const auto z = std::mismatch(a, a + size, b).first - a;
                    std::fprintf(stderr, "mismatch pos=%u m=%u buffer=%u byte=%zu %x %x\n",
                                 pos, m, i + 9, size_t(z), a[z], b[z]);
                    return 4;
                }
            }
            ++cases;
            if (base != 2048) continue;
            std::array<double, 13> samples[2];
            for (unsigned pass = 0; pass < 17; ++pass) for (unsigned side = 0; side < 2; ++side) {
                const auto arm = (pass + side) % 2;
                const auto us = run(arm, 96, false);
                if (pass >= 4) samples[arm][pass - 4] = us;
            }
            for (auto& row : samples) std::sort(row.begin(), row.end());
            std::printf("%u,%u,%.6f,%.6f\n", pos, m, samples[0][6], samples[1][6]);
        }
    }
    std::fprintf(stderr, "PASS %u fixtures\n", cases);
    return 0;
}
} // namespace

int main() {
    @autoreleasepool {
        return compare();
    }
}
