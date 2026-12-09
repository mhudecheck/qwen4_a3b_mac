#import <Foundation/Foundation.h>

#include <dlfcn.h>
#include <cstdio>

#include "qwen4/config.hpp"

namespace qwen4 {

void run_ane_probe() {
    @autoreleasepool {
        // Keep the image loaded after looking up its Objective-C classes. Do not
        // instantiate them or call private selectors (including model compilation).
        static void* const framework = dlopen(
            "/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine",
            RTLD_LAZY | RTLD_LOCAL);
        const bool client = framework && NSClassFromString(@"_ANEClient") != Nil;
        const bool descriptor = framework && NSClassFromString(@"_ANEInMemoryModelDescriptor") != Nil;
        const auto version = NSProcessInfo.processInfo.operatingSystemVersion;
        std::printf("ANE probe (macOS %ld.%ld.%ld): framework %s, _ANEClient %s, "
                    "_ANEInMemoryModelDescriptor %s (class lookup only).\n",
                    static_cast<long>(version.majorVersion), static_cast<long>(version.minorVersion),
                    static_cast<long>(version.patchVersion), framework ? "loaded" : "unavailable",
                    client ? "found" : "unavailable", descriptor ? "found" : "unavailable");
        std::printf("Top-%u-of-%u MoE picks experts from each token's router scores. "
                    "This engine keeps expert selection and weight gathers on the Metal GPU, "
                    "where MPP can use M5 GPU Neural Accelerators for matmul, "
                    "rather than encoding the changing expert choices as a static ANE graph.\n",
                    config::num_experts_per_tok, config::num_experts);
    }
}

} // namespace qwen4
