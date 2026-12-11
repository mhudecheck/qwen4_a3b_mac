#pragma once
#import <CommonCrypto/CommonDigest.h>
#import <CoreML/CoreML.h>
#include <span>
#include <stdexcept>

namespace qwen4::ane_model {
inline std::runtime_error failure(NSString* stage, NSError* error) {
    return std::runtime_error([[NSString stringWithFormat:@"Core ML %@: %@", stage,
                                error.localizedDescription ?: @"unexpected model contract"] UTF8String]);
}

inline NSString* digest(std::span<const std::byte> weights) {
    unsigned char bytes[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(weights.data(), static_cast<CC_LONG>(weights.size()), bytes);
    NSMutableString* hex = [NSMutableString stringWithCapacity:2 * sizeof(bytes)];
    for (auto b : bytes) [hex appendFormat:@"%02x", b];
    return hex;
}

// Inspect the actual model specialization selected for CPU+ANE on this machine.
inline void require_ane(NSURL* url, MLModelConfiguration* configuration,
                        NSUInteger expected_convolutions, bool require_all_operations) {
    auto done = dispatch_semaphore_create(0);
    __block bool placed = true;
    __block NSUInteger convolutions = 0;
    __block NSError* plan_error = nil;
    [MLComputePlan loadContentsOfURL:url configuration:configuration completionHandler:^(MLComputePlan* plan, NSError* err) {
        plan_error = err;
        for (MLModelStructureProgramOperation* op in plan.modelStructure.program.functions[@"main"].block.operations) {
            NSString* name = op.operatorName.pathExtension.length ? op.operatorName.pathExtension : op.operatorName;
            if ([name isEqualToString:@"const"]) continue;
            const bool conv = [name isEqualToString:@"conv"];
            if (conv) ++convolutions;
            if (conv || require_all_operations) {
                auto device = [plan computeDeviceUsageForMLProgramOperation:op].preferredComputeDevice;
                if (![device isKindOfClass:MLNeuralEngineComputeDevice.class]) placed = false;
            }
        }
        dispatch_semaphore_signal(done);
    }];
    dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
    if (plan_error) throw failure(@"compute plan", plan_error);
    if (!placed || convolutions != expected_convolutions)
        throw std::runtime_error("Core ML did not place the requested projection on the Neural Engine");
}
} // namespace qwen4::ane_model
