#include <cstring>
#include "ane_draft_context.hpp"
#include "ane_model.hpp"

namespace qwen4 {
using ane_model::failure;
constexpr NSUInteger channels = dflash_shape::dflash2_fc_in_dim;

struct AneDraftContext::Impl {
    MLModel* model = nil;
    MLMultiArray* input = nil;
    id<MLFeatureProvider> features = nil;
    NSURL* temporary = nil;
    ~Impl() {
        if (temporary) [NSFileManager.defaultManager removeItemAtURL:temporary error:nullptr];
    }
};

AneDraftContext::AneDraftContext(const std::filesystem::path& path, const Weights& weights)
    : impl_(std::make_unique<Impl>()) {
    @autoreleasepool {
        NSError* error = nil;
        NSURL* url = [NSURL fileURLWithFileSystemRepresentation:path.c_str() isDirectory:YES relativeToURL:nil];
        if (path.extension() != ".mlmodelc") {
            url = [MLModel compileModelAtURL:url error:&error];
            if (!url) throw failure(@"compile DFlash2 context", error);
            impl_->temporary = url;
        }
        auto configuration = [MLModelConfiguration new];
        configuration.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
        auto model = [MLModel modelWithContentsOfURL:url configuration:configuration error:&error];
        if (!model) throw failure(@"load DFlash2 context", error);
        auto desc = model.modelDescription;
        NSDictionary* tags = desc.metadata[MLModelCreatorDefinedKey];
        auto hashes = [NSMutableArray<NSString*> arrayWithCapacity:weights.size()];
        for (auto weight : weights) [hashes addObject:ane_model::digest(weight)];
        if (![tags[@"qwen4.dflash2.context.sha256"] isEqual:[hashes componentsJoinedByString:@","]])
            throw std::invalid_argument("Core ML DFlash2 context weights differ from the loaded draft checkpoint");
        auto in = desc.inputDescriptionsByName[@"taps"].multiArrayConstraint;
        auto out = desc.outputDescriptionsByName[@"context"].multiArrayConstraint;
        if (![in.shape isEqual:@[@1,@(channels),@1,@(tile)]] || in.dataType != MLMultiArrayDataTypeFloat16 ||
            ![out.shape isEqual:@[@1,@(parts * kv_dim),@1,@(tile)]] || out.dataType != MLMultiArrayDataTypeFloat16)
            throw failure(@"DFlash2 context dimensions", nil);
        ane_model::require_ane(url, configuration, 2, true);
        impl_->model = model;
        impl_->input = [[MLMultiArray alloc] initWithShape:in.shape dataType:in.dataType error:&error];
        if (!impl_->input) throw failure(@"DFlash2 input allocation", error);
        [impl_->input getMutableBytesWithHandler:^(void* bytes, NSInteger size, NSArray<NSNumber*>*) {
            std::memset(bytes, 0, static_cast<std::size_t>(size));
        }];
        impl_->features = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"taps":impl_->input} error:&error];
        if (!impl_->features) throw failure(@"DFlash2 input binding", error);
    }
}
AneDraftContext::~AneDraftContext() = default;

void AneDraftContext::project(std::span<const float> taps, std::uint32_t rows, std::span<float> kv) {
    if (!rows || rows > tile || taps.size() < rows * channels || kv.size() < rows * parts * kv_dim)
        throw std::invalid_argument("Invalid DFlash2 Neural Engine tile dimensions");
    @autoreleasepool {
        [impl_->input getMutableBytesWithHandler:^(void* data, NSInteger, NSArray<NSNumber*>* strides) {
            auto* dest = static_cast<_Float16*>(data);
            const auto cs = strides[1].unsignedIntegerValue, ts = strides[3].unsignedIntegerValue;
            // All model operations are independent across tile positions, including normalization.
            ane_model::transpose_tile(rows, channels, cs, ts, [&](auto row_index, auto tile_index) {
                dest[tile_index] = static_cast<_Float16>(taps[row_index]);
            });
        }];
        NSError* error = nil;
        auto prediction = [impl_->model predictionFromFeatures:impl_->features error:&error];
        if (!prediction) throw failure(@"DFlash2 context prediction", error);
        auto output = [prediction featureValueForName:@"context"].multiArrayValue;
        if (!output) throw failure(@"DFlash2 prediction output", nil);
        const auto cs = output.strides[1].unsignedIntegerValue, ts = output.strides[3].unsignedIntegerValue;
        [output getBytesWithHandler:^(const void* data, NSInteger) {
            const auto* src = static_cast<const _Float16*>(data);
            for (NSUInteger part = 0; part < parts; ++part) {
                const auto* input = src + part * kv_dim * cs;
                auto* dest = kv.data() + part * rows * kv_dim;
                ane_model::transpose_tile(rows, kv_dim, cs, ts, [&](auto row_index, auto tile_index) {
                    dest[row_index] = input[tile_index];
                });
            }
        }];
    }
    rows_processed_ += rows;
}
} // namespace qwen4
