#include "ane_ple.hpp"
#include "qwen4/cpu_ref.hpp"
#include "ane_model.hpp"
#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>

namespace qwen4 {
namespace {
constexpr NSUInteger tile = 32, width = config::ple_embed_dim;
constexpr NSUInteger value_width = config::hidden_size, key_width = 4 * value_width;

using ane_model::digest;
using ane_model::failure;

void unpack_head(std::span<const std::byte> source, format::DType dtype, std::span<float> output) {
    if (dtype == format::DType::Q4_G64) {
        cpu_ref::dequantize_q4_g64_row(source.first(format::engram_row_q4_g64_bytes), output);
    } else if (dtype == format::DType::Q3_G64) {
        cpu_ref::dequantize_q3_g64_row({reinterpret_cast<const format::Q3Block64*>(source.data()),
                                       config::ngram_head_dim / format::q3_block_elements}, output);
    } else if (dtype == format::DType::Q4_BLOCK32) {
        const auto* blocks = reinterpret_cast<const format::Q4Block32*>(source.data());
        for (unsigned j = 0; j < format::engram_row_blocks; ++j)
            cpu_ref::dequantize_q4_block(blocks[j], output.subspan(j * 32, 32));
    } else {
        throw std::invalid_argument("unsupported Engram format for Neural Engine projection");
    }
}
} // namespace

struct AnePle::Impl {
    MLModel* model = nil;
    MLMultiArray* input = nil;
    id<MLFeatureProvider> features = nil;
    NSURL* temporary = nil;
    ~Impl() {
        if (temporary) [NSFileManager.defaultManager removeItemAtURL:temporary error:nil];
    }
};

AnePle::AnePle(const std::filesystem::path& path, std::span<const std::byte> key,
               std::span<const std::byte> value) : impl_(std::make_unique<Impl>()) {
    @autoreleasepool {
        NSError* error = nil;
        NSURL* url = [NSURL fileURLWithFileSystemRepresentation:path.c_str() isDirectory:YES relativeToURL:nil];
        if (path.extension() != ".mlmodelc") {
            url = [MLModel compileModelAtURL:url error:&error];
            if (!url) throw failure(@"compile projection", error);
            impl_->temporary = url;
        }
        auto config = [MLModelConfiguration new];
        config.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
        ane_model::require_ane(url, config, 1, false);
        impl_->model = [MLModel modelWithContentsOfURL:url configuration:config error:&error];
        if (!impl_->model) throw failure(@"load projection", error);
        auto desc = impl_->model.modelDescription;
        NSDictionary* tags = desc.metadata[MLModelCreatorDefinedKey];
        if (![tags[@"qwen4.ple.key.sha256"] isEqual:digest(key)] ||
            ![tags[@"qwen4.ple.value.sha256"] isEqual:digest(value)])
            throw std::invalid_argument("Core ML Engram projection differs from the loaded checkpoint");
        auto in = desc.inputDescriptionsByName[@"embedding"].multiArrayConstraint;
        auto out = desc.outputDescriptionsByName[@"projections"].multiArrayConstraint;
        if (![in.shape isEqual:@[@1,@(width),@1,@(tile)]] || in.dataType != MLMultiArrayDataTypeFloat16 ||
            ![out.shape isEqual:@[@1,@(key_width + value_width),@1,@(tile)]] || out.dataType != MLMultiArrayDataTypeFloat16)
            throw failure(@"projection dimensions", nil);
        impl_->input = [[MLMultiArray alloc] initWithShape:in.shape dataType:in.dataType error:&error];
        if (!impl_->input) throw failure(@"input allocation", error);
        [impl_->input getMutableBytesWithHandler:^(void* bytes, NSInteger size, NSArray<NSNumber*>*) {
            std::memset(bytes, 0, static_cast<std::size_t>(size));
        }];
        impl_->features = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"embedding":impl_->input} error:&error];
        if (!impl_->features) throw failure(@"input binding", error);
    }
}
AnePle::~AnePle() = default;

void AnePle::project(std::span<const std::byte> staged, std::uint32_t rows, format::DType dtype,
                     std::span<float> keys, std::span<float> values) {
    const auto heads = std::size_t{rows} * config::ngram_heads;
    if (!rows || staged.size() % heads || keys.size() < rows * key_width || values.size() < rows * value_width)
        throw std::invalid_argument("invalid Engram projection buffers");
    const auto pitch = staged.size() / heads;
    const auto packed = dtype == format::DType::Q3_G64 ? format::engram_row_q3_bytes : format::engram_row_q4_bytes;
    if (pitch != packed && pitch != format::engram_page_bytes) throw std::invalid_argument("invalid Engram head stride");
    for (std::size_t offset = 0; offset < rows; offset += tile) {
        @autoreleasepool {
            const auto count = std::min<std::size_t>(tile, rows - offset);
            [impl_->input getMutableBytesWithHandler:^(void* data, NSInteger, NSArray<NSNumber*>* strides) {
                auto* dest = static_cast<_Float16*>(data);
                const auto cs = strides[1].unsignedIntegerValue, ts = strides[3].unsignedIntegerValue;
                for (std::size_t r = 0; r < count; ++r) {
                    for (std::size_t h = 0; h < config::ngram_heads; ++h) {
                        std::array<float, config::ngram_head_dim> decoded;
                        const auto head_offset = ((offset + r) * config::ngram_heads + h) * pitch;
                        unpack_head(staged.subspan(head_offset, pitch), dtype, decoded);
                        for (std::size_t j = 0; j < decoded.size(); ++j)
                            dest[(h * decoded.size() + j) * cs + r * ts] = static_cast<_Float16>(decoded[j]);
                    }
                }
            }];
            NSError* error = nil;
            auto prediction = [impl_->model predictionFromFeatures:impl_->features error:&error];
            if (!prediction) throw failure(@"Engram prediction", error);
            auto output = [prediction featureValueForName:@"projections"].multiArrayValue;
            if (!output) throw failure(@"Engram prediction output", nil);
            const auto cs = output.strides[1].unsignedIntegerValue, ts = output.strides[3].unsignedIntegerValue;
            [output getBytesWithHandler:^(const void* data, NSInteger) {
                const auto* src = static_cast<const _Float16*>(data);
                ane_model::transpose_tile(count, key_width, cs, ts, [&](auto row_index, auto tile_index) {
                    keys[offset * key_width + row_index] = src[tile_index];
                });
                ane_model::transpose_tile(count, value_width, cs, ts, [&](auto row_index, auto tile_index) {
                    values[offset * value_width + row_index] = src[key_width * cs + tile_index];
                });
            }];
        }
    }
    rows_processed_ += rows;
}
} // namespace qwen4
