#pragma once

#include "qwen4/config.hpp"
#include <filesystem>
#include <memory>
#include <span>

namespace qwen4 {

// Projects packed Engram rows into the model's layer-1 keys and values.
class AnePle {
public:
    AnePle(const std::filesystem::path& model_path, std::span<const std::byte> key_weights,
           std::span<const std::byte> value_weights);
    ~AnePle();
    void project(std::span<const std::byte> staged, std::uint32_t rows, format::DType format,
                 std::span<float> keys, std::span<float> values);
    [[nodiscard]] std::uint64_t rows_processed() const noexcept { return rows_processed_; }
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    std::uint64_t rows_processed_ = 0;
};
} // namespace qwen4
