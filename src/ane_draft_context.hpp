#pragma once

#include "dflash_shape.hpp"
#include <array>
#include <filesystem>
#include <memory>
#include <span>

namespace qwen4 {
class AneDraftContext {
public:
    static constexpr std::uint32_t tile = 32;
    static constexpr std::uint32_t kv_dim = dflash_shape::dflash2_num_kv_heads * dflash_shape::dflash2_head_dim;
    static constexpr std::uint32_t parts = 2 * dflash_shape::dflash2_num_layers;
    using Weights = std::array<std::span<const std::byte>, 2 + parts>;

    AneDraftContext(const std::filesystem::path& model_path, const Weights& weights);
    ~AneDraftContext();
    // Input [rows, tap channels]. Output [layer, key/value, rows, KV channels].
    void project(std::span<const float> taps, std::uint32_t rows, std::span<float> kv);
    [[nodiscard]] std::uint64_t rows_processed() const noexcept { return rows_processed_; }

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    std::uint64_t rows_processed_ = 0;
};
} // namespace qwen4
