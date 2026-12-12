#pragma once
#include "engine_dimensions.hpp"
#include <map>
#include <string>
#include <vector>

namespace qwen4::engine_detail {
struct WeightSpec {
    std::string name;
    std::vector<std::uint64_t> shape;
    bool expert;
    int layer;
};

std::uint64_t product(std::span<const std::uint64_t> dims);
std::uint64_t encoded_bytes(std::span<const std::uint64_t> dims, DType type);
std::vector<WeightSpec> weight_specs();
std::vector<WeightSpec> mtp_weight_specs();

// Tensor addresses and directory entries borrow this read-only mapping.
// Keep the owner alive for the lifetime of any Metal buffer views.
class CheckpointMapping {
public:
    explicit CheckpointMapping(const std::filesystem::path& path);
    void advise(std::size_t offset, std::size_t bytes, int advice) const noexcept;
    ~CheckpointMapping();
    CheckpointMapping(const CheckpointMapping&) = delete;
    CheckpointMapping& operator=(const CheckpointMapping&) = delete;
    std::byte* addr;
    std::size_t len;
};

class Q4M5File {
public:
    explicit Q4M5File(const std::filesystem::path& path);
    bool normalize_topk() const { return (header_.flags & format::q4m5_flag_norm_topk_prob) != 0; }
    bool interleaved_gate_up() const { return (header_.flags & format::q4m5_flag_interleaved_gate_up) != 0; }
    bool fwht_moe_down() const { return (header_.flags & format::q4m5_flag_fwht_moe_down) != 0; }
    const format::TensorDirectoryEntry& lookup(const WeightSpec& w) const;
    DType storage_dtype(const WeightSpec& w) const;
    std::byte* address(std::uint64_t offset) const { return mapping_.addr + offset; }
    std::uint64_t file_bytes() const noexcept { return header_.file_bytes; }
    const std::map<std::string, format::TensorDirectoryEntry, std::less<>>& entries() const noexcept { return entries_; }
    const format::TensorDirectoryEntry& entry(std::string_view name) const;
    void advise(std::uint64_t offset, std::uint64_t bytes, int advice) const noexcept {
        mapping_.advise(static_cast<std::size_t>(offset), static_cast<std::size_t>(bytes), advice);
    }
    void read(const WeightSpec& w, std::span<std::byte> dest) const;
    static Half to_fp16(const std::byte* src, std::size_t width);
private:
    template<class Range> static bool zero(const Range& r) {
        return std::ranges::all_of(r, [](auto v) { return v == 0; });
    }
    void get(std::uint64_t offset, std::span<std::byte> out) const {
        if (offset > mapping_.len || out.size() > mapping_.len - offset)
            throw std::runtime_error("short read from .q4m5");
        std::memcpy(out.data(), address(offset), out.size());
    }
    CheckpointMapping mapping_;
    format::Q4M5Header header_{};
    std::map<std::string, format::TensorDirectoryEntry, std::less<>> entries_;
};

struct MappedChunk {
    std::uint64_t first, end;
    std::vector<const WeightSpec*> tensors;
    bool is_shared = false;
};

bool is_hc_mix_up_tensor(std::string_view name) noexcept;
bool should_skip_gpu_hc_up(const Q4M5File& file, const WeightSpec& w, std::uint64_t page);
std::vector<MappedChunk> plan_mapped_chunks(const Q4M5File& file, const std::vector<WeightSpec>& specs,
                                           std::uint64_t max_buffer_bytes, bool skip_q4_hc_up = false,
                                           bool isolate_experts = false);
} // namespace qwen4::engine_detail
