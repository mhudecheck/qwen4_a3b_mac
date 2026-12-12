#include "q4m5_loader.hpp"
#include <cerrno>
#include <fcntl.h>
#include <numeric>
#include <sys/mman.h>
#include <sys/stat.h>
#include <system_error>
#include <unistd.h>

namespace qwen4::engine_detail {
std::uint64_t product(std::span<const std::uint64_t> dims) {
    return std::accumulate(dims.begin(), dims.end(), std::uint64_t{1}, mul);
}
std::uint64_t encoded_bytes(std::span<const std::uint64_t> dims, DType type) {
    const auto k = dims.back();
    switch (type) {
    case DType::FP16:
    case DType::BF16: return mul(product(dims), 2);
    case DType::FP32: return mul(product(dims), 4);
    case DType::Q4_BLOCK32:
        return mul(mul(product(dims.first(dims.size() - 1)), blocks(k)), sizeof(format::Q4Block32));
    case DType::Q3_G64:
        return mul(mul(product(dims.first(dims.size() - 1)), q3_blocks(k)), sizeof(format::Q3Block64));
    case DType::Q4_G64:
    case DType::Q4_G128: {
        const bool g64 = type == DType::Q4_G64;
        if (k % (g64 ? format::q4_g64_elements : format::q4_g128_elements)) break;
        return mul(product(dims.first(dims.size() - 1)),
                   g64 ? format::q4_g64_row_bytes(k) : format::q4_g128_row_bytes(k));
    }
    case DType::Q2_G64:
        if (k % format::q2_g64_elements) break;
        return mul(product(dims.first(dims.size() - 1)), format::q2_g64_row_bytes(k));
    case DType::INT4_TILE:
        if (dims.size() >= 2)
            return mul(mul(mul(product(dims.first(dims.size() - 2)), blocks(dims[dims.size() - 2])),
                           blocks(k)), sizeof(format::Int4Tile));
        break;
    }
    throw std::runtime_error("invalid tensor dtype or rank");
}

std::vector<WeightSpec> weight_specs() {
    std::vector<WeightSpec> specs;
    auto add = [&](std::string_view prefix, std::string_view suffix,
                   std::initializer_list<std::uint64_t> dims, bool expert = false, int layer = -1) {
        specs.push_back({std::string(prefix) + std::string(suffix), dims, expert, layer});
    };
    auto hc = [&](std::string prefix, int layer) {
        add(prefix, hf_keys::hc_mix_suffixes[0], {SH}, false, layer);
        add(prefix, hf_keys::hc_mix_suffixes[1], {R, SH}, false, layer);
        add(prefix, hf_keys::hc_mix_suffixes[2], {SH, R}, false, layer);
        if (layer >= 0) add(prefix, hf_keys::hc_inject_suffix, {S, SH}, false, layer);
    };
    add({}, hf_keys::embed_tokens, {V, H});
    add({}, hf_keys::lm_head, {V, H});
    hc(std::string(mixer), -1);
    for (std::uint32_t l = 0; l < num_hidden_layers; ++l) {
        const auto p = std::string(hf_keys::layer_prefix) + std::to_string(l) + ".";
        auto w = [&](std::string_view name, std::initializer_list<std::uint64_t> dims, bool expert = false) {
            add(p, name, dims, expert, l);
        };
        hc(p + std::string(hf_keys::attn_hc_prefix), l);
        hc(p + std::string(hf_keys::mlp_hc_prefix), l);
        if (layer_types[l] == LayerType::linear_attention) {
            w("linear_attn.A_log", {DH}); w("linear_attn.conv1d.weight", {DQKV, 1, C});
            w("linear_attn.dt_bias", {DH}); w("linear_attn.in_proj_a.weight", {DH, H});
            w("linear_attn.in_proj_b.weight", {DH, H}); w("linear_attn.in_proj_qkv.weight", {DQKV, H});
            w("linear_attn.in_proj_z.weight", {DV, H}); w("linear_attn.norm.weight", {DVD});
            w("linear_attn.out_proj.weight", {H, DV});
        } else {
            w("self_attn.indexer.index_qk_proj.weight", {indexer_qk_dim, H});
            w("self_attn.indexer.k_layernorm.weight", {indexer_head_dim});
            w("self_attn.indexer.q_layernorm.weight", {indexer_head_dim});
            w("self_attn.k_norm.weight", {head_dim}); w("self_attn.k_proj.weight", {KV, H});
            w("self_attn.o_proj.weight", {H, Q}); w("self_attn.q_norm.weight", {head_dim});
            w("self_attn.q_proj.weight", {2 * Q, H}); w("self_attn.v_proj.weight", {KV, H});
        }
        w("mlp.experts.down_proj", {E, H, I}, true);
        w("mlp.experts.gate_up_proj", {E, 2 * I, H}, true);
        w("mlp.gate.weight", {E, H}); w("mlp.shared_expert.down_proj.weight", {H, SI});
        w("mlp.shared_expert.gate_proj.weight", {SI, H}); w("mlp.shared_expert.up_proj.weight", {SI, H});
        w("mlp.shared_expert_gate.weight", {1, H});
        if (l + 1 == ple_layer_ids[0]) {
            w("ple.conv1d.weight", {SH, 1, ple_conv_kernel_size}); w("ple.key_proj.weight", {SH, ple_embed_dim});
            w("ple.norm_conv.weight", {SH}); w("ple.norm_key.weight", {SH}); w("ple.norm_query.weight", {SH});
            w("ple.value_proj.weight", {H, ple_embed_dim});
        }
    }
    return specs;
}

std::vector<WeightSpec> mtp_weight_specs() {
    std::vector<WeightSpec> specs;
    specs.reserve(31);
    auto add = [&](std::string_view prefix, std::string_view suffix,
                   std::initializer_list<std::uint64_t> dims, bool expert = false, int layer = -1) {
        specs.push_back({std::string(prefix) + std::string(suffix), dims, expert, layer});
    };
    auto hc = [&](std::string prefix, int layer) {
        add(prefix, hf_keys::hc_mix_suffixes[0], {SH}, false, layer);
        add(prefix, hf_keys::hc_mix_suffixes[1], {R, SH}, false, layer);
        add(prefix, hf_keys::hc_mix_suffixes[2], {SH, R}, false, layer);
        if (layer >= 0) add(prefix, hf_keys::hc_inject_suffix, {S, SH}, false, layer);
    };
    // MTP pre-FC norms & projections (4 tensors)
    add({}, "mtp.pre_fc_norm_embedding.weight", {H});
    add({}, "mtp.pre_fc_norm_hidden.weight", {SH});
    add({}, "mtp.fc_embedding.weight", {H, H});
    add({}, "mtp.fc_hidden.weight", {H, H});
    // MTP final hyper-connection mixer (3 tensors)
    hc(std::string(hf_keys::mtp_mixer_prefix), -1);
    // MTP layer 0 (24 tensors: attn_hc 4 + mlp_hc 4 + qsa 9 + moe 7)
    const auto p = std::string(hf_keys::mtp_layer_prefix) + "0.";
    auto w = [&](std::string_view name, std::initializer_list<std::uint64_t> dims, bool expert = false) {
        add(p, name, dims, expert, 0);
    };
    hc(p + std::string(hf_keys::attn_hc_prefix), 0);
    hc(p + std::string(hf_keys::mlp_hc_prefix), 0);
    w("self_attn.q_proj.weight", {2 * Q, H});
    w("self_attn.k_proj.weight", {KV, H});
    w("self_attn.v_proj.weight", {KV, H});
    w("self_attn.o_proj.weight", {H, Q});
    w("self_attn.q_norm.weight", {head_dim});
    w("self_attn.k_norm.weight", {head_dim});
    w("self_attn.indexer.index_qk_proj.weight", {indexer_qk_dim, H});
    w("self_attn.indexer.q_layernorm.weight", {indexer_head_dim});
    w("self_attn.indexer.k_layernorm.weight", {indexer_head_dim});
    w("mlp.gate.weight", {E, H});
    w("mlp.experts.gate_up_proj", {E, 2 * I, H}, true);
    w("mlp.experts.down_proj", {E, H, I}, true);
    w("mlp.shared_expert.gate_proj.weight", {SI, H});
    w("mlp.shared_expert.up_proj.weight", {SI, H});
    w("mlp.shared_expert.down_proj.weight", {H, SI});
    w("mlp.shared_expert_gate.weight", {1, H});
    return specs;
}

CheckpointMapping::CheckpointMapping(const std::filesystem::path& path) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
    if (fd == -1) throw std::system_error(errno, std::generic_category(), "open " + path.string());
    const struct Close { int fd; ~Close() { ::close(fd); } } close_on_exit{fd};
    struct stat st{};
    if (::fstat(fd, &st) != 0) throw std::system_error(errno, std::generic_category(), "stat " + path.string());
    if (!S_ISREG(st.st_mode) || st.st_size < static_cast<off_t>(sizeof(format::Q4M5Header)) ||
        static_cast<std::uint64_t>(st.st_size) > std::numeric_limits<std::size_t>::max())
        throw std::runtime_error("not a valid-size regular .q4m5: " + path.string());
    len = static_cast<std::size_t>(st.st_size);
    void* p = ::mmap(nullptr, len, PROT_READ, MAP_SHARED, fd, 0);
    if (p == MAP_FAILED) throw std::system_error(errno, std::generic_category(), "mmap " + path.string());
    addr = static_cast<std::byte*>(p);
}

Q4M5File::Q4M5File(const std::filesystem::path& path) : mapping_(path) {
    const auto size = mapping_.len;
    get(0, std::as_writable_bytes(std::span(&header_, 1)));
    const auto& h = header_;
    const auto dir_bytes = mul(h.tensor_count, sizeof(format::TensorDirectoryEntry));
    if (h.magic != format::q4m5_magic || h.version != format::q4m5_version ||
        h.header_bytes != sizeof(h) || h.directory_entry_bytes != sizeof(format::TensorDirectoryEntry) ||
        !h.tensor_count || h.tensor_count > 100'000 || h.file_bytes != size ||
        h.directory_offset < sizeof(h) || h.directory_offset % 8 ||
        h.data_offset > size || h.data_offset % format::q4m5_tensor_alignment ||
        h.directory_offset > h.data_offset || dir_bytes > h.data_offset - h.directory_offset ||
        (h.flags & ~format::q4m5_valid_flags_mask) || !zero(h.reserved))
        throw std::runtime_error("invalid .q4m5 v1 header");
    std::vector<format::TensorDirectoryEntry> records(h.tensor_count);
    get(h.directory_offset, std::as_writable_bytes(std::span(records)));
    std::vector<std::pair<std::uint64_t, std::uint64_t>> extents;
    for (const auto& e : records) {
        const auto end = std::find(e.name.begin(), e.name.end(), '\0');
        if (end == e.name.begin() || end == e.name.end() || !zero(std::span(end, e.name.end())) ||
            !e.rank || e.rank > e.shape.size() || !zero(std::span(e.shape).subspan(e.rank)) ||
            !zero(e.reserved) || e.offset < h.data_offset || e.offset % format::q4m5_tensor_alignment ||
            e.offset > size || e.byte_size > size - e.offset)
            throw std::runtime_error("invalid .q4m5 tensor directory entry");
        const auto shape = std::span(e.shape).first(e.rank);
        if (std::ranges::find(shape, 0) != shape.end() || e.byte_size != encoded_bytes(shape, e.dtype) ||
            !entries_.emplace(std::string(e.name.begin(), end), e).second)
            throw std::runtime_error("invalid .q4m5 tensor shape, size or duplicate name");
        extents.emplace_back(e.offset, e.offset + e.byte_size);
    }
    std::ranges::sort(extents);
    auto last = h.data_offset;
    for (const auto& [start, end] : extents) {
        if (start < last) throw std::runtime_error("overlapping .q4m5 tensors");
        last = end;
    }
    // C8(c): Advise MADV_RANDOM on CPU-only embed_tokens so host token lookups never prefetch 286 MB.
    // GPU weight chunks are advised MADV_WILLNEED individually in load_checkpoint() so skipped
    // tensors (e.g. input_mix_weight_up.weight repacked directly from mmap) don't bloat RSS.
    const auto page = static_cast<std::size_t>(::getpagesize());
    const auto floor_page = [page](std::size_t n) { return n / page * page; };
    const auto ceil_page = [page](std::size_t n) { return (n + page - 1) / page * page; };
    if (const auto it = entries_.find(hf_keys::embed_tokens); it != entries_.end()) {
        const auto embed_off = static_cast<std::size_t>(it->second.offset);
        const auto embed_end = embed_off + static_cast<std::size_t>(it->second.byte_size);
        const auto rand_start = ceil_page(embed_off);
        const auto rand_end = embed_end == size ? size : floor_page(embed_end);
        if (rand_end > rand_start) mapping_.advise(rand_start, rand_end - rand_start, MADV_RANDOM);
    }
}

const format::TensorDirectoryEntry& Q4M5File::lookup(const WeightSpec& w) const {
    auto it = entries_.find(w.name);
    if (it == entries_.end()) throw std::runtime_error("missing tensor: " + w.name);
    const auto& e = it->second;
    if (!std::ranges::equal(w.shape, std::span(e.shape).first(e.rank)))
        throw std::runtime_error("tensor has wrong shape: " + w.name);
    const bool supported = w.expert ? (e.dtype == DType::Q4_G128 || e.dtype == DType::Q3_G64 ||
            e.dtype == DType::Q2_G64 || e.dtype == DType::Q4_BLOCK32 || e.dtype == DType::INT4_TILE) :
        (e.dtype == DType::FP16 || e.dtype == DType::BF16 || e.dtype == DType::FP32 ||
         (w.shape.size() == 2 && (e.dtype == DType::Q3_G64 || e.dtype == DType::Q4_G64 || e.dtype == DType::Q4_BLOCK32)));
    if (!supported)
        throw std::runtime_error("tensor has unsupported dtype: " + w.name);
    if (w.expert && fwht_moe_down() && (e.dtype == DType::Q4_BLOCK32 || e.dtype == DType::INT4_TILE))
        throw std::runtime_error("FWHT requires Q2_G64, Q3_G64 or Q4_G128 routed experts: " + w.name);
    return e;
}

DType Q4M5File::storage_dtype(const WeightSpec& w) const {
    const auto wire = lookup(w).dtype;
    if (w.name == hf_keys::embed_tokens) return wire;
    if (wire == DType::INT4_TILE) return DType::Q4_BLOCK32;
    if (wire == DType::BF16 || wire == DType::FP32) return DType::FP16;
    return wire;
}

const format::TensorDirectoryEntry& Q4M5File::entry(std::string_view name) const {
    const auto it = entries_.find(name);
    if (it == entries_.end()) throw std::runtime_error("missing tensor: " + std::string(name));
    return it->second;
}

void Q4M5File::read(const WeightSpec& w, std::span<std::byte> dest) const {
    const auto& e = lookup(w);
    if (e.dtype == storage_dtype(w)) {
        get(e.offset, dest);
    } else if (e.dtype == DType::INT4_TILE) {
        const auto n = w.shape[1], k_blocks = blocks(w.shape[2]);
        std::vector<format::Int4Tile> strip(k_blocks);
        auto offset = e.offset;
        for (std::uint64_t layer = 0; layer < w.shape[0]; ++layer) {
            for (std::uint64_t row = 0; row < n; row += 32) {
                get(offset, std::as_writable_bytes(std::span(strip)));
                offset += k_blocks * sizeof(format::Int4Tile);
                for (std::uint64_t i = 0; i < std::min<std::uint64_t>(n - row, 32); ++i)
                    for (std::uint64_t j = 0; j < k_blocks; ++j) {
                        format::Q4Block32 b{strip[j].scale_fp16[i], {}};
                        std::copy_n(strip[j].packed.begin() + i * 16, 16, b.packed.begin());
                        const auto bidx = ((layer * n + row + i) * k_blocks + j) * sizeof(b);
                        std::memcpy(dest.data() + bidx, &b, sizeof(b));
                    }
            }
        }
    } else {
        const std::size_t width = e.dtype == DType::BF16 ? 2 : 4;
        for (std::size_t i = 0; i < dest.size() / 2; ++i) {
            const auto value = to_fp16(address(e.offset + i * width), width);
            if (!std::isfinite(static_cast<float>(value))) throw std::runtime_error("nonfinite: " + w.name);
            std::memcpy(dest.data() + i * 2, &value, 2);
        }
    }
}

Half Q4M5File::to_fp16(const std::byte* src, std::size_t width) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, src, width);
    if (width == 2) bits <<= 16;
    return static_cast<Half>(std::bit_cast<float>(bits));
}

void CheckpointMapping::advise(std::size_t offset, std::size_t bytes, int advice) const noexcept {
    if (!bytes || offset >= len) return;
    const std::size_t clamped = std::min(bytes, len - offset);
    (void)::madvise(addr + offset, clamped, advice); // Advisory only; mapping remains usable if not honored.
}
CheckpointMapping::~CheckpointMapping() { ::munmap(addr, len); }

bool is_hc_mix_up_tensor(std::string_view name) noexcept {
    return name.ends_with(hf_keys::hc_mix_suffixes[2]);
}

bool should_skip_gpu_hc_up(const Q4M5File& file, const WeightSpec& w, std::uint64_t page) {
    if (!is_hc_mix_up_tensor(w.name)) return false;
    const auto& e = file.lookup(w);
    return e.dtype == DType::Q4_G64 && file.storage_dtype(w) == DType::Q4_G64 &&
           (e.offset % page == 0) && (e.byte_size % page == 0) &&
           e.byte_size == std::uint64_t{SH} * format::q4_g64_row_bytes(R);
}

std::vector<MappedChunk> plan_mapped_chunks(const Q4M5File& file, const std::vector<WeightSpec>& specs,
                                           std::uint64_t max_buffer_bytes, bool skip_q4_hc_up, bool isolate_experts) {
    // On Apple Silicon this is 16 KiB. Use the VM page size rather than
    // confusing it with the checkpoint's minimum tensor alignment (256 B).
    const auto page = static_cast<std::uint64_t>(::getpagesize());
    const auto floor_page = [page](std::uint64_t n) { return n / page * page; };
    const auto ceil_page = [page, floor_page](std::uint64_t n) { return floor_page(n + page - 1); };
    const auto limit = floor_page(std::min<std::uint64_t>(4ull << 30, max_buffer_bytes));
    std::vector<const WeightSpec*> ordered;
    const format::TensorDirectoryEntry* embed = nullptr;
    const format::TensorDirectoryEntry* lm_head = nullptr;
    for (const auto& w : specs) {
        const auto& e = file.lookup(w);
        if (w.name == hf_keys::embed_tokens) {
            embed = &e;
        } else if (skip_q4_hc_up && should_skip_gpu_hc_up(file, w, page)) {
            // Repacked directly from CPU mmap into up_repacked (~99 MB GPU residency saved!).
            continue;
        } else if (e.dtype == file.storage_dtype(w)) {
            if (w.name == hf_keys::lm_head) lm_head = &e;
            ordered.push_back(&w);
        }
    }
    bool lm_head_wrapped = false;
    std::uint64_t lm_first = 0, lm_end = 0;
    if (lm_head) {
        lm_first = floor_page(lm_head->offset);
        lm_end = ceil_page(lm_head->offset + lm_head->byte_size);
        lm_head_wrapped = (lm_end - lm_first <= limit) &&
                          !(embed && lm_first < embed->offset + embed->byte_size && lm_end > embed->offset);
    }
    std::ranges::sort(ordered, {}, [&](const WeightSpec* w) { return file.lookup(*w).offset; });
    std::vector<MappedChunk> chunks;
    for (const auto* w : ordered) {
        const auto& e = file.lookup(*w);
        const auto first = floor_page(e.offset), end = ceil_page(e.offset + e.byte_size);
        // On legacy files a GPU tensor may share a VM page with the CPU
        // embedding. Copy just those boundary tensors, not the embedding pages.
        if (end - first > limit || (embed && first < embed->offset + embed->byte_size && end > embed->offset)) continue;
        const bool is_lm_head = w->name == hf_keys::lm_head;
        // Isolate lm_head.weight into its own standalone shared chunk so MTP can bind it
        // without pulling any neighboring base transformer weights into residency_mtp.
        if (!is_lm_head && lm_head_wrapped && first < lm_end && end > lm_first) continue;
        if (is_lm_head) {
            chunks.push_back({first, end, {w}, true});
            continue;
        }
        if (chunks.empty() || chunks.back().is_shared || first > chunks.back().end || end - chunks.back().first > limit ||
            (isolate_experts && (w->expert || chunks.back().tensors.back()->expert)))
            chunks.push_back({first, end, {}, false});
        auto& chunk = chunks.back();
        chunk.end = std::max(chunk.end, end);
        chunk.tensors.push_back(w);
    }
    return chunks;
}
} // namespace qwen4::engine_detail
