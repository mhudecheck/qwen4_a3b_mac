// Opt-in production ANE projection regression using the checkpoint's packed weights and Engram rows.
#include "../src/ane_ple.hpp"
#include "qwen4/cpu_ref.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace qwen4;
namespace cfg = config;
namespace fmt = format;
using Bytes = std::vector<std::byte>;
constexpr std::size_t rows = 35, key_width = cfg::hc_hidden_size, value_width = cfg::hidden_size;
constexpr std::size_t width = cfg::ple_embed_dim, heads = cfg::ngram_heads;

Bytes projection_weights(const std::filesystem::path& path, std::string_view name, std::size_t output_width) {
    std::ifstream file(path, std::ios::binary);
    file.exceptions(std::ios::failbit | std::ios::badbit);
    fmt::Q4M5Header header{};
    file.read(reinterpret_cast<char*>(&header), sizeof(header));
    if (header.magic != fmt::q4m5_magic || header.directory_entry_bytes != sizeof(fmt::TensorDirectoryEntry))
        throw std::runtime_error("Expected Q4M5 checkpoint");
    file.seekg(header.directory_offset);
    for (unsigned i = 0; i < header.tensor_count; ++i) {
        fmt::TensorDirectoryEntry e{};
        file.read(reinterpret_cast<char*>(&e), sizeof(e));
        const auto end = std::find(e.name.begin(), e.name.end(), '\0');
        if (name != std::string_view(e.name.data(), end - e.name.begin())) continue;
        if (e.dtype != fmt::DType::Q4_G64 || e.rank != 2 || e.shape[0] != output_width || e.shape[1] != width ||
            e.byte_size != output_width * fmt::q4_g64_row_bytes(width))
            throw std::runtime_error("Unexpected Q4_G64 projection layout: " + std::string(name));
        Bytes data(e.byte_size);
        file.seekg(e.offset);
        file.read(reinterpret_cast<char*>(data.data()), data.size());
        return data;
    }
    throw std::runtime_error("Missing checkpoint tensor: " + std::string(name));
}

struct Inputs {
    fmt::DType dtype;
    std::size_t pitch;
    Bytes compact, padded;
    std::vector<float> decoded;
};

Inputs read_rows(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    file.exceptions(std::ios::failbit | std::ios::badbit);
    fmt::EngramHeader header{};
    file.read(reinterpret_cast<char*>(&header), sizeof(header));
    if (header.magic != fmt::engram_magic || header.head_count != heads || header.head_dim != cfg::ngram_head_dim)
        throw std::runtime_error("Unexpected Engram header");
    const auto dtype = header.row_format;
    if (dtype != fmt::DType::Q4_G64 && dtype != fmt::DType::Q3_G64 && dtype != fmt::DType::Q4_BLOCK32)
        throw std::runtime_error("Unsupported Engram encoding");
    const auto pitch = dtype == fmt::DType::Q3_G64 ? fmt::engram_row_q3_bytes : fmt::engram_row_q4_bytes;
    Inputs result{dtype, pitch, Bytes(rows * heads * pitch),
                  Bytes(rows * heads * fmt::engram_page_bytes, std::byte{0xA5}), std::vector<float>(rows * width)};
    for (std::size_t h = 0; h < heads; ++h) {
        if (header.prime_vocab_sizes[h] < rows) throw std::runtime_error("Engram table is too short");
        file.seekg(header.head_file_offsets[h]);
        for (std::size_t row = 0; row < rows; ++row) {
            const auto idx = row * heads + h;
            auto packed = std::span(result.compact).subspan(idx * pitch, pitch);
            file.read(reinterpret_cast<char*>(packed.data()), pitch);
            file.seekg(header.row_stride_bytes() - pitch, std::ios::cur);
            std::copy(packed.begin(), packed.end(), result.padded.begin() + idx * fmt::engram_page_bytes);
            auto dest = std::span(result.decoded).subspan(idx * cfg::ngram_head_dim, cfg::ngram_head_dim);
            if (dtype == fmt::DType::Q4_G64) {
                cpu_ref::dequantize_q4_g64_row(packed, dest);
            } else if (dtype == fmt::DType::Q3_G64) {
                std::array<fmt::Q3Block64, cfg::ngram_head_dim / fmt::q3_block_elements> blocks;
                std::memcpy(blocks.data(), packed.data(), sizeof(blocks));
                cpu_ref::dequantize_q3_g64_row(blocks, dest);
            } else {
                std::array<fmt::Q4Block32, fmt::engram_row_blocks> blocks;
                std::memcpy(blocks.data(), packed.data(), sizeof(blocks));
                for (std::size_t b = 0; b < blocks.size(); ++b)
                    cpu_ref::dequantize_q4_block(blocks[b], dest.subspan(b * 32, 32));
            }
        }
    }
    return result;
}

double check_projection(const Inputs& input, std::span<const std::byte> weights,
                        std::size_t channels, std::span<const float> actual) {
    std::vector<float> expected(channels);
    double max_relative_rms = 0;
    for (std::size_t r = 0; r < rows; ++r) {
        cpu_ref::q4_g64_matvec(std::span(input.decoded).subspan(r * width, width), weights, expected);
        double err = 0, norm = 0;
        for (std::size_t c = 0; c < channels; ++c) {
            const double diff = actual[r * channels + c] - expected[c];
            err += diff * diff;
            norm += double(expected[c]) * expected[c];
        }
        if (!(err <= 1e-4 * norm) || !std::isfinite(norm))
            throw std::runtime_error("ANE projection exceeds 1% relative RMS error at row " + std::to_string(r));
        if (norm > 0) max_relative_rms = std::max(max_relative_rms, std::sqrt(err / norm));
    }
    return max_relative_rms;
}

struct Output {
    std::vector<float> keys, values;
    explicit Output(std::size_t count) : keys(count * key_width, std::numeric_limits<float>::quiet_NaN()),
                                         values(count * value_width, std::numeric_limits<float>::quiet_NaN()) {}
};

void verify(const std::filesystem::path& base, const std::filesystem::path& engram, const std::filesystem::path& model) {
    auto key = projection_weights(base, "model.language_model.layers.1.ple.key_proj.weight", key_width);
    auto value = projection_weights(base, "model.language_model.layers.1.ple.value_proj.weight", value_width);
    for (auto* tensor : {&key, &value}) {
        (*tensor)[0] ^= std::byte{1};
        bool rejected = false;
        try { AnePle wrong(model, key, value); }
        catch (const std::invalid_argument&) { rejected = true; }
        if (!rejected) throw std::runtime_error("Accepted a mismatched projection digest");
        (*tensor)[0] ^= std::byte{1};
    }

    const auto input = read_rows(engram);
    AnePle backend(model, key, value);
    Output compact(rows), padded(rows);
    backend.project(input.compact, rows, input.dtype, compact.keys, compact.values);
    backend.project(input.padded, rows, input.dtype, padded.keys, padded.values);
    if (compact.keys != padded.keys || compact.values != padded.values)
        throw std::runtime_error("Compact and padded projections differ");

    // Relocate rows 31..34 to columns 0..3, crossing the original 32-row tile boundary.
    constexpr std::size_t start = 31, count = rows - start;
    Output tail(count);
    backend.project(std::span(input.compact).subspan(start * heads * input.pitch), count, input.dtype,
                    tail.keys, tail.values);
    if (!std::equal(tail.keys.begin(), tail.keys.end(), compact.keys.begin() + start * key_width) ||
        !std::equal(tail.values.begin(), tail.values.end(), compact.values.begin() + start * value_width))
        throw std::runtime_error("Partial tile differs from multi-tile projection");
    if (backend.rows_processed() != rows * 2 + count) throw std::runtime_error("Incorrect projected row count");
    const auto key_err = check_projection(input, key, key_width, compact.keys);
    const auto value_err = check_projection(input, value, value_width, compact.values);
    std::cout << "PASS: both digests, compact and padded layout, 35-row projection and 4-row tail; "
              << "maximum per-row relative RMS error: key=" << key_err << " value=" << value_err << '\n';
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 4) { std::cerr << "usage: test-ane-ple BASE ENGRAM COREML_MODEL\n"; return 2; }
    try { verify(argv[1], argv[2], argv[3]); }
    catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
