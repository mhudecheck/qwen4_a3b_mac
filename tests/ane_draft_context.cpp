// Opt-in Apple Neural Engine regression. Run with a DFlash2 checkpoint and its exported Core ML package.
#include "../src/ane_draft_context.hpp"
#include "qwen4/cpu_ref.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <vector>

namespace {
using namespace qwen4;
using Projection = AneDraftContext;
constexpr auto hidden = config::hidden_size;
constexpr auto channels = dflash_shape::dflash2_fc_in_dim;
constexpr auto kv_dim = Projection::kv_dim;

struct Tensor {
    format::DType dtype;
    std::vector<std::byte> data;
};

std::vector<Tensor> load_weights(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    file.exceptions(std::ios::failbit | std::ios::badbit);
    format::Q4M5Header h;
    file.read(reinterpret_cast<char*>(&h), sizeof(h));
    if (h.magic != format::q4m5_magic || h.directory_entry_bytes != sizeof(format::TensorDirectoryEntry))
        throw std::runtime_error("Expected Q4M5 draft checkpoint");
    file.seekg(h.directory_offset);
    std::map<std::string, format::TensorDirectoryEntry> entries;
    for (std::uint32_t i = 0; i < h.tensor_count; ++i) {
        format::TensorDirectoryEntry e;
        file.read(reinterpret_cast<char*>(&e), sizeof(e));
        entries.emplace(std::string(e.name.begin(), std::find(e.name.begin(), e.name.end(), '\0')), e);
    }
    std::vector<std::string> names{"fc.weight", "hidden_norm.weight"};
    for (unsigned layer = 0; layer < dflash_shape::dflash2_num_layers; ++layer)
        for (auto kind : {"k", "v"})
            names.push_back("layers." + std::to_string(layer) + ".self_attn." + kind + "_proj.weight");
    std::vector<Tensor> result;
    for (const auto& name : names) {
        const auto& e = entries.at(name);
        file.seekg(e.offset);
        auto& t = result.emplace_back(Tensor{e.dtype, std::vector<std::byte>(e.byte_size)});
        file.read(reinterpret_cast<char*>(t.data.data()), e.byte_size);
    }
    return result;
}

float fp16(const std::byte* bytes) {
    _Float16 value;
    std::memcpy(&value, bytes, sizeof(value));
    return value;
}

std::vector<float> project_reference(const Tensor& t, std::span<const float> x, std::size_t n) {
    std::vector<float> result(n);
    if (t.dtype == format::DType::Q4_G64) {
        cpu_ref::q4_g64_matvec(x, t.data, result);
        return result;
    }
    if (t.dtype != format::DType::FP16 || t.data.size() != n * x.size() * sizeof(_Float16))
        throw std::runtime_error("Unexpected projection dtype or dimensions");
    for (std::size_t row = 0; row < n; ++row)
        for (std::size_t c = 0; c < x.size(); ++c)
            result[row] += x[c] * fp16(t.data.data() + (row * x.size() + c) * sizeof(_Float16));
    return result;
}

void verify(const std::filesystem::path& checkpoint, const std::filesystem::path& model) {
    auto tensors = load_weights(checkpoint);
    Projection::Weights weights;
    for (std::size_t i = 0; i < weights.size(); ++i) weights[i] = tensors.at(i).data;
    tensors.at(3).data.at(0) ^= std::byte{1};
    bool rejected = false;
    try { Projection mismatched(model, weights); }
    catch (const std::invalid_argument&) { rejected = true; }
    if (!rejected) throw std::runtime_error("Accepted modified layer-0 V projection");
    tensors[3].data[0] ^= std::byte{1};

    Projection backend(model, weights);
    constexpr unsigned tile = Projection::tile, offset = 11, count = 3;
    std::vector<float> taps(tile * channels), full(tile * Projection::parts * kv_dim), partial(count * Projection::parts * kv_dim);
    for (std::size_t i = 0; i < taps.size(); ++i) taps[i] = std::sin(i * 0.005f) * 0.1f;
    backend.project(taps, tile, full);
    const auto subset = std::span(taps).subspan(offset * channels, count * channels);
    backend.project(subset, count, partial);
    if (backend.rows_processed() != tile + count) throw std::runtime_error("Wrong ANE row count");

    auto x = project_reference(tensors[0], subset.first(channels), hidden);
    const float scale = 1 / std::sqrt(std::inner_product(x.begin(), x.end(), x.begin(), 0.0f) / hidden + 1e-6f);
    if (tensors[1].data.size() != hidden * 2) throw std::runtime_error("Wrong normalization dimensions");
    for (std::size_t i = 0; i < hidden; ++i) x[i] *= scale * fp16(tensors[1].data.data() + 2*i);
    for (unsigned part = 0; part < Projection::parts; ++part) {
        const auto expected = project_reference(tensors[2 + part], x, kv_dim);
        double squared_error = 0, squared_ref = 0;
        for (unsigned c = 0; c < kv_dim; ++c) {
            const float diff = partial[part * count * kv_dim + c] - expected[c];
            squared_error += diff * diff;
            squared_ref += expected[c] * expected[c];
            for (unsigned r = 0; r < count; ++r) {
                const float a = full[(part * tile + offset + r) * kv_dim + c];
                const float b = partial[(part * count + r) * kv_dim + c];
                if (!(std::abs(a - b) <= 1e-4f)) throw std::runtime_error("Partial tile differs from full tile");
            }
        }
        if (!(squared_error <= 1e-4 * squared_ref)) throw std::runtime_error("ANE projection differs from FP32 reference");
    }

    // Target verification can project a whole proposal before deciding which rows to commit.
    constexpr unsigned max_verifier_rows = 8;
    std::vector<float> projected_prefix(max_verifier_rows * Projection::parts * kv_dim);
    for (unsigned rows = 1; rows <= max_verifier_rows; ++rows) {
        backend.project(taps, rows, projected_prefix);
        const auto bytes = std::size_t{rows} * kv_dim * sizeof(float);
        for (unsigned part = 0; part < Projection::parts; ++part) {
            if (std::memcmp(full.data() + part * tile * kv_dim,
                            projected_prefix.data() + part * rows * kv_dim, bytes) != 0)
                throw std::runtime_error("ANE projection changed with the number of committed rows");
        }
    }
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 3) { std::cerr << "usage: test-ane-draft-context DFLASH2 COREML_MODEL\n"; return 2; }
    try { verify(argv[1], argv[2]); }
    catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
    std::cout << "Checkpoint binding, ANE placement, FP32 reference and partial tile layout passed\n";
}
