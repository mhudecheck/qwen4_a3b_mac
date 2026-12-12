#pragma once

#include "dflash_selector.hpp"
#include <CommonCrypto/CommonDigest.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <arm_neon.h>
#include <stdexcept>

namespace qwen4::distill {

// Add a recurrent correction to the rank-256 bilinear selector query before
// the existing successor dots. State is reset for every speculative block.
class MicroHead {
    static constexpr std::uint32_t D = 32, R = dflash_shape::dflash2_selector_rank;
    static_assert(R == 256 && dflash_shape::dflash2_selector_top_k == 16);
    std::array<float, 3 * R * D + D * D> parameters_{};
public:
    using Digest = std::array<unsigned char, CC_SHA256_DIGEST_LENGTH>;
    using State = std::array<float, D>;
    using Query = std::array<float, R>;

    static MicroHead load(const std::filesystem::path& path, const Digest& expected_draft) {
        MicroHead model;
        std::ifstream in(path, std::ios::binary);
        const auto read = [&](auto& value) {
            if (!in.read(reinterpret_cast<char*>(value.data()), sizeof(value)))
                throw std::runtime_error("Truncated selector micro-head");
        };
        std::array<char, 8> magic{};
        std::array<std::uint32_t, 2> shape{};
        Digest draft{}, stored{}, actual{};
        read(magic);
        read(shape);
        read(draft);
        read(stored);
        read(model.parameters_);
        CC_SHA256(model.parameters_.data(), sizeof(model.parameters_), actual.data());
        if (magic != std::array<char, 8>{'Q','4','M','I','C','R','1',0} ||
            shape[0] != D || shape[1] != R || draft != expected_draft || stored != actual ||
            in.peek() != std::char_traits<char>::eof() ||
            !std::all_of(model.parameters_.begin(), model.parameters_.end(), [](float x){ return std::isfinite(x); }))
            throw std::runtime_error("Invalid or mismatched selector micro-head");
        return model;
    }

    void refine(State& state, Query& mix, const _Float16* predecessor, const float* query) const {
        const auto *token = parameters_.data(), *q = token + R * D, *rec = q + R * D, *out = rec + D * D;
        float32x4_t next[D / 4]{};
        const auto add = [&](float x, const float* row) {
            #pragma clang loop unroll(full)
            for (unsigned i = 0; i < D / 4; ++i)
                next[i] = vfmaq_n_f32(next[i], vld1q_f32(row + 4 * i), x);
        };
        for (unsigned r = 0; r < R; ++r) {
            add(8.f * float(predecessor[r]), token + r * D);
            add(query[r] * 0.0625f, q + r * D);
        }
        for (unsigned j = 0; j < D; ++j) add(state[j], rec + j * D);
        for (unsigned j = 0; j < D / 4; ++j) vst1q_f32(state.data() + 4 * j, next[j]);
        for (auto& s : state) s = std::tanh(s);
        for (unsigned r = 0; r < R; r += 32) {
            float32x4_t tile[8];
            for (unsigned i = 0; i < 8; ++i) tile[i] = vld1q_f32(mix.data() + r + 4 * i);
            for (unsigned j = 0; j < D; ++j) {
                #pragma clang loop unroll(full)
                for (unsigned i = 0; i < 8; ++i)
                    tile[i] = vfmaq_n_f32(tile[i], vld1q_f32(out + j * R + r + 4 * i), state[j]);
            }
            for (unsigned i = 0; i < 8; ++i) vst1q_f32(mix.data() + r + 4 * i, tile[i]);
        }
    }
};
} // namespace qwen4::distill
