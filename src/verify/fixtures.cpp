#include "fixtures.hpp"
#include <bit>
namespace qwen4::verify_detail {
std::vector<float> floats(Random &rng, std::size_t n, float amplitude) {
    std::vector<float> v(n);
    for (auto &x : v)
        x = amplitude * rng.symmetric();
    return v;
}

HalfData half_random(Arena &arena, Random &rng, std::size_t count, float amplitude, float mean) {
    HalfData r{arena.elements<Half>(count), std::vector<float>(count)};
    auto *data = mapped<Half>(arena.rt, r.buffer);
    for (std::size_t i = 0; i < count; ++i) {
        data[i] = static_cast<Half>(mean + amplitude * rng.symmetric());
        r.ref[i] = static_cast<float>(data[i]);
    }
    return r;
}

BufferSlice upload(Arena &mem, const std::vector<float> &v) {
    return mem.put(std::span(v));
}

QuantData small_q4(Arena &mem, Random &rng, std::uint32_t rows, std::uint32_t k) {
    QuantData data{mem.elements<format::Q4Block32>(rows * blocks(k)), std::vector<float>(rows * k)};
    auto *w = mapped<format::Q4Block32>(mem.rt, data.buffer);
    for (std::uint32_t r = 0; r < rows; ++r) {
        for (std::uint32_t j = 0; j < k; ++j) {
            const auto b = r * blocks(k) + j / 32;
            if (!(j % 32))
                w[b] = {std::bit_cast<std::uint16_t>(static_cast<Half>(0.00390625f * (1 + rng.next() % 4))), {}};
            const int nibble = static_cast<int>(rng.next() & 15);
            w[b].packed[(j % 32) / 2] |= static_cast<std::uint8_t>(nibble << (4 * (j % 2)));
            data.ref[r * k + j] = float((nibble ^ 8) - 8) * float(std::bit_cast<Half>(w[b].scale_fp16));
        }
    }
    return data;
}

QuantData small_q3(Arena &mem, Random &rng, std::uint32_t rows, std::uint32_t k, float unit) {
    const auto stride = q3_blocks(k);
    QuantData data{mem.elements<format::Q3Block64>(rows * stride), std::vector<float>(rows * k)};
    auto *dst = mapped<format::Q3Block64>(mem.rt, data.buffer);
    for (std::uint32_t r = 0; r < rows; ++r) {
        for (std::uint32_t j = 0; j < stride; ++j) {
            auto &b = dst[r * stride + j];
            const auto scale = static_cast<Half>(unit * (1 + rng.next() % 4));
            const auto bias = static_cast<Half>(unit * (static_cast<int>(rng.next() % 41) - 32));
            b = {std::bit_cast<std::uint16_t>(scale), std::bit_cast<std::uint16_t>(bias), {}};
            for (unsigned i = 0; i < 64; ++i) {
                const auto q = static_cast<unsigned>(rng.next() & 7u);
                const auto bit = 3 * i, word = bit / 32, shift = bit % 32;
                b.packed[word] |= q << shift;
                if (shift > 29)
                    b.packed[word + 1] |= q >> (32 - shift);
                // Form the oracle from the unpacked code, independent of the row decoder.
                if (j * 64 + i < k)
                    data.ref[r * k + j * 64 + i] = float(q) * float(scale) + float(bias);
            }
        }
    }
    return data;
}

QuantData affine_q4(Arena &mem, Random &rng, std::uint32_t rows, std::uint32_t k, std::uint32_t group, float unit) {
    const auto stride = group == 64 ? format::q4_g64_row_bytes(k) : format::q4_g128_row_bytes(k);
    QuantData data{mem.take(rows * stride), std::vector<float>(std::size_t{rows} * k)};
    auto *bytes = mapped<std::uint8_t>(mem.rt, data.buffer);
    for (std::uint32_t r = 0; r < rows; ++r) {
        auto *row = bytes + r * stride;
        for (std::uint32_t j = 0; j < k / group; ++j) {
            const Half scale = unit * (1 + rng.next() % 4);
            const Half bias = unit * (static_cast<int>(rng.next() % 29) - 29);
            const Half affine[]{scale, bias};
            std::memcpy(row + k / 2 + j * sizeof(affine), affine, sizeof(affine));
            for (std::uint32_t i = j * group; i < (j + 1) * group; i += 2) {
                const auto q = static_cast<std::uint8_t>(rng.next());
                row[i / 2] = q;
                const auto offset = std::size_t{r} * k + i;
                data.ref[offset] = (q & 15) * float(scale) + float(bias);
                data.ref[offset + 1] = (q >> 4) * float(scale) + float(bias);
            }
        }
    }
    return data;
}

QuantData affine_q2(Arena &mem, Random &rng, std::uint32_t rows, std::uint32_t k, float unit) {
    const auto stride = format::q2_g64_row_bytes(k);
    QuantData data{mem.take(std::uint64_t{rows} * stride), std::vector<float>(std::size_t{rows} * k)};
    auto *bytes = mapped<std::uint8_t>(mem.rt, data.buffer);
    for (std::uint32_t r = 0; r < rows; ++r) {
        auto *row = bytes + std::size_t{r} * stride;
        for (std::uint32_t g = 0; g < k / format::q2_g64_elements; ++g) {
            const Half scale = unit * (1 + rng.next() % 4);
            const Half bias = unit * (static_cast<int>(rng.next() % 7) - 5);
            const Half affine[]{scale, bias};
            std::memcpy(row + k / 4 + g * sizeof(affine), affine, sizeof(affine));
            std::uint32_t words[4]{};
            for (std::uint32_t w = 0; w < 4; ++w) {
                std::uint32_t word = 0;
                for (std::uint32_t lane = 0; lane < 16; ++lane) {
                    const std::uint32_t q = static_cast<std::uint32_t>(rng.next() & 3u);
                    word |= q << (2 * lane);
                    const std::size_t idx = std::size_t{r} * k + g * format::q2_g64_elements + w * 16 + lane;
                    data.ref[idx] = static_cast<float>(q) * static_cast<float>(scale) + static_cast<float>(bias);
                }
                words[w] = word;
            }
            std::memcpy(row + g * 16, words, sizeof(words));
        }
    }
    return data;
}

} // namespace qwen4::verify_detail
