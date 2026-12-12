#include "qwen4/cpu_ref.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

#if defined(__clang__)
#pragma clang fp contract(off)
#endif

namespace qwen4::cpu_ref {
namespace {

using Size = std::size_t;
using U32 = std::uint32_t;
using Floats = std::vector<float>;
namespace cfg = config;
constexpr U32 H = cfg::hidden_size, S = cfg::hc_count, SH = cfg::hc_hidden_size;
constexpr U32 R = cfg::hc_lowrank, rotary = cfg::rotary_dim;

Size elements(std::initializer_list<Size> dims) {
    Size n = 1;
    for (const auto d : dims) {
        if (d && n > std::numeric_limits<Size>::max() / d) throw std::length_error("CPU tensor size overflow");
        n *= d;
    }
    return n;
}

Size rows_of(SequenceShape shape) { return elements({shape.batch, shape.tokens}); }

void expect(Size actual, Size expected, const char* name) {
    if (actual != expected) throw std::invalid_argument(std::string(name) + ": unexpected tensor size");
}

void check_mask(Mask mask, Size rows) {
    if (!mask.empty()) expect(mask.size(), rows, "padding mask");
}

float dot(const float* a, const float* b, Size n) {
    float sum = 0.0f;
    for (Size i = 0; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
float silu(float x) { return x * sigmoid(x); }
float softplus(float x) { return x > 20.0f ? x : std::log1p(std::exp(x)); }

// Allow internal in-place normalization after the entire group's variance has been read.
void norm_group(const float* x, const float* w, float* y, Size n, float eps) {
    const float inv = 1.0f / std::sqrt(dot(x, x, n) / static_cast<float>(n) + eps);
    for (Size i = 0; i < n; ++i) y[i] = (x[i] * inv) * (1.0f + w[i]);
}

void project(In x, In w, Out y, Size rows, Size in, Size out) {
    expect(x.size(), elements({rows, in}), "linear input");
    expect(w.size(), elements({out, in}), "linear weight");
    expect(y.size(), elements({rows, out}), "linear output");
    for (Size r = 0; r < rows; ++r)
        for (Size j = 0; j < out; ++j)
            y[r * out + j] = dot(x.data() + r * in, w.data() + j * in, in);
}

void causal_conv_silu(In x, In weight, SequenceShape shape, Size channels, Size kernel,
                      Size dilation, Size history_length, Out history, Out y) {
    const Size lookback = (kernel - 1) * dilation;
    expect(x.size(), elements({rows_of(shape), channels}), "convolution input");
    expect(y.size(), x.size(), "convolution output");
    expect(weight.size(), elements({channels, kernel}), "convolution weight");
    expect(history.size(), elements({shape.batch, channels, history_length}), "convolution history");
    for (Size b = 0; b < shape.batch; ++b) {
        for (Size c = 0; c < channels; ++c) {
            auto* past = history.data() + (b * channels + c) * history_length;
            const auto* w = weight.data() + c * kernel;
            for (Size t = 0; t < shape.tokens; ++t) {
                const auto i = (b * shape.tokens + t) * channels + c;
                const float current = x[i];
                float sum = 0.0f;
                for (Size j = 0; j + 1 < kernel; ++j)
                    sum += past[history_length - lookback + j * dilation] * w[j];
                y[i] = silu(sum + current * w[kernel - 1]);
                std::move(past + 1, past + history_length, past);
                past[history_length - 1] = current;
            }
        }
    }
}

void check_delta(const DeltaInputs& x, const DeltaShape& d, Out state, Out out) {
    if (!d.key_heads || !d.value_heads || d.value_heads % d.key_heads || !d.key_dim || !d.value_dim)
        throw std::invalid_argument("invalid grouped DeltaNet head shape");
    const Size rows = rows_of(d.sequence);
    expect(x.query.size(), elements({rows, d.key_heads, d.key_dim}), "delta query");
    expect(x.key.size(), x.query.size(), "delta key");
    expect(x.value.size(), elements({rows, d.value_heads, d.value_dim}), "delta value");
    expect(x.log_decay.size(), elements({rows, d.value_heads}), "delta decay");
    expect(x.beta.size(), x.log_decay.size(), "delta beta");
    expect(out.size(), x.value.size(), "delta output");
    expect(state.size(), elements({d.sequence.batch, d.value_heads, d.key_dim, d.value_dim}), "delta state");
}

void delta_qk(const DeltaInputs& x, const DeltaShape& d, Size row, Size h, bool l2, bool chunk,
              float* q, float* k) {
    const Size start = (row * d.key_heads + h / (d.value_heads / d.key_heads)) * d.key_dim;
    const auto* src_q = x.query.data() + start;
    const auto* src_k = x.key.data() + start;
    const Size n = d.key_dim;
    const float qnorm = l2 ? 1.0f / std::sqrt(dot(src_q, src_q, n) + cfg::delta_l2_eps) : 1.0f;
    const float knorm = l2 ? 1.0f / std::sqrt(dot(src_k, src_k, n) + cfg::delta_l2_eps) : 1.0f;
    const float root = std::sqrt(static_cast<float>(n));
    const float scale = 1.0f / root;
    for (Size i = 0; i < n; ++i) {
        const float qi = src_q[i] * qnorm;
        q[i] = chunk ? qi * scale : qi / root;
        k[i] = src_k[i] * knorm;
    }
}

void rotate(float* x, const float* cos, const float* sin) {
    constexpr Size half = rotary / 2;
    for (Size i = 0; i < half; ++i) {
        const float a = x[i], b = x[i + half];
        x[i] = a * cos[i] + (-b) * sin[i];
        x[i + half] = b * cos[i + half] + a * sin[i + half];
    }
}

// IEEE binary16 -> FP32, including subnormals. The dot products themselves are FP32.
float from_fp16(std::uint16_t bits) {
    const U32 sign = U32(bits & 0x8000) << 16;
    const U32 exponent = (bits >> 10) & 0x1f;
    const U32 mantissa = bits & 0x3ff;
    if (!exponent) {
        if (!mantissa) return std::bit_cast<float>(sign);
        const float magnitude = std::ldexp(static_cast<float>(mantissa), -24);
        return sign ? -magnitude : magnitude;
    }
    const U32 e32 = exponent == 31 ? 255 : exponent + 112;
    return std::bit_cast<float>(sign | (e32 << 23) | (mantissa << 13));
}

int q4_value(std::uint8_t packed, Size i) {
    const int nibble = (packed >> (4 * (i % 2))) & 15;
    return nibble < 8 ? nibble : nibble - 16;
}

constexpr Size q3_blocks(Size width) {
    return width / format::q3_block_elements + (width % format::q3_block_elements != 0);
}

void dequantize_q3_block(const format::Q3Block64& block, Out output) {
    const float scale = from_fp16(block.scale_fp16), bias = from_fp16(block.bias_fp16);
    for (Size i = 0; i < output.size(); ++i) {
        const Size bit = 3 * (i % 32), shift = bit % 32;
        const Size word = 3 * (i / 32) + bit / 32;
        const auto next = shift > 29 ? block.packed[word + 1] : 0u;
        const auto bits = block.packed[word] | (std::uint64_t{next} << 32);
        output[i] = static_cast<float>((bits >> shift) & 7u) * scale + bias;
    }
}

float read_fp16_le(std::span<const std::byte> bytes, Size offset) {
    const auto lo = std::to_integer<unsigned>(bytes[offset]);
    const auto hi = std::to_integer<unsigned>(bytes[offset + 1]);
    return from_fp16(static_cast<std::uint16_t>(lo | (hi << 8)));
}

template<Size Group>
Size affine_q4_stride(Size width) {
    if (width % Group) throw std::invalid_argument("affine Q4 row width must be a multiple of the group size");
    if constexpr (Group == format::q4_g64_elements) return format::q4_g64_row_bytes(width);
    else return format::q4_g128_row_bytes(width);
}

template<Size Group>
void decode_affine_q4(std::span<const std::byte> row, Out output) {
    const Size packed_bytes = output.size() / 2;
    for (Size first = 0; first < output.size(); first += Group) {
        const Size affine = packed_bytes + 4 * (first / Group);
        const float scale = read_fp16_le(row, affine), bias = read_fp16_le(row, affine + 2);
        for (Size i = first; i < first + Group; i += 2) {
            const auto packed = std::to_integer<unsigned>(row[i / 2]);
            output[i] = static_cast<float>(packed & 15u) * scale + bias;
            output[i + 1] = static_cast<float>(packed >> 4) * scale + bias;
        }
    }
}

template<Size Group>
void affine_q4_matvec(In input, std::span<const std::byte> weights, Out output) {
    const Size stride = affine_q4_stride<Group>(input.size());
    expect(weights.size(), elements({output.size(), stride}), "affine Q4 matvec weight bytes");
    if (output.empty()) return;
    Floats row(input.size());
    for (Size i = 0; i < output.size(); ++i) {
        decode_affine_q4<Group>(weights.subspan(i * stride, stride), row);
        output[i] = dot(input.data(), row.data(), input.size());
    }
}

int round_even(double x) {
    const double base = std::floor(x);
    const int i = static_cast<int>(base);
    const double fraction = x - base;
    return i + (fraction > 0.5 || (fraction == 0.5 && i % 2 != 0));
}

std::uint16_t encode_half_scale(double scale) {
    if (scale >= 65520.0) throw std::overflow_error("Q4_BLOCK32 scale overflows binary16");
    if (scale < 0x1p-14) return static_cast<std::uint16_t>(round_even(std::ldexp(scale, 24)));
    const int exponent = std::ilogb(scale);
    const int significand = round_even(std::ldexp(scale, 10 - exponent));
    return static_cast<std::uint16_t>((exponent + 14) * 1024 + significand);
}

void check_dense_matrix(Size size, Size height, Size width, Size stride) {
    if (!height || !width) return;
    const Size last_row = elements({height - 1, stride});
    if (stride < width || size < last_row || size - last_row < width)
        throw std::invalid_argument("matmul2d span or leading dimension is too small");
}

template<class ReadA, class ReadB>
void matmul_product(ReadA read_a, ReadB read_b, Out c, U32 m, U32 n, U32 k, U32 ldc,
                    bool transpose_a, bool transpose_b, bool accumulate) {
    check_dense_matrix(c.size(), m, n, ldc);
    for (Size i = 0; i < m; ++i) {
        for (Size j = 0; j < n; ++j) {
            float sum = 0.0f;
            for (Size p = 0; p < k; ++p) {
                const float a = transpose_a ? read_a(p, i) : read_a(i, p);
                const float b = transpose_b ? read_b(j, p) : read_b(p, j);
                sum += a * b;
            }
            auto& dest = c[i * ldc + j];
            if (accumulate) dest += sum;
            else dest = sum;
        }
    }
}

template<class A>
void matmul_tiled_b(std::span<const A> a, std::span<const format::Int4Tile> b, Out c,
                    U32 m, U32 n, U32 k, U32 lda, U32 ldb, U32 ldc,
                    bool transpose_a, bool transpose_b, bool accumulate) {
    constexpr Size tile_n = format::int4_tile_n, tile_k = format::int4_tile_k;
    const Size bh = transpose_b ? n : k, bw = transpose_b ? k : n;
    const auto blocks = [](Size x, Size tile) { return x / tile + (x % tile != 0); };
    const Size pitch = blocks(ldb, tile_k);
    check_dense_matrix(a.size(), transpose_a ? k : m, transpose_a ? m : k, lda);
    if (bh && bw && ldb < bw) throw std::invalid_argument("INT4_TILE logical leading dimension is too small");
    check_dense_matrix(b.size(), blocks(bh, tile_n), blocks(bw, tile_k), pitch);
    const auto read_a = [&](Size row, Size col) {
        if constexpr (std::is_same_v<A, float>) return a[row * lda + col];
        else return from_fp16(a[row * lda + col]);
    };
    const auto read_b = [&](Size row, Size col) {
        const auto& tile = b[(row / tile_n) * pitch + col / tile_k];
        const Size within = (row % tile_n) * tile_k + col % tile_k;
        const float scale = from_fp16(tile.scale_fp16[row % tile_n]);
        return scale * static_cast<float>(q4_value(tile.packed[within / 2], within));
    };
    matmul_product(read_a, read_b, c, m, n, k, ldc, transpose_a, transpose_b, accumulate);
}

void swiglu(In row, In gate, In up, In down, Out intermediate, Out output) {
    const Size width = intermediate.size();
    for (Size i = 0; i < width; ++i)
        intermediate[i] = silu(dot(row.data(), gate.data() + i * H, H)) * dot(row.data(), up.data() + i * H, H);
    for (Size j = 0; j < H; ++j)
        output[j] = dot(intermediate.data(), down.data() + j * width, width);
}

void sparse_moe_any_width(In hidden, const MoEWeights& w, U32 rows, bool norm_prob, Out output) {
    constexpr Size top = cfg::num_experts_per_tok;
    if (w.router.empty() || w.router.size() % H != 0) throw std::invalid_argument("MoE router weight must have width 2048");
    const Size experts = w.router.size() / H;
    if (experts < top) throw std::invalid_argument("MoE router has fewer than top_k experts");
    if (w.expert_down.empty() || w.expert_down.size() % elements({experts, H}) != 0)
        throw std::invalid_argument("MoE expert down projection has invalid size");
    const Size mid = w.expert_down.size() / elements({experts, H});
    if (w.shared.gate.empty() || w.shared.gate.size() % H != 0)
        throw std::invalid_argument("MoE shared gate projection has invalid size");
    const Size shared_mid = w.shared.gate.size() / H;

    if (experts == cfg::num_experts && mid == cfg::moe_intermediate_size &&
        shared_mid == cfg::shared_expert_intermediate_size) {
        sparse_moe(hidden, w, rows, norm_prob, output);
        return;
    }

    const Size proj_count = elements({mid, H});
    expect(hidden.size(), elements({rows, H}), "MoE hidden");
    expect(output.size(), elements({rows, H}), "MoE output");
    expect(w.expert_gate_up.size(), elements({experts, 2 * proj_count}), "MoE gate/up projections");
    expect(w.expert_down.size(), elements({experts, proj_count}), "MoE down projections");
    expect(w.shared.up.size(), elements({shared_mid, H}), "shared expert up projection");
    expect(w.shared.down.size(), elements({H, shared_mid}), "shared expert down projection");
    expect(w.shared_gate.size(), H, "shared expert output gate");
    if (!rows) return;

    Floats logits(elements({rows, experts}));
    project(hidden, w.router, logits, rows, H, experts);
    Floats probs(experts), intermediate(mid), shared_inter(shared_mid), expert_out(H), shared_out(H);
    std::vector<std::int32_t> order(experts);
    std::array<std::int32_t, top> top_ids{};
    std::array<float, top> top_weights{};
    for (Size r = 0; r < rows; ++r) {
        const auto row = hidden.subspan(r * H, H);
        const auto row_logits = In(logits).subspan(r * experts, experts);
        const float max_logit = *std::max_element(row_logits.begin(), row_logits.end());
        float sum = 0.0f;
        for (Size i = 0; i < experts; ++i) {
            probs[i] = std::exp(row_logits[i] - max_logit);
            sum += probs[i];
        }
        for (auto& v : probs) v /= sum;
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + top, order.end(), [&](auto a, auto b) {
            return probs[a] > probs[b] || (probs[a] == probs[b] && a < b);
        });
        float mass = 0.0f;
        for (Size i = 0; i < top; ++i) mass += probs[order[i]];
        for (Size i = 0; i < top; ++i) {
            const auto e = order[i];
            top_ids[i] = e;
            top_weights[i] = norm_prob ? probs[e] / mass : probs[e];
        }

        auto dest = output.subspan(r * H, H);
        std::fill(dest.begin(), dest.end(), 0.0f);
        std::array<Size, top> id_order{};
        std::iota(id_order.begin(), id_order.end(), 0);
        std::sort(id_order.begin(), id_order.end(), [&](Size a, Size b) { return top_ids[a] < top_ids[b]; });
        for (const auto i : id_order) {
            const Size e = static_cast<Size>(top_ids[i]);
            const auto gate = w.expert_gate_up.subspan((2 * e) * proj_count, proj_count);
            const auto up = w.expert_gate_up.subspan((2 * e + 1) * proj_count, proj_count);
            const auto down = w.expert_down.subspan(e * proj_count, proj_count);
            swiglu(row, gate, up, down, intermediate, expert_out);
            for (Size j = 0; j < H; ++j) dest[j] += expert_out[j] * top_weights[i];
        }
        swiglu(row, w.shared.gate, w.shared.up, w.shared.down, shared_inter, shared_out);
        const float g = sigmoid(dot(row.data(), w.shared_gate.data(), H));
        for (Size j = 0; j < H; ++j) dest[j] += shared_out[j] * g;
    }
}

} // namespace

void rms_norm(In input, In weight, Out output, U32 rows, U32 width, U32 group, float eps) {
    if (!width || !group || width % group) throw std::invalid_argument("invalid RMSNorm group size");
    expect(input.size(), elements({rows, width}), "RMSNorm input");
    expect(output.size(), input.size(), "RMSNorm output");
    expect(weight.size(), width, "RMSNorm weight");
    for (Size r = 0; r < rows; ++r) {
        for (Size j = 0; j < width; j += group) {
            const Size i = r * width + j;
            norm_group(input.data() + i, weight.data() + j, output.data() + i, group, eps);
        }
    }
}

void rms_norm_gated(In input, In weight, In gate, Out output, U32 rows, U32 width, GateActivation act, float eps) {
    if (!width) throw std::invalid_argument("zero gated RMSNorm width");
    expect(input.size(), elements({rows, width}), "gated RMSNorm input");
    expect(gate.size(), input.size(), "gated RMSNorm gate");
    expect(output.size(), input.size(), "gated RMSNorm output");
    expect(weight.size(), width, "gated RMSNorm weight");
    for (Size r = 0; r < rows; ++r) {
        const Size i = r * width;
        const auto* x = input.data() + i;
        const float inv = 1.0f / std::sqrt(dot(x, x, width) / static_cast<float>(width) + eps);
        for (Size j = 0; j < width; ++j) {
            const float g = act == GateActivation::silu ? silu(gate[i + j]) : sigmoid(gate[i + j]);
            output[i + j] = ((x[j] * inv) * weight[j]) * g;
        }
    }
}

void hyper_connection_mix(In streams, const HyperConnWeights& w, Out mixed, Out injection, U32 rows) {
    expect(mixed.size(), elements({rows, H}), "HC mixed output");
    if (!w.inject.empty() || !injection.empty()) {
        expect(w.inject.size(), elements({S, SH}), "HC injection weight");
        expect(injection.size(), elements({rows, S}), "HC injection output");
    }
    Floats u(elements({rows, SH})), low(elements({rows, R})), probabilities(u.size());
    rms_norm(streams, w.norm, u, rows, SH, H);
    project(u, w.mix_down, low, rows, SH, R);
    for (auto& v : low) v = silu(v / S);
    project(low, w.mix_up, probabilities, rows, R, SH);
    for (Size r = 0; r < rows; ++r) {
        for (Size j = 0; j < H; ++j) {
            float sum = 0.0f;
            for (Size s = 0; s < S; ++s) {
                const Size i = r * SH + s * H + j;
                sum += sigmoid(probabilities[i]) * u[i];
            }
            mixed[r * H + j] = sum / S;
        }
    }
    if (!injection.empty()) {
        project(u, w.inject, injection, rows, SH, S);
        for (auto& v : injection) v = 2.0f * sigmoid(v / S);
    }
}

void hyper_connection_inject(Out streams, In block, In injection, U32 rows) {
    expect(streams.size(), elements({rows, SH}), "HC streams");
    expect(block.size(), elements({rows, H}), "HC block output");
    expect(injection.size(), elements({rows, S}), "HC injection");
    for (Size r = 0; r < rows; ++r)
        for (Size s = 0; s < S; ++s)
            for (Size j = 0; j < H; ++j)
                streams[r * SH + s * H + j] += block[r * H + j] * injection[r * S + s];
}

void gated_delta_recurrent(const DeltaInputs& x, const DeltaShape& d, Out state, Out output, bool l2) {
    check_delta(x, d, state, output);
    if (!rows_of(d.sequence)) return;
    const Size dk = d.key_dim, dv = d.value_dim;
    Floats q(dk), k(dk), delta(dv);
    for (Size b = 0; b < d.sequence.batch; ++b) {
        for (Size h = 0; h < d.value_heads; ++h) {
            auto s = state.subspan((b * d.value_heads + h) * dk * dv, dk * dv);
            for (Size t = 0; t < d.sequence.tokens; ++t) {
                const Size row = b * d.sequence.tokens + t, i = row * d.value_heads + h;
                delta_qk(x, d, row, h, l2, false, q.data(), k.data());
                const float decay = std::exp(x.log_decay[i]);
                for (auto& v : s) v *= decay;
                std::fill(delta.begin(), delta.end(), 0.0f);
                for (Size a = 0; a < dk; ++a)
                    for (Size j = 0; j < dv; ++j) delta[j] += s[a * dv + j] * k[a];
                for (Size j = 0; j < dv; ++j) delta[j] = (x.value[i * dv + j] - delta[j]) * x.beta[i];
                auto y = output.subspan(i * dv, dv);
                std::fill(y.begin(), y.end(), 0.0f);
                for (Size a = 0; a < dk; ++a) {
                    for (Size j = 0; j < dv; ++j) {
                        auto& cell = s[a * dv + j];
                        cell += k[a] * delta[j];
                        y[j] += cell * q[a];
                    }
                }
            }
        }
    }
}

void gated_delta_chunkwise(const DeltaInputs& x, const DeltaShape& d, Out state, Out output, U32 chunk, bool l2) {
    check_delta(x, d, state, output);
    if (!chunk) throw std::invalid_argument("zero DeltaNet chunk size");
    if (!rows_of(d.sequence)) return;
    const Size dk = d.key_dim, dv = d.value_dim, capacity = std::min(chunk, d.sequence.tokens);
    Floats q(elements({capacity, dk})), k(q.size()), k_beta(dk), solved_k(q.size());
    Floats solved_v(elements({capacity, dv})), corrected(solved_v.size());
    Floats attn(elements({capacity, capacity})), cum(capacity), exp_cum(capacity);
    for (Size b = 0; b < d.sequence.batch; ++b) {
        for (Size h = 0; h < d.value_heads; ++h) {
            auto s = state.subspan((b * d.value_heads + h) * dk * dv, dk * dv);
            for (Size start = 0; start < d.sequence.tokens;) {
                // The reference right-pads with zero Q/K/V/beta/g. Those rows
                // do not affect the triangular solve or the outgoing state.
                const Size n = std::min<Size>(capacity, d.sequence.tokens - start);
                float log_decay = 0.0f;
                for (Size t = 0; t < n; ++t) {
                    const Size row = b * d.sequence.tokens + start + t, i = row * d.value_heads + h;
                    auto* qt = q.data() + t * dk;
                    auto* kt = k.data() + t * dk;
                    auto* uk = solved_k.data() + t * dk;
                    auto* uv = solved_v.data() + t * dv;
                    delta_qk(x, d, row, h, l2, true, qt, kt);
                    log_decay += x.log_decay[i];
                    cum[t] = log_decay;
                    exp_cum[t] = std::exp(log_decay);
                    const float beta = x.beta[i];
                    for (Size a = 0; a < dk; ++a) {
                        k_beta[a] = kt[a] * beta;
                        uk[a] = k_beta[a] * exp_cum[t];
                    }
                    for (Size j = 0; j < dv; ++j) uv[j] = x.value[i * dv + j] * beta;
                    // Forward substitution of both RHSs of the unit lower triangular system.
                    for (Size p = 0; p < t; ++p) {
                        const float decay = std::exp(cum[t] - cum[p]);
                        const auto* kp = k.data() + p * dk;
                        const float lower = dot(k_beta.data(), kp, dk) * decay;
                        for (Size a = 0; a < dk; ++a) uk[a] -= lower * solved_k[p * dk + a];
                        for (Size j = 0; j < dv; ++j) uv[j] -= lower * solved_v[p * dv + j];
                        attn[t * capacity + p] = dot(qt, kp, dk) * decay;
                    }
                    attn[t * capacity + t] = dot(qt, kt, dk);
                }
                for (Size t = 0; t < n; ++t) {
                    const Size row = b * d.sequence.tokens + start + t;
                    auto* y = output.data() + (row * d.value_heads + h) * dv;
                    auto* v = corrected.data() + t * dv;
                    std::fill_n(v, dv, 0.0f);
                    std::fill_n(y, dv, 0.0f);
                    for (Size a = 0; a < dk; ++a) {
                        const float uk = solved_k[t * dk + a], dq = q[t * dk + a] * exp_cum[t];
                        for (Size j = 0; j < dv; ++j) {
                            v[j] += uk * s[a * dv + j];
                            y[j] += dq * s[a * dv + j];
                        }
                    }
                    for (Size j = 0; j < dv; ++j) v[j] = solved_v[t * dv + j] - v[j];
                    for (Size j = 0; j < dv; ++j) {
                        float intra = 0.0f;
                        for (Size p = 0; p <= t; ++p) intra += attn[t * capacity + p] * corrected[p * dv + j];
                        y[j] += intra;
                    }
                }
                for (Size t = 0; t < n; ++t) {
                    const float decay = std::exp(cum[n - 1] - cum[t]);
                    for (Size a = 0; a < dk; ++a) k[t * dk + a] *= decay;
                }
                for (Size a = 0; a < dk; ++a) {
                    for (Size j = 0; j < dv; ++j) {
                        float update = 0.0f;
                        for (Size t = 0; t < n; ++t) update += k[t * dk + a] * corrected[t * dv + j];
                        auto& cell = s[a * dv + j];
                        cell = cell * exp_cum[n - 1] + update;
                    }
                }
                start += n;
            }
        }
    }
}

void gated_delta_net(In hidden, const DeltaNetWeights& w, SequenceShape shape, Mask valid,
                     DeltaNetState state, Out output, DeltaMode mode) {
    constexpr U32 QK = cfg::linear_key_dim, V = cfg::linear_value_dim, QKV = cfg::linear_qkv_dim;
    constexpr U32 heads = cfg::linear_num_value_heads, dim = cfg::linear_value_head_dim;
    constexpr U32 kernel = cfg::linear_conv_kernel_dim;
    const Size rows = rows_of(shape);
    if (elements({rows, heads}) > std::numeric_limits<U32>::max()) throw std::length_error("too many DeltaNet heads");
    check_mask(valid, rows);
    expect(hidden.size(), elements({rows, H}), "DeltaNet hidden");
    expect(w.a_log.size(), heads, "DeltaNet A_log");
    expect(w.dt_bias.size(), heads, "DeltaNet dt_bias");
    Floats masked;
    if (!valid.empty()) {
        masked.assign(hidden.begin(), hidden.end());
        for (Size r = 0; r < rows; ++r)
            for (Size j = 0; j < H; ++j) masked[r * H + j] *= static_cast<float>(valid[r]);
        hidden = masked;
    }
    Floats raw(elements({rows, QKV})), conv(raw.size()), z(elements({rows, V}));
    Floats g(elements({rows, heads})), beta(g.size());
    project(hidden, w.in_qkv, raw, rows, H, QKV);
    project(hidden, w.in_z, z, rows, H, V);
    project(hidden, w.in_a, g, rows, H, heads);
    project(hidden, w.in_b, beta, rows, H, heads);
    causal_conv_silu(raw, w.conv, shape, QKV, kernel, 1, kernel, state.conv_history, conv);

    Floats q(elements({rows, QK})), k(q.size()), v(z.size()), core(v.size()), gated(v.size());
    std::array<float, heads> scale{};
    for (Size h = 0; h < heads; ++h) scale[h] = -std::exp(w.a_log[h]);
    for (Size r = 0; r < rows; ++r) {
        const auto* tuple = conv.data() + r * QKV;
        std::copy_n(tuple, QK, q.data() + r * QK);
        std::copy_n(tuple + QK, QK, k.data() + r * QK);
        std::copy_n(tuple + 2 * QK, V, v.data() + r * V);
        for (Size h = 0; h < heads; ++h) {
            const Size i = r * heads + h;
            g[i] = scale[h] * softplus(g[i] + w.dt_bias[h]);
            beta[i] = sigmoid(beta[i]);
        }
    }
    const DeltaInputs inputs{q, k, v, g, beta};
    const DeltaShape delta_shape{shape};
    if (mode == DeltaMode::chunkwise) gated_delta_chunkwise(inputs, delta_shape, state.recurrent, core);
    else gated_delta_recurrent(inputs, delta_shape, state.recurrent, core);
    rms_norm_gated(core, w.norm, z, gated, static_cast<U32>(rows * heads), dim);
    project(gated, w.out, output, rows, V, H);
}

void rope_frequencies(Indices positions, SequenceShape shape, U32 axes, Out cos, Out sin, float theta) {
    if (axes != 1 && axes != 3) throw std::invalid_argument("RoPE needs one text axis or three position axes");
    const Size rows = rows_of(shape);
    expect(positions.size(), elements({axes, rows}), "RoPE positions");
    expect(cos.size(), elements({rows, rotary}), "RoPE cosine");
    expect(sin.size(), cos.size(), "RoPE sine");
    constexpr Size half = rotary / 2;
    std::array<float, half> inv{};
    for (Size j = 0; j < half; ++j)
        inv[j] = 1.0f / std::pow(theta, static_cast<float>(2 * j) / rotary);
    for (Size r = 0; r < rows; ++r) {
        for (Size j = 0; j < half; ++j) {
            const Size axis = j % 3;
            const Size plane = axes == 3 && j < cfg::mrope_section[axis] * 3 ? axis : 0;
            const float angle = static_cast<float>(positions[plane * rows + r]) * inv[j];
            cos[r * rotary + j + half] = cos[r * rotary + j] = std::cos(angle);
            sin[r * rotary + j + half] = sin[r * rotary + j] = std::sin(angle);
        }
    }
}

void partial_rope(Out x, In cos, In sin, SequenceShape shape, U32 heads, U32 dim) {
    if (dim < rotary) throw std::invalid_argument("RoPE head is smaller than the rotary dimension");
    const Size rows = rows_of(shape);
    expect(x.size(), elements({rows, heads, dim}), "RoPE input");
    expect(cos.size(), elements({rows, rotary}), "RoPE cosine");
    expect(sin.size(), cos.size(), "RoPE sine");
    for (Size r = 0; r < rows; ++r)
        for (Size h = 0; h < heads; ++h)
            rotate(x.data() + (r * heads + h) * dim, cos.data() + r * rotary, sin.data() + r * rotary);
}

void qsa_indexer(In hidden, In cos, In sin, const QSAIndexerWeights& w, SequenceShape shape,
                 const CompressionMask& mask, QSAIndexerState& cache, IndicesOut selected, bool include_tail) {
    constexpr U32 group = cfg::indexer_compress_ratio, dim = cfg::indexer_head_dim;
    constexpr U32 heads = cfg::indexer_n_heads, width = cfg::indexer_qk_dim;
    constexpr U32 stride = dim + 2 * rotary, group_stride = group * stride;
    constexpr U32 budget = cfg::indexer_budget, group_budget = cfg::indexer_group_budget;
    const Size rows = rows_of(shape), count_width = mask.count_length;
    const Size selections = budget + (include_tail ? group - 1 : 0);
    expect(selected.size(), elements({rows, selections}), "QSA selected indices");
    expect(cos.size(), elements({rows, rotary}), "QSA indexer cosine");
    expect(sin.size(), cos.size(), "QSA indexer sine");
    if (!rows) return;
    if (count_width <= shape.tokens) throw std::invalid_argument("QSA compression mask is missing query counts");
    expect(mask.counts.size(), elements({mask.broadcast ? 1 : Size{shape.batch}, count_width}), "QSA mask");
    expect(cache.keys.size(), elements({shape.batch, cache.group_slots, dim}), "QSA compressed cache");
    if (!cache.tail.empty()) expect(cache.tail.size(), elements({shape.batch, group_stride}), "QSA tail cache");
    expect(w.q_norm.size(), dim, "QSA indexer query norm");
    expect(w.k_norm.size(), dim, "QSA indexer key norm");

    const Size prefix = count_width - shape.tokens - 1;
    const std::int64_t physical_offset = mask.counts.front();
    if (physical_offset > 0 || -physical_offset > static_cast<std::int64_t>(prefix))
        throw std::invalid_argument("invalid QSA compression mask prefix");
    const auto counts_for = [&](Size b) { return mask.counts.subspan(mask.broadcast ? 0 : b * count_width, count_width); };

    U32 group_slots = 0;
    for (Size b = 0; b < shape.batch; ++b) {
        const auto counts = counts_for(b);
        if (!std::is_sorted(counts.begin(), counts.end()) || counts[prefix] < 0)
            throw std::invalid_argument("QSA compression counts must be cumulative with a nonnegative query boundary");
        const auto past = static_cast<U32>(counts[prefix]);
        if (past / group > cache.group_slots || (past % group && cache.tail.empty()))
            throw std::invalid_argument("QSA compression mask does not match retained history");
        group_slots = std::max(group_slots, static_cast<U32>(counts.back()) / group);
    }

    Floats qk(elements({rows, width}));
    project(hidden, w.qk, qk, rows, H, width);
    Floats keys(elements({shape.batch, group_slots, dim})), tails(elements({shape.batch, group_stride}));
    struct Candidate { float score; U32 id; };
    std::vector<Candidate> scores;
    scores.reserve(group_slots);
    std::fill(selected.begin(), selected.end(), -1);
    const float score_divisor = std::sqrt(static_cast<float>(dim));
    for (Size b = 0; b < shape.batch; ++b) {
        const auto counts = counts_for(b);
        const auto past = static_cast<U32>(counts[prefix]);
        U32 current_group = past / group;
        auto bkeys = Out(keys).subspan(b * group_slots * dim, Size{group_slots} * dim);
        auto* pool = tails.data() + b * group_stride;
        if (current_group)
            std::copy_n(cache.keys.data() + b * cache.group_slots * dim, Size{current_group} * dim, bkeys.data());
        if (past % group)
            std::copy_n(cache.tail.data() + b * group_stride, Size{past % group} * stride, pool);
        const auto finish_group = [&] {
            auto* dest = bkeys.data() + Size{current_group} * dim;
            for (Size j = 0; j < dim; ++j) {
                float sum = 0.0f;
                for (Size i = 0; i < group; ++i) sum += pool[i * stride + j];
                dest[j] = sum / group;
            }
            norm_group(dest, w.k_norm.data(), dest, dim, cfg::rms_norm_eps);
            rotate(dest, pool + dim, pool + dim + rotary);
            std::fill_n(pool, group_stride, 0.0f);
            ++current_group;
        };
        for (Size t = 0; t < shape.tokens; ++t) {
            const Size row = b * shape.tokens + t;
            auto* q = qk.data() + row * width;
            for (Size h = 0; h < heads; ++h) {
                auto* v = q + h * dim;
                norm_group(v, w.q_norm.data(), v, dim, cfg::rms_norm_eps);
                rotate(v, cos.data() + row * rotary, sin.data() + row * rotary);
            }
            const U32 count = static_cast<U32>(counts[prefix + t + 1]);
            const U32 previous = static_cast<U32>(counts[prefix + t]);
            if (count == previous) continue;
            const U32 rank = count - 1, target_group = rank / group;
            if (target_group > current_group) {
                finish_group();
                // Packed sequence jumps can skip whole groups; they stay zero.
                current_group = target_group;
            }
            auto* entry = pool + Size{rank % group} * stride;
            std::copy_n(q + heads * dim, dim, entry);
            std::copy_n(cos.data() + row * rotary, rotary, entry + dim);
            std::copy_n(sin.data() + row * rotary, rotary, entry + dim + rotary);
            if (rank % group == group - 1) finish_group();
        }

        U32 first_group = 0;
        const auto physical = [&](U32 rank) -> std::int32_t {
            const auto i = std::upper_bound(counts.begin(), counts.end(), static_cast<std::int32_t>(rank));
            const auto index = static_cast<std::int64_t>(i - counts.begin()) - 1 + physical_offset;
            if (index < 0 || index > std::numeric_limits<std::int32_t>::max()) return -1;
            return static_cast<std::int32_t>(index);
        };
        for (Size t = 0; t < shape.tokens; ++t) {
            const U32 count = static_cast<U32>(counts[prefix + t + 1]);
            const U32 increment = count - static_cast<U32>(counts[prefix + t]);
            if (!increment) continue;
            if (increment > 1) first_group = (count - 1) / group;
            const U32 complete = count / group;
            const Size row = b * shape.tokens + t;
            const auto* q = qk.data() + row * width;
            auto* dest = selected.data() + row * selections;
            scores.clear();
            for (U32 g = first_group; g < complete; ++g) {
                const auto* key = bkeys.data() + Size{g} * dim;
                float sum = 0.0f;
                for (Size h = 0; h < heads; ++h) sum += std::max(0.0f, dot(q + h * dim, key, dim));
                scores.push_back({sum / score_divisor, g});
            }
            const auto top = std::min<Size>(scores.size(), group_budget);
            std::partial_sort(scores.begin(), scores.begin() + top, scores.end(), [](const auto& a, const auto& b) {
                return a.score > b.score || (a.score == b.score && a.id < b.id);
            });
            for (Size i = 0; i < top; ++i)
                for (U32 j = 0; j < group; ++j) dest[i * group + j] = physical(scores[i].id * group + j);
            if (include_tail)
                for (U32 j = 0; j < count % group; ++j) dest[budget + j] = physical(complete * group + j);
        }
    }
    cache = {group_slots, std::move(keys), std::move(tails)};
}

void qsa_attention(In query, In key, In value, Indices selected, SequenceShape shape,
                   U32 kv_len, U32 selections, Out output) {
    constexpr U32 q_heads = cfg::num_attention_heads, kv_heads = cfg::num_key_value_heads, dim = cfg::head_dim;
    const Size rows = rows_of(shape);
    expect(query.size(), elements({rows, q_heads, dim}), "QSA attention query");
    expect(key.size(), elements({shape.batch, kv_len, kv_heads, dim}), "QSA attention key");
    expect(value.size(), key.size(), "QSA attention value");
    expect(selected.size(), elements({rows, selections}), "QSA attention indices");
    expect(output.size(), query.size(), "QSA attention output");
    const float scale = 1.0f / std::sqrt(static_cast<float>(dim));
    Floats scores;
    std::vector<U32> active;
    std::vector<bool> seen(kv_len);
    scores.reserve(selections);
    active.reserve(selections);
    for (Size r = 0; r < rows; ++r) {
        active.clear();
        for (auto i : selected.subspan(r * selections, selections)) {
            if (i == -1) continue;
            if (i < 0 || static_cast<U32>(i) >= kv_len) throw std::out_of_range("invalid QSA physical KV index");
            // HF turns indices into a mask, so repeated indices count only once.
            if (seen[i]) continue;
            seen[i] = true;
            active.push_back(static_cast<U32>(i));
        }
        for (const auto i : active) seen[i] = false;
        scores.resize(active.size());
        const Size kv_start = (r / shape.tokens) * kv_len;
        for (Size h = 0; h < q_heads; ++h) {
            const Size kv_head = h / (q_heads / kv_heads);
            const auto index = [&](Size j) { return ((kv_start + active[j]) * kv_heads + kv_head) * dim; };
            const auto* q = query.data() + (r * q_heads + h) * dim;
            auto* y = output.data() + (r * q_heads + h) * dim;
            std::fill_n(y, dim, 0.0f);
            if (active.empty()) continue;
            float max_score = -std::numeric_limits<float>::infinity();
            for (Size j = 0; j < active.size(); ++j) {
                scores[j] = dot(q, key.data() + index(j), dim) * scale;
                max_score = std::max(max_score, scores[j]);
            }
            float total = 0.0f;
            for (auto& score : scores) {
                score = std::exp(score - max_score);
                total += score;
            }
            for (Size j = 0; j < active.size(); ++j) {
                const float p = scores[j] / total;
                const auto* v = value.data() + index(j);
                for (Size a = 0; a < dim; ++a) y[a] += p * v[a];
            }
        }
    }
}

void qsa(In hidden, In cos, In sin, const QSAWeights& w, SequenceShape shape,
         const CompressionMask& mask, QSAState& cache, Out output) {
    constexpr U32 Q = cfg::qsa_query_dim, KV = cfg::qsa_kv_dim, dim = cfg::head_dim;
    constexpr U32 q_heads = cfg::num_attention_heads, kv_heads = cfg::num_key_value_heads;
    const Size rows = rows_of(shape);
    if (shape.tokens > std::numeric_limits<U32>::max() - cache.kv_len) throw std::length_error("QSA KV overflow");
    const U32 kv_len = cache.kv_len + shape.tokens;
    expect(output.size(), elements({rows, H}), "QSA output");
    expect(w.o.size(), elements({H, Q}), "QSA output projection");
    expect(w.q_norm.size(), dim, "QSA query norm");
    expect(w.k_norm.size(), dim, "QSA key norm");
    expect(cache.keys.size(), elements({shape.batch, cache.kv_len, KV}), "QSA key cache");
    expect(cache.values.size(), cache.keys.size(), "QSA value cache");
    if (!rows) return;

    Floats mixed(elements({rows, 2 * Q})), query(elements({rows, Q}));
    Floats key(elements({rows, KV})), value(key.size());
    project(hidden, w.q, mixed, rows, H, 2 * Q);
    project(hidden, w.k, key, rows, H, KV);
    project(hidden, w.v, value, rows, H, KV);
    for (Size r = 0; r < rows; ++r) {
        for (Size h = 0; h < q_heads; ++h)
            norm_group(mixed.data() + (r * q_heads + h) * 2 * dim, w.q_norm.data(),
                       query.data() + (r * q_heads + h) * dim, dim, cfg::rms_norm_eps);
        for (Size h = 0; h < kv_heads; ++h) {
            auto* v = key.data() + (r * kv_heads + h) * dim;
            norm_group(v, w.k_norm.data(), v, dim, cfg::rms_norm_eps);
        }
    }
    partial_rope(query, cos, sin, shape, q_heads, dim);
    partial_rope(key, cos, sin, shape, kv_heads, dim);
    const auto append = [&](In old, In current) {
        Floats next(elements({shape.batch, kv_len, KV}));
        const Size old_count = Size{cache.kv_len} * KV, new_count = Size{shape.tokens} * KV;
        for (Size b = 0; b < shape.batch; ++b) {
            auto* dest = next.data() + b * kv_len * KV;
            if (old_count) std::copy_n(old.data() + b * old_count, old_count, dest);
            std::copy_n(current.data() + b * new_count, new_count, dest + old_count);
        }
        return next;
    };
    auto keys = append(cache.keys, key), values = append(cache.values, value);
    std::vector<std::int32_t> selected(elements({rows, cfg::indexer_max_selected}));
    Floats attention(query.size());
    qsa_indexer(hidden, cos, sin, w.indexer, shape, mask, cache.indexer, selected);
    qsa_attention(query, keys, values, selected, shape, kv_len, cfg::indexer_max_selected, attention);
    for (Size h = 0; h < rows * q_heads; ++h)
        for (Size j = 0; j < dim; ++j) attention[h * dim + j] *= sigmoid(mixed[h * 2 * dim + dim + j]);
    project(attention, w.o, output, rows, Q, H);
    cache.keys = std::move(keys);
    cache.values = std::move(values);
    cache.kv_len = kv_len;
}

// Supplemental wire-format helpers. The float-span header API remains unchanged.
format::Q4Block32 quantize_q4_block(In values) {
    if (values.size() > format::q4_block_elements) throw std::invalid_argument("Q4_BLOCK32 input exceeds one block");
    double lo = 0.0, hi = 0.0;
    for (const double value : values) {
        if (!std::isfinite(value)) throw std::invalid_argument("nonfinite Q4_BLOCK32 input");
        lo = std::min(lo, value);
        hi = std::max(hi, value);
    }
    format::Q4Block32 result{};
    // Match the converter: quantize against the stored half scale, not the ideal scale.
    result.scale_fp16 = encode_half_scale(std::max(hi / 7.0, -lo / 8.0));
    if (result.scale_fp16) {
        const double scale = from_fp16(result.scale_fp16);
        for (Size i = 0; i < values.size(); ++i) {
            const int q = std::clamp(round_even(values[i] / scale), -8, 7);
            result.packed[i / 2] |= static_cast<std::uint8_t>((q & 15) << (4 * (i % 2)));
        }
    }
    return result;
}

void fwht_512_normalized(std::span<float> x) {
    if (x.size() != 512) throw std::invalid_argument("FWHT requires exactly 512 values");
    for (Size stride = 1; stride < 512; stride *= 2) {
        for (Size base = 0; base < 512; base += 2 * stride) {
            for (Size i = base; i < base + stride; ++i) {
                const float a = x[i], b = x[i + stride];
                x[i] = a + b;
                x[i + stride] = a - b;
            }
        }
    }
    const float scale = 1.0f / std::sqrt(512.0f);
    for (float& value : x) value *= scale;
}

void dequantize_q2_g64_row(std::span<const std::byte> src, std::span<float> dst) {
    constexpr Size group = format::q2_g64_elements;
    if (dst.empty() || dst.size() % group || src.size() != format::q2_g64_row_bytes(dst.size()))
        throw std::invalid_argument("invalid Q2_G64 row size");
    for (Size first = 0; first < dst.size(); first += group) {
        const Size affine = dst.size() / 4 + 4 * (first / group);
        const float scale = read_fp16_le(src, affine), bias = read_fp16_le(src, affine + 2);
        for (Size i = first; i < first + group; ++i) {
            const auto packed = std::to_integer<unsigned>(src[i / 4]);
            const auto code = (packed >> (2 * (i % 4))) & 3u;
            dst[i] = static_cast<float>(code) * scale + bias;
        }
    }
}

void dequantize_q4_block(const format::Q4Block32& block, Out output) {
    if (output.size() > format::q4_block_elements) throw std::invalid_argument("Q4_BLOCK32 output exceeds one block");
    const float scale = from_fp16(block.scale_fp16);
    for (Size i = 0; i < output.size(); ++i)
        output[i] = scale * static_cast<float>(q4_value(block.packed[i / 2], i));
}

void dequantize_q3_g64_row(std::span<const format::Q3Block64> blocks, Out output) {
    expect(blocks.size(), q3_blocks(output.size()), "Q3_G64 row blocks");
    for (const auto& block : blocks) {
        const auto count = std::min<Size>(format::q3_block_elements, output.size());
        dequantize_q3_block(block, output.first(count));
        output = output.subspan(count);
    }
}

void q3_g64_matvec(In input, std::span<const format::Q3Block64> weights, Out output) {
    const Size stride = q3_blocks(input.size());
    expect(weights.size(), elements({output.size(), stride}), "Q3_G64 matvec weight blocks");
    if (output.empty()) return;
    Floats row(input.size());
    for (Size i = 0; i < output.size(); ++i) {
        dequantize_q3_g64_row(weights.subspan(i * stride, stride), row);
        output[i] = dot(input.data(), row.data(), input.size());
    }
}

void dequantize_q4_g64_row(std::span<const std::byte> row, Out output) {
    constexpr Size group = format::q4_g64_elements;
    expect(row.size(), affine_q4_stride<group>(output.size()), "Q4_G64 row bytes");
    decode_affine_q4<group>(row, output);
}

void dequantize_q4_g128_row(std::span<const std::byte> row, Out output) {
    constexpr Size group = format::q4_g128_elements;
    expect(row.size(), affine_q4_stride<group>(output.size()), "Q4_G128 row bytes");
    decode_affine_q4<group>(row, output);
}

void q4_g64_matvec(In input, std::span<const std::byte> weights, Out output) {
    affine_q4_matvec<format::q4_g64_elements>(input, weights, output);
}

void q4_g128_matvec(In input, std::span<const std::byte> weights, Out output) {
    affine_q4_matvec<format::q4_g128_elements>(input, weights, output);
}

void engram_dequantize(std::span<const format::EngramRow> rows, Out embeddings) {
    constexpr Size block_width = format::q4_block_elements;
    if (rows.size() % cfg::ngram_heads) throw std::invalid_argument("incomplete Engram token rows");
    expect(embeddings.size(), elements({rows.size(), cfg::ngram_head_dim}), "Engram embedding output");
    for (Size r = 0; r < rows.size(); ++r)
        for (Size b = 0; b < format::engram_row_blocks; ++b)
            dequantize_q4_block(rows[r].blocks[b], embeddings.subspan(r * cfg::ngram_head_dim + b * block_width, block_width));
}

void ple(In streams, In embeddings, const PLEWeights& w, SequenceShape shape, Mask valid, Out history, Out output) {
    const Size rows = rows_of(shape);
    if (rows > std::numeric_limits<U32>::max()) throw std::length_error("too many PLE tokens");
    check_mask(valid, rows);
    expect(output.size(), elements({rows, SH}), "PLE output");
    Floats keys(output.size()), queries(output.size()), gated(output.size()), normalized(output.size());
    Floats values(elements({rows, H}));
    project(embeddings, w.key_proj, keys, rows, cfg::ple_embed_dim, SH);
    project(embeddings, w.value_proj, values, rows, cfg::ple_embed_dim, H);
    expect(w.norm_key.size(), SH, "PLE key norm");
    rms_norm(streams, w.norm_query, queries, static_cast<U32>(rows), SH, H);
    const float scale = std::sqrt(static_cast<float>(H));
    for (Size r = 0; r < rows; ++r) {
        for (Size s = 0; s < S; ++s) {
            const Size i = r * SH + s * H;
            auto* key = keys.data() + i;
            norm_group(key, w.norm_key.data() + s * H, key, H, cfg::rms_norm_eps);
            const float score = dot(key, queries.data() + i, H) / scale;
            const float sign = static_cast<float>((score > 0) - (score < 0));
            const float gate = sigmoid(std::sqrt(std::max(std::abs(score), cfg::ple_gate_floor)) * sign);
            for (Size j = 0; j < H; ++j) gated[i + j] = gate * values[r * H + j];
        }
    }
    rms_norm(gated, w.norm_conv, normalized, static_cast<U32>(rows), SH, H);
    if (!valid.empty()) {
        for (Size r = 0; r < rows; ++r) {
            const float keep = static_cast<float>(valid[r]);
            for (Size j = 0; j < SH; ++j) {
                normalized[r * SH + j] *= keep;
                gated[r * SH + j] *= keep;
            }
        }
    }
    causal_conv_silu(normalized, w.conv, shape, SH, cfg::ple_conv_kernel_size, cfg::ple_conv_dilation,
                     cfg::ple_conv_history, history, output);
    for (Size i = 0; i < output.size(); ++i) output[i] += gated[i];
}

void moe_top8(In hidden, In router, U32 rows, bool norm_prob,
              Out router_logits, Out top_weights, IndicesOut top_experts) {
    constexpr U32 experts = cfg::num_experts, top = cfg::num_experts_per_tok;
    expect(top_weights.size(), elements({rows, top}), "MoE top weights");
    expect(top_experts.size(), top_weights.size(), "MoE top indices");
    project(hidden, router, router_logits, rows, H, experts);
    std::array<float, experts> p;
    std::array<std::int32_t, experts> order;
    for (Size r = 0; r < rows; ++r) {
        auto logits = router_logits.subspan(r * experts, experts);
        const float max_logit = *std::max_element(logits.begin(), logits.end());
        float sum = 0.0f;
        for (Size i = 0; i < experts; ++i) {
            p[i] = std::exp(logits[i] - max_logit);
            sum += p[i];
        }
        for (auto& v : p) v /= sum;
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + top, order.end(), [&](auto a, auto b) {
            return p[a] > p[b] || (p[a] == p[b] && a < b);
        });
        float mass = 0.0f;
        for (Size i = 0; i < top; ++i) mass += p[order[i]];
        for (Size i = 0; i < top; ++i) {
            const auto e = order[i];
            top_experts[r * top + i] = e;
            top_weights[r * top + i] = norm_prob ? p[e] / mass : p[e];
        }
    }
}

void shared_expert(In hidden, const SwiGLUWeights& w, In gate, U32 rows, Out output) {
    constexpr Size mid = cfg::shared_expert_intermediate_size;
    expect(hidden.size(), elements({rows, H}), "shared expert hidden");
    expect(output.size(), hidden.size(), "shared expert output");
    expect(w.gate.size(), mid * H, "shared expert gate projection");
    expect(w.up.size(), mid * H, "shared expert up projection");
    expect(w.down.size(), H * mid, "shared expert down projection");
    expect(gate.size(), H, "shared expert output gate");
    std::array<float, mid> intermediate;
    for (Size r = 0; r < rows; ++r) {
        const auto row = hidden.subspan(r * H, H);
        auto out = output.subspan(r * H, H);
        swiglu(row, w.gate, w.up, w.down, intermediate, out);
        const float g = sigmoid(dot(row.data(), gate.data(), H));
        for (auto& v : out) v *= g;
    }
}

void sparse_moe(In hidden, const MoEWeights& w, U32 rows, bool norm_prob, Out output) {
    constexpr Size experts = cfg::num_experts, top = cfg::num_experts_per_tok, mid = cfg::moe_intermediate_size;
    constexpr Size proj_count = mid * H;
    expect(output.size(), elements({rows, H}), "MoE output");
    expect(w.expert_gate_up.size(), experts * 2 * proj_count, "MoE gate/up projections");
    expect(w.expert_down.size(), experts * proj_count, "MoE down projections");
    Floats logits(elements({rows, experts})), weights(elements({rows, top})), shared(output.size());
    std::vector<std::int32_t> ids(weights.size());
    moe_top8(hidden, w.router, rows, norm_prob, logits, weights, ids);
    shared_expert(hidden, w.shared, w.shared_gate, rows, shared);
    std::array<float, mid> intermediate;
    std::array<float, H> expert_out;
    for (Size r = 0; r < rows; ++r) {
        const auto row = hidden.subspan(r * H, H);
        const auto routed = Indices(ids).subspan(r * top, top);
        auto dest = output.subspan(r * H, H);
        std::fill(dest.begin(), dest.end(), 0.0f);
        std::array<Size, top> order;
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](Size a, Size b) { return routed[a] < routed[b]; });
        for (const auto i : order) {
            const Size e = static_cast<Size>(routed[i]);
            const auto gate = w.expert_gate_up.subspan((2 * e) * proj_count, proj_count);
            const auto up = w.expert_gate_up.subspan((2 * e + 1) * proj_count, proj_count);
            const auto down = w.expert_down.subspan(e * proj_count, proj_count);
            swiglu(row, gate, up, down, intermediate, expert_out);
            for (Size j = 0; j < H; ++j) dest[j] += expert_out[j] * weights[r * top + i];
        }
        for (Size j = 0; j < H; ++j) dest[j] += shared[r * H + j];
    }
}

void mtp_pre_fc_ref(In base_hidden, In next_token_embeddings,
                    In pre_fc_norm_hidden, In pre_fc_norm_embedding,
                    MatrixView fc_embedding, MatrixView fc_hidden,
                    U32 rows, Out res_hc_out, float eps) {
    expect(base_hidden.size(), elements({rows, SH}), "MTP base hidden");
    expect(next_token_embeddings.size(), elements({rows, H}), "MTP next token embeddings");
    expect(pre_fc_norm_hidden.size(), SH, "MTP pre_fc_norm_hidden");
    expect(pre_fc_norm_embedding.size(), H, "MTP pre_fc_norm_embedding");
    if (fc_embedding.rows != H || fc_embedding.cols != H)
        throw std::invalid_argument("MTP fc_embedding must be [2048, 2048]");
    if (fc_hidden.rows != H || fc_hidden.cols != H)
        throw std::invalid_argument("MTP fc_hidden must be [2048, 2048]");
    expect(fc_embedding.values.size(), elements({H, H}), "MTP fc_embedding values");
    expect(fc_hidden.values.size(), elements({H, H}), "MTP fc_hidden values");
    expect(res_hc_out.size(), elements({rows, SH}), "MTP res_hc output");
    if (!rows) return;

    // Step 1: ONE full-8192 RMSNorm across all 4 streams combined, with (1 + w) convention.
    Floats h_norm(elements({rows, SH}));
    rms_norm(base_hidden, pre_fc_norm_hidden, h_norm, rows, SH, SH, eps);

    // Step 2: 2048-dim RMSNorm on next token embedding, with (1 + w) convention.
    Floats e_norm(elements({rows, H}));
    rms_norm(next_token_embeddings, pre_fc_norm_embedding, e_norm, rows, H, H, eps);

    // Step 3: For each stream s = 0..3: res_hc[s] = fc_embedding @ e_norm + fc_hidden @ h_norm[s].
    Floats emb_proj(elements({rows, H}));
    project(e_norm, fc_embedding.values, emb_proj, rows, H, H);
    project(h_norm, fc_hidden.values, res_hc_out, elements({rows, S}), H, H);
    for (Size r = 0; r < rows; ++r) {
        const auto* ep = emb_proj.data() + r * H;
        for (Size s = 0; s < S; ++s) {
            auto* dst = res_hc_out.data() + (r * S + s) * H;
            for (Size j = 0; j < H; ++j) dst[j] += ep[j];
        }
    }
}

void mtp_layer_ref(In base_hidden, In next_token_embeddings, In cos, In sin,
                   const MTPWeights& weights, SequenceShape shape,
                   const CompressionMask& mask, bool norm_topk_prob,
                   QSAState& draft_cache, Out mtp_hidden_out,
                   Out mixed_out, In lm_head_weight, Out logits_out) {
    const Size rows_sz = rows_of(shape);
    if (rows_sz > std::numeric_limits<U32>::max()) throw std::length_error("too many MTP tokens");
    const U32 rows = static_cast<U32>(rows_sz);

    expect(mtp_hidden_out.size(), elements({rows, SH}), "MTP hidden output");
    if (!mixed_out.empty()) expect(mixed_out.size(), elements({rows, H}), "MTP mixed output");
    const bool want_logits = !lm_head_weight.empty() || !logits_out.empty();
    Size vocab = 0;
    if (want_logits) {
        if (lm_head_weight.empty() || lm_head_weight.size() % H != 0)
            throw std::invalid_argument("MTP lm_head weight must have width 2048");
        vocab = lm_head_weight.size() / H;
        expect(logits_out.size(), elements({rows, vocab}), "MTP draft logits");
    }

    // Steps 1-3: pre-FC RMSNorms + fc_embedding + fc_hidden -> [rows, 4, 2048].
    mtp_pre_fc_ref(base_hidden, next_token_embeddings,
                   weights.pre_fc_norm_hidden, weights.pre_fc_norm_embedding,
                   weights.fc_embedding, weights.fc_hidden, rows, mtp_hidden_out, cfg::rms_norm_eps);
    if (!rows) return;

    // Step 4: One Qwen4 full-attention (QSA) + Sparse MoE decoder layer (mtp.layers.0).
    Floats mixed(elements({rows, H})), block_out(elements({rows, H})), injection(elements({rows, S}));
    hyper_connection_mix(mtp_hidden_out, weights.attention_hc, mixed, injection, rows);
    qsa(mixed, cos, sin, weights.attention, shape, mask, draft_cache, block_out);
    hyper_connection_inject(mtp_hidden_out, block_out, injection, rows);

    hyper_connection_mix(mtp_hidden_out, weights.mlp_hc, mixed, injection, rows);
    sparse_moe_any_width(mixed, weights.moe, rows, norm_topk_prob, block_out);
    hyper_connection_inject(mtp_hidden_out, block_out, injection, rows);

    // Step 5: Collapse 4-stream mtp_hidden_out with mtp.hyper_connection_mixer (compute_injection=0),
    // then optional shared lm_head projection.
    if (!mixed_out.empty() || want_logits) {
        const HyperConnWeights final_mixer{weights.mixer.norm, weights.mixer.mix_down, weights.mixer.mix_up, {}};
        Out mixed_dst = !mixed_out.empty() ? mixed_out : Out(mixed);
        hyper_connection_mix(mtp_hidden_out, final_mixer, mixed_dst, {}, rows);
        if (want_logits) project(mixed_dst, lm_head_weight, logits_out, rows, H, vocab);
    }
}

void mtp(In base_hidden, In next_token_embeddings, In cos, In sin, const MTPWeights& weights,
         SequenceShape shape, const CompressionMask& mask, bool norm_topk_prob,
         QSAState& draft_cache, Out hidden_out) {
    const Size rows_sz = rows_of(shape);
    if (rows_sz > std::numeric_limits<U32>::max()) throw std::length_error("too many MTP tokens");
    if (hidden_out.size() == elements({rows_sz, SH})) {
        mtp_layer_ref(base_hidden, next_token_embeddings, cos, sin, weights, shape, mask, norm_topk_prob,
                      draft_cache, hidden_out, {});
        return;
    }
    expect(hidden_out.size(), elements({rows_sz, H}), "MTP collapsed output");
    Floats streams(elements({rows_sz, SH}));
    mtp_layer_ref(base_hidden, next_token_embeddings, cos, sin, weights, shape, mask, norm_topk_prob,
                  draft_cache, streams, hidden_out);
}

void matmul2d(In a, In b, Out c, U32 m, U32 n, U32 k, U32 lda, U32 ldb, U32 ldc,
              bool transpose_a, bool transpose_b, bool accumulate) {
    check_dense_matrix(a.size(), transpose_a ? k : m, transpose_a ? m : k, lda);
    check_dense_matrix(b.size(), transpose_b ? n : k, transpose_b ? k : n, ldb);
    matmul_product([&](Size i, Size j) { return a[i * lda + j]; },
                   [&](Size i, Size j) { return b[i * ldb + j]; },
                   c, m, n, k, ldc, transpose_a, transpose_b, accumulate);
}

// Supplemental overloads consume wire encodings directly and keep the reduction
// in FP32. For tiled RHS, ldb is the padded view's logical row stride, not bytes.
void matmul2d(std::span<const std::uint16_t> a, std::span<const std::uint16_t> b, Out c,
              U32 m, U32 n, U32 k, U32 lda, U32 ldb, U32 ldc,
              bool transpose_a, bool transpose_b, bool accumulate) {
    check_dense_matrix(a.size(), transpose_a ? k : m, transpose_a ? m : k, lda);
    check_dense_matrix(b.size(), transpose_b ? n : k, transpose_b ? k : n, ldb);
    matmul_product([&](Size i, Size j) { return from_fp16(a[i * lda + j]); },
                   [&](Size i, Size j) { return from_fp16(b[i * ldb + j]); },
                   c, m, n, k, ldc, transpose_a, transpose_b, accumulate);
}

void matmul2d(In a, std::span<const format::Int4Tile> b, Out c,
              U32 m, U32 n, U32 k, U32 lda, U32 ldb, U32 ldc,
              bool transpose_a, bool transpose_b, bool accumulate) {
    matmul_tiled_b(a, b, c, m, n, k, lda, ldb, ldc, transpose_a, transpose_b, accumulate);
}

void matmul2d(std::span<const std::uint16_t> a, std::span<const format::Int4Tile> b, Out c,
              U32 m, U32 n, U32 k, U32 lda, U32 ldb, U32 ldc,
              bool transpose_a, bool transpose_b, bool accumulate) {
    matmul_tiled_b(a, b, c, m, n, k, lda, ldb, ldc, transpose_a, transpose_b, accumulate);
}

void lm_head(In hidden, In weight, U32 rows, Out logits) {
    project(hidden, weight, logits, rows, H, cfg::vocab_size);
}

} // namespace qwen4::cpu_ref
