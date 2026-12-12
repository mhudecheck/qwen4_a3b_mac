#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>

namespace qwen4::config {

using u32 = std::uint32_t;
enum class LayerType { linear_attention, full_attention };

inline constexpr std::string_view architecture = "Qwen4MoeForConditionalGeneration";
inline constexpr std::string_view model_type = "qwen4_moe";
inline constexpr std::string_view text_model_type = "qwen4_moe_text";
inline constexpr std::string_view transformers_version = "5.26.0.dev0";
inline constexpr bool language_model_only = false; // Source checkpoint; this engine is text-only.
inline constexpr u32 image_token_id = 248056, video_token_id = 248057;
inline constexpr u32 vision_start_token_id = 248053, vision_end_token_id = 248054;

inline constexpr u32 num_hidden_layers = 40, full_attention_interval = 4, hidden_size = 2048;
inline constexpr auto layer_types = [] {
    std::array<LayerType, num_hidden_layers> types{};
    for (u32 i = 0; i < num_hidden_layers; ++i)
        types[i] = (i + 1) % full_attention_interval == 0 ? LayerType::full_attention
                                                        : LayerType::linear_attention;
    return types;
}();
inline constexpr u32 hc_count = 4, hc_lowrank = 256, hc_hidden_size = hc_count * hidden_size;
inline constexpr u32 linear_num_key_heads = 16, linear_key_head_dim = 128;
inline constexpr u32 linear_num_value_heads = 32, linear_value_head_dim = 128, linear_conv_kernel_dim = 4;
inline constexpr u32 linear_key_dim = linear_num_key_heads * linear_key_head_dim;
inline constexpr u32 linear_value_dim = linear_num_value_heads * linear_value_head_dim;
inline constexpr u32 linear_qkv_dim = 2 * linear_key_dim + linear_value_dim;
inline constexpr u32 delta_chunk_size = 64; // Python fallback default, not a JSON field.
inline constexpr float delta_l2_eps = 1e-6f;
inline constexpr std::string_view mamba_ssm_dtype = "float32", dtype = "bfloat16";
inline constexpr std::string_view hidden_act = "silu", output_gate_type = "sigmoid";

inline constexpr u32 num_attention_heads = 16, num_key_value_heads = 2, head_dim = 256;
inline constexpr u32 qsa_query_dim = num_attention_heads * head_dim;
inline constexpr u32 qsa_kv_dim = num_key_value_heads * head_dim;
inline constexpr bool attention_bias = false;
inline constexpr float attention_dropout = 0.0f;
inline constexpr float partial_rotary_factor = 0.25f, rope_theta = 10'000'000.0f;
inline constexpr u32 rotary_dim = static_cast<u32>(head_dim * partial_rotary_factor);
inline constexpr std::string_view rope_type = "default";
inline constexpr bool mrope_interleaved = true;
inline constexpr std::array<u32, 3> mrope_section{11, 11, 10};
inline constexpr u32 max_position_embeddings = 1'048'576;
inline constexpr u32 indexer_n_heads = 4, indexer_kv_heads = 1, indexer_head_dim = 128;
inline constexpr u32 indexer_compress_ratio = 4, indexer_budget = 2048;
inline constexpr u32 indexer_qk_dim = (indexer_n_heads + indexer_kv_heads) * indexer_head_dim;
inline constexpr u32 indexer_group_budget = indexer_budget / indexer_compress_ratio;
inline constexpr u32 indexer_max_selected = indexer_budget + indexer_compress_ratio - 1;

inline constexpr u32 num_experts = 256, num_experts_per_tok = 8;
inline constexpr u32 moe_intermediate_size = 512, shared_expert_intermediate_size = 512;
inline constexpr bool output_router_logits = false;
inline constexpr float router_aux_loss_coef = 0.001f;
// norm_topk_prob is read by the router but omitted from config.json. The converter
// must resolve it from the matching HF configuration before writing a real .q4m5.

inline constexpr u32 ngram_size = 3, heads_per_ngram = 8, ngram_vocab_size_base = 10'000'000;
inline constexpr u32 make_ngram_vocab_size_divisible_by = 512, split_ngram_parts = 128;
inline constexpr std::array<u32, 1> ple_layer_ids{2}; // One-based; HF tensor key uses layers.1.
inline constexpr u32 ple_conv_kernel_size = 4, ple_embed_dim = 2048;
inline constexpr u32 ngram_heads = (ngram_size - 1) * heads_per_ngram;
inline constexpr u32 ngram_head_dim = ple_embed_dim / ngram_heads;
inline constexpr u32 ple_conv_dilation = ngram_size;
inline constexpr u32 ple_conv_history = (ple_conv_kernel_size - 1) * ple_conv_dilation;
inline constexpr float ple_gate_floor = 1e-6f;

inline constexpr u32 vocab_size = 248320, bos_token_id = 248044, eos_token_id = 248044;
inline constexpr std::optional<u32> pad_token_id = std::nullopt;
inline constexpr float rms_norm_eps = 1e-6f, initializer_range = 0.02f;
inline constexpr bool tie_word_embeddings = false, use_cache = true;
inline constexpr u32 mtp_num_hidden_layers = 1;
inline constexpr bool mtp_use_dedicated_embeddings = false;
namespace mtp {
inline constexpr u32 num_hidden_layers = mtp_num_hidden_layers;
inline constexpr bool hybrid = true;
inline constexpr std::array<LayerType, num_hidden_layers> layer_types{LayerType::full_attention};
inline constexpr std::optional<u32> mtp_use_hidden_state_from_layer = std::nullopt;
inline constexpr float rope_theta = 10'000'000.0f;
} // namespace mtp

// Metadata only: visual tensors are not required by the text engine.
namespace vision {
inline constexpr std::string_view model_type = "qwen4_moe_vision", hidden_act = "gelu_pytorch_tanh";
inline constexpr std::array<u32, 0> deepstack_visual_indexes{};
inline constexpr u32 depth = 27, hidden_size = 1152, in_channels = 3, intermediate_size = 4304;
inline constexpr u32 num_heads = 16, num_position_embeddings = 2304, out_hidden_size = 2048;
inline constexpr u32 patch_size = 16, spatial_merge_size = 2, temporal_patch_size = 2;
inline constexpr float initializer_range = 0.02f;
} // namespace vision

static_assert(rotary_dim == 64 && linear_qkv_dim == 8192 && indexer_qk_dim == 640);
static_assert(ple_embed_dim % ngram_heads == 0 && ngram_head_dim == 128);

} // namespace qwen4::config

namespace qwen4::hf_keys {

using namespace std::string_view_literals;
inline constexpr auto lm_head = "lm_head.weight"sv;
inline constexpr auto embed_tokens = "model.language_model.embed_tokens.weight"sv;
inline constexpr auto layer_prefix = "model.language_model.layers."sv; // Append decimal index and '.'.
inline constexpr auto mixer_prefix = "model.language_model.hyper_connection_mixer."sv;
inline constexpr auto mtp_layer_prefix = "mtp.layers."sv; // Append '0.'. Apply full-attention layer suffixes.
inline constexpr auto mtp_mixer_prefix = "mtp.hyper_connection_mixer."sv;
inline constexpr std::array mtp_input_keys{
    "mtp.fc_embedding.weight"sv, "mtp.fc_hidden.weight"sv,
    "mtp.pre_fc_norm_embedding.weight"sv, "mtp.pre_fc_norm_hidden.weight"sv,
};
inline constexpr auto attn_hc_prefix = "attn_hyper_connection."sv;
inline constexpr auto mlp_hc_prefix = "mlp_hyper_connection."sv;
inline constexpr std::array hc_mix_suffixes{
    "hc_norm.weight"sv, "input_mix_weight_down.weight"sv, "input_mix_weight_up.weight"sv,
};
inline constexpr auto hc_inject_suffix = "block_inject_weight.weight"sv; // Not present on final mixers.
inline constexpr std::array delta_suffixes{
    "linear_attn.A_log"sv, "linear_attn.conv1d.weight"sv, "linear_attn.dt_bias"sv,
    "linear_attn.in_proj_a.weight"sv, "linear_attn.in_proj_b.weight"sv, "linear_attn.in_proj_qkv.weight"sv,
    "linear_attn.in_proj_z.weight"sv, "linear_attn.norm.weight"sv, "linear_attn.out_proj.weight"sv,
};
inline constexpr std::array qsa_suffixes{
    "self_attn.indexer.index_qk_proj.weight"sv, "self_attn.indexer.k_layernorm.weight"sv,
    "self_attn.indexer.q_layernorm.weight"sv, "self_attn.k_norm.weight"sv, "self_attn.k_proj.weight"sv,
    "self_attn.o_proj.weight"sv, "self_attn.q_norm.weight"sv, "self_attn.q_proj.weight"sv,
    "self_attn.v_proj.weight"sv,
};
inline constexpr std::array moe_suffixes{
    "mlp.experts.down_proj"sv, "mlp.experts.gate_up_proj"sv, "mlp.gate.weight"sv,
    "mlp.shared_expert.down_proj.weight"sv, "mlp.shared_expert.gate_proj.weight"sv,
    "mlp.shared_expert.up_proj.weight"sv, "mlp.shared_expert_gate.weight"sv,
};
inline constexpr std::array ple_suffixes{
    "ple.conv1d.weight"sv, "ple.key_proj.weight"sv, "ple.norm_conv.weight"sv,
    "ple.norm_key.weight"sv, "ple.norm_query.weight"sv, "ple.value_proj.weight"sv,
};
// The source has 128 numbered shards, not an unsharded ngram_embedding.weight.
// These shards and the three int64 buffers below convert to .engram, not .q4m5.
inline constexpr auto engram_shard_prefix = "ple.ple_embedding.ngram_embedding.shard_"sv;
inline constexpr auto engram_shard_suffix = ".weight"sv;
inline constexpr std::array engram_metadata_suffixes{
    "ple.ple_embedding.layer_multipliers"sv, "ple.ple_embedding.ngram_heads_offsets"sv,
    "ple.ple_embedding.ngram_heads_vocab_sizes"sv,
};

} // namespace qwen4::hf_keys

namespace qwen4::format {

// Wire v1: all numbers little-endian; offsets are absolute byte offsets. Reserved
// fields and padding are zero. Readers validate bounds/alignment and arithmetic
// overflow before allocating or accessing payloads. Do not cast untrusted bytes.
inline constexpr std::array<char, 8> q4m5_magic{'Q', '4', 'M', '5', '\0', '\0', '\0', '\0'};
// 256 bytes is the v1 minimum. Writers may align each payload offset to
// 16 KiB (a multiple of 256) for page-aligned mappings. Inter-tensor padding
// does not count toward byte_size and never changes a tensor's row stride.
inline constexpr std::uint32_t q4m5_version = 1, q4m5_tensor_alignment = 256;
inline constexpr std::size_t tensor_name_bytes = 160, max_tensor_rank = 6;
enum class DType : std::uint32_t {
    FP16 = 1, BF16 = 2, FP32 = 3, Q4_BLOCK32 = 4, INT4_TILE = 5, Q3_G64 = 6,
    Q4_G64 = 7, Q4_G128 = 8, Q2_G64 = 9,
};
[[nodiscard]] constexpr bool is_q2(DType t) noexcept { return t == DType::Q2_G64; }
[[nodiscard]] constexpr std::string_view dtype_name(DType t) noexcept {
    switch (t) {
    case DType::FP16: return "FP16";
    case DType::BF16: return "BF16";
    case DType::FP32: return "FP32";
    case DType::Q4_BLOCK32: return "Q4_BLOCK32";
    case DType::INT4_TILE: return "INT4_TILE";
    case DType::Q3_G64: return "Q3_G64";
    case DType::Q4_G64: return "Q4_G64";
    case DType::Q4_G128: return "Q4_G128";
    case DType::Q2_G64: return "Q2_G64";
    }
    return "UNKNOWN";
}
inline constexpr std::uint32_t q4m5_flag_norm_topk_prob = 1u << 0; // Clear: keep full-softmax top-k mass.
// Set: experts.gate_up_proj stores [E, I, 2, H] interleaved (gate[j], up[j])
// row pairs per expert so gate and up sit in the same DRAM row buffer.
inline constexpr std::uint32_t q4m5_flag_interleaved_gate_up = 1u << 1;
// Set: routed experts.down_proj rows are pre-rotated along I by H_512 / sqrt(512).
inline constexpr std::uint32_t q4m5_flag_fwht_moe_down = 1u << 2;
inline constexpr std::uint32_t q4m5_valid_flags_mask =
    q4m5_flag_norm_topk_prob | q4m5_flag_interleaved_gate_up | q4m5_flag_fwht_moe_down;

struct Q4M5Header {
    std::array<char, 8> magic;
    std::uint32_t version;
    std::uint32_t header_bytes;
    std::uint32_t tensor_count;
    std::uint32_t directory_entry_bytes;
    std::uint64_t directory_offset; // 8-byte aligned, directory contiguous.
    std::uint64_t data_offset;      // First allowed payload byte, 256-byte aligned.
    std::uint64_t file_bytes;
    std::uint32_t flags; // Bitmask of q4m5_flag_* (valid: q4m5_valid_flags_mask); unknown bits are invalid. Router policy must be explicit in the writer.
    std::array<std::uint32_t, 3> reserved;
};

struct TensorDirectoryEntry {
    std::array<char, tensor_name_bytes> name; // Unique, NUL-terminated exact HF key, zero-filled remainder.
    std::array<std::uint64_t, max_tensor_rank> shape; // HF logical axis order, unused dimensions zero.
    std::uint64_t offset;    // 256-byte aligned, disjoint payloads.
    std::uint64_t byte_size; // Encoded bytes, excluding inter-tensor alignment padding.
    DType dtype;
    std::uint32_t rank; // 1..max_tensor_rank, all used extents nonzero.
    std::array<std::uint64_t, 3> reserved;
};

// FP16/BF16/FP32 payloads are dense row-major with IEEE binary16/bfloat16/
// binary32 bits. Q4_BLOCK32 stores ceil(last_extent/32) blocks per logical row.
// q is two's complement [-8,7], lower nibble first; decode x = scale * q.
// Tail values are zero. Nonnegative finite FP16 scale; zero scale yields zeros.
inline constexpr std::uint32_t q4_block_elements = 32;
struct Q4Block32 {
    std::uint16_t scale_fp16;
    std::array<std::uint8_t, q4_block_elements / 2> packed;
};

// MLX 3-bit affine: 64 values per block, with 3 little-endian uint32_t
// words per 32 values. For element i, let w point to packed[3 * (i / 32)]
// and bit = 3 * (i % 32). In the little-endian bit stream:
// val = ((uint64_t(w[bit / 32]) | (uint64_t(next) << 32)) >> (bit % 32)) & 7,
// where next = w[bit / 32 + 1] only when bit % 32 > 29, otherwise zero.
// Decode x = val * scale + bias, with both affine parameters in IEEE FP16.
inline constexpr std::uint32_t q3_block_elements = 64;
struct Q3Block64 {
    std::uint16_t scale_fp16;
    std::uint16_t bias_fp16;
    std::array<std::uint32_t, 6> packed;
};
static_assert(sizeof(Q3Block64) == 28 && offsetof(Q3Block64, packed) == 4);

// Split-SoA Q4 affine: store rows in row-major order, each with K = last_extent
// elements and G = K / group_size groups (K must be a multiple of group_size).
// The first K/2 bytes are unsigned nibbles 0..15 (low = even, high = odd),
// matching MLX's little-endian uint32 packing. Q4_G64 preserves MLX affine
// group_size=64 nibble and FP16 bits.
// The packed stream is followed immediately by G little-endian FP16 pairs,
// {scale, bias} in group order (half2). Decode x = float(nibble) * scale + bias.
// There is no inter-row padding: strides are 36*G (G64) and 68*G (G128).
// K/2 is a multiple of 32 (G64) or 64 (G128), so both streams are 16-byte
// aligned whenever the row starts there. With a 16-byte-aligned base, all rows
// are aligned when K is a multiple of 256 (G64) or 512 (G128). In particular, G128 expert
// widths 2048 and 512 stride by 1088 and 272 bytes; G64 Engram rows stride by
// 72 bytes and cannot all be read with aligned uint4 loads.
inline constexpr std::uint32_t q4_g64_elements = 64, q4_g128_elements = 128;
[[nodiscard]] constexpr std::uint64_t q4_g64_row_bytes(std::uint64_t k) noexcept {
    return (k / q4_g64_elements) * (q4_g64_elements / 2 + 4);
}
[[nodiscard]] constexpr std::uint64_t q4_g128_row_bytes(std::uint64_t k) noexcept {
    return (k / q4_g128_elements) * (q4_g128_elements / 2 + 4);
}
static_assert(q4_g128_row_bytes(2048) == 1088 && q4_g128_row_bytes(512) == 272);

// Split-SoA Q2 affine (group_size=64, 2.50 bpw): per row of K elements (K % 64 == 0, G = K / 64).
// The first K/4 bytes (16 bytes per group of 64 weights) store unsigned 2-bit codes 0..3,
// 16 weights per little-endian uint32_t, LSB-first: weight i in 0..15 is (word >> (2*i)) & 3u.
// Followed immediately by G little-endian FP16 {scale, bias} pairs (half2, 4 bytes/group).
// Decode: w = float(q2) * float(scale) + float(bias). Row stride = 20 * G bytes:
// H=2048 -> 640 B (40*16 B), I=512 -> 160 B (10*16 B), both 16-byte aligned.
inline constexpr std::uint32_t q2_g64_elements = 64;
[[nodiscard]] constexpr std::uint64_t q2_g64_row_bytes(std::uint64_t k) noexcept {
    return (k / q2_g64_elements) * (q2_g64_elements / 4 + 4);
}
static_assert(q2_g64_row_bytes(2048) == 640 && q2_g64_row_bytes(512) == 160);

// INT4_TILE is an engine wire layout, not an SDK tensor binary format. For each
// leading-axis slice of [..., N, K], store tiles in [ceil(N/32), ceil(K/32)]
// row-major order. 32 row scales, then 32 packed rows of 32 values (same Q4
// convention). Zero-pad both axes. Repack as needed for MPP int4b_format and
// apply the per-K-block scales before summing reductions across blocks.
inline constexpr std::uint32_t int4_tile_n = 32, int4_tile_k = 32;
struct Int4Tile {
    std::array<std::uint16_t, int4_tile_n> scale_fp16;
    std::array<std::uint8_t, int4_tile_n * int4_tile_k / 2> packed;
};

inline constexpr std::array<char, 8> engram_magic{'E', 'N', 'G', 'R', 'A', 'M', '\0', '\0'};
inline constexpr std::uint32_t engram_version = 1, engram_page_bytes = 4096;
inline constexpr std::uint32_t engram_flag_compact_rows = 1u << 0;
// Each head row stores one 128-value vector (16 heads per token).
// Legacy (flags == 0): the header is zero-padded to 4096 bytes, and each
// Q4_BLOCK32 row occupies one 4 KiB wire page, regardless of VM page size.
// Compact: tables start at header_bytes, with no header or row padding;
// row_bytes stores the stride (56 for Q3_G64, 72 for Q4_BLOCK32 or Q4_G64).
// The two 72-byte encodings are distinguished by row_format, not row_bytes.
// In both layouts tables are contiguous in head order, with no HF vocabulary
// padding rows. head_file_offsets are exact byte offsets in the .engram file.
// Row r of head h starts at head_file_offsets[h] + r * row_stride_bytes().
struct EngramHeader {
    std::array<char, 8> magic;
    std::uint32_t version;
    std::uint32_t header_bytes; // Size of this record, not including page padding.
    std::uint32_t row_bytes;    // Existing wire field: 4096 legacy, exact stride compact.
    DType row_format;          // Q4_BLOCK32 legacy; Q3_G64, Q4_BLOCK32 or Q4_G64 compact.
    std::uint32_t layer_id;    // One-based model layer ID, not PLE ordinal.
    std::uint32_t unigram_vocab_size;
    std::uint32_t eos_token_id;
    std::uint32_t head_count;
    std::uint32_t head_dim;
    std::uint32_t ngram_size;
    std::uint32_t heads_per_ngram;
    std::uint32_t flags;       // engram_flag_compact_rows or zero; unknown bits are invalid.
    std::uint64_t file_bytes;
    std::array<std::uint64_t, config::ngram_heads> prime_vocab_sizes;
    std::array<std::uint64_t, config::ngram_heads> head_file_offsets;
    std::array<std::uint64_t, config::ngram_size> layer_multipliers; // Copy exact checkpoint values.
    std::array<std::uint64_t, 21> reserved;

    [[nodiscard]] constexpr std::uint32_t row_stride_bytes() const noexcept {
        return (flags & engram_flag_compact_rows) ? row_bytes : engram_page_bytes;
    }
};

inline constexpr std::size_t engram_row_blocks = config::ngram_head_dim / q4_block_elements;
inline constexpr std::uint32_t engram_row_q4_bytes = engram_row_blocks * sizeof(Q4Block32);
inline constexpr std::uint32_t engram_row_q3_bytes =
    (config::ple_embed_dim / config::ngram_heads / q3_block_elements) * sizeof(Q3Block64);
static_assert(engram_row_q3_bytes == 56 && config::ngram_heads * engram_row_q3_bytes == 896);
inline constexpr std::uint32_t engram_row_q4_g64_bytes = q4_g64_row_bytes(config::ngram_head_dim);
static_assert(engram_row_q4_bytes == 72 && engram_row_q4_g64_bytes == 72);
static_assert(config::ngram_heads * engram_row_q4_g64_bytes == 1152);

struct EngramRow {
    std::array<Q4Block32, engram_row_blocks> blocks;
    std::array<std::uint8_t, engram_page_bytes - engram_row_q4_bytes> padding;
};

static_assert(sizeof(Q4M5Header) == 64 && offsetof(Q4M5Header, directory_offset) == 24);
static_assert(sizeof(TensorDirectoryEntry) == 256 && offsetof(TensorDirectoryEntry, offset) == 208);
static_assert(sizeof(Q4Block32) == 18 && sizeof(Int4Tile) == 576);
static_assert(sizeof(EngramHeader) == 512 && offsetof(EngramHeader, prime_vocab_sizes) == 64);
static_assert(offsetof(EngramHeader, layer_multipliers) == 320);
static_assert(sizeof(EngramRow) == engram_page_bytes);

} // namespace qwen4::format
