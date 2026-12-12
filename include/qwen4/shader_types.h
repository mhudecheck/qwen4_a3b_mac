#pragma once

#ifdef __METAL_VERSION__
namespace qwen4 { namespace shader {
using u32 = unsigned int;
#else
#include <cstdint>
#include <type_traits>
namespace qwen4 { namespace shader {
using u32 = std::uint32_t;
#endif

// FP32 projections store each row in float4 vectors. Transpose each 32-lane
// tile so consecutive lanes read the same four channels of their Q4 words.
constexpr u32 packed_projection_index(u32 row, u32 rows, u32 vector_index) {
    const u32 plane = (vector_index / 256u) * 8u + (vector_index & 7u);
    return (plane * rows + row) * 32u + ((vector_index / 8u) & 31u);
}

// Constant-buffer ABI. All scalars are 32 bits, dimensions count elements
// unless marked *_bytes, and reserved fields must be zero unless documented
// as flag bitmasks below. Value-init on host.
// B = batch, T = incoming tokens per sequence, H = model hidden size.
enum class RMSNormMode : u32 { one_plus_weight = 0, gated_sigmoid = 1, gated_silu = 2 };
struct alignas(16) RMSNormParams {
    u32 rows, width, group_size; // [rows,width]; group_size divides width.
    RMSNormMode mode;
    float eps;
    u32 reserved[3];
};

// HyperConnParams::reserved[0] flag bits (zero preserves baseline behavior):
//   bit 0: use on-the-fly stream_sq[4] RMS normalization (P2.1)
//   bit 1: repacked [H, 4, hc_lowrank] input_mix_weight_up layout (P2.1)
enum HyperConnFlags : u32 {
    hc_flag_stream_sq_norm = 1u << 0,
    hc_flag_repacked_mix_up = 1u << 1,
    hc_flag_packed_streams = 1u << 2,
    hc_flag_qsa_projection = 1u << 3, // Attention epilogue only. Otherwise emit DeltaNet fragments.
};
struct alignas(16) HyperConnParams {
    u32 rows, hidden_size, hc_count, hc_lowrank; // Streams [rows,hc_count,H].
    float eps;
    u32 compute_injection; // 0 for the final mixer; 1 for a sublayer.
    u32 reserved[2];       // [0]: HyperConnFlags bitmask; [1]: optional one-based DFlash2 tap for attention epilogue.
};

struct alignas(16) DeltaNetParams {
    u32 batch_size, seq_len, hidden_size, conv_kernel_size;
    u32 num_key_heads, key_head_dim, num_value_heads, value_head_dim;
    u32 chunk_size, conv_state_len, normalize_qk, reserved;
    float rms_eps, l2_eps, query_scale; // Scale = 1/sqrt(key_head_dim).
    u32 reserved_tail; // 1 selects the SIMD-matrix path for batched Q4 input projection.
};

struct alignas(16) QSAParams {
    u32 batch_size, query_len, kv_len, kv_capacity; // K/V [B,kv_capacity,kv_heads,D].
    u32 hidden_size, query_heads, kv_heads, head_dim;
    // Indices [B,query_len,selected_per_query], -1 sentinel; 0 selects identity mask [0..kv_len) in fused decode kernels.
    u32 rotary_dim, selected_per_query;
    float rms_eps, softmax_scale;
};

enum : u32 {
    qsa_union_rows = 4,
    qsa_union_groups_per_row = 513,
    qsa_short_cache_tokens = 128,
    qsa_query_pair_cache_tokens = 256,
    qsa_verify_partitions = 8,
};

// A split grows only after a causal key count divisible by the partition count.
constexpr bool qsa_query_pair_starts_with_single(u32 pos, u32 rows) {
    if ((pos & 1u) == 0 || rows < 2u) return false;
    const auto last_pair_key_count = pos + (rows / 2u) * 2u - 1u;
    const auto next_boundary = ((pos + qsa_verify_partitions) / qsa_verify_partitions) * qsa_verify_partitions;
    return next_boundary <= last_pair_key_count;
}

struct alignas(16) QSAIndexerParams {
    u32 batch_size, query_len, kv_len, hidden_size;
    u32 query_heads, kv_heads, head_dim, rotary_dim;
    u32 group_size, token_budget, group_count, group_capacity;
    u32 include_tail, stable_topk; // stable_topk bit 0: break ties by smaller group index; upper bits reserved (zero).
    float rms_eps, score_scale;    // 1/sqrt(head_dim).
};

// MoEParams::reserved flag bits (zero preserves baseline behavior):
//   bit 0: fuse HC inject into MoE down reduce (P2.2)
//   bit 1: interleaved [E, I, 2, H] gate/up rows (P2.2)
//   bit 2: fuse router top-8 prologue into gate_up (P2.5)
//   bit 3: accumulate stream_sq[4] in MoE down+inject epilogue (P2.1)
enum MoEFlags : u32 {
    moe_flag_fuse_hc_inject = 1u << 0,
    moe_flag_interleaved_gate_up = 1u << 1,
    moe_flag_fuse_router_topk = 1u << 2,
    moe_flag_accum_stream_sq = 1u << 3,
};
struct alignas(16) MoEParams {
    u32 rows, hidden_size, num_experts, top_k;
    u32 intermediate_size, shared_intermediate_size, norm_topk_prob, reserved; // reserved: MoEFlags bitmask.
};

// Flags may select pipeline specializations: MPP tile and execution-scope
// geometry are compile-time properties, not dispatch-time overrides.
enum MatMulFlags : u32 {
    matmul_transpose_a = 1u << 0, matmul_transpose_b = 1u << 1,
    matmul_accumulate = 1u << 2,
};
struct alignas(16) MatMul2dParams {
    u32 m, n, k, flags; // op(A)[m,k] * op(B)[k,n] -> C[m,n].
    u32 lda, ldb, ldc, reserved; // Physical row strides, in logical elements.
};

struct alignas(16) PLEParams {
    u32 batch_size, seq_len, hidden_size, hc_count;
    u32 embed_dim, ngram_heads, ngram_head_dim, engram_row_bytes;
    u32 conv_kernel_size, conv_dilation, conv_history_len;
    float rms_eps;
    float gate_floor;
    u32 reserved[3];
};

struct alignas(16) RopeParams {
    u32 batch_size, seq_len, head_count, head_dim;
    u32 rotary_dim, first_position, position_axes; // 0 implicit, 1 text IDs, 3 M-RoPE axes.
    float theta;
    u32 mrope_section_t, mrope_section_h, mrope_section_w, reserved;
};

struct alignas(16) LmHeadParams {
    // Keep 16-byte ABI unchanged. first_row slices input rows before LM head;
    // fused linear/HC-inject variants select behavior via dedicated entry points.
    u32 rows, hidden_size, vocab_size, first_row; // Slice input rows before the linear projection.
};

// Shared per-step decode state updated once on host before committing a reusable
// Metal 4 command buffer (P1.2). Fixed 256-byte POD layout.
struct alignas(16) DecodeStepState {
    u32 pos, kv_len, complete_groups, tail_len, query_tokens, use_identity_mask, group_size, token_budget;
    float rope_theta, rms_eps, softmax_scale, score_scale;
    u32 rotary_dim, head_dim, kv_capacity, group_capacity;
    u32 reserved[48];
};

#ifndef __METAL_VERSION__
static_assert(sizeof(float) == 4 && sizeof(u32) == 4);
template <typename T, unsigned Bytes>
inline constexpr bool valid_param_abi = std::is_trivial_v<T> && std::is_standard_layout_v<T> &&
                                        alignof(T) == 16 && sizeof(T) == Bytes;
static_assert(valid_param_abi<RMSNormParams, 32>);
static_assert(valid_param_abi<HyperConnParams, 32>);
static_assert(valid_param_abi<DeltaNetParams, 64>);
static_assert(valid_param_abi<QSAParams, 48>);
static_assert(valid_param_abi<QSAIndexerParams, 64>);
static_assert(valid_param_abi<MoEParams, 32>);
static_assert(valid_param_abi<MatMul2dParams, 32>);
static_assert(valid_param_abi<PLEParams, 64>);
static_assert(valid_param_abi<RopeParams, 48>);
static_assert(valid_param_abi<LmHeadParams, 16>);
static_assert(valid_param_abi<DecodeStepState, 256>);
#endif

} } // namespace qwen4::shader
