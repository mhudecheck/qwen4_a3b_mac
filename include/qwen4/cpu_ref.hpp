#pragma once

#include "qwen4/config.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace qwen4::cpu_ref {

using In = std::span<const float>;
using Out = std::span<float>;
using Mask = std::span<const std::uint8_t>; // Empty means all valid; otherwise [B,T], 0 or 1.
using Indices = std::span<const std::int32_t>;
using IndicesOut = std::span<std::int32_t>;

// FP32 verification oracle: no BF16 casts or fast/relaxed math. Arrays are
// contiguous row-major unless strides are specified; spans must not overlap
// unless in-place operation is explicit. Checkpoint linear weights are [out,in].
// B = batch, T = new tokens, H = 2048, S = 4 streams, R = 256 HC low rank.
struct SequenceShape { std::uint32_t batch, tokens; };
struct MatrixView { In values; std::uint32_t rows, cols; };

// Grouped RMSNorm uses x * rsqrt(mean(x^2) + eps) * (1 + w), w[width].
void rms_norm(In input, In weight, Out output, std::uint32_t rows, std::uint32_t width,
              std::uint32_t group_size, float eps = config::rms_norm_eps);
enum class GateActivation { sigmoid, silu };
// Gated variant uses w (not 1+w), then multiplies activation(gate).
void rms_norm_gated(In input, In weight, In gate, Out output, std::uint32_t rows,
                    std::uint32_t width, GateActivation activation = GateActivation::sigmoid,
                    float eps = config::rms_norm_eps);

struct HyperConnWeights {
    In norm;        // [S*H], groups of H.
    In mix_down;    // [R,S*H]
    In mix_up;      // [S*H,R]
    In inject;      // [S,S*H], empty for final mixer.
};
// u = grouped_rms_norm(streams), p = sigmoid(up(silu(down(u)/S))).
// mixed = mean_s(p_s * u_s); injection = 2*sigmoid(inject(u)/S).
void hyper_connection_mix(In streams, const HyperConnWeights& weights, Out mixed,
                          Out injection, std::uint32_t rows); // [rows,H], [rows,S] or empty.
// Add to the original (not normalized) streams: streams += block_out * injection.
void hyper_connection_inject(Out streams, In block_out, In injection, std::uint32_t rows);

struct DeltaShape {
    SequenceShape sequence;
    std::uint32_t key_heads = config::linear_num_key_heads;
    std::uint32_t key_dim = config::linear_key_head_dim;
    std::uint32_t value_heads = config::linear_num_value_heads;
    std::uint32_t value_dim = config::linear_value_head_dim;
};
// q,k[B,T,Hk,Dk], v/output[B,T,Hv,Dv], beta/log_decay[B,T,Hv]. Q/K head
// h/(Hv/Hk) serves value head h. Optional L2 norm (sum + eps), then q/sqrt(Dk).
// state[B,Hv,Dk,Dv] is initialized by the caller and updated in place.
struct DeltaInputs { In query, key, value, log_decay, beta; };
// S' = exp(g)*S; S = S' + k outer (beta*(v - k^T*S')); out = q^T*S.
void gated_delta_recurrent(const DeltaInputs& input, const DeltaShape& shape, Out state,
                           Out output, bool l2_normalize_qk = true);
// FP32 fallback: pad to full chunks; solve the unit lower triangular system
// with cumulative log-decay, scan chunk boundaries, discard padded outputs.
void gated_delta_chunkwise(const DeltaInputs& input, const DeltaShape& shape, Out state,
                           Out output, std::uint32_t chunk_size = config::delta_chunk_size,
                           bool l2_normalize_qk = true);

struct DeltaNetWeights {
    In in_qkv;      // [8192,H], Q[2048], K[2048], V[4096].
    In in_z;        // [4096,H]
    In in_a, in_b;  // Each [32,H].
    In conv;        // [8192,1,4], depthwise, no bias.
    In a_log, dt_bias, norm, out; // [32], [32], [128], [H,4096].
};
struct DeltaNetState {
    Out conv_history; // [B,8192,4], chronological projected QKV, initial all zero.
    Out recurrent;    // [B,32,128,128], initial all zero.
};
// Mask hidden input, project, causal conv + SiLU, g=-exp(A_log)*softplus(a+dt_bias),
// beta=sigmoid(b), delta core, per-value-head RMSNormGated(sigmoid(z)), out projection.
enum class DeltaMode { recurrent, chunkwise };
void gated_delta_net(In hidden, const DeltaNetWeights& weights, SequenceShape shape, Mask valid,
                     DeltaNetState state, Out output, DeltaMode mode);

// Each cosine/sine tensor is [B,T,64] with frequencies repeated in both halves.
// Input positions [B,T] (text) or [3,B,T] (interleaved time/height/width).
void rope_frequencies(Indices positions, SequenceShape shape, std::uint32_t position_axes,
                      Out cos, Out sin, float theta = config::rope_theta);
// In-place x[B,T,heads,dim]; rotate_half on only the first 64 features, not
// adjacent pairs and not the entire head. The indexer also uses 64 (not 32).
void partial_rope(Out x, In cos, In sin, SequenceShape shape,
                  std::uint32_t heads, std::uint32_t dim);

struct QSAIndexerWeights {
    In qk; // [640,H], Q[4*128] then K[128].
    In q_norm, k_norm; // Each [128], 1+w convention.
};
struct CompressionMask {
    Indices counts; // HF cumulative counts (physical KV mapping); query slice is the last T+1.
    std::uint32_t count_length; // Width including any packed/static prefix.
    bool broadcast;            // One mask row rather than B rows.
};
struct QSAIndexerState {
    std::uint32_t group_slots = 0;
    std::vector<float> keys; // [B,group_slots,128], batch-padded; retain complete compressed keys.
    std::vector<float> tail; // [B,4,128+64+64], raw keys + cos + sin; zero unused entries.
};
// Project, norm/rotate Q; mean-pool 4 raw keys, norm and rotate with the
// group's first position. Score groups as sum_heads(relu(q dot k))/sqrt(128).
// Only complete causal groups take the 512 group slots. Expand rank indices
// to physical KV indices via cumulative counts, then include unfinished tail
// (up to 3 extra tokens). Invalid selections use -1, including padding.
// Output [B,T,2048 + (include_tail ? 3 : 0)]. Cache is per layer, per sequence.
void qsa_indexer(In hidden, In cos, In sin, const QSAIndexerWeights& weights, SequenceShape shape,
                 const CompressionMask& mask, QSAIndexerState& cache, IndicesOut selected,
                 bool include_tail = true);

struct QSAWeights {
    In q; // [16*2*256,H], output order [head, Q then gate, feature].
    In k, v; // Each [2*256,H].
    In o; // [H,16*256]
    In q_norm, k_norm; // Each [256], 1+w convention.
    QSAIndexerWeights indexer;
};
struct QSAState {
    std::uint32_t kv_len = 0;
    std::vector<float> keys, values; // Each [B,kv_len,2,256]; keys already rotated.
    QSAIndexerState indexer;
};
// FP32 sparse softmax(QK^T/sqrt(256)) @ V over selected physical KV tokens.
// Q[B,T,16,256], K/V[B,kv_len,2,256]; each KV head serves 8 consecutive Q heads.
void qsa_attention(In query, In key, In value, Indices selected, SequenceShape shape,
                   std::uint32_t kv_len, std::uint32_t selected_per_query, Out output);
// RMSNorm + partial RoPE for Q/K, update KV, run indexer and sparse attention,
// multiply by sigmoid(query_gate), then apply O projection.
void qsa(In hidden, In cos, In sin, const QSAWeights& weights, SequenceShape shape,
         const CompressionMask& mask, QSAState& cache, Out output);

// In-place orthonormal Walsh-Hadamard transform in natural order.
void fwht_512_normalized(std::span<float> x);
// Packed LSB-first codes followed by one FP16 scale/bias pair per 64 values.
void dequantize_q2_g64_row(std::span<const std::byte> src, std::span<float> dst);

void dequantize_q4_block(const format::Q4Block32& block, Out output);

// Decode one Q3_G64 row into FP32. Supply ceil(output.size()/64) blocks;
// padding in the final block is ignored.
void dequantize_q3_g64_row(std::span<const format::Q3Block64> blocks, Out output);
// Row-major Q3_G64 weights [output.size(), input.size()], independently
// packed per row. Multiply one FP32 vector and overwrite the FP32 output.
void q3_g64_matvec(In input, std::span<const format::Q3Block64> weights, Out output);

// Split-SoA affine Q4: each K-wide row has K/2 packed bytes (unsigned nibbles,
// low nibble first), then K/group_size little-endian FP16 {scale,bias} pairs.
// K must be a multiple of the group size; rows have no padding. Matvec weights
// are [output.size(), input.size()]; reductions are FP32 and overwrite output.
void dequantize_q4_g64_row(std::span<const std::byte> row, Out output);
void dequantize_q4_g128_row(std::span<const std::byte> row, Out output);
void q4_g64_matvec(In input, std::span<const std::byte> weights, Out output);
void q4_g128_matvec(In input, std::span<const std::byte> weights, Out output);

// Decode legacy staged rows [B,T,16] to concatenated [B,T,2048] bigram/trigram features.
void engram_dequantize(std::span<const format::EngramRow> rows, Out embeddings);
struct PLEWeights {
    In key_proj;    // [S*H,2048]
    In value_proj;  // [H,2048], shared across streams.
    In norm_key, norm_query, norm_conv; // Each [S*H], groups of H.
    In conv;        // [S*H,1,4], depthwise, dilation 3, no bias.
};
// score = dot(norm(key),norm(stream))/sqrt(H); gate = sigmoid(sign(score)*
// sqrt(max(abs(score),1e-6))). Output = gated_value + SiLU(conv(norm(gated_value))).
// Mask the normalized conv input and the unnormalized direct term. Output [B,T,S,H]
// is added to the streams by the decoder before attention HC. History [B,S*H,9]
// is chronological normalized, masked gated values, initially zero; mutated in place.
void ple(In streams, In embeddings, const PLEWeights& weights, SequenceShape shape, Mask valid,
         Out conv_history, Out output);

struct SwiGLUWeights { In gate, up, down; }; // [512,H], [512,H], [H,512].
struct MoEWeights {
    In router;          // [256,H]
    In expert_gate_up;  // [256,2*512,H], gate then up per expert.
    In expert_down;     // [256,H,512]
    SwiGLUWeights shared;
    In shared_gate;     // [1,H]
};
// Router softmax is over all 256 logits before top-8, then optionally normalize
// the selected mass. Router outputs [rows,256], weights and ids [rows,8].
// Ties are backend-dependent in HF; verification should use tie-free inputs.
void moe_top8(In hidden, In router, std::uint32_t rows, bool norm_topk_prob,
              Out router_logits, Out top_weights, IndicesOut top_experts);
void shared_expert(In hidden, const SwiGLUWeights& weights, In gate_weight, std::uint32_t rows, Out output);
// Sum routed SwiGLU expert outputs in expert ID order, plus sigmoid(shared_gate(x))*shared(x).
void sparse_moe(In hidden, const MoEWeights& weights, std::uint32_t rows, bool norm_topk_prob, Out output);

struct MTPWeights {
    In pre_fc_norm_embedding, pre_fc_norm_hidden; // [2048], [8192] (1+w convention).
    MatrixView fc_embedding, fc_hidden;           // Each [2048,2048].
    HyperConnWeights attention_hc, mlp_hc, mixer;
    QSAWeights attention;
    MoEWeights moe;
};
// Exact FP32 Qwen4 MTP input fusion (llama.cpp qwen4exp.cpp lines 642-683):
//   1) h_norm = RMSNorm_full_8192(base_hidden, eps) * (1 + pre_fc_norm_hidden), reshaped [rows,4,2048]
//   2) e_norm = RMSNorm_2048(next_token_embeddings, eps) * (1 + pre_fc_norm_embedding)
//   3) For each stream s = 0..3: res_hc[r,s] = fc_embedding @ e_norm[r] + fc_hidden @ h_norm[r,s]
void mtp_pre_fc_ref(In base_hidden, In next_token_embeddings,
                    In pre_fc_norm_hidden, In pre_fc_norm_embedding,
                    MatrixView fc_embedding, MatrixView fc_hidden,
                    std::uint32_t rows, Out res_hc_out,
                    float eps = config::rms_norm_eps);
// Exact FP32 Qwen4 MTP full forward (llama.cpp qwen4exp.cpp lines 642-683):
//   Steps 1-3: mtp_pre_fc_ref -> res_hc [rows,4,2048]
//   Step 4:    QSA (attn_hc -> qsa -> inject) + Sparse MoE (mlp_hc -> moe -> inject)
//              -> mtp_hidden_out [rows,4,2048] (this output feeds MTP-2 / MTP-3)
//   Step 5:    mtp.hyper_connection_mixer (compute_injection=0) -> mixed_out [rows,2048]
//              + optional shared lm_head @ mixed_out -> logits_out [rows,vocab] when provided.
void mtp_layer_ref(In base_hidden, In next_token_embeddings, In cos, In sin,
                   const MTPWeights& weights, SequenceShape shape,
                   const CompressionMask& mask, bool norm_topk_prob,
                   QSAState& draft_cache, Out mtp_hidden_out,
                   Out mixed_out, In lm_head_weight = {}, Out logits_out = {});
// Exact FP32 MTP forward wrapper preserving the original ABI: writes collapsed
// post-mixer [rows,2048] when hidden_out.size() == rows*2048, or 4-stream
// mtp_hidden_out [rows,8192] when hidden_out.size() == rows*8192.
void mtp(In base_hidden, In next_token_embeddings, In cos, In sin, const MTPWeights& weights,
         SequenceShape shape, const CompressionMask& mask, bool norm_topk_prob,
         QSAState& draft_cache, Out hidden_out);

// Logical op(A)[M,K]*op(B)[K,N]. Physical leading dimensions are in elements.
// With accumulate=false overwrite C, otherwise add the product to existing C.
void matmul2d(In a, In b, Out c, std::uint32_t m, std::uint32_t n, std::uint32_t k,
              std::uint32_t lda, std::uint32_t ldb, std::uint32_t ldc,
              bool transpose_a = false, bool transpose_b = false, bool accumulate = false);
void lm_head(In hidden, In weight, std::uint32_t rows, Out logits); // Untied [248320,H] weight.

} // namespace qwen4::cpu_ref
