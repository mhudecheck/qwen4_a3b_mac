#pragma once
#include "engine_ops.hpp"
#include "hc_norm.hpp"
#include <cstdlib>
#include "ane_ple.hpp"
#include "ane_draft_context.hpp"
#include "q4m5_loader.hpp"
#include "dflash_selector.hpp"

namespace qwen4::engine_detail {
struct MixerWeights {
    WeightSlice norm;
    LinearWeight down, up, inject;
    BufferSlice up_repacked{}, down_norm{};
    bool affine_q4 = false, fp16 = false;
};

inline constexpr std::uint64_t hc_repacked_up_bytes = std::uint64_t{SH} * format::q4_g64_row_bytes(R);
static_assert(hc_repacked_up_bytes == 1'179'648 && hc_repacked_up_bytes % 256 == 0);

void repack_hc_mix_up(const std::byte* src, std::byte* dst);
inline constexpr std::uint64_t packed_delta_row_bytes = format::q4_g64_row_bytes(H);
inline constexpr std::uint64_t packed_delta_layer_bytes = (DQKV + DV + 2u * DH) * packed_delta_row_bytes;
inline constexpr std::uint64_t packed_delta_bytes =
    (num_hidden_layers - num_hidden_layers / full_attention_interval) * packed_delta_layer_bytes;
static_assert(H == 2048u && packed_delta_row_bytes == 1152u && packed_delta_layer_bytes % 256u == 0u);
static_assert((DQKV | DV | DH) % 8u == 0u);

// Arrange eight output rows in the same order as the verifier matrix fragments.
void pack_delta_projection(const std::byte* src, std::byte* dst, std::uint32_t outputs);
struct DeltaWeights {
    // QKV, Z, A, B, in dispatch order.
    std::array<LinearWeight, 4> proj;
    std::array<BufferSlice, 4> packed_proj{};
    LinearWeight out;
    WeightSlice conv, norm, a_log, dt_bias;
    BufferSlice log_float, bias_float;
    bool q4_proj = false;
};

struct MoeWeights {
    LinearWeight router, shared_gate, shared_up, shared_down, shared_coeff;
    WeightSlice gate_up, down;
    std::array<BufferSlice, 6> fused;
    bool q4 = false, q3 = false, q2 = false, split_shared = false;
};

struct LayerCache {
    MixerWeights attn_mix, mlp_mix;
    DeltaWeights delta;
    QsaWeights qsa;
    MoeWeights moe;
};

struct PleWeights {
    LinearWeight key, value;
    WeightSlice norm_key, norm_query, norm_conv, conv;
};

struct ModelCache {
    PipelineCache pipes;
    std::array<LayerCache, num_hidden_layers> layers;
    WeightSlice embed;
    const std::byte* embed_data = nullptr;
    LinearWeight lm_head;
    MixerWeights final_mix;
    PleWeights ple;
    std::unique_ptr<AnePle> ane_ple;
    std::uint32_t ane_min_rows = 64;
    bool use_ane_ple(std::uint32_t rows) const { return ane_ple && rows >= ane_min_rows; }
    engram::HeadTable primes;
    engram::Multipliers multipliers;
    bool all_q4 = false;
    bool routed_q3 = false;

    void pack_delta_verifier_weights(Arena& weights) {
        if (!all_q4) return;
        constexpr std::array widths{DQKV, DV, DH, DH};
        const auto packed = weights.take(packed_delta_bytes, "Packed DeltaNet verifier weights");
        auto& rt = weights.rt;
        std::uint64_t offset = 0;
        for (std::uint32_t l = 0; l < num_hidden_layers; ++l) {
            if (layer_types[l] != LayerType::linear_attention) continue;
            auto& delta = layers[l].delta;
            for (std::size_t j = 0; j < widths.size(); ++j) {
                const auto size = widths[j] * packed_delta_row_bytes;
                delta.packed_proj[j] = sub_slice(packed, offset, size);
                pack_delta_projection(rt.map_shared(delta.proj[j].slice).data(),
                                      rt.map_shared(delta.packed_proj[j]).data(), widths[j]);
                offset += size;
            }
        }
    }

    template<class Lookup, class HostHcUp = std::nullptr_t>
    void resolve(Arena& weights, Lookup lookup, const std::byte* mapped_embed,
                 const engram::EngramStreamer* streamer, std::uint64_t seed,
                 HostHcUp host_hc_up = nullptr) {
        auto& rt = weights.rt;
        pipes.resolve(rt);
        embed = lookup(hf_keys::embed_tokens, "");
        embed_data = mapped_embed ? mapped_embed : rt.map_shared(embed.slice).data();
        const auto lm = lookup(hf_keys::lm_head, "");
        lm_head = {pipes, lm};
        if (lm.type == DType::Q4_G64) lm_head.kernel = {pipes.get<lm_q4_g64>(), 8};
        if (lm.type == DType::Q3_G64) lm_head.kernel = {pipes.get<lm_q3>(), 4};
        const auto resolve_mix = [&](std::string_view prefix, bool injection) {
            MixerWeights w{lookup(prefix, hf_keys::hc_mix_suffixes[0]),
                           {pipes, lookup(prefix, hf_keys::hc_mix_suffixes[1])},
                           {pipes, lookup(prefix, hf_keys::hc_mix_suffixes[2])}, {}, {}};
            if (injection) w.inject = {pipes, lookup(prefix, hf_keys::hc_inject_suffix)};
            w.affine_q4 = w.down.type == DType::Q4_G64 && w.up.type == w.down.type &&
                          (!injection || w.inject.type == w.down.type);
            w.fp16 = w.down.type == DType::FP16 && w.up.type == w.down.type && w.inject.type == w.down.type;
            return w;
        };
        final_mix = resolve_mix(mixer, false);
        // Both DeltaNet scans take FP32 A_log and dt_bias. Expand these tiny,
        // immutable vectors once rather than launching two casts per layer/token.
        constexpr std::uint64_t stat_stride = 256;
        static_assert(DH * sizeof(float) <= stat_stride);
        const auto stat = weights.take(2 * num_hidden_layers * stat_stride, "DeltaNet FP32 parameters");
        bool is_all_q4 = lm.type == DType::Q4_G64 && final_mix.affine_q4;
        bool all_routed_q3 = true;
        std::vector<std::pair<MixerWeights*, std::string>> q4_mixers;
        q4_mixers.reserve(2 * num_hidden_layers + 1);
        if (final_mix.affine_q4)
            q4_mixers.emplace_back(&final_mix, std::string(mixer) + std::string(hf_keys::hc_mix_suffixes[2]));
        for (std::uint32_t l = 0; l < num_hidden_layers; ++l) {
            const auto prefix = std::string(hf_keys::layer_prefix) + std::to_string(l) + ".";
            const auto get = [&](std::string_view name) { return lookup(prefix, name); };
            const auto lin = [&](std::string_view name) { return LinearWeight(pipes, get(name)); };
            auto& layer = layers[l];
            const auto attn_pre = prefix + std::string(hf_keys::attn_hc_prefix);
            const auto mlp_pre = prefix + std::string(hf_keys::mlp_hc_prefix);
            layer.attn_mix = resolve_mix(attn_pre, true);
            layer.mlp_mix = resolve_mix(mlp_pre, true);
            if (layer.attn_mix.affine_q4)
                q4_mixers.emplace_back(&layer.attn_mix, attn_pre + std::string(hf_keys::hc_mix_suffixes[2]));
            if (layer.mlp_mix.affine_q4)
                q4_mixers.emplace_back(&layer.mlp_mix, mlp_pre + std::string(hf_keys::hc_mix_suffixes[2]));
            is_all_q4 = is_all_q4 && layer.attn_mix.affine_q4 && layer.mlp_mix.affine_q4;
            if (layer_types[l] == LayerType::linear_attention) {
                auto& d = layer.delta;
                d.proj = {lin("linear_attn.in_proj_qkv.weight"), lin("linear_attn.in_proj_z.weight"),
                          lin("linear_attn.in_proj_a.weight"), lin("linear_attn.in_proj_b.weight")};
                d.out = lin("linear_attn.out_proj.weight");
                d.conv = get("linear_attn.conv1d.weight"); d.norm = get("linear_attn.norm.weight");
                d.a_log = get("linear_attn.A_log"); d.dt_bias = get("linear_attn.dt_bias");
                d.q4_proj = std::ranges::all_of(d.proj, [](const auto& w) { return w.type == DType::Q4_G64; });
                d.log_float = sub_slice(stat, 2 * l * stat_stride, DH * sizeof(float));
                d.bias_float = sub_slice(stat, (2 * l + 1) * stat_stride, DH * sizeof(float));
                std::copy_n(mapped<const Half>(rt, d.a_log.slice), DH, mapped<float>(rt, d.log_float));
                std::copy_n(mapped<const Half>(rt, d.dt_bias.slice), DH, mapped<float>(rt, d.bias_float));
                is_all_q4 = is_all_q4 && d.q4_proj && d.out.type == DType::Q4_G64;
            } else {
                layer.qsa = resolve_qsa(pipes, get);
                const auto& q = layer.qsa;
                is_all_q4 = is_all_q4 && q.q.type == DType::Q4_G64 && q.k.type == DType::Q4_G64 &&
                            q.v.type == DType::Q4_G64 && q.index.type == DType::Q4_G64 && q.out.type == DType::Q4_G64;
            }
            auto& m = layer.moe;
            m.router = lin("mlp.gate.weight");
            m.gate_up = get("mlp.experts.gate_up_proj"); m.down = get("mlp.experts.down_proj");
            m.shared_gate = lin("mlp.shared_expert.gate_proj.weight"); m.shared_up = lin("mlp.shared_expert.up_proj.weight");
            m.shared_down = lin("mlp.shared_expert.down_proj.weight"); m.shared_coeff = lin("mlp.shared_expert_gate.weight");
            m.fused = {m.gate_up.slice, m.down.slice, m.shared_gate.slice, m.shared_up.slice, m.shared_down.slice, m.shared_coeff.slice};
            m.q4 = m.gate_up.type == DType::Q4_G128 && m.down.type == DType::Q4_G128;
            m.q3 = m.gate_up.type == DType::Q3_G64 && m.down.type == DType::Q3_G64;
            const bool shared_q4 = m.shared_gate.type == DType::Q4_G64 && m.shared_up.type == DType::Q4_G64 &&
                                   m.shared_down.type == DType::Q4_G64 && m.shared_coeff.type == DType::Q4_G64;
            const bool shared_fp16 = m.shared_gate.type == DType::FP16 && m.shared_up.type == DType::FP16 &&
                                     m.shared_down.type == DType::FP16 && m.shared_coeff.type == DType::FP16;
            const bool fused_q3_hybrid = m.q3 && shared_q4;
            m.split_shared = (m.q4 || fused_q3_hybrid) ? !shared_q4 : !shared_fp16;
            is_all_q4 = is_all_q4 && (m.q4 || fused_q3_hybrid) && !m.split_shared;
            all_routed_q3 = all_routed_q3 && m.q3;
            if (l + 1 == ple_layer_ids[0]) {
                ple = {lin("ple.key_proj.weight"), lin("ple.value_proj.weight"), get("ple.norm_key.weight"),
                       get("ple.norm_query.weight"), get("ple.norm_conv.weight"), get("ple.conv1d.weight")};
                is_all_q4 = is_all_q4 && ple.key.type == DType::Q4_G64 && ple.value.type == DType::Q4_G64;
            }
        }
        // P2.1 load-time repack (< 5 ms, 95.5 MB): transpose [4, 2048, 256] -> [2048, 4, 256]
        // for all Q4_G64 HyperConnection input_mix_weight_up tensors into one contiguous Metal buffer.
        if (!q4_mixers.empty()) {
            const auto repacked_all = weights.take(q4_mixers.size() * hc_repacked_up_bytes, "HC repacked mix_up");
            auto* dst_base = rt.map_shared(repacked_all).data();
            constexpr std::uint64_t norm_bytes = SH * sizeof(Half);
            const auto* option = std::getenv("QWEN4_HC_NORM");
            const auto norms = option && std::string_view(option) == "1"
                ? weights.take(q4_mixers.size() * norm_bytes, "HC down normalization") : BufferSlice{};
            for (std::size_t idx = 0; idx < q4_mixers.size(); ++idx) {
                auto* mw = q4_mixers[idx].first;
                if (norms.buffer.id && mw->norm.type == DType::FP16 && mw->norm.slice.size_bytes >= norm_bytes) {
                    mw->down_norm = sub_slice(norms, idx * norm_bytes, norm_bytes);
                    pack_hc_down_norm(mapped<const Half>(rt, mw->norm.slice), mapped<Half>(rt, mw->down_norm));
                }
                const auto off = idx * hc_repacked_up_bytes;
                mw->up_repacked = sub_slice(repacked_all, off, hc_repacked_up_bytes);
                const std::byte* src = nullptr;
                if (mw->up.slice.buffer.id) {
                    src = rt.map_shared(mw->up.slice).data();
                } else if constexpr (!std::is_same_v<HostHcUp, std::nullptr_t>) {
                    src = host_hc_up(q4_mixers[idx].second);
                }
                if (!src) throw std::logic_error("missing HC input_mix_weight_up source");
                repack_hc_mix_up(src, dst_base + off);
            }
        }
        all_q4 = is_all_q4;
        routed_q3 = is_all_q4 && all_routed_q3;
        primes = streamer ? streamer->header().prime_vocab_sizes : engram::build_prime_vocab_table().prime_sizes;
        multipliers = streamer ? streamer->header().layer_multipliers : engram::build_layer_multipliers(seed);
    }
};

struct MtpCache {
    WeightSlice pre_fc_norm_embedding{}, pre_fc_norm_hidden{};
    LinearWeight fc_embedding{}, fc_hidden{};
    MixerWeights attn_mix{}, mlp_mix{}, final_mix{};
    QsaWeights qsa{};
    MoeWeights moe{};
    bool norm_topk = true;
    bool interleaved_gate_up = false;
    bool loaded = false;

    template<class Lookup, class HostHcUp = std::nullptr_t>
    void resolve(Arena& weights, const PipelineCache& pipes, Lookup lookup,
                 bool norm_topk_flag, bool interleaved_flag, HostHcUp host_hc_up = nullptr) {
        auto& rt = weights.rt;
        pre_fc_norm_embedding = lookup("", "mtp.pre_fc_norm_embedding.weight");
        pre_fc_norm_hidden = lookup("", "mtp.pre_fc_norm_hidden.weight");
        fc_embedding = {pipes, lookup("", "mtp.fc_embedding.weight")};
        fc_hidden = {pipes, lookup("", "mtp.fc_hidden.weight")};
        const auto resolve_mix = [&](std::string_view prefix, bool injection) {
            MixerWeights w{lookup(prefix, hf_keys::hc_mix_suffixes[0]),
                           {pipes, lookup(prefix, hf_keys::hc_mix_suffixes[1])},
                           {pipes, lookup(prefix, hf_keys::hc_mix_suffixes[2])}, {}, {}};
            if (injection) w.inject = {pipes, lookup(prefix, hf_keys::hc_inject_suffix)};
            w.affine_q4 = w.down.type == DType::Q4_G64 && w.up.type == DType::Q4_G64 &&
                          (!injection || w.inject.type == DType::Q4_G64);
            w.fp16 = w.down.type == DType::FP16 && w.up.type == DType::FP16 &&
                     (!injection || w.inject.type == DType::FP16);
            return w;
        };
        const std::string p = std::string(hf_keys::mtp_layer_prefix) + "0.";
        final_mix = resolve_mix(hf_keys::mtp_mixer_prefix, false);
        attn_mix = resolve_mix(p + std::string(hf_keys::attn_hc_prefix), true);
        mlp_mix = resolve_mix(p + std::string(hf_keys::mlp_hc_prefix), true);
        const auto get = [&](std::string_view name) { return lookup(p, name); };
        const auto lin = [&](std::string_view name) { return LinearWeight(pipes, get(name)); };
        qsa = resolve_qsa(pipes, get);
        moe.router = lin("mlp.gate.weight");
        moe.gate_up = get("mlp.experts.gate_up_proj");
        moe.down = get("mlp.experts.down_proj");
        moe.shared_gate = lin("mlp.shared_expert.gate_proj.weight");
        moe.shared_up = lin("mlp.shared_expert.up_proj.weight");
        moe.shared_down = lin("mlp.shared_expert.down_proj.weight");
        moe.shared_coeff = lin("mlp.shared_expert_gate.weight");
        moe.fused = {moe.gate_up.slice, moe.down.slice, moe.shared_gate.slice,
                     moe.shared_up.slice, moe.shared_down.slice, moe.shared_coeff.slice};
        moe.q4 = moe.gate_up.type == DType::Q4_G128 && moe.down.type == DType::Q4_G128;
        moe.q3 = moe.gate_up.type == DType::Q3_G64 && moe.down.type == DType::Q3_G64;
        moe.q2 = moe.gate_up.type == DType::Q2_G64 && moe.down.type == DType::Q2_G64;
        moe.split_shared = moe.shared_gate.type != DType::Q4_G64 || moe.shared_up.type != DType::Q4_G64 ||
                           moe.shared_down.type != DType::Q4_G64 || moe.shared_coeff.type != DType::Q4_G64;
        const bool all_q4_mtp = fc_embedding.type == DType::Q4_G64 && fc_hidden.type == DType::Q4_G64 &&
                                final_mix.affine_q4 && attn_mix.affine_q4 && mlp_mix.affine_q4 &&
                                qsa.q.type == DType::Q4_G64 && qsa.k.type == DType::Q4_G64 &&
                                qsa.v.type == DType::Q4_G64 && qsa.index.type == DType::Q4_G64 &&
                                qsa.out.type == DType::Q4_G64 && (moe.q4 || moe.q3 || moe.q2) && !moe.split_shared &&
                                moe.router.type == DType::FP16;
        if (!all_q4_mtp) throw std::runtime_error("MTP checkpoint must use Q4_G64 dense, Q4_G128/Q3_G64/Q2_G64 experts, and FP16 norms/router");
        // Repack the 3 MTP HC mix_up weights ([4, 2048, 256] -> [2048, 4, 256], ~3.5 MB total).
        const std::array<std::pair<MixerWeights*, std::string>, 3> mixers{{
            {&attn_mix, p + std::string(hf_keys::attn_hc_prefix) + std::string(hf_keys::hc_mix_suffixes[2])},
            {&mlp_mix, p + std::string(hf_keys::mlp_hc_prefix) + std::string(hf_keys::hc_mix_suffixes[2])},
            {&final_mix, std::string(hf_keys::mtp_mixer_prefix) + std::string(hf_keys::hc_mix_suffixes[2])},
        }};
        const auto repacked = weights.take(mixers.size() * hc_repacked_up_bytes, "MTP HC repacked mix_up");
        auto* dst_base = rt.map_shared(repacked).data();
        for (std::size_t idx = 0; idx < mixers.size(); ++idx) {
            auto* mw = mixers[idx].first;
            const auto off = idx * hc_repacked_up_bytes;
            mw->up_repacked = sub_slice(repacked, off, hc_repacked_up_bytes);
            const std::byte* src = nullptr;
            if (mw->up.slice.buffer.id) {
                src = rt.map_shared(mw->up.slice).data();
            } else if constexpr (!std::is_same_v<HostHcUp, std::nullptr_t>) {
                src = host_hc_up(mixers[idx].second);
            }
            if (!src) throw std::logic_error("missing MTP HC input_mix_weight_up source");
            repack_hc_mix_up(src, dst_base + off);
        }
        norm_topk = norm_topk_flag;
        interleaved_gate_up = interleaved_flag;
        loaded = true;
    }
};

struct DFlash2FileLayout {
    std::uint64_t gpu_prefix_bytes = 0;
    bool is_q4 = false;
};

DFlash2FileLayout validate_dflash2_file(const Q4M5File& df, std::uint64_t page);
struct DraftScreenWeights {
    static constexpr std::uint32_t rank = 256;
    static constexpr std::uint32_t partitions = 128;
    static constexpr std::uint32_t picks = 4;
    static constexpr std::uint32_t merge_groups = 16;
    static constexpr std::uint64_t catalog_bytes = std::uint64_t{V} * format::q4_g64_row_bytes(rank);
    static constexpr std::uint64_t payload_bytes =
        H * rank * sizeof(Half) + catalog_bytes + V * (sizeof(float) + sizeof(TokenId));
    static constexpr std::uint64_t scratch_bytes = std::uint64_t{dflash2_block_size - 1u} *
        ((rank + V + 1u) * sizeof(float) + partitions * picks * sizeof(TokenId) +
         merge_groups * dflash2_selector_top_k * (sizeof(float) + sizeof(TokenId)));

    BufferSlice basis{}, catalog{}, bias{}, tokens{};
};

DraftScreenWeights load_draft_screen(Arena& memory, const std::filesystem::path& path,
                                     std::span<const std::byte> head, const Q4M5File& draft);
struct DFlash2Cache {
    DraftScreenWeights screen;
    std::vector<std::uint32_t> shortlist_prior;
    std::unique_ptr<AneDraftContext> ane_context;
    struct Layer {
        WeightSlice in_norm{}, post_norm{};
        WeightSlice attn_base{}, attn_kproj{};
        WeightSlice q_proj{}, k_proj{}, v_proj{}, o_proj{}, q_norm{}, k_norm{};
        WeightSlice mlp_base{}, mlp_kproj{};
        WeightSlice gate_proj{}, up_proj{}, down_proj{};
    };
    WeightSlice fc{}, hidden_norm{}, norm{}, hidden_proj{};
    std::array<Layer, dflash2_num_layers> layers{};
    SelectorCodebook pred_cb_cpu, succ_cb_cpu;
    std::array<float, H> mask_embed{};
    std::uint64_t gpu_prefix_bytes = 0;
    bool is_q4 = false;
    bool loaded = false;

    void resolve(const Q4M5File& df, BufferHandle gpu_buf, std::uint64_t gpu_prefix, bool q4_flag) {
        const auto get = [&](std::string_view name) -> WeightSlice {
            const auto& e = df.entry(name);
            return {{gpu_buf, e.offset, e.byte_size}, e.dtype};
        };
        fc = get("fc.weight");
        hidden_norm = get("hidden_norm.weight");
        norm = get("norm.weight");
        hidden_proj = get("candidate_selector.hidden_projection.weight");
        for (std::uint32_t l = 0; l < dflash2_num_layers; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            auto& L = layers[l];
            L.in_norm = get(p + "input_layernorm.weight");
            L.post_norm = get(p + "post_attention_layernorm.weight");
            L.attn_base = get(p + "attention_conv.base_kernel");
            L.attn_kproj = get(p + "attention_conv.kernel_projection.weight");
            L.q_proj = get(p + "self_attn.q_proj.weight");
            L.k_proj = get(p + "self_attn.k_proj.weight");
            L.v_proj = get(p + "self_attn.v_proj.weight");
            L.o_proj = get(p + "self_attn.o_proj.weight");
            L.q_norm = get(p + "self_attn.q_norm.weight");
            L.k_norm = get(p + "self_attn.k_norm.weight");
            L.mlp_base = get(p + "mlp_conv.base_kernel");
            L.mlp_kproj = get(p + "mlp_conv.kernel_projection.weight");
            L.gate_proj = get(p + "mlp.gate_proj.weight");
            L.up_proj = get(p + "mlp.up_proj.weight");
            L.down_proj = get(p + "mlp.down_proj.weight");
        }
        const auto codebook = [&](std::string_view name, std::size_t rows) {
            return SelectorCodebook(reinterpret_cast<const Half*>(df.address(df.entry(name).offset)), rows);
        };
        pred_cb_cpu = codebook("candidate_selector.predecessor_codebook", 4096);
        succ_cb_cpu = codebook("candidate_selector.successor_codebook", 16384);
        gpu_prefix_bytes = gpu_prefix;
        is_q4 = q4_flag;
        loaded = true;
    }
};

struct Sequence {
    explicit Sequence(Metal4Runtime& rt) : arena(rt), mtp_arena(rt, false, ResidencyGroup::mtp) {}
    Arena arena;
    Arena mtp_arena;
    std::array<LayerState, num_hidden_layers> layers{};
    BufferSlice ple_history{};
    BufferSlice ple_history_backup{};
    std::uint32_t state_bank = 0;
    bool spec_allocated = false;
    // Optional MTP 1-layer QSA KV cache + most recent committed trunk hidden state [4, 2048].
    LayerState mtp_qsa{};
    BufferSlice last_trunk_h{};
    std::uint32_t mtp_pos = 0;
    bool has_last_trunk_h = false;
    // Optional DFlash2 5-layer fixed 2048-slot sliding-window FP32 KV cache (20 MiB total regardless of 128K!)
    // + pending target hidden taps [<=max_spec_m, 5*H]. Invariant: dflash2_kv_pos + dflash2_pending_count == tokens.size().
    std::array<BufferSlice, dflash2_num_layers> dflash2_k_cache{};
    std::array<BufferSlice, dflash2_num_layers> dflash2_v_cache{};
    // A screened verifier and the draft share the catalog score scratch.
    // Verifier commands can outlive the request-local draft plan.
    BufferSlice screen_scores{};
    BufferSlice dflash2_pending_taps{};
    std::uint32_t dflash2_kv_pos = 0;
    std::uint32_t dflash2_pending_count = 0;
    std::vector<TokenId> tokens;
    std::size_t prompt_length = 0;
    std::size_t next_copy_source = 0, next_copy_position = 0;
    bool valid = true;

    // Only for a completed DFlash2 sequence with both verifier banks allocated.
    // Preserve buffer identities referenced by the verifier's reusable batches.
    void restart_dflash2() {
        valid = false;
        const auto clear = [&](BufferSlice slice) {
            std::ranges::fill(arena.rt.map_shared(slice), std::byte{});
        };
        for (std::size_t i = 0; i < layers.size(); ++i) {
            const auto& layer = layers[i];
            if (layer_types[i] == LayerType::linear_attention) {
                clear(layer.conv);
                clear(layer.recurrent);
                clear(layer.recurrent_alt);
                clear(layer.conv_backup);
            } else {
                // Like a prefix restore to position zero, no QSA KV or
                // compressed group is live. The unfinished raw ring is state.
                clear(layer.raw_keys);
                clear(layer.raw_keys_backup);
            }
        }
        clear(ple_history);
        clear(ple_history_backup);
        for (auto slice : dflash2_k_cache) clear(slice);
        for (auto slice : dflash2_v_cache) clear(slice);
        clear(dflash2_pending_taps);
        state_bank = 0;
        dflash2_kv_pos = dflash2_pending_count = 0;
        tokens.clear();
        prompt_length = next_copy_source = next_copy_position = 0;
        valid = true;
    }
};
} // namespace qwen4::engine_detail
