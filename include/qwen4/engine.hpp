#pragma once

#include "qwen4/config.hpp"
#include "qwen4/engram_streamer.hpp"
#include "qwen4/metal4_runtime.hpp"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace qwen4 {

using TokenId = engram::TokenId;

struct EngineOptions {
    metal4::RuntimeOptions runtime;
    metal4::ShaderCompileOptions shaders;
    engram::StreamerOptions engram;
    std::uint32_t max_context_tokens = 4096; // Allocation limit, <= config::max_position_embeddings.
    std::uint32_t prefill_chunk_tokens = 256;
    bool q4_kv_cache = true; // Q4_0 quantized QSA KV cache (6.40 KB/tok) vs legacy FP16 (21.1 KB/tok).
    std::string dflash2_checkpoint_path{}; // Optional DFlash2 draft checkpoint (.q4m5); overridden by CheckpointFiles::dflash2_q4m5.
    std::filesystem::path ane_ple_model{}; // Core ML Engram projections from this checkpoint.
    std::filesystem::path ane_draft_context_model{};
    std::filesystem::path draft_shortlist_prior{};
    std::uint32_t ane_draft_min_rows = 1;
    std::uint32_t ane_min_rows = 64; // Minimum real rows per submission to the dedicated Neural Engine.
    std::filesystem::path draft_screen{};
    bool consistent_verify = false; // Common router and attention arithmetic across batched verifier widths.
    bool matrix_delta_verify = false; // FP32 SIMD-matrix projection for seven or eight verifier rows.
};

struct CheckpointFiles {
    std::filesystem::path q4m5;
    std::filesystem::path engram;
    std::filesystem::path mtp_q4m5{}; // Optional 4-bit MTP checkpoint (.q4m5); empty disables MTP.
    std::filesystem::path dflash2_q4m5{}; // Optional DFlash2 draft checkpoint (.q4m5); empty disables DFlash2.
};

enum class SyntheticMode {
    dram_benchmark, // ~4 GiB touched working set: alias weight slabs as needed, not one hot expert/layer tile.
    full_footprint,  // ~16 GiB class: distinct quantized weights for every layer/expert; not a byte cap.
};
struct SyntheticOptions {
    SyntheticMode mode = SyntheticMode::dram_benchmark;
    std::uint64_t seed = 0;
    // None: deterministic procedural PLE rows (no I/O). Set to a pre-generated
    // synthetic .engram to benchmark the real I/O and staging path.
    std::optional<std::filesystem::path> engram_file;
};

// Owned by the result so concurrent engines and later steps cannot
// overwrite a caller's timing. Prefill includes all chunks in the call.
struct StepStats {
    double engram_stall_ms = 0.0;
    bool used_reusable_batches = false;
    std::optional<double> batch_a_gpu_ms;
    std::optional<double> batch_b_gpu_ms;
};

struct DecodeResult {
    std::vector<float> logits; // Exactly vocab_size, for the next token after the last committed token.
    TokenId greedy_token;
    std::uint32_t context_tokens;
    double wall_ms;
    std::optional<double> gpu_ms;
    StepStats stats{};
};

struct MtpStepResult {
    DecodeResult base;
    TokenId draft_token;
    bool draft_accepted; // True iff draft_token was also committed to the sequence.
};

struct SamplingOptions {
    float temperature = 0.0f;         // 0 = greedy argmax; >0 = top-k/top-p softmax sampling
    std::uint32_t top_k = 20;         // 0 or >64 clamped to 64 when temperature > 0 (GPU top-K)
    float top_p = 0.95f;              // nucleus sampling threshold in (0, 1]
    float presence_penalty = 0.0f;    // OpenAI-style flat logit subtraction for seen generated tokens
    float repeat_penalty = 1.0f;      // llama.cpp/HF multiplicative penalty (>= 1.0) for seen generated tokens
    std::uint32_t repeat_last_n = 256;// sliding window of recent generated tokens (0 = all generated in turn)
    std::uint64_t seed = 0;           // 0 = random seed per session; nonzero = deterministic PRNG
    void validate() const;
    [[nodiscard]] bool active() const noexcept {
        return temperature > 0.0f || presence_penalty != 0.0f || repeat_penalty != 1.0f;
    }
};

enum class SpeculativeMode : std::uint32_t { none = 0, ngram = 1, mtp = 2, dflash2 = 3 };
struct SpeculativeOptions {
    SpeculativeMode mode = SpeculativeMode::none;
    std::uint32_t draft_tokens = 2;        // K in 1..7 (verify batch M = K + 1 <= 8)
    std::uint32_t shortlist_size = 32768;  // Draft-only vocab shortlist for MTP/DFlash2 (0 = full 248K)
    bool parallel_verify = false; // Faster batched target; may differ numerically from greedy M=1.
    float min_draft_confidence = 0.0f; // DFlash2 prefix probability threshold. Zero keeps all draft rows.
    std::uint32_t prompt_lookup_width = 0; // Greedy parallel DFlash2 may verify up to this many prompt-copy rows (<=128).
    std::uint32_t pipeline_budget = 0; // Remaining decode tokens, including this step. Zero disables lookahead.
};
struct SpeculativeStepResult {
    bool chained = false; // This step includes the cost of a completed next-step draft.
    bool reused_draft = false;
    std::vector<TokenId> tokens; // Verified output including the target's bonus token.
    std::uint32_t draft_count = 0;
    std::uint32_t accepted_count = 0; // 0..draft_count
    double wall_ms = 0.0;
    double gpu_ms = 0.0;
    double draft_ms = 0.0;
    double verify_ms = 0.0;
    double engram_stall_ms = 0.0;
};

enum class VerifyStatus { passed, failed, skipped };
struct VerifyCase {
    std::string name;
    VerifyStatus status;
    float max_abs_error;
    float max_rel_error;
    std::string detail;
};
struct VerifyOptions {
    std::uint64_t seed = 0;
    float abs_tolerance = 1e-4f;
    float rel_tolerance = 1e-3f;
};
struct VerifyReport {
    std::vector<VerifyCase> cases;
    [[nodiscard]] bool ok() const noexcept {
        if (cases.empty()) return false;
        bool ran = false;
        for (const auto& test : cases) {
            if (test.status == VerifyStatus::failed) return false;
            ran |= test.status == VerifyStatus::passed;
        }
        return ran;
    }
};

// Synchronous, single-sequence, text-token inference. Internal state includes
// DeltaNet conv/recurrent caches, full-attention KV and QSA compression caches,
// PLE convolution/token history and a separate draft cache when MTP is available.
// Failures are reported as exceptions. No Objective-C objects in the API.
namespace bench_detail { struct EngineDiagnostics; }

class Qwen4Engine {
public:
    explicit Qwen4Engine(const EngineOptions& options = {});
    ~Qwen4Engine();
    Qwen4Engine(const Qwen4Engine&) = delete;
    Qwen4Engine& operator=(const Qwen4Engine&) = delete;

    // Load text tensors by exact HF name/shape, validate both wire formats, and
    // clear sequence state. Vision tensors may be omitted. MTP tensors alone
    // are insufficient to enable MTP without a reference forward contract.
    void load_checkpoint(const CheckpointFiles& files);
    void load_synthetic(const SyntheticOptions& options = {});
    [[nodiscard]] std::uint64_t ane_draft_rows() const noexcept;
    [[nodiscard]] std::uint64_t ane_ple_rows() const noexcept;
    [[nodiscard]] bool mtp_available() const noexcept;
    [[nodiscard]] bool dflash2_available() const noexcept;
    // Synchronous temporary sequence. Its lifetime must be nested inside the engine's.
    // A false guard leaves the current sequence active when the capacity or memory budget is exceeded.
    class ShortContext {
        friend class Qwen4Engine;
        Qwen4Engine* owner_;
        explicit ShortContext(Qwen4Engine* owner) noexcept : owner_(owner) {}
    public:
        ShortContext(const ShortContext&) = delete;
        ShortContext& operator=(const ShortContext&) = delete;
        ~ShortContext();
        explicit operator bool() const noexcept { return owner_ != nullptr; }
    };
    [[nodiscard]] ShortContext try_short_context(std::uint32_t capacity);
    void reset_sequence();
    void set_sampling(const SamplingOptions& options);
    void reset_sampling_history();

    // Replace sequence state with a nonempty prompt. Only compute/return the
    // final prompt row's logits. prefill_continue appends to live caches without
    // resetting sequence state. decode_step consumes one supplied token.
    // after_chunk receives the absolute sequence length between completed chunks. If it throws,
    // start a new prompt or restore a saved prefix before using the sequence.
    // A nonzero chunk_limit caps only this call, including its Engram lookahead.
    [[nodiscard]] DecodeResult prefill(std::span<const TokenId> tokens,
                                       const std::function<void(std::size_t)>& after_chunk = {},
                                       std::uint32_t chunk_limit = 0);
    [[nodiscard]] DecodeResult prefill_continue(std::span<const TokenId> tokens,
                                              const std::function<void(std::size_t)>& after_chunk = {},
                                              std::uint32_t chunk_limit = 0);
    // Snapshot/restore active DeltaNet/QSA-ring/PLE state in plain host RAM (~65 MB,
    // zero extra GPU residency) for instant prefix reuse across multi-turn chats.
    // Supply the current prefill result's logits to allow exact-prompt retries.
    // On an exact hit, restore selects a fresh token with the active sampler.
    // Without exact_token only strict prefixes are eligible.
    void save_prefix_checkpoint(std::uint32_t slot = 0, std::span<const float> next_logits = {});
    [[nodiscard]] std::size_t restore_prefix_checkpoint(std::span<const TokenId> tokens,
                                                        std::uint32_t slot = 0, TokenId* exact_token = nullptr);
    [[nodiscard]] DecodeResult decode_step(TokenId token);
    // Greedy draft and verify: consume token, accept at most one additional
    // draft token against base logits. Roll back all caches for rejected tokens.
    // If unavailable, report unsupported without mutating sequence state.
    [[nodiscard]] MtpStepResult decode_mtp_step(TokenId token);
    // Draft via n-gram, MTP, or DFlash2 and return up to K+1 target tokens.
    // Greedy parallel DFlash2 can also verify a matching prompt span up to prompt_lookup_width.
    // Default: validate and commit one canonical greedy step at a time.
    // parallel_verify opts into a batched target with rollback but different rounding.
    [[nodiscard]] SpeculativeStepResult decode_speculative_step(
        TokenId current_token, const SpeculativeOptions& spec);

    // Compare GPU stages to FP32 on bounded deterministic cases without changing
    // loaded weights or the live sequence. Explicitly report unsupported cases.
    [[nodiscard]] VerifyReport verify_all(const VerifyOptions& options = {});

private:
    friend struct bench_detail::EngineDiagnostics;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace qwen4
