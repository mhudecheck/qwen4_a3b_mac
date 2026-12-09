#pragma once

#include "qwen4/config.hpp"
#include "qwen4/metal4_runtime.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <span>

namespace qwen4::engram {

using TokenId = std::uint32_t;
using Multipliers = std::array<std::uint64_t, config::ngram_size>;
using ShiftedTokens = std::array<TokenId, config::ngram_size>;
using HeadTable = std::array<std::uint64_t, config::ngram_heads>;
using HeadRows = HeadTable; // Each ID is local to its head, not a global HF row number.

inline constexpr std::uint64_t splitmix_gamma = 0x9E3779B97F4A7C15ULL;
[[nodiscard]] constexpr std::uint64_t splitmix64(std::uint64_t value) noexcept {
    value += splitmix_gamma;
    value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9ULL;
    value = (value ^ (value >> 27)) * 0x94D049BB133111EBULL;
    return value ^ (value >> 31);
}

// Reference builder for synthetic files. For real files use checkpoint values:
// the seed isn't specified in the provided JSON. ple_ordinal is zero-based
// among PLE layers (0 here), not the decoder layer index or config layer ID.
[[nodiscard]] constexpr Multipliers build_layer_multipliers(std::uint64_t seed,
                                                            std::uint32_t ple_ordinal = 0) noexcept {
    constexpr auto max_signed = static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max());
    constexpr auto half_bound = max_signed / config::vocab_size / 2;
    const auto base_seed = seed + 10007ULL * ple_ordinal;
    Multipliers result{};
    for (std::uint32_t i = 0; i < config::ngram_size; ++i)
        result[i] = 2 * (splitmix64(base_seed + splitmix_gamma * (i + 1)) % half_bound) + 1;
    return result;
}

[[nodiscard]] constexpr bool is_prime(std::uint64_t n) noexcept {
    if (n < 2 || n % 2 == 0) return n == 2;
    for (std::uint64_t d = 3; d <= n / d; d += 2)
        if (n % d == 0) return false;
    return true;
}

struct PrimeVocabTable {
    HeadTable prime_sizes;
    HeadTable hf_row_offsets; // Cumulative logical rows in the original concatenated embedding.
    HeadTable file_offsets;   // Absolute byte offsets in .engram.
    std::uint64_t hf_padded_row_count;
    std::uint64_t file_bytes;
};

namespace detail {

[[nodiscard]] constexpr PrimeVocabTable build_vocab_table(std::uint64_t first_row_offset,
                                                          std::uint32_t row_stride_bytes,
                                                          std::uint32_t ple_ordinal) noexcept {
    PrimeVocabTable table{};
    std::uint64_t candidate = config::ngram_vocab_size_base - 1;
    std::uint64_t rows = 0;
    const auto skip = std::uint64_t{ple_ordinal} * config::ngram_heads;
    for (std::uint64_t i = 0; i < skip + config::ngram_heads; ++i) {
        do { ++candidate; } while (!is_prime(candidate));
        if (i < skip) continue;
        const auto h = i - skip;
        table.prime_sizes[h] = candidate;
        table.hf_row_offsets[h] = rows;
        table.file_offsets[h] = first_row_offset + rows * row_stride_bytes;
        rows += candidate;
    }
    constexpr auto divisor = config::make_ngram_vocab_size_divisible_by;
    table.hf_padded_row_count = ((rows + divisor - 1) / divisor) * divisor;
    table.file_bytes = first_row_offset + rows * row_stride_bytes;
    return table;
}

} // namespace detail

// ple_ordinal is zero-based in the checkpoint's PLE layer list for both layouts.
[[nodiscard]] constexpr PrimeVocabTable build_prime_vocab_table(std::uint32_t ple_ordinal = 0) noexcept {
    return detail::build_vocab_table(format::engram_page_bytes, format::engram_page_bytes, ple_ordinal);
}

// The compact v1 header is immediately followed by the first head's rows.
// Pass the encoded row stride for the chosen format (56 for Q3 or 72 for Q4).
[[nodiscard]] constexpr PrimeVocabTable build_compact_vocab_table(std::uint32_t row_stride_bytes,
                                                                 std::uint32_t ple_ordinal = 0) noexcept {
    return detail::build_vocab_table(sizeof(format::EngramHeader), row_stride_bytes, ple_ordinal);
}

// Prior tokens in chronological order, excluding current, trimmed at the
// current packed-sequence boundary by the caller. Current EOS can still see
// its preceding context; following tokens cannot see past that EOS.
[[nodiscard]] constexpr ShiftedTokens shift_ignore_eos(TokenId current,
                                                       std::span<const TokenId> history) noexcept {
    ShiftedTokens result{};
    result.fill(config::eos_token_id);
    result[0] = current;
    for (std::uint32_t shift = 1; shift < config::ngram_size && shift <= history.size(); ++shift) {
        const auto token = history[history.size() - shift];
        if (token == config::eos_token_id) break;
        result[shift] = token;
    }
    return result;
}

// Products and XOR use the int64 bit pattern; remainder is signed floor-mod
// as in torch.remainder. Arguments are valid tokens and validated header data
// (nonzero primes). SplitMix64 builds multipliers, not the per-token hash.
[[nodiscard]] constexpr HeadRows ngram_rows(const ShiftedTokens& tokens, const HeadTable& prime_sizes,
                                           const Multipliers& multipliers) noexcept {
    HeadRows result{};
    auto mixed = tokens[0] * multipliers[0];
    for (std::uint32_t i = 1; i < config::ngram_size; ++i) {
        mixed ^= tokens[i] * multipliers[i];
        for (std::uint32_t j = 0; j < config::heads_per_ngram; ++j) {
            const auto h = (i - 1) * config::heads_per_ngram + j;
            const auto p = prime_sizes[h];
            const bool negative = (mixed >> 63) != 0;
            const auto magnitude = (negative ? std::uint64_t{0} - mixed : mixed) % p;
            result[h] = negative && magnitude != 0 ? p - magnitude : magnitude;
        }
    }
    return result;
}

struct StreamerOptions {
    std::uint32_t slot_count = 3;
    std::uint32_t tokens_per_slot = 256;
    // Default ON: bypass page cache via fcntl(F_NOCACHE) so random .engram reads
    // never trigger macOS read-ahead eviction of .q4m5 weight pages.
    bool no_cache = true;
    bool pin_host_pages = true;
    std::uint32_t worker_threads = config::ngram_heads; // Parallel pread pool (QD=16 by default).
};

struct PrefetchTicket { std::uint64_t id = 0; };
struct StagedRows {
    metal4::BufferSlice slice; // Packed [tokens,16,header().row_stride_bytes()], in request order.
    std::uint32_t tokens;
};

// Owns a persistent parallel pread worker pool and slots of persistently mapped
// Metal shared memory. Workers issue concurrent pread() calls directly into the
// slot (retrying EINTR and handling partial reads), never using mmap so large
// .engram tables cannot pollute the page cache; errors propagate through wait().
// GPU residency and host page locking are separate. Control API is single-threaded;
// runtime must outlive it.
class EngramStreamer {
public:
    EngramStreamer(metal4::Metal4Runtime& runtime, const std::filesystem::path& file,
                   const StreamerOptions& options = {});
    ~EngramStreamer(); // Join/drain I/O. Caller must retire GPU reads before teardown.
    EngramStreamer(const EngramStreamer&) = delete;
    EngramStreamer& operator=(const EngramStreamer&) = delete;

    [[nodiscard]] const format::EngramHeader& header() const noexcept;
    [[nodiscard]] std::uint64_t staged_bytes() const noexcept;
    // Copies a nonempty request (at most tokens_per_slot). Returns nullopt if
    // all slots are leased; it never overwrites a CPU/GPU consumer's slot.
    [[nodiscard]] std::optional<PrefetchTicket> prefetch(std::span<const HeadRows> rows);
    // Async overload that throws if all slots are leased and invokes on_complete()
    // on the completing worker thread once all heads finish reading into the pinned
    // staging buffer (always invoked even on I/O error so GPU events never deadlock;
    // errors still propagate through wait()). on_complete must not call back into
    // EngramStreamer.
    [[nodiscard]] PrefetchTicket prefetch(std::span<const HeadRows> rows,
                                          std::function<void()> on_complete);
    // Returns the pinned Metal staging slice for an active ticket without waiting
    // for I/O completion (for pre-encoding GPU batches gated on on_complete).
    [[nodiscard]] StagedRows staged(PrefetchTicket ticket) const;
    [[nodiscard]] bool ready(PrefetchTicket ticket) const;
    [[nodiscard]] StagedRows wait(PrefetchTicket ticket);
    // Releases after wait (also after errors) or cancels by draining pending
    // I/O. If submitted to Metal, call only after every GPU read has completed.
    void release(PrefetchTicket ticket);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Create a new sparse file with the real logical address space (hundreds of GB
// logical) via ftruncate and write deterministic Q4 data into the requested
// rows. Other rows read as zero. Materialize the benchmark's entire working
// set to measure NVMe reads rather than sparse holes. Never overwrite a file.
void generate_synthetic_engram(const std::filesystem::path& file, std::uint64_t seed,
                               std::span<const HeadRows> materialized_rows = {});

} // namespace qwen4::engram
