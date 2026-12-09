#include "qwen4/engram_streamer.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <system_error>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace qwen4::engram {
namespace {

using format::EngramHeader;
using format::engram_page_bytes;
static_assert(std::endian::native == std::endian::little, "Engram v1 is little-endian");
constexpr std::uint64_t kLargeEngramBytes = 100ULL * 1024 * 1024; // Force F_NOCACHE above 100 MB on disk.

[[noreturn]] void io_error(const char* operation) {
    throw std::system_error(errno, std::generic_category(), operation);
}

struct File {
    int fd = -1;
    ~File() { if (fd >= 0) ::close(fd); }
    File() = default;
    File(const File&) = delete;
    File& operator=(const File&) = delete;
};

void read_exact(int fd, std::span<std::byte> dest, std::uint64_t offset) {
    while (!dest.empty()) {
        const auto n = ::pread(fd, dest.data(), dest.size(), static_cast<off_t>(offset));
        if (n < 0) {
            if (errno == EINTR) continue;
            io_error("pread .engram");
        }
        if (n == 0) throw std::runtime_error("unexpected EOF in .engram");
        dest = dest.subspan(static_cast<std::size_t>(n));
        offset += static_cast<std::uint64_t>(n);
    }
}

void write_exact(int fd, std::span<const std::byte> src, std::uint64_t offset) {
    while (!src.empty()) {
        const auto n = ::pwrite(fd, src.data(), src.size(), static_cast<off_t>(offset));
        if (n < 0) {
            if (errno == EINTR) continue;
            io_error("pwrite .engram");
        }
        if (n == 0) throw std::runtime_error("no progress writing .engram");
        src = src.subspan(static_cast<std::size_t>(n));
        offset += static_cast<std::uint64_t>(n);
    }
}

EngramHeader load_header(int fd, std::uint64_t& allocated_bytes) {
    struct stat info{};
    if (::fstat(fd, &info) == -1) io_error("fstat .engram");
    if (!S_ISREG(info.st_mode) || info.st_size < static_cast<off_t>(sizeof(EngramHeader)))
        throw std::runtime_error(".engram must be a regular file with a complete header");
    allocated_bytes = info.st_blocks > 0 ? static_cast<std::uint64_t>(info.st_blocks) * 512ULL : 0ULL;

    EngramHeader h{};
    read_exact(fd, std::as_writable_bytes(std::span{&h, 1}), 0);
    const bool compact = (h.flags & format::engram_flag_compact_rows) != 0;
    const bool q4 = h.row_format == format::DType::Q4_BLOCK32;
    const bool q3 = h.row_format == format::DType::Q3_G64;
    const bool q4_g64 = h.row_format == format::DType::Q4_G64;
    const bool valid_rows = compact ? (q3 && h.row_bytes == format::engram_row_q3_bytes) ||
                                      (q4 && h.row_bytes == format::engram_row_q4_bytes) ||
                                      (q4_g64 && h.row_bytes == format::engram_row_q4_g64_bytes)
                                    : q4 && h.row_bytes == engram_page_bytes;
    if (h.magic != format::engram_magic || h.version != format::engram_version ||
        h.header_bytes != sizeof(h) || !valid_rows || (h.flags & ~format::engram_flag_compact_rows) ||
        h.unigram_vocab_size != config::vocab_size || h.eos_token_id != config::eos_token_id ||
        h.head_count != config::ngram_heads || h.head_dim != config::ngram_head_dim ||
        h.ngram_size != config::ngram_size || h.heads_per_ngram != config::heads_per_ngram ||
        h.file_bytes != static_cast<std::uint64_t>(info.st_size) ||
        std::any_of(h.reserved.begin(), h.reserved.end(), [](auto v) { return v != 0; }))
        throw std::runtime_error("invalid .engram v1 header");

    const auto layer = std::find(config::ple_layer_ids.begin(), config::ple_layer_ids.end(), h.layer_id);
    if (layer == config::ple_layer_ids.end()) throw std::runtime_error("unknown .engram PLE layer");
    const auto ordinal = static_cast<std::uint32_t>(layer - config::ple_layer_ids.begin());
    const auto table = compact ? build_compact_vocab_table(h.row_stride_bytes(), ordinal)
                               : build_prime_vocab_table(ordinal);
    if (h.prime_vocab_sizes != table.prime_sizes || h.head_file_offsets != table.file_offsets ||
        h.file_bytes != table.file_bytes)
        throw std::runtime_error("invalid .engram head tables or file size");
    if (!compact) {
        std::array<std::byte, engram_page_bytes - sizeof(h)> padding{};
        read_exact(fd, padding, sizeof(h));
        if (std::any_of(padding.begin(), padding.end(), [](auto v) { return v != std::byte{}; }))
            throw std::runtime_error("nonzero padding in .engram header page");
    }

    // Do not regenerate the checkpoint multipliers with a synthetic seed.
    constexpr auto max_multiplier = std::uint64_t{std::numeric_limits<std::int64_t>::max()} / config::vocab_size;
    for (const auto m : h.layer_multipliers)
        if (m % 2 == 0 || m > max_multiplier) throw std::runtime_error("invalid .engram layer multiplier");
    return h;
}

void validate_rows(std::span<const HeadRows> rows, const EngramHeader& h) {
    for (const auto& token : rows)
        for (std::size_t head = 0; head < token.size(); ++head)
            if (token[head] >= h.prime_vocab_sizes[head]) throw std::out_of_range(".engram head row out of range");
}

std::uint64_t row_offset(const EngramHeader& h, const HeadRows& token, std::size_t head) {
    return h.head_file_offsets[head] + token[head] * h.row_stride_bytes();
}

std::uint64_t staged_bytes(const EngramHeader& h) {
    // Keep full wire pages for legacy consumers; compact rows have no padding.
    return std::uint64_t{h.head_count} * h.row_stride_bytes();
}

} // namespace

struct EngramStreamer::Impl {
    // Bit 63 indicates a slot is published with unclaimed items; bits 0..31 count attached workers.
    static constexpr std::uint64_t kSlotPublished = std::uint64_t{1} << 63;
    static constexpr std::uint64_t kWorkerCountMask = (std::uint64_t{1} << 32) - 1;

    struct alignas(64) Slot {
        PrefetchTicket ticket{};
        metal4::BufferHandle buffer{};
        std::span<std::byte> mapped{};
        std::vector<HeadRows> rows;
        std::function<void()> on_complete;
        std::exception_ptr error;
        std::uint32_t total_items = 0;
        std::atomic<std::uint64_t> state{0};
        std::atomic<std::uint32_t> next_item{0};
        std::atomic<std::uint32_t> remaining{0};
        std::atomic<std::uint32_t> io_done{0};
    };

    metal4::Metal4Runtime& runtime;
    File file;
    EngramHeader metadata{};
    std::uint32_t tokens_per_slot = 0;
    std::size_t slot_count = 0;
    std::unique_ptr<Slot[]> slots;
    std::mutex error_mutex;
    alignas(64) std::atomic<std::uint64_t> work_epoch{0};
    std::atomic<bool> stopping{false};
    std::vector<std::thread> workers;
    std::uint64_t next_id = 1;

    explicit Impl(metal4::Metal4Runtime& owner) : runtime(owner) {}

    ~Impl() {
        if (!workers.empty()) {
            stopping.store(true, std::memory_order_seq_cst);
            work_epoch.fetch_add(1, std::memory_order_seq_cst);
            work_epoch.notify_all();
            for (auto& w : workers) {
                if (w.joinable()) w.join();
            }
        }
        for (std::size_t i = 0; i < slot_count; ++i) {
            if (!slots[i].buffer.id) continue;
            // GPU users must have retired the buffer before teardown.
            try { runtime.release_buffer(slots[i].buffer); } catch (...) {}
        }
    }

    void run() {
        const auto payload_row_bytes = metadata.row_stride_bytes();
        for (;;) {
            const std::uint64_t epoch_before_scan = work_epoch.load(std::memory_order_seq_cst);
            bool did_work = false;
            for (std::size_t s = 0; s < slot_count; ++s) {
                auto& slot = slots[s];
                std::uint64_t st = slot.state.load(std::memory_order_seq_cst);
                while (st & kSlotPublished) {
                    if (slot.state.compare_exchange_weak(
                            st, st + 1, std::memory_order_acquire, std::memory_order_relaxed)) {
                        did_work = true;
                        const std::uint32_t total = slot.total_items;
                        for (;;) {
                            const std::uint32_t idx = slot.next_item.fetch_add(1, std::memory_order_relaxed);
                            if (idx >= total) {
                                slot.state.fetch_and(~kSlotPublished, std::memory_order_relaxed);
                                break;
                            }
                            const std::size_t token_idx = idx / config::ngram_heads;
                            const std::size_t head = idx % config::ngram_heads;
                            std::exception_ptr err;
                            try {
                                read_exact(file.fd,
                                           slot.mapped.subspan(std::size_t{idx} * payload_row_bytes, payload_row_bytes),
                                           row_offset(metadata, slot.rows[token_idx], head));
                            } catch (...) {
                                err = std::current_exception();
                            }
                            if (err) {
                                std::lock_guard err_lock(error_mutex);
                                if (!slot.error) slot.error = std::move(err);
                            }
                            if (slot.remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                                // All heads for this request are in the pinned Metal staging buffer.
                                slot.state.fetch_and(~kSlotPublished, std::memory_order_relaxed);
                                {
                                    auto cb = std::move(slot.on_complete);
                                    slot.on_complete = nullptr;
                                    if (cb) {
                                        try {
                                            cb();
                                        } catch (...) {
                                            std::lock_guard err_lock(error_mutex);
                                            if (!slot.error) slot.error = std::current_exception();
                                        }
                                    }
                                }
                                slot.io_done.store(1, std::memory_order_release);
                                slot.io_done.notify_all();
                                break;
                            }
                        }
                        const std::uint64_t prev = slot.state.fetch_sub(1, std::memory_order_release);
                        if (((prev - 1) & kWorkerCountMask) == 0 && (prev & kSlotPublished) == 0) {
                            slot.state.notify_all();
                        }
                        break;
                    }
                }
            }
            if (did_work) continue;
            if (stopping.load(std::memory_order_seq_cst)) return;
            work_epoch.wait(epoch_before_scan, std::memory_order_acquire);
        }
    }

    std::optional<PrefetchTicket> enqueue(std::span<const HeadRows> rows,
                                          std::function<void()> on_complete) {
        if (rows.empty() || rows.size() > tokens_per_slot)
            throw std::invalid_argument("invalid .engram request size");
        validate_rows(rows, metadata);
        for (std::size_t i = 0; i < slot_count; ++i) {
            auto& slot = slots[i];
            if (slot.ticket.id) continue;
            if (!next_id) throw std::overflow_error(".engram prefetch ticket ID exhausted");
            slot.rows.assign(rows.begin(), rows.end());
            slot.on_complete = std::move(on_complete);
            slot.error = nullptr;
            const auto total = static_cast<std::uint32_t>(rows.size() * config::ngram_heads);
            slot.total_items = total;
            slot.next_item.store(0, std::memory_order_relaxed);
            slot.remaining.store(total, std::memory_order_relaxed);
            slot.io_done.store(0, std::memory_order_relaxed);
            slot.ticket.id = next_id++;
            slot.state.store(kSlotPublished, std::memory_order_seq_cst);
            work_epoch.fetch_add(1, std::memory_order_seq_cst);
            work_epoch.notify_all();
            return slot.ticket;
        }
        return std::nullopt;
    }

    Slot& find(PrefetchTicket ticket) const {
        if (ticket.id) {
            for (std::size_t i = 0; i < slot_count; ++i) {
                if (slots[i].ticket.id == ticket.id) return slots[i];
            }
        }
        throw std::invalid_argument("invalid or released .engram prefetch ticket");
    }
};

EngramStreamer::EngramStreamer(metal4::Metal4Runtime& runtime, const std::filesystem::path& path,
                               const StreamerOptions& options)
    : impl_(std::make_unique<Impl>(runtime)) {
    if (!options.slot_count || !options.tokens_per_slot ||
        options.tokens_per_slot > std::numeric_limits<std::uint32_t>::max() / config::ngram_heads)
        throw std::invalid_argument(".engram requires nonempty prefetch slots");

    auto& impl = *impl_;
    impl.file.fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (impl.file.fd == -1) io_error("open .engram");
    if (options.no_cache) {
#ifdef F_NOCACHE
        if (::fcntl(impl.file.fd, F_NOCACHE, 1) == -1) io_error("fcntl(F_NOCACHE) .engram");
#else
        throw std::runtime_error(".engram no_cache requires F_NOCACHE");
#endif
    }
#ifdef F_RDAHEAD
    // Random 72-byte lookups never benefit from kernel sequential cluster read-ahead.
    (void)::fcntl(impl.file.fd, F_RDAHEAD, 0);
#endif
    std::uint64_t allocated_bytes = 0;
    impl.metadata = load_header(impl.file.fd, allocated_bytes);
    if (!options.no_cache && allocated_bytes > kLargeEngramBytes) {
        // Protect unified page cache (e.g. 18.6 GB .q4m5 mmap) from eviction by real multi-GB .engram files.
#ifdef F_NOCACHE
        if (::fcntl(impl.file.fd, F_NOCACHE, 1) == -1 && errno != ENOTSUP)
            io_error("fcntl(F_NOCACHE) .engram");
#endif
    }
    impl.tokens_per_slot = options.tokens_per_slot;
    const auto bytes = options.tokens_per_slot * qwen4::engram::staged_bytes(impl.metadata);
    impl.slots = std::make_unique<Impl::Slot[]>(options.slot_count);
    impl.slot_count = options.slot_count;
    for (std::size_t i = 0; i < impl.slot_count; ++i) {
        auto& slot = impl.slots[i];
        slot.rows.reserve(options.tokens_per_slot);
        slot.buffer = runtime.allocate_buffer(bytes, {metal4::Storage::shared, options.pin_host_pages},
                                              "Engram prefetch slot");
        slot.mapped = runtime.map_shared({slot.buffer, 0, bytes});
        if (slot.mapped.size() != bytes) throw std::runtime_error("incomplete .engram staging buffer mapping");
    }
    // Spawn persistent parallel pread pool (QD=16 by default).
    const std::uint32_t requested_threads = options.worker_threads ? options.worker_threads : config::ngram_heads;
    const std::uint32_t thread_count = std::clamp<std::uint32_t>(requested_threads, 1u, 64u);
    impl.workers.reserve(thread_count);
    for (std::uint32_t i = 0; i < thread_count; ++i) {
        impl.workers.emplace_back([p = impl_.get()] { p->run(); });
    }
}

EngramStreamer::~EngramStreamer() = default;

const EngramHeader& EngramStreamer::header() const noexcept { return impl_->metadata; }

std::uint64_t EngramStreamer::staged_bytes() const noexcept {
    return qwen4::engram::staged_bytes(impl_->metadata);
}

std::optional<PrefetchTicket> EngramStreamer::prefetch(std::span<const HeadRows> rows) {
    return impl_->enqueue(rows, {});
}

PrefetchTicket EngramStreamer::prefetch(std::span<const HeadRows> rows,
                                        std::function<void()> on_complete) {
    auto ticket = impl_->enqueue(rows, std::move(on_complete));
    if (!ticket) throw std::runtime_error("all Engram staging slots are busy");
    return *ticket;
}

StagedRows EngramStreamer::staged(PrefetchTicket ticket) const {
    const auto& slot = impl_->find(ticket);
    return {{slot.buffer, 0, slot.rows.size() * qwen4::engram::staged_bytes(impl_->metadata)},
            static_cast<std::uint32_t>(slot.rows.size())};
}

bool EngramStreamer::ready(PrefetchTicket ticket) const {
    return impl_->find(ticket).io_done.load(std::memory_order_acquire) != 0;
}

StagedRows EngramStreamer::wait(PrefetchTicket ticket) {
    auto& slot = impl_->find(ticket);
    while (slot.io_done.load(std::memory_order_acquire) == 0) {
        slot.io_done.wait(0, std::memory_order_acquire);
    }
    if (slot.error) std::rethrow_exception(slot.error);
    return {{slot.buffer, 0, slot.rows.size() * qwen4::engram::staged_bytes(impl_->metadata)},
            static_cast<std::uint32_t>(slot.rows.size())};
}

void EngramStreamer::release(PrefetchTicket ticket) {
    auto& slot = impl_->find(ticket);
    while (slot.io_done.load(std::memory_order_acquire) == 0) {
        slot.io_done.wait(0, std::memory_order_acquire);
    }
    for (std::uint64_t st = slot.state.load(std::memory_order_acquire); st != 0;
         st = slot.state.load(std::memory_order_acquire)) {
        slot.state.wait(st, std::memory_order_acquire);
    }
    slot.error = nullptr;
    slot.on_complete = nullptr;
    slot.rows.clear();
    slot.io_done.store(0, std::memory_order_relaxed);
    slot.ticket = {};
}

void generate_synthetic_engram(const std::filesystem::path& path, std::uint64_t seed,
                               std::span<const HeadRows> materialized_rows) {
    constexpr auto table = build_prime_vocab_table();
    const EngramHeader header{
        format::engram_magic, format::engram_version, sizeof(EngramHeader), engram_page_bytes,
        format::DType::Q4_BLOCK32, config::ple_layer_ids.front(), config::vocab_size, config::eos_token_id,
        config::ngram_heads, config::ngram_head_dim, config::ngram_size, config::heads_per_ngram, 0,
        table.file_bytes, table.prime_sizes, table.file_offsets, build_layer_multipliers(seed), {}};
    static_assert(table.file_bytes <= std::numeric_limits<off_t>::max());
    validate_rows(materialized_rows, header);
    std::vector<std::uint64_t> offsets;
    if (materialized_rows.size() > offsets.max_size() / config::ngram_heads)
        throw std::length_error("too many synthetic .engram rows");
    offsets.reserve(materialized_rows.size() * config::ngram_heads);
    for (const auto& token : materialized_rows)
        for (std::size_t head = 0; head < token.size(); ++head)
            offsets.push_back(row_offset(header, token, head));
    std::sort(offsets.begin(), offsets.end());
    offsets.erase(std::unique(offsets.begin(), offsets.end()), offsets.end());

    File file;
    file.fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
    if (file.fd == -1) io_error("create synthetic .engram");
    try {
        while (::ftruncate(file.fd, static_cast<off_t>(table.file_bytes)) == -1) {
            if (errno != EINTR) io_error("ftruncate synthetic .engram");
        }
        alignas(engram_page_bytes) std::array<std::byte, engram_page_bytes> page{};
        std::memcpy(page.data(), &header, sizeof(header));
        write_exact(file.fd, page, 0);

        alignas(engram_page_bytes) format::EngramRow row{};
        for (const auto offset : offsets) {
            // A row depends on its address, not request order or duplicates.
            auto random = splitmix64(seed ^ (offset / engram_page_bytes));
            for (auto& block : row.blocks) {
                random = splitmix64(random);
                block.scale_fp16 = static_cast<std::uint16_t>(0x2400 + (random & 0x7ff));
                for (std::size_t i = 0; i < block.packed.size(); ++i) {
                    if (i % 8 == 0) random = splitmix64(random);
                    block.packed[i] = static_cast<std::uint8_t>(random >> (8 * (i % 8)));
                }
            }
            write_exact(file.fd, std::as_bytes(std::span{&row, 1}), offset);
        }
        while (::fsync(file.fd) == -1) {
            if (errno != EINTR) io_error("fsync synthetic .engram");
        }
    } catch (...) {
        ::unlink(path.c_str());
        throw;
    }
}

} // namespace qwen4::engram
