#pragma once
#include "qwen4/engine.hpp"
#include "qwen4/shader_types.h"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <limits>
#include <stdexcept>
namespace qwen4::gpu_detail {
using namespace metal4;
using Clock = std::chrono::steady_clock;
using Half = _Float16;
constexpr std::uint32_t ceil_div(std::uint32_t n, std::uint32_t d) {
    return n / d + (n % d != 0);
}
inline double ms_since(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
inline std::uint64_t mul(std::uint64_t a, std::uint64_t b) {
    if (b && a > std::numeric_limits<std::uint64_t>::max() / b)
        throw std::runtime_error("tensor size overflow");
    return a * b;
}
inline std::uint64_t blocks(std::uint64_t n) {
    return n / 32 + (n % 32 != 0);
}
constexpr std::uint64_t q3_blocks(std::uint64_t n) {
    return n / format::q3_block_elements + (n % format::q3_block_elements != 0);
}

class Arena {
  public:
    explicit Arena(Metal4Runtime &runtime, bool decode_scratch = false, ResidencyGroup residency = ResidencyGroup::base)
        : rt(runtime), decode_scratch(decode_scratch), group(residency) {}
    Arena(const Arena &) = delete;
    Arena &operator=(const Arena &) = delete;
    ~Arena() { clear(); }
    void clear() noexcept {
        for (auto slot : slots) {
            try {
                rt.release_buffer(slot.buffer);
            } catch (...) {
            }
        }
        slots.clear();
        bytes = next = 0;
    }
    // For synchronous decode scratch only: all previous GPU uses are retired.
    void rewind() noexcept { next = 0; }
    BufferSlice take(std::uint64_t size, std::string_view label = {}, bool zero = false) {
        // 16-byte minimum for optional arguments and addressable scratch sentinels.
        size = std::max<std::uint64_t>(size, 16);
        // Decode's QSA mask and selected-index arrays grow a few bytes per
        // token. Keep spare backing capacity to avoid Metal allocation and
        // residency changes on virtually every step; bind only the live extent.
        const auto capacity = decode_scratch ? (size + 4095) / 4096 * 4096 : size;
        const BufferOptions opts{Storage::shared, false, group};
        if (next == slots.size()) {
            auto h = rt.allocate_buffer(capacity, opts, label);
            try {
                slots.push_back({h, 0, capacity});
            } catch (...) {
                rt.release_buffer(h);
                throw;
            }
            bytes += capacity;
        } else if (slots[next].size_bytes < size) {
            auto h = rt.allocate_buffer(capacity, opts, label);
            try {
                rt.release_buffer(slots[next].buffer);
            } catch (...) {
                rt.release_buffer(h);
                throw;
            }
            bytes += capacity - slots[next].size_bytes;
            slots[next] = {h, 0, capacity};
        }
        BufferSlice s{slots[next++].buffer, 0, size};
        if (zero)
            std::ranges::fill(rt.map_shared(s), std::byte{});
        return s;
    }
    template <class T = float> BufferSlice elements(std::uint64_t count, bool zero = false) {
        return take(mul(count, sizeof(T)), {}, zero);
    }
    template <class T> BufferSlice put(std::span<const T> data) {
        auto s = elements<T>(data.size());
        std::memcpy(rt.map_shared(s).data(), data.data(), data.size_bytes());
        return s;
    }
    Metal4Runtime &rt;
    std::uint64_t bytes = 0;

  private:
    std::vector<BufferSlice> slots;
    const bool decode_scratch;
    const ResidencyGroup group;
    std::size_t next = 0;
};

struct Batch {
    Metal4Runtime &rt;
    explicit Batch(Metal4Runtime &runtime, std::string_view label, ResidencyGroup residency = ResidencyGroup::base)
        : rt(runtime) {
        rt.begin_batch(label, residency);
    }
    ~Batch() { rt.cancel_batch(); }
    Timing finish() { return rt.wait(rt.submit()); }
};

template <class T> T *mapped(Metal4Runtime &rt, BufferSlice s) {
    return reinterpret_cast<T *>(rt.map_shared(s).data());
}

struct Random {
    std::uint64_t state;
    std::uint64_t next() {
        state += engram::splitmix_gamma;
        return engram::splitmix64(state);
    }
    float symmetric() { return static_cast<float>(next() >> 40) * 0x1p-23f - 1.0f; }
};

template <class T> BufferSlice constant(Metal4Runtime &rt, const T &value) {
    return rt.upload_constants(std::as_bytes(std::span(&value, 1)));
}

inline void launch(Metal4Runtime &rt, const PipelineInfo &pipe, BufferSlice params, Grid grid, Grid tg,
                   DispatchMode mode, std::initializer_list<BufferSlice> args, bool barrier_after = true) {
    std::array<BufferBinding, 31> slots;
    if (args.size() >= slots.size())
        throw std::logic_error("too many kernel arguments");
    slots[0] = {0, params};
    std::uint32_t i = 1;
    for (const auto &s : args) {
        slots[i] = {i, s};
        ++i;
    }
    rt.dispatch({pipe.handle, grid, tg, mode, std::span(slots).first(i)});
    if (barrier_after)
        rt.barrier();
}

template <class Params>
void launch(Metal4Runtime &rt, const PipelineInfo &pipe, const Params &p, Grid grid, Grid tg, DispatchMode mode,
            std::initializer_list<BufferSlice> args, bool barrier_after = true) {
    launch(rt, pipe, constant(rt, p), grid, tg, mode, args, barrier_after);
}

// Named dispatch is retained for standalone verification and microbenchmarks.
template <class Params>
void launch(Metal4Runtime &rt, std::string_view name, const Params &p, Grid grid, Grid tg, DispatchMode mode,
            std::initializer_list<BufferSlice> args, bool barrier_after = true) {
    launch(rt, rt.pipeline(name), p, grid, tg, mode, args, barrier_after);
}

constexpr auto groups = DispatchMode::threadgroups, threads = DispatchMode::threads;
constexpr Grid tg256{256}, tg128{128};
} // namespace qwen4::gpu_detail
