#pragma once
// Diagnostic build only. Aggregate phase boundaries without per-step I/O.
// Metal feedback and the calling thread use the same monotonic host clock.
#include <algorithm>
#include <array>
#include <chrono>
#include <ostream>

namespace qwen4::host_timing {
using Clock = std::chrono::steady_clock;
using Time = Clock::time_point;

inline double ms(Time a, Time b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

struct Window {
    Time first{}, last{};
    double gpu = 0;
    unsigned batches = 0;

    void observe(Time submitted, double feedback_ms, double gpu_ms) {
        if (!batches++ || submitted < first) first = submitted;
        last = std::max(last, submitted + std::chrono::duration_cast<Clock::duration>(
                             std::chrono::duration<double, std::milli>(feedback_ms)));
        gpu += gpu_ms;
    }
};

struct Phase {
    double setup = 0, queue = 0, resume = 0, gpu = 0;
    unsigned batches = 0;

    void add(Time start, Time end, const Window& w) {
        if (!w.batches) {
            setup += ms(start, end);
            return;
        }
        setup += ms(start, w.first);
        // Covers queue gaps, scheduling, device waits and callback latency.
        // Submissions within a phase can overlap. Use their envelope once.
        queue += ms(w.first, w.last) - w.gpu;
        resume += ms(w.last, end);
        gpu += w.gpu;
        batches += w.batches;
    }
};

struct Request {
    std::array<Phase, 3> phases{};
    Window window{};
    Time mark{};
    double selector = 0, ane = 0, ane_exposed = 0, slots = 0;
    unsigned cycles = 0, slot_builds = 0;

    void start(Time t) { mark = t; window = {}; }
    void finish(unsigned phase, Time end) {
        phases[phase].add(mark, end, window);
        start(end);
    }
    void record_ane(Time begin, Time end) {
        ane += ms(begin, end);
        // Time after the final verifier feedback that was spent inside the
        // synchronous ANE call. This is a subset of resume, never added twice.
        if (window.batches) ane_exposed += std::max(0., ms(std::max(begin, window.last), end));
    }
    void write(std::ostream& out) const {
        constexpr std::array names{"draft", "target", "commit"};
        out << " timed_cycles=" << cycles << " selector_ms=" << selector
            << " ane_call_ms=" << ane << " ane_exposed_ms=" << ane_exposed << " slot_ms=" << slots
            << " slot_builds=" << slot_builds;
        for (unsigned i = 0; i < phases.size(); ++i) {
            const auto& p = phases[i];
            out << ' ' << names[i] << "_setup_ms=" << p.setup << ' ' << names[i] << "_queue_ms=" << p.queue
                << ' ' << names[i] << "_resume_ms=" << p.resume << ' ' << names[i] << "_gpu_ms=" << p.gpu
                << ' ' << names[i] << "_batches=" << p.batches;
        }
    }
};
inline std::ostream& operator<<(std::ostream& out, const Request& timing) {
    timing.write(out);
    return out;
}
// Captured at the prefill boundary, before per-decode statistics start.
inline thread_local bool new_kernels = true;
inline thread_local bool force_cold_prefill = false;
inline thread_local bool reused_verifier = false;
inline thread_local Request request;
} // namespace qwen4::host_timing
