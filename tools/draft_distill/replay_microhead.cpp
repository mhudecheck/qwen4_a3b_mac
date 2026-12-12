// CPU-only replay for the compact synthetic records exported by microhead.py.
// No labels enter the selector. Compare both paths and cut points in Python.
#include "microhead.hpp"
#include <chrono>
#include <iostream>
#include <vector>

namespace {
using namespace qwen4;
using distill::MicroHead;
constexpr unsigned K = 7, C = 16, R = 256;
struct Window {
    std::uint32_t anchor, k, ids[K * C];
    float query[K * R], unary[K * C];
};
struct Output {
    std::uint32_t width{}, path[K]{};
};
static_assert(sizeof(Window) == 4 * (2 + K * (R + 2 * C)));
static_assert(sizeof(Output) == 4 * (1 + K));

template<class T>
void read(T* dst, std::size_t n) {
    if (!std::cin.read(reinterpret_cast<char*>(dst), n * sizeof(T)))
        throw std::runtime_error("truncated replay");
}

Output select(const Window& w, SelectorCodebook& pred, SelectorCodebook& succ, const MicroHead* model) {
    MicroHead::State state{};
    auto previous = w.anchor;
    Output result{};
    result.width = w.k;
    double confidence = 1;
    for (unsigned j = 0; j < w.k; ++j) {
        const auto* p = pred.row(previous);
        const auto* q = w.query + j * R;
        MicroHead::Query mixed{};
        for (unsigned i = 0; i < R; ++i) mixed[i] = float(p[i]) * q[i];
        if (model) model->refine(state, mixed, p, q);
        const auto* ids = w.ids + j * C;
        auto scores = succ.dots(mixed.data(), ids);
        for (unsigned k = 0; k < C; ++k) scores[k] += w.unary[j * C + k];
        const auto best = std::max_element(scores.begin(), scores.end());
        previous = ids[best - scores.begin()];
        result.path[j] = previous;
        double mass = 0;
        for (float x : scores) mass += std::exp(double(x) - *best);
        confidence /= mass;
        if (j && confidence < 0.45f && j < result.width) result.width = j;
    }
    return result;
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    try {
        MicroHead::Digest digest{};
        read(digest.data(), digest.size());
        const auto model = MicroHead::load(argv[1], digest);
        std::uint32_t n, vocab;
        read(&n, 1);
        read(&vocab, 1);
        if (!n || n > 8192 || !vocab || vocab > config::vocab_size)
            throw std::runtime_error("invalid replay size");
        std::vector<_Float16> p(vocab * R), s(vocab * R);
        read(p.data(), p.size());
        read(s.data(), s.size());
        SelectorCodebook pred(p.data(), 0), succ(s.data(), 0);
        std::vector<Window> data(n);
        read(data.data(), data.size());
        for (const auto& w : data) {
            if (!w.k || w.k > K || w.anchor >= vocab ||
                *std::max_element(std::begin(w.ids), std::end(w.ids)) >= vocab)
                throw std::runtime_error("invalid replay token");
        }
        std::vector<Output> results(n);
        for (bool enabled : {false, true}) {
            std::array<double, 9> times{};
            for (auto& us : times) {
                const auto start = std::chrono::steady_clock::now();
                for (unsigned i = 0; i < n; ++i)
                    results[i] = select(data[i], pred, succ, enabled ? &model : nullptr);
                us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / n;
            }
            std::sort(times.begin(), times.end());
            std::cerr << (enabled ? "causal" : "baseline") << " median_us_per_window=" << times[4] << '\n';
            std::cout.write(reinterpret_cast<const char*>(results.data()), n * sizeof(Output));
        }
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << '\n';
        return 1;
    }
}
