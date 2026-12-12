#include "suffix_lookup.hpp"

#include <array>
#include <cassert>
#include <chrono>
#include <iostream>
#include <string_view>

using qwen4::suffix_lookup::OutputSuffixLookup;
using Tokens = std::vector<std::uint32_t>;

static Tokens encode(std::string_view text) {
    return {text.begin(), text.end()};
}

static void benchmark(OutputSuffixLookup& lookup, std::size_t size) {
    // Every candidate matches 15 tokens but differs at the 16th.
    Tokens history(size, 7);
    for (std::size_t i = 0; i < size; i += 16) history[i] = 100 + i;
    lookup.reset(history);
    std::array<std::uint32_t, 32> out{};
    assert(lookup.propose(out, 32, 16) == 0);
    constexpr int iterations = 10000;
    const auto start = std::chrono::steady_clock::now();
    std::size_t sum = 0;
    for (int i = 0; i < iterations; ++i) {
        sum += lookup.propose(out, 32);
        sum += out[0];
    }
    const auto elapsed = std::chrono::steady_clock::now() - start;
    assert(sum == iterations * (size + 100));
    const double ns = std::chrono::duration<double, std::nano>(elapsed).count() / iterations;
    std::cout << size << " tokens: " << ns << " ns/query (mean)\n";
    assert(ns < 5000);
}

int main() {
    OutputSuffixLookup lookup;
    std::array<std::uint32_t, 64> out{};
    for (int n = 0; n <= 4; ++n) {
        lookup.reset(Tokens(n, 1));
        assert(!lookup.propose(out, 8));
    }
    lookup.append(Tokens{1});
    assert(lookup.propose(out, 8) == 1 && out[0] == 1);
    assert(!lookup.propose({}, 8) && !lookup.propose(out, 0));
    assert(!lookup.propose(out, 8, 5, 4));

    lookup.reset(encode("WITH src AS (SELECT * FROM orders)"));
    lookup.append(encode("\nWITH src AS ("));
    assert(lookup.propose(out, 6) == 6);
    assert(Tokens(out.begin(), out.begin() + 6) == encode("SELECT"));
    assert(lookup.propose(std::span(out).first(2), 8) == 2);

    lookup.reset({});
    for (auto id : encode("def parse(x):\n    return x\n\ndef parse("))
        lookup.append(std::span(&id, 1));
    auto n = lookup.propose(out, out.size());
    assert(Tokens(out.begin(), out.begin() + n) == encode("x):\n    return x\n\ndef parse("));

    lookup.reset(encode("Xabcd1Yabcd2Xabcd"));
    assert(lookup.propose(out, 1) == 1 && out[0] == '1');
    assert(lookup.propose(out, 1, 4, 4) == 1 && out[0] == '2');
    assert(!lookup.propose(out, 1, 6));
    lookup.reset(encode("Xabcd"));
    assert(!lookup.propose(out, 1));

    benchmark(lookup, 32768);
    benchmark(lookup, 262144);
    lookup.append(encode("abcd1234abcd"));
    assert(lookup.propose(out, 4) == 4 && out[0] == '1');
}
