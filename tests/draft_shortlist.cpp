#include "../src/draft_shortlist.hpp"
#include <array>
#include <iostream>
#include <sstream>

int main() {
    using namespace qwen4::draft_shortlist;
    using Id = std::uint32_t;
    for (auto invalid : {"", "junk", "19 19", "-1", "100", "17abc", "4294967296"}) {
        std::istringstream input(invalid);
        try { (void)read_prior(input, 100); }
        catch (const std::invalid_argument&) { continue; }
        std::cerr << "unexpectedly accepted " << invalid << '\n';
        return 1;
    }
    std::istringstream input("99\n84 83\t82\n");
    const auto prior = read_prior(input, 100);
    const std::array<Id, 2> stops{99, 98};
    const std::array<Id, 4> prompt{96, 98, 96, 95};
    const auto plain = build(32, 100, stops, prompt, {});
    const auto boosted = build(32, 100, stops, prompt, prior);
    const std::array<Id, 6> prefix{99, 98, 96, 95, 84, 83};
    if (plain.size() != 32 || boosted.size() != 32 || !std::equal(prefix.begin(), prefix.end(), boosted.begin())) return 1;
    for (Id i = 0; i < 28; ++i) if (plain[4+i] != i) return 1;
    for (Id i = 0; i < 26; ++i) if (boosted[6+i] != i) return 1;
    if (build(2, 100, stops, prompt, prior) != std::vector<Id>{99, 98}) return 1;
    if (!build(0, 100, stops, prompt, prior).empty()) return 1;
    try { (void)build(101, 100, stops, prompt, prior); }
    catch (const std::invalid_argument&) { return 0; }
    return 1;
}
