// Check the request allowlist and exclusive creation without loading a model.
#include "draft_distill/capture.hpp"

int main(int argc, char** argv) {
    using namespace draft_distill;
    if (argc != 2 || setenv("QWEN4_DRAFT_CORPUS", argv[1], 1)) return 1;
    const auto root = std::filesystem::path(argv[1]);
    const std::array<std::uint32_t, 3> tokens{3, 4, 5};
    const auto check = [&](auto prompt, auto limit, auto seed) {
        Request request(prompt, limit, seed);
        return tape != nullptr;
    };
    std::ofstream(root / "0.ids") << "3 4 5\n";
    if (check(tokens, token_limit, first_seed + 1) ||
        check(tokens, token_limit - 1, first_seed) ||
        check(std::span(tokens).first(2), token_limit, first_seed) ||
        check(std::array<std::uint32_t, 3>{3, 4, 6}, token_limit, first_seed) ||
        std::filesystem::exists(root / "0.bin")) return 2;
    if (!check(tokens, token_limit, first_seed) || tape || !std::filesystem::exists(root / "0.bin")) return 3;
    try {
        check(tokens, token_limit, first_seed);
        return 4;
    } catch (const std::runtime_error&) {
        return tape ? 5 : 0;
    }
}
