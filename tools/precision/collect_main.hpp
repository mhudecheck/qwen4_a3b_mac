#include <charconv>
#include <sstream>

int main(int argc, char** argv) {
    using namespace qwen4;
    if (argc != 5) {
        std::cerr << "usage: collect_hessian WEIGHTS ENGRAM LAYER|all IDS > diagonal.bin\n";
        return 2;
    }
    try {
        auto& selected = precision::moments;
        const std::string_view arg(argv[3]);
        if (arg == "all") {
            for (auto& layer : selected) layer.emplace();
        } else {
            unsigned layer = 0;
            const auto end = arg.data() + arg.size();
            const auto result = std::from_chars(arg.data(), end, layer);
            if (result.ec != std::errc{} || result.ptr != end || layer >= selected.size())
                throw std::invalid_argument("expected layer 0 through 39 or all");
            selected[layer].emplace();
        }
        std::ifstream examples(argv[4]);
        if (!examples) throw std::invalid_argument("cannot read calibration prompts");
        EngineOptions opts;
        opts.max_context_tokens = opts.prefill_chunk_tokens = 256;
        Qwen4Engine engine(opts);
        engine.load_checkpoint({argv[1], argv[2]});
        std::uint64_t total = 0;
        std::string line;
        while (std::getline(examples, line)) {
            std::istringstream input(line);
            std::vector<TokenId> ids;
            std::string word;
            while (input >> word) {
                TokenId id = 0;
                const auto end = word.data() + word.size();
                const auto result = std::from_chars(word.data(), end, id);
                if (result.ec != std::errc{} || result.ptr != end || id >= config::vocab_size || ids.size() == 256)
                    throw std::invalid_argument("expected 24..256 valid IDs on each line");
                ids.push_back(id);
            }
            if (ids.size() < 24) throw std::invalid_argument("expected 24..256 valid IDs on each line");
            static_cast<void>(engine.prefill(ids));
            total += ids.size();
            for (unsigned l = 0; l < selected.size(); ++l) {
                if (selected[l] && selected[l]->pairs() != config::num_experts_per_tok * total)
                    throw std::runtime_error("incomplete grouped prefill at layer " + std::to_string(l));
            }
        }
        if (!total || examples.bad()) throw std::runtime_error("empty or unreadable calibration prompts");
        for (unsigned l = 0; l < selected.size(); ++l) {
            if (!selected[l]) continue;
            std::cerr << "layer=" << l << " positions=" << total << " routed_pairs=" << selected[l]->pairs() << '\n';
            selected[l]->write(std::cout);
        }
        return std::cout.flush() ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "calibration failed: " << e.what() << '\n';
        return 1;
    }
}
