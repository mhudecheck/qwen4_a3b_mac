int main(int argc, char** argv) {
    using namespace qwen4;
    if (argc != 5) {
        std::cerr << "usage: collect_hessian WEIGHTS ENGRAM LAYER IDS > diagonal.bin\n";
        return 2;
    }
    try {
        std::istringstream number(argv[3]);
        if (!(number >> precision::layer) || !number.eof() || precision::layer >= 40)
            throw std::invalid_argument("expected layer 0 through 39");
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
            TokenId id;
            while (input >> id) ids.push_back(id);
            if (!input.eof() || ids.size() < 24 || ids.size() > 256 ||
                std::ranges::any_of(ids, [](auto t) { return t >= 248320; }))
                throw std::invalid_argument("expected 24..256 valid IDs on each line");
            static_cast<void>(engine.prefill(ids));
            total += ids.size();
        }
        const auto pairs = std::accumulate(precision::counts.begin(), precision::counts.end(), std::uint64_t{0});
        if (!total || examples.bad() || pairs != 8*total)
            throw std::runtime_error("incomplete calibration, grouped prefill required");
        std::cerr << "positions=" << total << " routed_pairs=" << pairs << '\n';
        for (const auto* array : {&precision::gate, &precision::down}) {
            if (!std::ranges::all_of(*array, [](double v) { return std::isfinite(v); }))
                throw std::runtime_error("non-finite sum");
            std::cout.write(reinterpret_cast<const char*>(array->data()), array->size()*sizeof(double));
        }
        std::cout.write(reinterpret_cast<const char*>(precision::counts.data()), sizeof(precision::counts));
        return std::cout.flush() ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "calibration failed: " << e.what() << '\n';
        return 1;
    }
}
