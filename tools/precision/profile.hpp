#pragma once
// Included only by build/profile_moe. The normal engine cannot replace a
// single layer or expose all vocabulary logits at each prefill position.
#include <sstream>

namespace qwen4::precision {
using namespace engine_detail;
using Prompt = std::vector<TokenId>;

inline std::vector<Prompt> read_prompts(const char* path) {
    std::ifstream file(path);
    std::vector<Prompt> prompts;
    std::string line;
    while (std::getline(file, line)) {
        std::istringstream row(line);
        Prompt tokens;
        TokenId id;
        while (row >> id) tokens.push_back(id);
        if (!row.eof() || tokens.size() < 24 || tokens.size() > 128 ||
            std::ranges::any_of(tokens, [](TokenId t) { return t >= V; }))
            throw std::runtime_error("expected 24..128 token IDs per calibration prompt");
        prompts.push_back(std::move(tokens));
    }
    if (prompts.empty() || file.bad()) throw std::runtime_error("cannot read calibration prompts");
    return prompts;
}

struct Divergence {
    double sum = 0;
    std::size_t rows = 0, changed = 0;

    void add(std::span<const float> teacher, std::span<const float> student) {
        if (teacher.size() != student.size() || teacher.empty() || teacher.size() % V)
            throw std::runtime_error("incompatible calibration logits");
        for (std::size_t i = 0; i < teacher.size(); i += V) {
            auto a = teacher.subspan(i, V), b = student.subspan(i, V);
            const auto ma = std::max_element(a.begin(), a.end());
            const auto mb = std::max_element(b.begin(), b.end());
            changed += (ma - a.begin()) != (mb - b.begin());
            // KL(P||Q) = E_P[a-b] + log(Z_b/Z_a) after centering both rows.
            double pa = 0, pb = 0, dot = 0;
            for (std::uint32_t j = 0; j < V; ++j) {
                const double x = double(a[j]) - *ma, y = double(b[j]) - *mb;
                const double w = std::exp(x);
                pa += w;
                pb += std::exp(y);
                dot += w * (x - y);
            }
            const double kl = dot / pa + std::log(pb / pa);
            if (!std::isfinite(kl) || kl < -1e-8) throw std::runtime_error("invalid KL divergence");
            sum += std::max(0., kl);
            ++rows;
        }
    }
};

inline int run(int argc, char** argv) {
    if (argc != 6) {
        std::cerr << "usage: profile_moe Q4_REFERENCE ENGRAM Q2_EXPERTS Q3_EXPERTS PROMPTS.ids\n";
        return 2;
    }
    try {
        const auto prompts = read_prompts(argv[5]);
        const Q4M5File q2(argv[3]), q3(argv[4]);
        EngineOptions options;
        options.max_context_tokens = options.prefill_chunk_tokens = 128;
        Qwen4Engine engine(options);
        engine.load_checkpoint({argv[1], argv[2]});
        auto& state = bench_detail::EngineDiagnostics::calibration_state(engine);
        const auto& ref = *state.checkpoint;
        for (const auto* file : {&q2, &q3}) {
            if (file->normalize_topk() != ref.normalize_topk() ||
                file->interleaved_gate_up() != ref.interleaved_gate_up() ||
                file->fwht_moe_down() != ref.fwht_moe_down())
                throw std::runtime_error("checkpoint layout or routing flags differ");
        }
        for (const auto& w : weight_specs()) {
            if (!w.expert) continue;
            if (ref.storage_dtype(w) != DType::Q4_G128 || q2.storage_dtype(w) != DType::Q2_G64 ||
                q3.storage_dtype(w) != DType::Q3_G64)
                throw std::runtime_error("expected uniform Q4, Q2, Q3 expert files");
        }
        const auto logits = [&](const Prompt& tokens) {
            state.reset();
            std::vector<TokenId> ids;
            auto result = state.forward(tokens, true, {}, nullptr, nullptr, {}, ~0u, &ids);
            if (result.logits.size() != tokens.size() * V) throw std::runtime_error("incomplete logits");
            return std::move(result.logits);
        };
        std::vector<std::vector<float>> teacher;
        for (const auto& tokens : prompts) teacher.push_back(logits(tokens));
        if (logits(prompts.front()) != teacher.front()) throw std::runtime_error("unstable Q4 reference");

        // Unwire old weights before mapping their replacement. Even one
        // extra 336 MiB Q3 layer exceeds the M5 Pro's residency headroom.
        const auto bind = [&](WeightSlice& dest, const Q4M5File& file, const std::string& name) {
            const auto& entry = file.entry(name);
            auto& handles = state.wrapped_weights;
            const auto it = std::ranges::find(handles, dest.slice.buffer.id, &BufferHandle::id);
            if (it == handles.end() || dest.slice.offset_bytes || entry.offset % getpagesize() ||
                entry.byte_size % getpagesize()) throw std::runtime_error("expected page-aligned expert tensors");
            state.rt.release_buffer(*it);
            handles.erase(it);
            const auto buffer = state.rt.wrap_shared_nocopy(file.address(entry.offset), entry.byte_size, name);
            handles.push_back(buffer);
            dest = WeightSlice{{buffer, 0, entry.byte_size}, entry.dtype};
        };
        std::cout << std::setprecision(14) << "{\"layers\":{\n";
        for (unsigned layer = 0; layer < num_hidden_layers; ++layer) {
            auto& moe = state.model_cache.layers[layer].moe;
            const auto prefix = std::string(hf_keys::layer_prefix) + std::to_string(layer) + ".mlp.experts.";
            const auto swap_layer = [&](const Q4M5File& file) {
                // Every plan referencing the retired buffers must be gone.
                state.fused_plan.reset();
                bind(moe.gate_up, file, prefix + "gate_up_proj");
                bind(moe.down, file, prefix + "down_proj");
                moe.fused[0] = moe.gate_up.slice;
                moe.fused[1] = moe.down.slice;
                moe.q4 = moe.down.type == DType::Q4_G128;
                moe.q3 = moe.down.type == DType::Q3_G64;
                moe.q2 = moe.down.type == DType::Q2_G64;
            };
            const auto evaluate = [&](const Q4M5File& file) {
                swap_layer(file);
                Divergence d;
                for (std::size_t i = 0; i < prompts.size(); ++i) d.add(teacher[i], logits(prompts[i]));
                return d;
            };
            const auto b = evaluate(q3);
            const auto a = evaluate(q2);
            swap_layer(ref);
            std::cout << "\"" << layer << "\":{\"q2\":" << a.sum/a.rows << ",\"q3\":" << b.sum/b.rows
                      << ",\"q4\":0,\"q2_top1_changes\":" << a.changed << ",\"q3_top1_changes\":" << b.changed
                      << ",\"rows\":" << a.rows << "}" << (layer+1 == num_hidden_layers ? "" : ",") << std::endl;
        }
        if (logits(prompts.front()) != teacher.front()) throw std::runtime_error("reference changed after calibration");
        std::cout << "}}\n";
    } catch (const std::exception& e) {
        std::cerr << "calibration failed: " << e.what() << '\n';
        return 1;
    }
    return 0;
}
} // namespace qwen4::precision
