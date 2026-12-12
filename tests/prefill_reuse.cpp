// Exercise fresh-request state reset with tiny shared buffers and no GPU dispatch.
#include "../src/engine_model.hpp"
#include <iostream>

namespace {
using namespace qwen4::engine_detail;

void check(Metal4Runtime& rt) {
    Sequence seq(rt);
    seq.spec_allocated = true;
    std::vector<BufferSlice> persistent;
    const auto state = [&](Arena& arena) {
        persistent.push_back(arena.take(16));
        return persistent.back();
    };
    for (std::size_t i = 0; i < seq.layers.size(); ++i) {
        auto& layer = seq.layers[i];
        if (layer_types[i] == LayerType::linear_attention) {
            layer.conv = state(seq.arena);
            layer.recurrent = state(seq.arena);
            layer.recurrent_alt = state(seq.arena);
            layer.conv_backup = state(seq.arena);
        } else {
            layer.raw_keys = state(seq.arena);
            layer.raw_keys_backup = state(seq.arena);
        }
    }
    seq.ple_history = state(seq.arena);
    seq.ple_history_backup = state(seq.arena);
    for (auto& slice : seq.dflash2_k_cache) slice = state(seq.mtp_arena);
    for (auto& slice : seq.dflash2_v_cache) slice = state(seq.mtp_arena);
    seq.dflash2_pending_taps = state(seq.mtp_arena);
    const auto base = seq.arena.bytes, draft = seq.mtp_arena.bytes;
    rt.commit_residency(false);
    const auto allocated = rt.current_allocated_bytes();
    for (unsigned round = 0; round < 100; ++round) {
        for (auto buffer : persistent) std::ranges::fill(rt.map_shared(buffer), std::byte{0x5a});
        seq.state_bank = round % 2;
        seq.tokens.assign(13, 42);
        seq.prompt_length = 9;
        seq.next_copy_source = 2;
        seq.next_copy_position = 3;
        seq.dflash2_kv_pos = 8;
        seq.dflash2_pending_count = 5;
        seq.restart_dflash2();
        if (!seq.valid || !seq.spec_allocated || seq.state_bank || !seq.tokens.empty() ||
            seq.prompt_length || seq.next_copy_source || seq.next_copy_position ||
            seq.dflash2_kv_pos || seq.dflash2_pending_count)
            throw std::runtime_error("Fresh sequence retained request state");
        for (auto buffer : persistent)
            if (!std::ranges::all_of(rt.map_shared(buffer), [](auto v) { return v == std::byte{}; }))
                throw std::runtime_error("Fresh sequence retained recurrent or draft history");
        if (seq.arena.bytes != base || seq.mtp_arena.bytes != draft || rt.current_allocated_bytes() != allocated)
            throw std::runtime_error("Fresh sequence changed Metal allocations");
    }
}
} // namespace

int main() {
    try {
        qwen4::metal4::Metal4Runtime rt;
        check(rt);
        std::cout << "100 fresh DFlash2 sequence resets retained stable buffers. Metal budget "
                  << rt.device_info().recommended_working_set_bytes << " bytes\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
