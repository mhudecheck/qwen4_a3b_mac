#include "indexer_cache_reference.hpp"
#include "qwen4/config.hpp"

namespace qwen4::verify_detail {
void IndexerCacheReference::append(cpu_ref::In qk, cpu_ref::In cos, cpu_ref::In sin, cpu_ref::In k_norm) {
    using namespace config;
    constexpr auto d = indexer_head_dim, group = indexer_compress_ratio;
    for (std::size_t row = 0; row < qk.size() / indexer_qk_dim; ++row) {
        if (pending.empty()) {
            const auto c = cos.subspan(row * rotary_dim, rotary_dim), s = sin.subspan(row * rotary_dim, rotary_dim);
            first_cos.assign(c.begin(), c.end());
            first_sin.assign(s.begin(), s.end());
        }
        for (float key : qk.subspan((row + 1) * indexer_qk_dim - d, d))
            pending.push_back(static_cast<_Float16>(key));
        if (pending.size() != group * d)
            continue;
        std::array<float, d> pooled{};
        for (std::size_t i = 0; i < pending.size(); ++i)
            pooled[i % d] += pending[i];
        for (auto &v : pooled)
            v /= group;
        cpu_ref::rms_norm(pooled, k_norm, pooled, 1, d, d);
        cpu_ref::partial_rope(pooled, first_cos, first_sin, {1, 1}, 1, d);
        keys.insert(keys.end(), pooled.begin(), pooled.end());
        pending.clear();
    }
}
} // namespace qwen4::verify_detail
