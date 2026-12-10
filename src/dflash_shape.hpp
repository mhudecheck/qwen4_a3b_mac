#pragma once
#include "qwen4/config.hpp"
namespace qwen4::dflash_shape {
constexpr std::uint32_t dflash2_num_layers = 5;
constexpr std::uint32_t dflash2_intermediate_size = 6144;
constexpr std::uint32_t dflash2_num_q_heads = 16;
constexpr std::uint32_t dflash2_num_kv_heads = 2;
constexpr std::uint32_t dflash2_head_dim = 128;
constexpr std::uint32_t dflash2_sliding_window = 2048;
constexpr std::uint32_t dflash2_block_size = 8;
constexpr std::uint32_t dflash2_mask_token_id = 248077;
constexpr std::uint32_t dflash2_selector_rank = 256;
constexpr std::uint32_t dflash2_selector_top_k = 16;
constexpr std::uint32_t dflash2_conv_group_size = 16;
constexpr std::uint32_t dflash2_conv_proj_out = 512;
constexpr std::uint32_t dflash2_fc_in_dim = 5 * config::hidden_size;
} // namespace qwen4::dflash_shape
