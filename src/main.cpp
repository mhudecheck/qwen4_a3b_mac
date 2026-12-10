#include "qwen4/engine.hpp"

#include <charconv>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace qwen4 {
void run_ane_probe();
void run_benchmarks(bool full_footprint, bool engram_nocache);
void print_run_memory_stats(std::ostream& out);
double current_metal_allocated_mb();
double last_engram_stall_ms() noexcept;
DecodeResult decode_greedy(Qwen4Engine& engine, TokenId token);
void run_profile(Qwen4Engine& engine, TokenId token, const DecodeResult& single_batch, std::ostream& out);
}

namespace {
using namespace std::string_view_literals;

void usage(std::ostream& out) {
    out << "Usage: qwen4_m5 verify [--seed N]\n"
           "       qwen4_m5 bench [--full-footprint] [--engram-nocache]\n"
           "       qwen4_m5 ane-probe\n"
           "       qwen4_m5 run|generate --weights FILE.q4m5 --engram FILE.engram --tokens ID[,ID...]\n"
           "                             [--steps N | --max-tokens N] [--max-context N] [--prefill-chunk N]\n"
           "                             [--kv-cache q4|fp16] [--ignore-eos] [--profile]\n"
           "                             [--mtp FILE.q4m5] [--dflash2 FILE.q4m5]\n"
           "                             [--spec none|ngram|mtp|dflash2] [--draft-k 1..7] [--shortlist N] [--parallel-verify]\n"
           "       qwen4_m5 serve --weights FILE.q4m5 --engram FILE.engram\n"
           "                      [--steps N | --max-tokens N] [--max-context N] [--prefill-chunk N]\n"
           "                      [--kv-cache q4|fp16] [--ignore-eos] [--stream]\n"
           "                      [--mtp FILE.q4m5] [--dflash2 FILE.q4m5]\n"
           "                      [--spec none|ngram|mtp|dflash2] [--draft-k 1..7] [--shortlist N] [--parallel-verify]\n";
}

std::uint32_t uint_arg(std::string_view text, std::string_view name) {
    if (text.empty()) throw std::invalid_argument("empty " + std::string(name));
    std::uint32_t value = 0;
    const auto [p, ec] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (ec != std::errc{} || p != text.data() + text.size())
        throw std::invalid_argument("invalid " + std::string(name) + ": " + std::string(text));
    return value;
}

std::vector<qwen4::TokenId> token_list(std::string_view text) {
    std::vector<qwen4::TokenId> tokens;
    for (;;) {
        const auto comma = text.find(',');
        auto token = uint_arg(text.substr(0, comma), "token ID");
        if (token >= qwen4::config::vocab_size) throw std::invalid_argument("token ID out of vocabulary");
        tokens.push_back(token);
        if (comma == text.npos) return tokens;
        text.remove_prefix(comma + 1);
    }
}

int verify(std::uint32_t seed = 0) {
    qwen4::Qwen4Engine engine;
    const auto report = engine.verify_all({.seed = seed});
    for (const auto& test : report.cases) {
        using enum qwen4::VerifyStatus;
        const auto status = test.status == passed ? "PASS" : test.status == failed ? "FAIL" : "SKIP";
        std::cout << status << ' ' << test.name;
        if (test.status != skipped)
            std::cout << " abs=" << test.max_abs_error << " rel=" << test.max_rel_error;
        if (!test.detail.empty()) std::cout << " — " << test.detail;
        std::cout << '\n';
    }
    return report.ok() ? 0 : 1;
}

int run(std::span<char*> args) {
    qwen4::CheckpointFiles files;
    std::vector<qwen4::TokenId> tokens;
    std::optional<std::uint32_t> steps, max_context, prefill_chunk, draft_k, shortlist;
    std::optional<bool> q4_kv_cache;
    std::optional<qwen4::SpeculativeMode> spec_mode;
    bool parallel_verify = false, ignore_eos = false, profile = false;
    while (!args.empty()) {
        const std::string_view key(args.front());
        if (key == "--ignore-eos" || key == "--profile" || key == "--parallel-verify") {
            auto& flag = key == "--parallel-verify" ? parallel_verify : key == "--profile" ? profile : ignore_eos;
            if (flag) throw std::invalid_argument("unknown or repeated option: " + std::string(key));
            flag = true;
            args = args.subspan(1);
            continue;
        }
        if (args.size() < 2 || std::string_view(args[1]).starts_with("--"))
            throw std::invalid_argument("missing value for " + std::string(key));
        if (key == "--weights" && files.q4m5.empty()) files.q4m5 = args[1];
        else if (key == "--engram" && files.engram.empty()) files.engram = args[1];
        else if (key == "--mtp" && files.mtp_q4m5.empty()) files.mtp_q4m5 = args[1];
        else if (key == "--dflash2" && files.dflash2_q4m5.empty()) files.dflash2_q4m5 = args[1];
        else if (key == "--tokens" && tokens.empty()) tokens = token_list(args[1]);
        else if ((key == "--steps" || key == "--max-tokens") && !steps) steps = uint_arg(args[1], "step count");
        else if (key == "--max-context" && !max_context) max_context = uint_arg(args[1], "max context");
        else if (key == "--prefill-chunk" && !prefill_chunk) {
            const auto c = uint_arg(args[1], "prefill chunk");
            if (c == 0 || c > qwen4::config::max_position_embeddings)
                throw std::invalid_argument("invalid --prefill-chunk");
            prefill_chunk = c;
        } else if (key == "--kv-cache" && !q4_kv_cache) {
            const std::string_view val(args[1]);
            if (val == "q4") q4_kv_cache = true;
            else if (val == "fp16") q4_kv_cache = false;
            else throw std::invalid_argument("invalid --kv-cache (expected q4 or fp16): " + std::string(val));
        } else if (key == "--spec" && !spec_mode) {
            const std::string_view val(args[1]);
            if (val == "none") spec_mode = qwen4::SpeculativeMode::none;
            else if (val == "ngram") spec_mode = qwen4::SpeculativeMode::ngram;
            else if (val == "mtp") spec_mode = qwen4::SpeculativeMode::mtp;
            else if (val == "dflash2") spec_mode = qwen4::SpeculativeMode::dflash2;
            else throw std::invalid_argument("invalid --spec mode (expected none, ngram, mtp, or dflash2): " + std::string(val));
        } else if (key == "--draft-k" && !draft_k) {
            const auto k = uint_arg(args[1], "draft-k");
            if (k < 1 || k > 7) throw std::invalid_argument("invalid --draft-k: must be in 1..7");
            draft_k = k;
        } else if (key == "--shortlist" && !shortlist) {
            const auto s = uint_arg(args[1], "shortlist");
            if (s > qwen4::config::vocab_size)
                throw std::invalid_argument("invalid --shortlist: must be <= vocab_size");
            shortlist = s;
        } else {
            throw std::invalid_argument("unknown or repeated option: " + std::string(key));
        }
        args = args.subspan(2);
    }
    if (files.q4m5.empty() || files.engram.empty() || tokens.empty())
        throw std::invalid_argument("run requires --weights, --engram and --tokens");
    qwen4::SpeculativeOptions spec;
    spec.parallel_verify = parallel_verify;
    spec.mode = spec_mode.value_or(!files.dflash2_q4m5.empty()
                                       ? qwen4::SpeculativeMode::dflash2
                                       : (!files.mtp_q4m5.empty() ? qwen4::SpeculativeMode::mtp
                                                                  : qwen4::SpeculativeMode::none));
    if (draft_k) spec.draft_tokens = *draft_k;
    else if (spec.mode == qwen4::SpeculativeMode::dflash2) spec.draft_tokens = 3u;
    if (shortlist) spec.shortlist_size = *shortlist;
    if (spec.mode == qwen4::SpeculativeMode::mtp && files.mtp_q4m5.empty())
        throw std::invalid_argument("--spec mtp requires --mtp FILE.q4m5");
    if (spec.mode == qwen4::SpeculativeMode::dflash2 && files.dflash2_q4m5.empty())
        throw std::invalid_argument("--spec dflash2 requires --dflash2 FILE.q4m5");
    if (profile && spec.mode != qwen4::SpeculativeMode::none)
        throw std::invalid_argument("--profile is only supported with --spec none");
    qwen4::EngineOptions options;
    options.q4_kv_cache = q4_kv_cache.value_or(true);
    options.prefill_chunk_tokens = prefill_chunk.value_or(512u);
    if (options.prefill_chunk_tokens > options.engram.tokens_per_slot) {
        options.engram.tokens_per_slot = options.prefill_chunk_tokens;
    }
    if (max_context) {
        if (*max_context == 0 || *max_context > qwen4::config::max_position_embeddings)
            throw std::invalid_argument("invalid max context: must be in 1..max_position_embeddings");
        options.max_context_tokens = *max_context;
    }
    const auto n = steps.value_or(profile ? 2 : 1);
    if (profile && n < 2) throw std::invalid_argument("--profile needs at least two generated tokens");
    if (tokens.size() > options.max_context_tokens ||
        (n && n - 1 > options.max_context_tokens - tokens.size()))
        throw std::invalid_argument("requested prompt and generation exceed the CLI context limit");
    qwen4::Qwen4Engine engine(options);
    using Clock = std::chrono::steady_clock;
    const auto load_start = Clock::now();
    engine.load_checkpoint(files);
    const auto load_ms = std::chrono::duration<double, std::milli>(Clock::now() - load_start).count();
    std::cerr << std::fixed << std::setprecision(3) << "Load checkpoint: " << load_ms << " ms,";
    qwen4::print_run_memory_stats(std::cerr);
    std::cerr << '\n';

    const auto tps = [](std::size_t count, double ms) { return ms > 0.0 ? 1000.0 * count / ms : 0.0; };
    auto result = engine.prefill(tokens);
    std::cerr << "Prefill " << tokens.size() << " tokens: wall_ms=" << result.wall_ms << " gpu_ms=";
    if (result.gpu_ms) std::cerr << *result.gpu_ms;
    else std::cerr << "n/a";
    std::cerr << " prefill_tps=" << tps(tokens.size(), result.wall_ms) << '\n';

    // C5: Stop on both <|endoftext|> (248044) and <|im_end|> (248046) unless --ignore-eos.
    constexpr qwen4::TokenId im_end_token_id = 248046;
    const auto is_stop_token = [](qwen4::TokenId id) {
        return id == qwen4::config::eos_token_id || id == im_end_token_id;
    };
    // The first emitted token comes from prefill; count only actual decode calls.
    std::uint32_t decoded = 0;
    double decode_wall = 0.0, decode_gpu = 0.0, engram_stall = 0.0;
    bool gpu_timed = true;
    std::uint32_t spec_cycles = 0, spec_drafts = 0, spec_accepted = 0;
    double spec_draft_ms = 0.0, spec_verify_ms = 0.0;

    if (spec.mode == qwen4::SpeculativeMode::none) {
        for (std::uint32_t i = 0; i < n; ++i) {
            if (i) std::cout << ',';
            std::cout << result.greedy_token << std::flush;
            if ((!ignore_eos && is_stop_token(result.greedy_token)) || i + 1 == n) break;
            const auto next = result.greedy_token;
            result = qwen4::decode_greedy(engine, next);
            ++decoded;
            decode_wall += result.wall_ms;
            if (result.gpu_ms) decode_gpu += *result.gpu_ms;
            else gpu_timed = false;
            engram_stall += qwen4::last_engram_stall_ms();
            if (profile && decoded == 1) {
                // Replay the same token at the same context, without charging the
                // deliberately split submissions to the measured decode rate.
                (void)engine.prefill(tokens);
                qwen4::run_profile(engine, next, result, std::cerr);
            }
        }
    } else if (n > 0) {
        std::cout << result.greedy_token << std::flush;
        std::uint32_t emitted = 1;
        qwen4::TokenId cur_tok = result.greedy_token;
        if ((ignore_eos || !is_stop_token(cur_tok)) && emitted < n) {
            while (emitted < n) {
                const std::uint32_t remaining = n - emitted;
                auto step_spec = spec;
                if (remaining == 1) {
                    step_spec.mode = qwen4::SpeculativeMode::none;
                    step_spec.draft_tokens = 0;
                } else {
                    step_spec.draft_tokens = std::min(spec.draft_tokens, remaining - 1);
                }
                const auto step = engine.decode_speculative_step(cur_tok, step_spec);
                ++spec_cycles;
                spec_drafts += step.draft_count;
                spec_accepted += step.accepted_count;
                spec_draft_ms += step.draft_ms;
                spec_verify_ms += step.verify_ms;
                decode_wall += step.wall_ms;
                decode_gpu += step.gpu_ms;
                if (step.gpu_ms <= 0.0) gpu_timed = false;
                engram_stall += step.engram_stall_ms;
                bool stopped = false;
                for (const auto tok : step.tokens) {
                    std::cout << ',' << tok << std::flush;
                    ++emitted;
                    ++decoded;
                    cur_tok = tok;
                    if ((!ignore_eos && is_stop_token(tok)) || emitted >= n) {
                        stopped = true;
                        break;
                    }
                }
                if (stopped) break;
            }
        }
    }
    std::cout << '\n';
    if (profile && !decoded) std::cerr << "Profile skipped: prefill emitted EOS (use --ignore-eos to continue).\n";
    if (spec.mode != qwen4::SpeculativeMode::none) {
        const char* mode_str = spec.mode == qwen4::SpeculativeMode::dflash2 ? "dflash2"
                             : spec.mode == qwen4::SpeculativeMode::mtp ? "mtp" : "ngram";
        const double accept_rate = spec_drafts ? (100.0 * spec_accepted / spec_drafts) : 0.0;
        const double avg_toks = spec_cycles ? (static_cast<double>(decoded) / spec_cycles) : 0.0;
        std::cerr << "spec=" << mode_str
                  << " verifier=" << (spec.parallel_verify ? "parallel" : "greedy")
                  << " draft_k=" << spec.draft_tokens
                  << " shortlist=" << spec.shortlist_size
                  << " cycles=" << spec_cycles
                  << " drafts=" << spec_drafts
                  << " accepted=" << spec_accepted
                  << " accept_rate=" << accept_rate << '%'
                  << " avg_toks_per_cycle=" << avg_toks
                  << " draft_ms=" << spec_draft_ms
                  << " verify_ms=" << spec_verify_ms
                  << " engram_stall_ms=" << engram_stall
                  << " decode_tps=" << tps(decoded, decode_wall)
                  << " gpu_tps=";
        if (gpu_timed && (!decoded || decode_gpu > 0.0)) std::cerr << tps(decoded, decode_gpu);
        else std::cerr << "n/a";
        std::cerr << " metal_mb=" << qwen4::current_metal_allocated_mb() << '\n';
    }
    std::cerr << "Decode " << decoded << " tokens: wall_ms=" << decode_wall << " gpu_ms=";
    if (gpu_timed) std::cerr << decode_gpu;
    else std::cerr << "n/a";
    std::cerr << " decode_wall_tps=" << tps(decoded, decode_wall) << " decode_gpu_tps=";
    if (gpu_timed && (!decoded || decode_gpu > 0.0)) std::cerr << tps(decoded, decode_gpu);
    else std::cerr << "n/a";
    std::cerr << " ms_per_tok=" << (decoded ? decode_wall / decoded : 0.0)
              << " engram_stall_ms=" << engram_stall << '\n';
    return 0;
}
int serve(std::span<char*> args) {
    qwen4::CheckpointFiles files;
    std::optional<std::uint32_t> default_steps, max_context, prefill_chunk, draft_k, shortlist;
    std::optional<bool> q4_kv_cache;
    std::optional<qwen4::SpeculativeMode> spec_mode;
    bool parallel_verify = false, ignore_eos = false, stream_tokens = false;
    while (!args.empty()) {
        const std::string_view key(args.front());
        if (key == "--ignore-eos" || key == "--stream" || key == "--parallel-verify") {
            auto& flag = key == "--parallel-verify" ? parallel_verify : key == "--stream" ? stream_tokens : ignore_eos;
            if (flag) throw std::invalid_argument("unknown or repeated option: " + std::string(key));
            flag = true;
            args = args.subspan(1);
            continue;
        }
        if (args.size() < 2 || std::string_view(args[1]).starts_with("--"))
            throw std::invalid_argument("missing value for " + std::string(key));
        if (key == "--weights" && files.q4m5.empty()) files.q4m5 = args[1];
        else if (key == "--engram" && files.engram.empty()) files.engram = args[1];
        else if (key == "--mtp" && files.mtp_q4m5.empty()) files.mtp_q4m5 = args[1];
        else if (key == "--dflash2" && files.dflash2_q4m5.empty()) files.dflash2_q4m5 = args[1];
        else if ((key == "--steps" || key == "--max-tokens") && !default_steps) default_steps = uint_arg(args[1], "step count");
        else if (key == "--max-context" && !max_context) max_context = uint_arg(args[1], "max context");
        else if (key == "--prefill-chunk" && !prefill_chunk) {
            const auto c = uint_arg(args[1], "prefill chunk");
            if (c == 0 || c > qwen4::config::max_position_embeddings)
                throw std::invalid_argument("invalid --prefill-chunk");
            prefill_chunk = c;
        } else if (key == "--kv-cache" && !q4_kv_cache) {
            const std::string_view val(args[1]);
            if (val == "q4") q4_kv_cache = true;
            else if (val == "fp16") q4_kv_cache = false;
            else throw std::invalid_argument("invalid --kv-cache (expected q4 or fp16): " + std::string(val));
        } else if (key == "--spec" && !spec_mode) {
            const std::string_view val(args[1]);
            if (val == "none") spec_mode = qwen4::SpeculativeMode::none;
            else if (val == "ngram") spec_mode = qwen4::SpeculativeMode::ngram;
            else if (val == "mtp") spec_mode = qwen4::SpeculativeMode::mtp;
            else if (val == "dflash2") spec_mode = qwen4::SpeculativeMode::dflash2;
            else throw std::invalid_argument("invalid --spec mode: " + std::string(val));
        } else if (key == "--draft-k" && !draft_k) {
            const auto k = uint_arg(args[1], "draft-k");
            if (k < 1 || k > 7) throw std::invalid_argument("invalid --draft-k: must be in 1..7");
            draft_k = k;
        } else if (key == "--shortlist" && !shortlist) {
            const auto s = uint_arg(args[1], "shortlist");
            if (s > qwen4::config::vocab_size) throw std::invalid_argument("invalid --shortlist");
            shortlist = s;
        } else {
            throw std::invalid_argument("unknown or repeated option: " + std::string(key));
        }
        args = args.subspan(2);
    }
    if (files.q4m5.empty() || files.engram.empty())
        throw std::invalid_argument("serve requires --weights and --engram");
    qwen4::SpeculativeOptions spec;
    spec.parallel_verify = parallel_verify;
    spec.mode = spec_mode.value_or(!files.dflash2_q4m5.empty()
                                       ? qwen4::SpeculativeMode::dflash2
                                       : (!files.mtp_q4m5.empty() ? qwen4::SpeculativeMode::mtp
                                                                  : qwen4::SpeculativeMode::none));
    if (draft_k) spec.draft_tokens = *draft_k;
    else if (spec.mode == qwen4::SpeculativeMode::dflash2) spec.draft_tokens = 3u;
    if (shortlist) spec.shortlist_size = *shortlist;
    if (spec.mode == qwen4::SpeculativeMode::mtp && files.mtp_q4m5.empty())
        throw std::invalid_argument("--spec mtp requires --mtp FILE.q4m5");
    if (spec.mode == qwen4::SpeculativeMode::dflash2 && files.dflash2_q4m5.empty())
        throw std::invalid_argument("--spec dflash2 requires --dflash2 FILE.q4m5");
    qwen4::EngineOptions options;
    options.q4_kv_cache = q4_kv_cache.value_or(true);
    options.prefill_chunk_tokens = prefill_chunk.value_or(512u);
    if (options.prefill_chunk_tokens > options.engram.tokens_per_slot) {
        options.engram.tokens_per_slot = options.prefill_chunk_tokens;
    }
    if (max_context) {
        if (*max_context == 0 || *max_context > qwen4::config::max_position_embeddings)
            throw std::invalid_argument("invalid max context");
        options.max_context_tokens = *max_context;
    }
    const std::uint32_t def_n = default_steps.value_or(512);
    qwen4::Qwen4Engine engine(options);
    using Clock = std::chrono::steady_clock;
    const auto load_start = Clock::now();
    engine.load_checkpoint(files);
    const auto load_ms = std::chrono::duration<double, std::milli>(Clock::now() - load_start).count();
    std::cerr << std::fixed << std::setprecision(3) << "Load checkpoint: " << load_ms << " ms,";
    qwen4::print_run_memory_stats(std::cerr);
    std::cerr << '\n' << std::flush;

    // Pre-warm shaders & reusable batches with a tiny 2-token warmup so first prompt has 0 jitter.
    {
        const std::array<qwen4::TokenId, 2> warm_toks{248045u, 846u};
        const auto r = engine.prefill(warm_toks);
        if (spec.mode != qwen4::SpeculativeMode::none) {
            (void)engine.decode_speculative_step(r.greedy_token, spec);
        } else {
            (void)qwen4::decode_greedy(engine, r.greedy_token);
        }
        engine.reset_sequence();
    }

    std::cout << "READY\n" << std::flush;

    constexpr qwen4::TokenId im_end_token_id = 248046;
    const auto is_stop_token = [](qwen4::TokenId id) {
        return id == qwen4::config::eos_token_id || id == im_end_token_id;
    };
    const auto tps = [](std::size_t count, double ms) { return ms > 0.0 ? 1000.0 * count / ms : 0.0; };

    std::vector<qwen4::TokenId> cached_tokens;
    std::string line;
    while (std::getline(std::cin, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
        if (line.empty()) continue;
        if (line == "QUIT" || line == "EXIT") break;
        std::uint32_t n = def_n;
        std::string_view sv(line);
        const auto sp = sv.find(' ');
        if (sp != sv.npos) {
            n = uint_arg(sv.substr(0, sp), "max tokens");
            sv.remove_prefix(sp + 1);
            while (!sv.empty() && sv.front() == ' ') sv.remove_prefix(1);
        }
        try {
            const auto tokens = token_list(sv);
            if (tokens.size() >= options.max_context_tokens)
                throw std::invalid_argument("prompt exceeds max_context_tokens");
            n = std::min<std::uint32_t>(n, options.max_context_tokens - static_cast<std::uint32_t>(tokens.size()));
            std::size_t prefill_new = tokens.size();
            qwen4::DecodeResult result{};
            if (!cached_tokens.empty() && tokens.size() > cached_tokens.size() &&
                std::equal(cached_tokens.begin(), cached_tokens.end(), tokens.begin())) {
                const auto delta = std::span(tokens).subspan(cached_tokens.size());
                prefill_new = delta.size();
                result = engine.prefill_continue(delta);
                cached_tokens.insert(cached_tokens.end(), delta.begin(), delta.end());
            } else {
                // Check saved host-RAM checkpoints: slot 1 (previous full prompt), then slot 0 (system+tools prefix).
                std::size_t restored = engine.restore_prefix_checkpoint(tokens, 1);
                if (!restored) restored = engine.restore_prefix_checkpoint(tokens, 0);
                if (restored) {
                    const auto delta = std::span(tokens).subspan(restored);
                    prefill_new = delta.size();
                    result = engine.prefill_continue(delta);
                    cached_tokens = tokens;
                    // Update slot 1 to this turn's full prompt boundary for fast multi-turn replay.
                    engine.save_prefix_checkpoint(1);
                } else {
                    cached_tokens.clear();
                    // Find end of first system message (<|im_end|> = 248046, plus optional \n = 198) to checkpoint it in slot 0.
                    std::size_t sys_end = 0;
                    for (std::size_t idx = 0; idx + 2 < tokens.size(); ++idx) {
                        if (tokens[idx] == im_end_token_id) {
                            sys_end = idx + (tokens[idx + 1] == 198u ? 2u : 1u);
                            break;
                        }
                    }
                    if (sys_end >= 256 && sys_end < tokens.size()) {
                        auto r0 = engine.prefill(std::span(tokens).first(sys_end));
                        engine.save_prefix_checkpoint(0);
                        auto r1 = engine.prefill_continue(std::span(tokens).subspan(sys_end));
                        result = r1;
                        result.wall_ms += r0.wall_ms;
                        if (r0.gpu_ms && r1.gpu_ms) result.gpu_ms = *r0.gpu_ms + *r1.gpu_ms;
                    } else {
                        result = engine.prefill(tokens);
                    }
                    cached_tokens = tokens;
                    if (tokens.size() >= 256) engine.save_prefix_checkpoint(1);
                }
            }
            const double prefill_wall_ms = result.wall_ms;
            std::vector<qwen4::TokenId> out_ids;
            out_ids.reserve(n);
            std::uint32_t decoded = 0, spec_cycles = 0, spec_drafts = 0, spec_accepted = 0;
            double decode_wall = 0.0, decode_gpu = 0.0, engram_stall = 0.0;
            bool gpu_timed = true;
            if (spec.mode == qwen4::SpeculativeMode::none) {
                for (std::uint32_t i = 0; i < n; ++i) {
                    out_ids.push_back(result.greedy_token);
                    if (stream_tokens) std::cout << "TOK " << result.greedy_token << '\n' << std::flush;
                    if ((!ignore_eos && is_stop_token(result.greedy_token)) || i + 1 == n) break;
                    const auto committed_tok = result.greedy_token;
                    result = qwen4::decode_greedy(engine, committed_tok);
                    cached_tokens.push_back(committed_tok);
                    ++decoded;
                    decode_wall += result.wall_ms;
                    if (result.gpu_ms) decode_gpu += *result.gpu_ms;
                    else gpu_timed = false;
                    engram_stall += qwen4::last_engram_stall_ms();
                }
            } else if (n > 0) {
                out_ids.push_back(result.greedy_token);
                if (stream_tokens) std::cout << "TOK " << result.greedy_token << '\n' << std::flush;
                qwen4::TokenId cur_tok = result.greedy_token;
                if ((ignore_eos || !is_stop_token(cur_tok)) && out_ids.size() < n) {
                    while (out_ids.size() < n) {
                        const auto remaining = static_cast<std::uint32_t>(n - out_ids.size());
                        auto step_spec = spec;
                        if (remaining == 1) {
                            step_spec.mode = qwen4::SpeculativeMode::none;
                            step_spec.draft_tokens = 0;
                        } else {
                            step_spec.draft_tokens = std::min(spec.draft_tokens, remaining - 1);
                        }
                        const auto step = engine.decode_speculative_step(cur_tok, step_spec);
                        cached_tokens.push_back(cur_tok);
                        for (std::size_t k = 0; k + 1 < step.tokens.size(); ++k) {
                            cached_tokens.push_back(step.tokens[k]);
                        }
                        ++spec_cycles;
                        spec_drafts += step.draft_count;
                        spec_accepted += step.accepted_count;
                        decode_wall += step.wall_ms;
                        decode_gpu += step.gpu_ms;
                        if (step.gpu_ms <= 0.0) gpu_timed = false;
                        engram_stall += step.engram_stall_ms;
                        bool stopped = false;
                        std::vector<qwen4::TokenId> batch_emit;
                        batch_emit.reserve(step.tokens.size());
                        for (const auto tok : step.tokens) {
                            out_ids.push_back(tok);
                            batch_emit.push_back(tok);
                            ++decoded;
                            cur_tok = tok;
                            if ((!ignore_eos && is_stop_token(tok)) || out_ids.size() >= n) {
                                stopped = true;
                                break;
                            }
                        }
                        if (stream_tokens && !batch_emit.empty()) {
                            std::cout << "TOK ";
                            for (std::size_t j = 0; j < batch_emit.size(); ++j) {
                                if (j) std::cout << ',';
                                std::cout << batch_emit[j];
                            }
                            std::cout << '\n' << std::flush;
                        }
                        if (stopped) break;
                    }
                }
            }
            if (!stream_tokens) {
                std::cout << "TOKENS ";
                for (std::size_t i = 0; i < out_ids.size(); ++i) {
                    if (i) std::cout << ',';
                    std::cout << out_ids[i];
                }
                std::cout << '\n';
            } else {
                std::cout << "DONE\n";
            }
            const double accept_rate = spec_drafts ? (100.0 * spec_accepted / spec_drafts) : 0.0;
            const double avg_toks = spec_cycles ? (static_cast<double>(decoded) / spec_cycles) : 1.0;
            std::cout << "STATS" << std::fixed << std::setprecision(2)
                      << " prefill_new=" << prefill_new
                      << " prefill_tps=" << tps(prefill_new, prefill_wall_ms)
                      << " decode_wall_tps=" << tps(decoded, decode_wall)
                      << " decode_gpu_tps=" << (gpu_timed && (!decoded || decode_gpu > 0.0) ? tps(decoded, decode_gpu) : 0.0)
                      << " accept_rate=" << accept_rate
                      << " avg_toks=" << avg_toks
                      << " decoded=" << decoded
                      << " wall_ms=" << decode_wall
                      << " engram_stall_ms=" << engram_stall << '\n' << std::flush;
        } catch (const std::exception& e) {
            cached_tokens.clear();
            std::cout << "ERROR " << e.what() << '\n' << std::flush;
        }
    }
    return 0;
}
}

int main(int argc, char** argv) {
    const std::span args(argv + 1, static_cast<std::size_t>(argc - 1));
    if (args.empty()) { usage(std::cerr); return 2; }
    const std::string_view command(args.front());
    try {
        if ((command == "--help" || command == "-h") && args.size() == 1) { usage(std::cout); return 0; }
        if (command == "verify" && args.size() == 1) return verify();
        if (command == "verify" && args.size() == 3 && std::string_view(args[1]) == "--seed")
            return verify(uint_arg(args[2], "verification seed"));
        if (command == "ane-probe" && args.size() == 1) { qwen4::run_ane_probe(); return 0; }
        if (command == "run" || command == "generate") return run(args.subspan(1));
        if (command == "serve") return serve(args.subspan(1));
        if (command == "bench") {
            bool full = false, nocache = false;
            for (std::string_view arg : args.subspan(1)) {
                if (arg == "--full-footprint" && !full) full = true;
                else if (arg == "--engram-nocache" && !nocache) nocache = true;
                else throw std::invalid_argument("unknown or repeated option: " + std::string(arg));
            }
            qwen4::run_benchmarks(full, nocache);
            return 0;
        }
        throw std::invalid_argument("invalid command or arguments");
    } catch (const std::invalid_argument& error) {
        std::cerr << "qwen4_m5: " << error.what() << '\n';
        usage(std::cerr);
        return 2;
    } catch (const std::exception& error) {
        std::cerr << "qwen4_m5: " << error.what() << '\n';
        return 1;
    }
}
