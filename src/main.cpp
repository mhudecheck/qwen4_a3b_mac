#ifdef QWEN4_HOST_TIMING
#include "host_timing.hpp"
#endif
#ifdef QWEN4_DRAFT_COLLECTOR
#include "draft_distill/capture.hpp"
#endif
#include "qwen4/engine.hpp"
#include "serve_cancel.hpp"
#include "think_loop_guard.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace qwen4 {
void run_ane_probe();
void run_benchmarks(bool full_footprint, bool engram_nocache);
void print_run_memory_stats(const Qwen4Engine& engine, std::ostream& out);
double current_metal_allocated_mb();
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
           "                             [--spec none|ngram|mtp|dflash2] [--draft-k 1..7] [--shortlist N] [--draft-shortlist-prior FILE] [--draft-screen FILE] [--approx-target-screen] [--parallel-verify] [--consistent-verify] [--matrix-delta-verify] [--min-draft-confidence P] [--prompt-lookup-width N] [--ane-ple MODEL] [--ane-min-rows N] [--ane-draft-context MODEL] [--ane-draft-min-rows N]\n"
           "                             [--temp F] [--top-k N] [--top-p F] [--presence-penalty F]\n"
           "                             [--repeat-penalty F] [--repeat-last-n N] [--seed N]\n"
           "       qwen4_m5 serve --weights FILE.q4m5 --engram FILE.engram\n"
           "                      [--steps N | --max-tokens N] [--max-context N] [--prefill-chunk N]\n"
           "                      [--kv-cache q4|fp16] [--ignore-eos] [--stream]\n"
           "                      [--mtp FILE.q4m5] [--dflash2 FILE.q4m5]\n"
           "                      [--spec none|ngram|mtp|dflash2] [--draft-k 1..7] [--shortlist N] [--draft-shortlist-prior FILE] [--draft-screen FILE] [--approx-target-screen] [--parallel-verify] [--consistent-verify] [--matrix-delta-verify] [--min-draft-confidence P] [--prompt-lookup-width N] [--ane-ple MODEL] [--ane-min-rows N] [--ane-draft-context MODEL] [--ane-draft-min-rows N]\n"
           "                      [--temp F] [--top-k N] [--top-p F] [--presence-penalty F]\n"
           "                      [--repeat-penalty F] [--repeat-last-n N] [--seed N]\n"
           "                      [--think-loop-guard] [--max-think-tokens N]\n";
}

std::uint32_t uint_arg(std::string_view text, std::string_view name) {
    if (text.empty()) throw std::invalid_argument("empty " + std::string(name));
    std::uint32_t value = 0;
    const auto [p, ec] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (ec != std::errc{} || p != text.data() + text.size())
        throw std::invalid_argument("invalid " + std::string(name) + ": " + std::string(text));
    return value;
}

std::uint64_t uint64_arg(std::string_view text, std::string_view name) {
    if (text.empty()) throw std::invalid_argument("empty " + std::string(name));
    std::uint64_t value = 0;
    const auto [p, ec] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (ec != std::errc{} || p != text.data() + text.size())
        throw std::invalid_argument("invalid " + std::string(name) + ": " + std::string(text));
    return value;
}

float float_arg(std::string_view text, std::string_view name) {
    if (text.empty()) throw std::invalid_argument("empty " + std::string(name));
    const std::string buf(text);
    errno = 0;
    char* end = nullptr;
    const float value = std::strtof(buf.c_str(), &end);
    if (errno != 0 || end != buf.c_str() + buf.size() || !std::isfinite(value))
        throw std::invalid_argument("invalid " + std::string(name) + ": " + buf);
    return value;
}

qwen4::SamplingOptions parse_sample_command(std::string_view sv, std::uint32_t default_repeat_last_n) {
    std::vector<std::string_view> parts;
    while (!sv.empty()) {
        while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t')) sv.remove_prefix(1);
        if (sv.empty()) break;
        const auto sp = sv.find_first_of(" \t");
        parts.push_back(sv.substr(0, sp));
        if (sp == sv.npos) break;
        sv.remove_prefix(sp + 1);
    }
    if (parts.size() != 6 && parts.size() != 7)
        throw std::invalid_argument("SAMPLE expects 6 or 7 fields: temp top_k top_p presence_penalty repeat_penalty seed [repeat_last_n]");
    qwen4::SamplingOptions opts{};
    opts.temperature = float_arg(parts[0], "temp");
    opts.top_k = uint_arg(parts[1], "top-k");
    opts.top_p = float_arg(parts[2], "top-p");
    opts.presence_penalty = float_arg(parts[3], "presence-penalty");
    opts.repeat_penalty = float_arg(parts[4], "repeat-penalty");
    opts.seed = uint64_arg(parts[5], "seed");
    opts.repeat_last_n = (parts.size() == 7) ? uint_arg(parts[6], "repeat-last-n") : default_repeat_last_n;
    return opts;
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

struct GenerationOptions {
    qwen4::CheckpointFiles files;
    qwen4::EngineOptions engine;
    qwen4::SpeculativeOptions spec;
    qwen4::SamplingOptions sampling;
    std::vector<qwen4::TokenId> tokens;
    std::optional<std::uint32_t> steps, max_think_tokens;
    bool ignore_eos = false, profile = false, stream_tokens = false, think_loop_guard = false;
};

GenerationOptions parse_generation_options(std::span<char*> args, bool serving) {
    GenerationOptions cmd;
    auto& files = cmd.files;
    std::optional<std::uint32_t> max_context, prefill_chunk, draft_k, shortlist, prompt_lookup_width;
    bool seen_ane_min_rows = false, seen_ane_draft_min_rows = false;
    std::optional<bool> q4_kv_cache;
    std::optional<qwen4::SpeculativeMode> spec_mode;
    std::optional<float> temp, top_p, presence_penalty, repeat_penalty, min_draft_confidence;
    std::optional<std::uint32_t> top_k, repeat_last_n;
    std::optional<std::uint64_t> seed;

    while (!args.empty()) {
        const std::string_view key(args.front());
        bool* flag = nullptr;
        if (key == "--ignore-eos") flag = &cmd.ignore_eos;
        else if (key == "--parallel-verify") flag = &cmd.spec.parallel_verify;
        else if (key == "--matrix-delta-verify") flag = &cmd.engine.matrix_delta_verify;
        else if (key == "--approx-target-screen") flag = &cmd.engine.approx_target_screen;
        else if (key == "--consistent-verify") flag = &cmd.engine.consistent_verify;
        else if (!serving && key == "--profile") flag = &cmd.profile;
        else if (serving && key == "--stream") flag = &cmd.stream_tokens;
        else if (serving && key == "--think-loop-guard") flag = &cmd.think_loop_guard;
        if (flag) {
            if (*flag) throw std::invalid_argument("repeated option: " + std::string(key));
            *flag = true;
            args = args.subspan(1);
            continue;
        }
        if (args.size() < 2 || std::string_view(args[1]).starts_with("--"))
            throw std::invalid_argument("missing value for " + std::string(key));
        if (key == "--weights" && files.q4m5.empty()) files.q4m5 = args[1];
        else if (key == "--ane-min-rows" && !seen_ane_min_rows) {
            seen_ane_min_rows = true;
            cmd.engine.ane_min_rows = uint_arg(args[1], "ane-min-rows");
            if (!cmd.engine.ane_min_rows) throw std::invalid_argument("--ane-min-rows must be positive");
        }
        else if (key == "--draft-screen" && cmd.engine.draft_screen.empty())
            cmd.engine.draft_screen = args[1];
        else if (key == "--draft-shortlist-prior" && cmd.engine.draft_shortlist_prior.empty())
            cmd.engine.draft_shortlist_prior = args[1];
        else if (key == "--ane-draft-context" && cmd.engine.ane_draft_context_model.empty())
            cmd.engine.ane_draft_context_model = args[1];
        else if (key == "--ane-draft-min-rows" && !seen_ane_draft_min_rows) {
            seen_ane_draft_min_rows = true;
            cmd.engine.ane_draft_min_rows = uint_arg(args[1], "ane-draft-min-rows");
            if (!cmd.engine.ane_draft_min_rows) throw std::invalid_argument("--ane-draft-min-rows must be positive");
        }
        else if (key == "--ane-ple" && cmd.engine.ane_ple_model.empty()) cmd.engine.ane_ple_model = args[1];
        else if (key == "--engram" && files.engram.empty()) files.engram = args[1];
        else if (key == "--mtp" && files.mtp_q4m5.empty()) files.mtp_q4m5 = args[1];
        else if (key == "--dflash2" && files.dflash2_q4m5.empty()) files.dflash2_q4m5 = args[1];
        else if (!serving && key == "--tokens" && cmd.tokens.empty()) cmd.tokens = token_list(args[1]);
        else if ((key == "--steps" || key == "--max-tokens") && !cmd.steps) cmd.steps = uint_arg(args[1], "step count");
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
        } else if (key == "--prompt-lookup-width" && !prompt_lookup_width) {
            prompt_lookup_width = uint_arg(args[1], "prompt-lookup-width");
            if (*prompt_lookup_width > 128 || (*prompt_lookup_width && *prompt_lookup_width < 16))
                throw std::invalid_argument("--prompt-lookup-width must be 0 or 16..128");
        } else if (key == "--min-draft-confidence" && !min_draft_confidence) {
            const auto value = float_arg(args[1], "min-draft-confidence");
            if (!(value >= 0.0f && value <= 1.0f))
                throw std::invalid_argument("--min-draft-confidence expects a value in [0, 1]");
            min_draft_confidence = value;
        } else if (key == "--shortlist" && !shortlist) {
            const auto s = uint_arg(args[1], "shortlist");
            if (s > qwen4::config::vocab_size)
                throw std::invalid_argument("invalid --shortlist: must be <= vocab_size");
            shortlist = s;
        } else if (key == "--temp" && !temp) {
            const auto t = float_arg(args[1], "temp");
            if (t < 0.0f) throw std::invalid_argument("invalid --temp: must be >= 0");
            temp = t;
        } else if (key == "--top-k" && !top_k) {
            top_k = uint_arg(args[1], "top-k");
        } else if (key == "--top-p" && !top_p) {
            const auto tp = float_arg(args[1], "top-p");
            if (tp <= 0.0f || tp > 1.0f) throw std::invalid_argument("invalid --top-p: must be in (0, 1]");
            top_p = tp;
        } else if (key == "--presence-penalty" && !presence_penalty) {
            presence_penalty = float_arg(args[1], "presence-penalty");
        } else if (key == "--repeat-penalty" && !repeat_penalty) {
            const auto rp = float_arg(args[1], "repeat-penalty");
            if (rp <= 0.0f) throw std::invalid_argument("invalid --repeat-penalty: must be > 0");
            repeat_penalty = rp;
        } else if (key == "--repeat-last-n" && !repeat_last_n) {
            repeat_last_n = uint_arg(args[1], "repeat-last-n");
        } else if (key == "--seed" && !seed) {
            seed = uint64_arg(args[1], "seed");
        } else if (serving && key == "--max-think-tokens" && !cmd.max_think_tokens) {
            cmd.max_think_tokens = uint_arg(args[1], "max-think-tokens");
        } else {
            throw std::invalid_argument("unknown or repeated option: " + std::string(key));
        }
        args = args.subspan(2);
    }
    if (serving && (files.q4m5.empty() || files.engram.empty()))
        throw std::invalid_argument("serve requires --weights and --engram");
    if (!serving && (files.q4m5.empty() || files.engram.empty() || cmd.tokens.empty()))
        throw std::invalid_argument("run requires --weights, --engram and --tokens");
    auto& spec = cmd.spec;
    spec.mode = spec_mode.value_or(!files.dflash2_q4m5.empty()
                                       ? qwen4::SpeculativeMode::dflash2
                                       : (!files.mtp_q4m5.empty() ? qwen4::SpeculativeMode::mtp
                                                                  : qwen4::SpeculativeMode::none));
    if (draft_k) spec.draft_tokens = *draft_k;
    else if (spec.mode == qwen4::SpeculativeMode::dflash2) spec.draft_tokens = 3u;
    if (shortlist) spec.shortlist_size = *shortlist;
    if (prompt_lookup_width.value_or(0)) {
        if (!spec.parallel_verify || spec.mode != qwen4::SpeculativeMode::dflash2)
            throw std::invalid_argument("--prompt-lookup-width requires --spec dflash2 --parallel-verify");
        spec.prompt_lookup_width = *prompt_lookup_width;
    }
    if (min_draft_confidence) {
        if (*min_draft_confidence > 0.0f && (!spec.parallel_verify || spec.mode != qwen4::SpeculativeMode::dflash2))
            throw std::invalid_argument("--min-draft-confidence requires --spec dflash2 --parallel-verify");
        spec.min_draft_confidence = *min_draft_confidence;
    }
    if (spec.mode == qwen4::SpeculativeMode::mtp && files.mtp_q4m5.empty())
        throw std::invalid_argument("--spec mtp requires --mtp FILE.q4m5");
    if (spec.mode == qwen4::SpeculativeMode::dflash2 && files.dflash2_q4m5.empty())
        throw std::invalid_argument("--spec dflash2 requires --dflash2 FILE.q4m5");
    if (cmd.profile && spec.mode != qwen4::SpeculativeMode::none)
        throw std::invalid_argument("--profile is only supported with --spec none");
    auto& options = cmd.engine;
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
    auto& sampling = cmd.sampling;
    if (temp) sampling.temperature = *temp;
    if (top_k) sampling.top_k = *top_k;
    if (top_p) sampling.top_p = *top_p;
    if (presence_penalty) sampling.presence_penalty = *presence_penalty;
    if (repeat_penalty) sampling.repeat_penalty = *repeat_penalty;
    if (repeat_last_n) sampling.repeat_last_n = *repeat_last_n;
    if (seed) sampling.seed = *seed;

    return cmd;
}

int run(std::span<char*> args) {
    const auto cmd = parse_generation_options(args, false);
    const auto n = cmd.steps.value_or(cmd.profile ? 2 : 1);
    if (cmd.profile && n < 2) throw std::invalid_argument("--profile needs at least two generated tokens");
    if (cmd.tokens.size() > cmd.engine.max_context_tokens ||
        (n && n - 1 > cmd.engine.max_context_tokens - cmd.tokens.size()))
        throw std::invalid_argument("requested prompt and generation exceed the CLI context limit");
    qwen4::Qwen4Engine engine(cmd.engine);
    using Clock = std::chrono::steady_clock;
    const auto load_start = Clock::now();
    engine.load_checkpoint(cmd.files);
    engine.set_sampling(cmd.sampling);
    const auto load_ms = std::chrono::duration<double, std::milli>(Clock::now() - load_start).count();
    std::cerr << std::fixed << std::setprecision(3) << "Load checkpoint: " << load_ms << " ms,";
    qwen4::print_run_memory_stats(engine, std::cerr);
    std::cerr << '\n';

    const auto tps = [](std::size_t count, double ms) { return ms > 0.0 ? 1000.0 * count / ms : 0.0; };
    auto result = engine.prefill(cmd.tokens);
    std::cerr << "Prefill " << cmd.tokens.size() << " tokens: wall_ms=" << result.wall_ms << " gpu_ms=";
    if (result.gpu_ms) std::cerr << *result.gpu_ms;
    else std::cerr << "n/a";
    std::cerr << " prefill_tps=" << tps(cmd.tokens.size(), result.wall_ms) << '\n';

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

    if (cmd.spec.mode == qwen4::SpeculativeMode::none) {
        for (std::uint32_t i = 0; i < n; ++i) {
            if (i) std::cout << ',';
            std::cout << result.greedy_token << std::flush;
            if ((!cmd.ignore_eos && is_stop_token(result.greedy_token)) || i + 1 == n) break;
            const auto next = result.greedy_token;
            result = qwen4::decode_greedy(engine, next);
            ++decoded;
            decode_wall += result.wall_ms;
            if (result.gpu_ms) decode_gpu += *result.gpu_ms;
            else gpu_timed = false;
            engram_stall += result.stats.engram_stall_ms;
            if (cmd.profile && decoded == 1) {
                // Replay the same token at the same context, without charging the
                // deliberately split submissions to the measured decode rate.
                (void)engine.prefill(cmd.tokens);
                qwen4::run_profile(engine, next, result, std::cerr);
            }
        }
    } else if (n > 0) {
        std::cout << result.greedy_token << std::flush;
        std::uint32_t emitted = 1;
        qwen4::TokenId cur_tok = result.greedy_token;
        if ((cmd.ignore_eos || !is_stop_token(cur_tok)) && emitted < n) {
            while (emitted < n) {
                const std::uint32_t remaining = n - emitted;
                auto step_spec = cmd.spec;
                step_spec.prompt_lookup_width = std::min(step_spec.prompt_lookup_width, remaining);
                if (remaining == 1) {
                    step_spec.mode = qwen4::SpeculativeMode::none;
                    step_spec.draft_tokens = 0;
                    step_spec.min_draft_confidence = 0.0f;
                } else {
                    step_spec.draft_tokens = std::min(cmd.spec.draft_tokens, remaining - 1);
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
                    if ((!cmd.ignore_eos && is_stop_token(tok)) || emitted >= n) {
                        stopped = true;
                        break;
                    }
                }
                if (stopped) break;
            }
        }
    }
    std::cout << '\n';
    if (cmd.profile && !decoded) std::cerr << "Profile skipped: prefill emitted EOS (use --ignore-eos to continue).\n";
    if (cmd.spec.mode != qwen4::SpeculativeMode::none) {
        const char* mode_str = cmd.spec.mode == qwen4::SpeculativeMode::dflash2 ? "dflash2"
                             : cmd.spec.mode == qwen4::SpeculativeMode::mtp ? "mtp" : "ngram";
        const double accept_rate = spec_drafts ? (100.0 * spec_accepted / spec_drafts) : 0.0;
        const double avg_toks = spec_cycles ? (static_cast<double>(decoded) / spec_cycles) : 0.0;
        std::cerr << "spec=" << mode_str
                  << " verifier=" << (cmd.spec.parallel_verify ? "parallel" : "greedy")
                  << " draft_k=" << cmd.spec.draft_tokens
                  << " shortlist=" << cmd.spec.shortlist_size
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
    if (engine.ane_draft_rows()) std::cerr << "Neural Engine DFlash2 context rows: " << engine.ane_draft_rows() << '\n';
    if (engine.ane_ple_rows()) std::cerr << "Neural Engine Engram rows: " << engine.ane_ple_rows() << '\n';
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
    const auto cmd = parse_generation_options(args, true);
    const auto def_n = cmd.steps.value_or(512);
    qwen4::Qwen4Engine engine(cmd.engine);
    using Clock = std::chrono::steady_clock;
    const auto load_start = Clock::now();
    engine.load_checkpoint(cmd.files);
    engine.set_sampling(cmd.sampling);
    const auto load_ms = std::chrono::duration<double, std::milli>(Clock::now() - load_start).count();
    std::cerr << std::fixed << std::setprecision(3) << "Load checkpoint: " << load_ms << " ms,";
    qwen4::print_run_memory_stats(engine, std::cerr);
    std::cerr << '\n' << std::flush;

    // Pre-warm shaders & reusable batches with a tiny 2-token warmup so first prompt has 0 jitter.
    if (cmd.engine.max_context_tokens > 2) {
        const std::array<qwen4::TokenId, 2> warm_toks{248045u, 846u};
        const auto r = engine.prefill(warm_toks);
        if (cmd.spec.mode != qwen4::SpeculativeMode::none) {
            (void)engine.decode_speculative_step(r.greedy_token, cmd.spec);
        } else {
            (void)qwen4::decode_greedy(engine, r.greedy_token);
        }
        engine.reset_sequence();
    }

    const char* control = std::getenv("QWEN4_SERVE_CANCEL_FD");
    const int cancel_fd = control ? static_cast<int>(uint_arg(control, "cancel fd")) : -1;
    std::cout << (cancel_fd >= 0 ? "READY CANCEL\n" : "READY\n") << std::flush;

    constexpr qwen4::TokenId im_end_token_id = 248046;
    const auto is_stop_token = [](qwen4::TokenId id) {
        return id == qwen4::config::eos_token_id || id == im_end_token_id;
    };
    const auto tps = [](std::size_t count, double ms) { return ms > 0.0 ? 1000.0 * count / ms : 0.0; };

    std::vector<qwen4::TokenId> conversation_tokens;
    constexpr std::uint32_t recovery_slot = 2;
    std::size_t recovery_source_length = 0;
    std::size_t guarded_prompt_length = 0;
    auto request_sampling = cmd.sampling;
#ifdef QWEN4_HOST_TIMING
    // In paired diagnostics only, alternate AB then BA with a fresh prompt
    // per request. Export actual reuse too, so a headroom fallback is visible.
    const bool compare_prefill = std::getenv("QWEN4_PROFILE_PAIR_PREFILL");
    if (compare_prefill && std::getenv("QWEN4_PROFILE_PAIR_KERNELS"))
        throw std::runtime_error("Select a single paired diagnostic");
    const bool compare_kernels = std::getenv("QWEN4_PROFILE_PAIR_KERNELS");
    unsigned prefill_request = 0;
#endif
    qwen4::ThinkLoopGuard guard{cmd.think_loop_guard, cmd.max_think_tokens.value_or(0u)};
    std::string line;
    bool retry_without_parking = false;
    while (retry_without_parking || std::getline(std::cin, line)) {
        const bool allow_parking = !std::exchange(retry_without_parking, false);
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
        if (line.empty()) continue;
        if (line == "QUIT" || line == "EXIT") break;
        if (line.starts_with("SAMPLE ")) {
            try {
                auto opts = parse_sample_command(std::string_view(line).substr(7), cmd.sampling.repeat_last_n);
                opts.validate();
                request_sampling = opts;
            } catch (const std::exception& e) {
                std::cout << "ERROR " << e.what() << '\n' << std::flush;
            }
            continue;
        }
        bool using_conversation = false;
        bool filling = false;
        bool short_request = false;
        bool response_started = false;
        try {
#ifdef QWEN4_HOST_TIMING
            const bool candidate = (++prefill_request & 2u) != 0;
            qwen4::host_timing::new_kernels = !compare_kernels || candidate;
            qwen4::host_timing::force_cold_prefill = compare_kernels || (compare_prefill && !candidate);
            qwen4::host_timing::reused_verifier = false;
#endif
            const auto previous_draft_rows = engine.ane_draft_rows();
            const auto previous_ane_rows = engine.ane_ple_rows();
            std::uint32_t n = def_n;
            std::string_view sv(line);
            qwen4::ServeCancellation cancel{cancel_fd, 0};
            if (sv.starts_with("REQUEST ")) {
                sv.remove_prefix(8);
                const auto end = sv.find(' ');
                if (end == sv.npos || cancel_fd < 0) throw std::invalid_argument("invalid cancellable request");
                const auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + end, cancel.request);
                if (ec != std::errc{} || ptr != sv.data() + end || !cancel.request)
                    throw std::invalid_argument("invalid request ID");
                sv.remove_prefix(end + 1);
                cancel.check();  // A disconnect can precede native admission.
            }
            // A retry can lower the prefill limit without resizing this worker
            // or carrying the override into the following request.
            auto chunk_size = cmd.engine.prefill_chunk_tokens;
            if (sv.starts_with("PREFILL ")) {
                sv.remove_prefix(8);
                const auto end = sv.find(' ');
                if (end == sv.npos) throw std::invalid_argument("missing prefill request");
                const auto limit = uint_arg(sv.substr(0, end), "request prefill chunk");
                if (!limit || limit > chunk_size) throw std::invalid_argument("invalid request prefill chunk");
                chunk_size = limit;
                sv.remove_prefix(end + 1);
            }
            const auto sp = sv.find(' ');
            if (sp != sv.npos) {
                n = uint_arg(sv.substr(0, sp), "max tokens");
                sv.remove_prefix(sp + 1);
                while (!sv.empty() && sv.front() == ' ') sv.remove_prefix(1);
            }
            const auto tokens = token_list(sv);
#ifdef QWEN4_DRAFT_COLLECTOR
            draft_distill::Request capture(tokens, n, request_sampling.seed);
#endif
            if (tokens.size() > cmd.engine.max_context_tokens)
                throw std::invalid_argument("prompt exceeds max_context_tokens");
            // Prefill already predicts the first output, even at full capacity.
            n = std::min<std::uint32_t>(n, cmd.engine.max_context_tokens - static_cast<std::uint32_t>(tokens.size()) + 1);
            const auto guarded_length = std::exchange(guarded_prompt_length, 0);
            std::size_t prefill_new = tokens.size();
            qwen4::DecodeResult result{};
            const auto slots = static_cast<std::uint32_t>(tokens.size()) + (n ? n - 1 : 0);
            // A much shorter prompt cannot extend the active conversation. Isolate it before
            // even trying a shared system prefix, since restoring that prefix rewinds live KV.
            short_request = allow_parking && conversation_tokens.size() >= 16384 && tokens.size() <= 2048;
            const auto parked = engine.try_short_context(short_request ? slots : 0);
            short_request = static_cast<bool>(parked);
            std::vector<qwen4::TokenId> short_tokens;
            auto& cached_tokens = parked ? short_tokens : conversation_tokens;
            std::size_t assistant_start = 0;
            if (!parked && n >= 32 && tokens.size() >= 8192 && cmd.files.mtp_q4m5.empty() &&
                (guard.enabled || guard.max_think_tokens > 0)) {
                const auto marker = std::find(tokens.rbegin(), tokens.rend(), qwen4::ThinkLoopGuard::im_start_token_id);
                if (marker != tokens.rend() &&
                    std::find(marker.base(), tokens.end(), qwen4::ThinkLoopGuard::think_end_token_id) == tokens.end())
                    assistant_start = static_cast<std::size_t>(marker.base() - tokens.begin() - 1);
            }
            const auto after_chunk = [&](std::size_t position) {
                cancel.check();
                // Use an existing boundary before the assistant header. The retry
                // changes that header but shares the preceding conversation.
                if (assistant_start && position && position <= assistant_start &&
                    assistant_start - position < chunk_size) {
                    recovery_source_length = 0;
                    try {
                        engine.save_prefix_checkpoint(recovery_slot);
                        recovery_source_length = tokens.size();
                    } catch (const std::bad_alloc&) {
                        // Recovery can still use the system checkpoint.
                    }
                    assistant_start = 0;
                }
            };
            using_conversation = !parked;
            engine.set_sampling(request_sampling);
            filling = true;
            if (!cached_tokens.empty() && tokens.size() > cached_tokens.size() &&
                std::equal(cached_tokens.begin(), cached_tokens.end(), tokens.begin())) {
                const auto delta = std::span(tokens).subspan(cached_tokens.size());
                prefill_new = delta.size();
                if (delta.size() <= chunk_size && assistant_start)
                    after_chunk(cached_tokens.size());
                result = engine.prefill_continue(delta, after_chunk, chunk_size);
                cached_tokens.insert(cached_tokens.end(), delta.begin(), delta.end());
                if (!parked && tokens.size() >= 256) engine.save_prefix_checkpoint(1, result.logits);
            } else {
                // Prefer the full prompt, then the guard prefix on a compatible
                // retry, then the system and tools. A shorter retry could need
                // DFlash2 rows skipped by the original prefill.
                std::size_t restored = engine.restore_prefix_checkpoint(tokens, 1, &result.greedy_token);
                if (!restored && !parked && guarded_length && recovery_source_length &&
                    tokens.size() >= std::max(guarded_length, recovery_source_length)) {
                    restored = engine.restore_prefix_checkpoint(tokens, recovery_slot);
                }
                if (!restored) restored = engine.restore_prefix_checkpoint(tokens, 0);
                if (restored) {
                    const auto delta = std::span(tokens).subspan(restored);
                    prefill_new = delta.size();
                    cached_tokens = tokens;
                    if (!delta.empty()) {
                        if (delta.size() <= chunk_size && assistant_start)
                            after_chunk(restored);
                        result = engine.prefill_continue(delta, after_chunk, chunk_size);
                        if (!parked && tokens.size() >= 256) engine.save_prefix_checkpoint(1, result.logits);
                    }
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
                        auto r0 = engine.prefill(std::span(tokens).first(sys_end), after_chunk, chunk_size);
                        if (!parked) engine.save_prefix_checkpoint(0);
                        cancel.check();
                        // Only the prediction at the end of the entire prompt belongs to this request.
                        if (request_sampling.seed) engine.set_sampling(request_sampling);
                        if (tokens.size() - sys_end <= chunk_size && assistant_start)
                            after_chunk(sys_end);
                        result = engine.prefill_continue(std::span(tokens).subspan(sys_end), after_chunk, chunk_size);
                        result.wall_ms += r0.wall_ms;
                        if (r0.gpu_ms && result.gpu_ms) *result.gpu_ms += *r0.gpu_ms;
                        else result.gpu_ms.reset();
                    } else {
                        result = engine.prefill(tokens, after_chunk, chunk_size);
                    }
                    cached_tokens = tokens;
                    if (!parked && tokens.size() >= 256) engine.save_prefix_checkpoint(1, result.logits);
                }
            }
            filling = false;
            cancel.check();
            const double prefill_wall_ms = result.wall_ms;
            std::vector<qwen4::TokenId> out_ids;
            out_ids.reserve(n);
            std::uint32_t decoded = 0, spec_cycles = 0, spec_drafts = 0, spec_accepted = 0;
#ifdef QWEN4_HOST_TIMING
            qwen4::host_timing::request = {};
#endif
            double decode_wall = 0.0, decode_gpu = 0.0, engram_stall = 0.0;
            bool gpu_timed = true;
            const bool check_guard = guard.enabled || guard.max_think_tokens > 0;
            guard.reset(tokens, n);
            response_started = cmd.stream_tokens && n != 0;
            if (cmd.spec.mode == qwen4::SpeculativeMode::none) {
                for (std::uint32_t i = 0; i < n; ++i) {
                    out_ids.push_back(result.greedy_token);
                    if (cmd.stream_tokens) std::cout << "TOK " << result.greedy_token << '\n' << std::flush;
                    if (check_guard) guard.observe(result.greedy_token);
                    if ((!cmd.ignore_eos && is_stop_token(result.greedy_token)) || guard.triggered || i + 1 == n) break;
                    const auto committed_tok = result.greedy_token;
                    cancel.check();
                    result = qwen4::decode_greedy(engine, committed_tok);
                    cached_tokens.push_back(committed_tok);
                    ++decoded;
                    decode_wall += result.wall_ms;
                    if (result.gpu_ms) decode_gpu += *result.gpu_ms;
                    else gpu_timed = false;
                    engram_stall += result.stats.engram_stall_ms;
                }
            } else if (n > 0) {
                out_ids.push_back(result.greedy_token);
                if (cmd.stream_tokens) std::cout << "TOK " << result.greedy_token << '\n' << std::flush;
                if (check_guard) guard.observe(result.greedy_token);
                qwen4::TokenId cur_tok = result.greedy_token;
                if ((cmd.ignore_eos || !is_stop_token(cur_tok)) && !guard.triggered && out_ids.size() < n) {
                    while (out_ids.size() < n) {
                        cancel.check();
                        const auto remaining = static_cast<std::uint32_t>(n - out_ids.size());
                        auto step_spec = cmd.spec;
                        step_spec.prompt_lookup_width = std::min(step_spec.prompt_lookup_width, remaining);
                        if (remaining == 1) {
                            step_spec.mode = qwen4::SpeculativeMode::none;
                            step_spec.draft_tokens = 0;
                            step_spec.min_draft_confidence = 0.0f;
                        } else {
                            step_spec.draft_tokens = std::min(cmd.spec.draft_tokens, remaining - 1);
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
                        const auto batch_start = out_ids.size();
                        for (const auto tok : step.tokens) {
                            out_ids.push_back(tok);
                            ++decoded;
                            cur_tok = tok;
                            if (check_guard) guard.observe(tok);
                            if ((!cmd.ignore_eos && is_stop_token(tok)) || guard.triggered || out_ids.size() >= n) {
                                stopped = true;
                                break;
                            }
                        }
                        if (cmd.stream_tokens && out_ids.size() > batch_start) {
                            std::cout << "TOK ";
                            for (std::size_t j = batch_start; j < out_ids.size(); ++j) {
                                if (j != batch_start) std::cout << ',';
                                std::cout << out_ids[j];
                            }
                            std::cout << '\n' << std::flush;
                        }
                        if (stopped) break;
                    }
                }
            }
            response_started = true;
            if (!cmd.stream_tokens) {
                std::cout << "TOKENS ";
                for (std::size_t i = 0; i < out_ids.size(); ++i) {
                    if (i) std::cout << ',';
                    std::cout << out_ids[i];
                }
                std::cout << '\n';
            } else {
                std::cout << "DONE\n";
            }
            if (guard.triggered && !parked) guarded_prompt_length = tokens.size();
            const double accept_rate = spec_drafts ? (100.0 * spec_accepted / spec_drafts) : 0.0;
            const double avg_toks = spec_cycles ? (static_cast<double>(decoded) / spec_cycles) : 1.0;
            std::cout << "STATS" << std::fixed << std::setprecision(2)
                      << " prefill_new=" << prefill_new
                      << " context_parked=" << (parked ? 1 : 0)
                      << " prefill_tps=" << tps(prefill_new, prefill_wall_ms)
                      << " decode_wall_tps=" << tps(decoded, decode_wall)
                      << " decode_gpu_tps=" << (gpu_timed && (!decoded || decode_gpu > 0.0) ? tps(decoded, decode_gpu) : 0.0)
                      << " accept_rate=" << accept_rate
                      << " avg_toks=" << avg_toks
                      << " decoded=" << decoded
#ifdef QWEN4_HOST_TIMING
                      << " cycles=" << spec_cycles << " proposed=" << spec_drafts << " accepted=" << spec_accepted
#endif
                      << " wall_ms=" << decode_wall
                      << " engram_stall_ms=" << engram_stall
                      << " ane_draft_rows=" << (engine.ane_draft_rows() - previous_draft_rows)
                      << " ane_ple_rows=" << (engine.ane_ple_rows() - previous_ane_rows)
#ifdef QWEN4_HOST_TIMING
                      << " pair_trial=" << qwen4::host_timing::new_kernels
                      << " verifier_reused=" << qwen4::host_timing::reused_verifier
                      << " metal_end_mib=" << qwen4::current_metal_allocated_mb()
                      << qwen4::host_timing::request
#endif
                      << " loop_break=" << (guard.triggered ? 1 : 0) << '\n' << std::flush;
        } catch (const qwen4::ServeRequestCancelled&) {
            // A partial long prefill may have skipped old draft KV. Only completed
            // prefixes are reusable. Parked contexts restore themselves on unwind.
            if (using_conversation && filling) conversation_tokens.clear();
            std::cout << "CANCELLED\n" << std::flush;
        } catch (const std::exception& e) {
            if (short_request && !response_started &&
                (dynamic_cast<const std::bad_alloc*>(&e) || dynamic_cast<const qwen4::metal4::BufferAllocationError*>(&e))) {
                // The guard has already restored the original sequence. Retry the same input once
                // with the usual single-sequence policy before writing any tokens to the client.
                retry_without_parking = true;
                continue;
            }
            if (using_conversation) conversation_tokens.clear();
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
