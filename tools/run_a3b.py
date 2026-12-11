#!/usr/bin/env python3
"""Run a one-turn Qwen4 A3B chat prompt with the native engine."""

import argparse
from collections import deque
from functools import lru_cache
import heapq
import json
from pathlib import Path
import re
import subprocess
import sys
import unicodedata


ROOT = Path(__file__).resolve().parents[1]
MLX_4BIT = ROOT / "models/Qwen4-35B-A3B-4bit-text"
MLX_3BIT = ROOT / "models/Qwen4-35B-A3B-3bit-text"
DEFAULT_WEIGHTS_HYBRID = ROOT / "models/qwen4_a3b_hybrid_q3e.q4m5"
DEFAULT_WEIGHTS_V2 = ROOT / "models/qwen4_a3b_4bit_v2.q4m5"
DEFAULT_ENGRAM_V2 = ROOT / "models/qwen4_a3b_4bit_v2.engram"
DEFAULT_WEIGHTS_V1 = ROOT / "models/qwen4_a3b_4bit.q4m5"
DEFAULT_ENGRAM_V1 = ROOT / "models/qwen4_a3b_4bit.engram"
DEFAULT_MTP_4BIT = ROOT / "models/qwen4_a3b_4bit_mtp.q4m5"
DEFAULT_MTP_Q2E = ROOT / "models/qwen4_a3b_4bit_mtp_q2e.q4m5"
DEFAULT_DFLASH2_F16 = ROOT / "models/qwen4_a3b_dflash2_f16.q4m5"
DEFAULT_DFLASH2_Q4 = ROOT / "models/qwen4_a3b_dflash2_q4.q4m5"
CONTRACTION = re.compile(r"'(?:s|t|re|ve|m|ll|d)", re.IGNORECASE)
# The checkpoint's Split expression specialized to ASCII, where L is A-Z/a-z,
# M is empty and N is 0-9. re.ASCII gives the same whitespace set as the model.
ASCII_PIECES = re.compile(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\nA-Za-z0-9]?[A-Za-z]+|[0-9]"
    r"| ?[^\sA-Za-z0-9]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+", re.ASCII
)
ENGINE_RATES = re.compile(r"\b(prefill_tps|decode_wall_tps|decode_gpu_tps)=([0-9]+(?:\.[0-9]+)?|n/a)(?=\s|$)")


def default_mlx_dir():
    return MLX_4BIT if (MLX_4BIT / "tokenizer.json").is_file() else MLX_3BIT


def default_weights_path():
    return DEFAULT_WEIGHTS_V2 if DEFAULT_WEIGHTS_V2.is_file() else DEFAULT_WEIGHTS_V1


def default_engram_path():
    return DEFAULT_ENGRAM_V2 if DEFAULT_ENGRAM_V2.is_file() else DEFAULT_ENGRAM_V1


def byte_alphabet():
    """GPT-2 byte-to-Unicode alphabet (bijective and space-free)."""
    visible = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    extra = iter(range(256, 512))
    return [chr(b if b in visible else next(extra)) for b in range(256)]


def pretokenize(text):
    """Match the Qwen Split regex's alternatives in order, using Unicode categories."""
    if text.isascii():
        yield from (match[0] for match in ASCII_PIECES.finditer(text))
        return
    categories = [unicodedata.category(c)[0] for c in text]
    # Rust/Unicode \s does not include the extra C0 separators in str.isspace().
    spaces = [c.isspace() and not "\x1c" <= c <= "\x1f" for c in text]
    n = len(text)

    def symbol(i):
        return not spaces[i] and categories[i] not in "LMN"

    i = 0
    while i < n:
        start = i
        if text[i] == "'" and (match := CONTRACTION.match(text, i)):
            i = match.end()
        elif categories[i] in "LM" or (
            i + 1 < n and text[i] not in "\r\n" and categories[i] not in "LN"
            and categories[i + 1] in "LM"
        ):
            i += 1
            while i < n and categories[i] in "LM":
                i += 1
        elif categories[i] == "N":
            i += 1
        elif symbol(i) or (text[i] == " " and i + 1 < n and symbol(i + 1)):
            if text[i] == " ":
                i += 1
            while i < n and symbol(i):
                i += 1
            while i < n and text[i] in "\r\n":
                i += 1
        else:
            last_newline = None
            while i < n and spaces[i]:
                if text[i] in "\r\n":
                    last_newline = i
                i += 1
            if last_newline is not None:
                i = last_newline + 1
            elif i < n and i - start > 1:
                # \s+(?!\S) backtracks one character before a non-space.
                i -= 1
        yield text[start:i]


class QwenTokenizer:
    def __init__(self, path):
        with open(path, encoding="utf-8") as fp:
            data = json.load(fp)
        model = data["model"]
        if model["type"] != "BPE" or data["normalizer"] is not None:
            raise ValueError("expected the Qwen byte-level BPE tokenizer")
        self.vocab = model["vocab"]
        self.ranks = {
            tuple(merge.split(" ") if isinstance(merge, str) else merge): rank
            for rank, merge in enumerate(model["merges"])
        }
        self.ignore_merges = model.get("ignore_merges", False)
        self.inverse = {index: token for token, index in self.vocab.items()}
        self.added = {}
        self.special_ids = set()
        for token in data["added_tokens"]:
            text, index = token["content"], token["id"]
            if any(token.get(flag) for flag in ("single_word", "lstrip", "rstrip")):
                raise ValueError(f"unsupported added-token matching flags: {text!r}")
            self.added[text] = index
            self.inverse[index] = text
            if token["special"]:
                self.special_ids.add(index)
        self.added_pattern = re.compile("(" + "|".join(
            map(re.escape, sorted(self.added, key=len, reverse=True))
        ) + ")")
        self.byte_chars = byte_alphabet()
        self.char_bytes = {ch: b for b, ch in enumerate(self.byte_chars)}
        self._common_word_ids = lru_cache(maxsize=8192)(self._encode_word)

    def bpe(self, text):
        if self.ignore_merges and text in self.vocab:
            return [self.vocab[text]]
        symbols = list(text)
        n = len(symbols)
        prev = list(range(-1, n - 1))
        following = list(range(1, n + 1))
        heap = []

        def offer(left):
            if left < 0 or following[left] == n:
                return
            right = following[left]
            rank = self.ranks.get((symbols[left], symbols[right]))
            if rank is not None:
                heapq.heappush(heap, (rank, left, right))

        for left in range(n - 1):
            offer(left)
        while heap:
            rank, left, right = heapq.heappop(heap)
            if following[left] != right or self.ranks.get((symbols[left], symbols[right])) != rank:
                continue  # The pair was invalidated by an earlier merge.
            symbols[left] += symbols[right]
            following[left], following[right] = following[right], n
            if following[left] != n:
                prev[following[left]] = left
            offer(prev[left])
            offer(left)
        ids = []
        i = 0
        while i < n:
            ids.append(self.vocab[symbols[i]])
            i = following[i]
        return ids

    def _encode_word(self, word):
        encoded = "".join(self.byte_chars[b] for b in word.encode("utf-8"))
        return self.bpe(encoded)

    def encode(self, text):
        ids = []
        for part in self.added_pattern.split(text):
            if part in self.added:
                ids.append(self.added[part])
            else:
                for word in pretokenize(part):
                    # Bound both the number and size of cached tokenizer pieces.
                    ids.extend(self._common_word_ids(word) if len(word) <= 64 else self._encode_word(word))
        return ids

    def token_bytes(self, index):
        token = self.inverse.get(index)
        if token is None:
            raise ValueError(f"token ID {index} is not in tokenizer.json")
        if token in self.added:
            return token.encode("utf-8")
        try:
            return bytes(self.char_bytes[ch] for ch in token)
        except KeyError:
            return token.encode("utf-8")

    def decode(self, ids, skip_special=False):
        decoded = bytearray()
        for index in ids:
            if not skip_special or index not in self.special_ids:
                decoded.extend(self.token_bytes(index))
        return decoded.decode("utf-8", errors="replace")


def chat_prompt(prompt):
    return f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"


def run_engine(args, prompt_ids):
    cmd = [str(args.engine), "generate", "--weights", str(args.weights), "--engram", str(args.engram),
           "--tokens", ",".join(map(str, prompt_ids)), "--steps", str(args.steps)]
    if args.max_context is not None:
        cmd.extend(["--max-context", str(args.max_context)])
    if args.kv_cache is not None:
        cmd.extend(["--kv-cache", str(args.kv_cache)])
    if args.prefill_chunk is not None:
        cmd.extend(["--prefill-chunk", str(args.prefill_chunk)])
    if args.mtp is not None:
        cmd.extend(["--mtp", str(args.mtp)])
    if args.dflash2 is not None:
        cmd.extend(["--dflash2", str(args.dflash2)])
    if args.spec is not None:
        cmd.extend(["--spec", str(args.spec)])
    if args.draft_k is not None:
        cmd.extend(["--draft-k", str(args.draft_k)])
    if args.draft_shortlist_prior:
        cmd.extend(["--draft-shortlist-prior", str(args.draft_shortlist_prior.resolve())])
    if args.ane_draft_context:
        cmd.extend(["--ane-draft-context", str(args.ane_draft_context), "--ane-draft-min-rows", str(args.ane_draft_min_rows)])
    if args.ane_ple:
        cmd.extend(["--ane-ple", str(args.ane_ple), "--ane-min-rows", str(args.ane_min_rows)])
    if args.prompt_lookup_width:
        cmd.extend(["--prompt-lookup-width", str(args.prompt_lookup_width)])
    if args.min_draft_confidence:
        cmd.extend(["--min-draft-confidence", str(args.min_draft_confidence)])
    if args.draft_screen:
        cmd.extend(["--draft-screen", str(args.draft_screen.resolve())])
    if args.consistent_verify:
        cmd.append("--consistent-verify")
    if args.matrix_delta_verify:
        cmd.append("--matrix-delta-verify")
    if args.parallel_verify:
        cmd.append("--parallel-verify")
    if args.shortlist is not None:
        cmd.extend(["--shortlist", str(args.shortlist)])
    if args.temp is not None:
        cmd.extend(["--temp", str(args.temp)])
    if args.top_k is not None:
        cmd.extend(["--top-k", str(args.top_k)])
    if args.top_p is not None:
        cmd.extend(["--top-p", str(args.top_p)])
    if args.presence_penalty is not None:
        cmd.extend(["--presence-penalty", str(args.presence_penalty)])
    if args.repeat_penalty is not None:
        cmd.extend(["--repeat-penalty", str(args.repeat_penalty)])
    if args.repeat_last_n is not None:
        cmd.extend(["--repeat-last-n", str(args.repeat_last_n)])
    if args.seed is not None:
        cmd.extend(["--seed", str(args.seed)])
    if args.ignore_eos:
        cmd.append("--ignore-eos")
    if args.profile:
        cmd.append("--profile")
    proc = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace")
    rates = dict(ENGINE_RATES.findall(proc.stderr))
    if args.profile or proc.returncode:
        sys.stderr.write(proc.stderr)
    else:
        for line in proc.stderr.splitlines():
            if not ENGINE_RATES.search(line):
                print(line, file=sys.stderr)
    if proc.returncode:
        raise ValueError(f"qwen4_m5 exited with status {proc.returncode}")
    output = proc.stdout.strip()
    if not re.fullmatch(r"[0-9]+(?:,[0-9]+)*", output):
        raise ValueError("expected comma-separated output IDs from qwen4_m5")
    return [int(token) for token in output.split(",")], rates


def format_rate(rates, key):
    value = rates.get(key, "n/a")
    return value if value == "n/a" else f"{float(value):.2f} tok/s"


def run_chat(args, tokenizer):
    dflash2_path = args.dflash2
    if dflash2_path is None and args.mtp is None and args.spec in (None, "dflash2"):
        if DEFAULT_DFLASH2_Q4.is_file():
            dflash2_path = DEFAULT_DFLASH2_Q4
        elif DEFAULT_DFLASH2_F16.is_file():
            dflash2_path = DEFAULT_DFLASH2_F16
    mtp_path = args.mtp if args.mtp is not None else (
        None if dflash2_path is not None else (DEFAULT_MTP_Q2E if DEFAULT_MTP_Q2E.is_file() else None)
    )
    if args.spec is not None:
        spec_mode = args.spec
    elif dflash2_path is not None:
        spec_mode = "dflash2"
    elif mtp_path is not None:
        spec_mode = "mtp"
    else:
        spec_mode = "none"
    draft_k = args.draft_k if args.draft_k is not None else (3 if spec_mode == "dflash2" else 2)
    max_ctx = args.max_context if args.max_context is not None else 2048
    cmd = [str(args.engine), "serve", "--weights", str(args.weights), "--engram", str(args.engram),
           "--steps", str(args.steps), "--max-context", str(max_ctx), "--spec", spec_mode]
    if args.kv_cache is not None:
        cmd.extend(["--kv-cache", str(args.kv_cache)])
    if args.prefill_chunk is not None:
        cmd.extend(["--prefill-chunk", str(args.prefill_chunk)])
    if dflash2_path is not None and spec_mode == "dflash2":
        cmd.extend(["--dflash2", str(dflash2_path), "--draft-k", str(draft_k)])
    elif mtp_path is not None and spec_mode == "mtp":
        cmd.extend(["--mtp", str(mtp_path), "--draft-k", str(draft_k)])
    elif spec_mode == "ngram":
        cmd.extend(["--draft-k", str(draft_k)])
    if args.draft_shortlist_prior:
        cmd.extend(["--draft-shortlist-prior", str(args.draft_shortlist_prior.resolve())])
    if args.ane_draft_context:
        cmd.extend(["--ane-draft-context", str(args.ane_draft_context), "--ane-draft-min-rows", str(args.ane_draft_min_rows)])
    if args.ane_ple:
        cmd.extend(["--ane-ple", str(args.ane_ple), "--ane-min-rows", str(args.ane_min_rows)])
    if args.prompt_lookup_width:
        cmd.extend(["--prompt-lookup-width", str(args.prompt_lookup_width)])
    if args.min_draft_confidence:
        cmd.extend(["--min-draft-confidence", str(args.min_draft_confidence)])
    if args.draft_screen:
        cmd.extend(["--draft-screen", str(args.draft_screen.resolve())])
    if args.consistent_verify:
        cmd.append("--consistent-verify")
    if args.matrix_delta_verify:
        cmd.append("--matrix-delta-verify")
    if args.parallel_verify:
        cmd.append("--parallel-verify")
    if args.shortlist is not None:
        cmd.extend(["--shortlist", str(args.shortlist)])
    if args.temp is not None:
        cmd.extend(["--temp", str(args.temp)])
    if args.top_k is not None:
        cmd.extend(["--top-k", str(args.top_k)])
    if args.top_p is not None:
        cmd.extend(["--top-p", str(args.top_p)])
    if args.presence_penalty is not None:
        cmd.extend(["--presence-penalty", str(args.presence_penalty)])
    if args.repeat_penalty is not None:
        cmd.extend(["--repeat-penalty", str(args.repeat_penalty)])
    if args.repeat_last_n is not None:
        cmd.extend(["--repeat-last-n", str(args.repeat_last_n)])
    if args.seed is not None:
        cmd.extend(["--seed", str(args.seed)])
    if args.ignore_eos:
        cmd.append("--ignore-eos")

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
    ready = proc.stdout.readline().strip()
    if ready != "READY":
        proc.kill()
        raise ValueError(f"qwen4_m5 serve failed to start (got {ready!r})")

    stop_ids = {tokenizer.added["<|im_end|>"], tokenizer.added["<|endoftext|>"]}
    history = deque()
    history_tokens = 0
    assistant_prefix = tokenizer.encode("<|im_start|>assistant\n")
    turn_end = tokenizer.encode("<|im_end|>\n")
    print("A3B_READY", flush=True)
    interactive = sys.stdin.isatty()
    try:
        while True:
            if interactive:
                sys.stdout.write("\nYou> ")
                sys.stdout.flush()
            line = sys.stdin.readline()
            if not line:
                break
            prompt = line.strip()
            if not prompt:
                continue
            if prompt in ("/quit", "/exit"):
                break
            if prompt == "/reset":
                history.clear()
                history_tokens = 0
                print("[history cleared]", flush=True)
                continue
            current = tokenizer.encode(chat_prompt(prompt))
            if len(current) > max_ctx:
                print(f"ERROR prompt needs {len(current)} tokens with --max-context {max_ctx}",
                      file=sys.stderr, flush=True)
                continue
            limit = max_ctx - min(args.steps - 1, 16)
            while history and history_tokens + len(current) > limit:
                history_tokens -= len(history.popleft())
            prompt_ids = [token for exchange in history for token in exchange]
            prompt_ids.extend(current)
            proc.stdin.write(f"{args.steps} {','.join(map(str, prompt_ids))}\n")
            proc.stdin.flush()
            tok_line = proc.stdout.readline().strip()
            if tok_line.startswith("ERROR "):
                print(tok_line, file=sys.stderr, flush=True)
                continue
            if not tok_line.startswith("TOKENS "):
                raise ValueError(f"unexpected serve output: {tok_line!r}")
            stats_line = proc.stdout.readline().strip()
            raw_ids = tok_line[7:].strip()
            ids = [int(t) for t in raw_ids.split(",")] if raw_ids else []
            if args.ignore_eos:
                text = tokenizer.decode(ids, skip_special=True)
                exchange = current[:-len(assistant_prefix)] + tokenizer.encode(
                    "<|im_start|>assistant\n" + text + "<|im_end|>\n")
            else:
                stop = next((i for i, token in enumerate(ids) if token in stop_ids), len(ids))
                text = tokenizer.decode(ids[:stop])
                # Reusing generated IDs also preserves native prefix-cache hits when
                # decoding and re-encoding the same text would change token boundaries.
                exchange = current + ids[:stop] + turn_end
            history.append(exchange)
            history_tokens += len(exchange)
            print(text, flush=True)
            print(f"[{len(prompt_ids)} prompt / {len(ids)} gen | {stats_line}]", flush=True)
            if not interactive:
                print("<<<END_TURN>>>", flush=True)
    finally:
        try:
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
        except Exception:
            pass
        proc.wait(timeout=10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    prompts = parser.add_mutually_exclusive_group()
    prompts.add_argument("prompt", nargs="?", default=None, help="user message (omit with --chat)")
    prompts.add_argument("--prompt", dest="named_prompt", help="user message")
    parser.add_argument("--chat", action="store_true", help="load engine once and run persistent interactive chat")
    parser.add_argument("--weights", type=Path, default=default_weights_path(),
                        help="packed .q4m5 file (defaults to 4-bit v2 if available, otherwise v1)")
    parser.add_argument("--engram", type=Path, default=default_engram_path(),
                        help="packed .engram file (defaults to 4-bit v2 if available, otherwise v1)")
    parser.add_argument("--mlx-dir", type=Path, default=default_mlx_dir(),
                        help="directory with tokenizer.json (defaults to 4-bit if available, otherwise 3-bit)")
    parser.add_argument("--engine", type=Path, default=ROOT / "build/qwen4_m5")
    parser.add_argument("--steps", "--max-tokens", dest="steps", type=int, default=256,
                        help="maximum engine generation steps")
    parser.add_argument("--max-context", type=int, default=None, help="maximum context length (default: 4096, or 2048 for --chat)")
    parser.add_argument("--kv-cache", choices=("q4", "fp16"), default=None,
                        help="QSA KV cache format (default: engine q4)")
    parser.add_argument("--prefill-chunk", type=int, default=None,
                        help="prefill chunk size in tokens (default: engine 512)")
    parser.add_argument("--mtp", type=Path, default=None, help="optional 4-bit MTP checkpoint (.q4m5)")
    parser.add_argument("--dflash2", type=Path, default=None, help="optional DFlash2 draft checkpoint (.q4m5)")
    parser.add_argument("--spec", choices=("none", "ngram", "mtp", "dflash2"), default=None,
                        help="speculative decoding mode (none, ngram, mtp, dflash2)")
    parser.add_argument("--ane-min-rows", type=int, default=64, help="minimum number of rows to project on the Neural Engine")
    parser.add_argument("--ane-draft-context", type=Path, help="Core ML DFlash2 context projection from the draft weights")
    parser.add_argument("--ane-draft-min-rows", type=int, default=1, help="minimum DFlash2 context rows for ANE offload")
    parser.add_argument("--ane-ple", type=Path, help="Core ML Engram projection exported from these weights")
    parser.add_argument("--prompt-lookup-width", type=int, default=0,
                        help="maximum greedy prompt-copy verification width (0 disables it, 16..128 enables it)")
    parser.add_argument("--min-draft-confidence", type=float, default=0.0,
                        help="DFlash2 prefix confidence cutoff for parallel verification (0 disables it)")
    parser.add_argument("--consistent-verify", action="store_true",
                        help="use consistent verifier arithmetic across draft widths")
    parser.add_argument("--draft-screen", type=Path, help="projected vocabulary catalog for greedy DFlash2 drafts")
    parser.add_argument("--matrix-delta-verify", action="store_true",
                        help="use SIMD matrix projection for seven or eight DeltaNet verifier rows")
    parser.add_argument("--parallel-verify", action="store_true", help="faster batched target; may differ from greedy decode")
    parser.add_argument("--draft-k", type=int, default=None, help="speculative draft tokens K in 1..7")
    parser.add_argument("--draft-shortlist-prior", type=Path, help="optional DFlash2 draft token ID prior")
    parser.add_argument("--shortlist", type=int, default=None,
                        help="draft-only vocab shortlist size (default 32768; 0 = full 248K)")
    parser.add_argument("--temp", type=float, default=None, help="sampling temperature (0 = greedy)")
    parser.add_argument("--top-k", type=int, default=None, help="top-k sampling pool size (<= 64 on GPU)")
    parser.add_argument("--top-p", type=float, default=None, help="nucleus sampling top-p in (0, 1]")
    parser.add_argument("--presence-penalty", type=float, default=None, help="flat logit penalty for seen tokens")
    parser.add_argument("--repeat-penalty", type=float, default=None, help="multiplicative repeat penalty (>= 1.0)")
    parser.add_argument("--repeat-last-n", type=int, default=None, help="sliding window for penalties (0 = full turn)")
    parser.add_argument("--seed", type=int, default=None, help="deterministic PRNG seed (0 = random)")
    parser.add_argument("--ignore-eos", action="store_true", help="continue generating past EOS")
    parser.add_argument("--profile", action="store_true", help="enable and show native engine profiling")
    args = parser.parse_args()
    if args.named_prompt is not None:
        args.prompt = args.named_prompt
    if not args.chat and args.prompt is None:
        parser.error("prompt is required unless --chat is passed")
    if not 1 <= args.steps <= 0xFFFFFFFF:
        parser.error("--steps must be a positive 32-bit integer")
    if args.max_context is not None and not 1 <= args.max_context <= 0xFFFFFFFF:
        parser.error("--max-context must be a positive 32-bit integer")
    if args.prefill_chunk is not None and not 1 <= args.prefill_chunk <= 0xFFFFFFFF:
        parser.error("--prefill-chunk must be a positive 32-bit integer")
    if args.draft_k is not None and not 1 <= args.draft_k <= 7:
        parser.error("--draft-k must be in 1..7")
    if args.shortlist is not None and not 0 <= args.shortlist <= 248320:
        parser.error("--shortlist must be in 0..248320")
    try:
        tokenizer = QwenTokenizer(args.mlx_dir / "tokenizer.json")
        if args.chat:
            run_chat(args, tokenizer)
            return
        prompt_ids = tokenizer.encode(chat_prompt(args.prompt))
        ids, rates = run_engine(args, prompt_ids)
        if args.ignore_eos:
            text = tokenizer.decode(ids, skip_special=True)
        else:
            stop_ids = {tokenizer.added["<|im_end|>"], tokenizer.added["<|endoftext|>"]}
            stop = next((i for i, token in enumerate(ids) if token in stop_ids), len(ids))
            text = tokenizer.decode(ids[:stop])
        print(text, flush=True)
        print(f"{len(prompt_ids)} prompt / {len(ids)} engine tokens | "
              f"prefill {format_rate(rates, 'prefill_tps')} | "
              f"decode wall {format_rate(rates, 'decode_wall_tps')} | "
              f"decode GPU {format_rate(rates, 'decode_gpu_tps')}", file=sys.stderr)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"run_a3b: {exc}\n")


if __name__ == "__main__":
    main()
