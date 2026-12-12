#!/usr/bin/env python3
"""OpenAI-compatible HTTP server wrapping the native Metal 4 Qwen4-35B-A3B engine."""

import argparse
from array import array
import codecs
from collections import OrderedDict
from contextlib import closing, contextmanager
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import itertools
import json
import math
import os
from pathlib import Path
import queue
import re
import select
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import run_a3b  # noqa: E402

MODEL_ID = "qwen4-35b-a3b"
ASSISTANT_START = "<|im_start|>assistant\n"
CLOSED_THINK = "<think>\n\n</think>\n\n"
RECOVERY_INSTRUCTION = ("Give the final answer to my original request now, exactly in the format it requests. "
                        "Keep any discussion of how you reached the answer private. "
                        "If clarification is essential, ask one concise question. Use the appropriate tool when required.")
TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
XML_FN_RE = re.compile(r"<function=([^>\s]+)>\s*(.*?)\s*</function>", re.DOTALL)
XML_PARAM_RE = re.compile(r"<parameter=([^>\s]+)>(.*?)</parameter>", re.DOTALL)
MAX_BODY_BYTES = 32 << 20
_PREFILL_TIMEOUT = re.compile(r"Metal 4: submission [0-9]+ \('Qwen4 prefill chunk'\): .* \[MTL4CommandQueueErrorDomain 1\]")


def tool_invocation(call):
    fn = call.get("function") or {}
    arguments = fn.get("arguments", "")
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except (ValueError, RecursionError):
            return fn.get("name", ""), False, arguments
    return fn.get("name", ""), True, arguments


def assistant_fingerprint(content, reasoning, tool_calls):
    tc_key = [(tc.get("id"), tool_invocation(tc)) for tc in tool_calls or []]
    # Pi parses each call and sends it back with JSON.stringify. Preserve the
    # argument values, including whitespace inside strings, across that round trip.
    payload = (content or "", (reasoning or "").strip(), tc_key)
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).digest()


class ByteLimitedCache:
    """A thread-safe LRU for digest keys and flat strings or token arrays."""

    entry_bytes = 320

    def __init__(self, max_bytes):
        self.entries = OrderedDict()
        self.max_bytes = max_bytes
        self.bytes = 0
        self.lock = threading.Lock()

    def get(self, key):
        with self.lock:
            value = self.entries.get(key)
            if value is not None:
                self.entries.move_to_end(key)
            return value

    def __setitem__(self, key, value):
        # Include the digest key and mapping entry in the charge.
        size = sys.getsizeof(value) + self.entry_bytes
        with self.lock:
            previous = self.entries.pop(key, None)
            if previous is not None:
                self.bytes -= sys.getsizeof(previous) + self.entry_bytes
            if size <= self.max_bytes:
                self.entries[key] = value
                self.bytes += size
            while self.bytes > self.max_bytes:
                _, oldest = self.entries.popitem(last=False)
                self.bytes -= sys.getsizeof(oldest) + self.entry_bytes


def extract_text(content):
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if item.get("type") in ("text", "input_text", "output_text"):
                    parts.append(str(item.get("text", "")))
                elif "text" in item:
                    parts.append(str(item["text"]))
        return "\n".join(p for p in parts if p)
    return str(content)


def repeated_tool_plan(messages, end=None):
    """Check the last three completed tool rounds for an identical stalled plan."""
    if end is None:
        end = len(messages)
    previous = None
    shared_calls = None
    for _ in range(3):
        start = end
        while start and messages[start - 1].get("role") == "tool":
            start -= 1
        if start == end or start == 0:
            return False
        assistant = messages[start - 1]
        calls = assistant.get("tool_calls") or []
        reasoning = assistant.get("reasoning_content") or assistant.get("reasoning") or ""
        if assistant.get("role") != "assistant" or len(reasoning) < 128 or len(calls) != end - start:
            return False
        results = {m.get("tool_call_id"): extract_text(m.get("content")) for m in messages[start:end]}
        ids = [c.get("id") for c in calls]
        if not all(ids) or len(set(ids)) != len(calls) or set(ids) != results.keys():
            return False
        invocations = [tool_invocation(c) for c in calls]
        state = (reasoning, extract_text(assistant.get("content")),
                 [(fn, results[call_id]) for (fn, _, _), call_id in zip(invocations, ids)])
        if previous is not None and previous != state:
            return False
        current = {json.dumps(call, sort_keys=True, ensure_ascii=False) for call in invocations}
        shared_calls = current if shared_calls is None else shared_calls & current
        if not shared_calls:
            return False
        previous, end = state, start - 1
    return True


def _format_qwen_turns(messages, tools, disable_thinking, raw_assistant_cache, guard_tool_plans=True):
    """Render complete ChatML turns and fingerprint the conversation for replay."""
    sys_parts = []
    conv = []
    for msg in messages:
        role = msg.get("role", "user")
        if role in ("system", "developer"):
            text = extract_text(msg.get("content"))
            if text:
                sys_parts.append(text)
        else:
            conv.append(msg)

    if tools:
        tool_lines = [json.dumps(t, ensure_ascii=False) for t in tools]
        tool_block = (
            "# Tools\n\n"
            "You have access to the following functions:\n\n"
            "<tools>\n" + "\n".join(tool_lines) + "\n</tools>\n\n"
            "If you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
            "<tool_call>\n"
            "<function=example_function_name>\n"
            "<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
            "</function>\n"
            "</tool_call>"
        )
        sys_parts.append(tool_block)

    out = []
    prefix = hashlib.sha256()

    def append_turn(role, text):
        out.append((role, text))
        prefix.update(text.encode("utf-8"))

    if sys_parts:
        append_turn("system", "<|im_start|>system\n" + "\n\n".join(sys_parts) + "<|im_end|>\n")

    previous_round = pending_call = None
    repeated_rounds = 0
    i = 0
    while i < len(conv):
        msg = conv[i]
        role = msg.get("role", "user")
        if role == "tool":
            # Group consecutive tool responses into a single user turn as Qwen expects.
            tool_chunks = []
            while i < len(conv) and conv[i].get("role") == "tool":
                t_text = extract_text(conv[i].get("content"))
                tool_chunks.append(f"<tool_response>\n{t_text}\n</tool_response>")
                i += 1
            body = "\n".join(tool_chunks)
            # Pi assigns a new ID on every invocation. Pair each result with its
            # own ID, then compare calls by function and arguments across rounds.
            if (pending_call and len(tool_chunks) == 1 and pending_call.get("id") and
                    pending_call["id"] == msg.get("tool_call_id")):
                invocation = json.dumps(tool_invocation(pending_call), sort_keys=True, separators=(",", ":"))
                current_round = (invocation, body)
                repeated_rounds = repeated_rounds + 1 if current_round == previous_round else 1
                previous_round = current_round
                if repeated_rounds >= 3:
                    body += (f"\n\nThe last {repeated_rounds} calls used the same tool and arguments "
                             "and returned the same result. Use this result to choose your next action.")
            else:
                previous_round, repeated_rounds = None, 0
            if guard_tool_plans and tools and repeated_tool_plan(conv, i):
                body += ("\n\nThe last three rounds repeated the same plan and returned the same results. "
                         "Use the results above to finish the task or take a different action.")
            pending_call = None
            append_turn("tool", "<|im_start|>user\n" + body + "<|im_end|>\n")
            continue

        if role != "assistant" or pending_call:
            previous_round, repeated_rounds = None, 0
        pending_call = None
        if role == "assistant":
            text = extract_text(msg.get("content"))
            reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
            tcs = msg.get("tool_calls") or []
            if len(tcs) == 1:
                pending_call = tcs[0]
            else:
                previous_round, repeated_rounds = None, 0
            fp = assistant_fingerprint(text, reasoning, tcs)
            cached = raw_assistant_cache.get((prefix.digest(), fp)) if raw_assistant_cache is not None else None
            if cached is not None:
                append_turn("assistant", "<|im_start|>assistant\n" + cached + "<|im_end|>\n")
                i += 1
                continue
            body_parts = []
            if reasoning and "<think>" not in text:
                body_parts.append(f"<think>{reasoning}</think>")
            if text:
                body_parts.append(text)
            for tc in tcs:
                fn = tc.get("function") or {}
                fn_name = fn.get("name", "")
                fn_args = fn.get("arguments", "{}")
                if isinstance(fn_args, str):
                    try:
                        parsed_args = json.loads(fn_args)
                    except json.JSONDecodeError:
                        parsed_args = {}
                elif isinstance(fn_args, dict):
                    parsed_args = fn_args
                else:
                    parsed_args = {}
                if isinstance(parsed_args, dict):
                    param_lines = []
                    for k, v in parsed_args.items():
                        v_str = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
                        param_lines.append(f"<parameter={k}>\n{v_str}\n</parameter>")
                    params_block = ("\n" + "\n".join(param_lines) + "\n") if param_lines else "\n"
                    body_parts.append(f"<tool_call>\n<function={fn_name}>{params_block}</function>\n</tool_call>")
                else:
                    call_json = json.dumps({"name": fn_name, "arguments": parsed_args}, ensure_ascii=False)
                    body_parts.append(f"<tool_call>\n{call_json}\n</tool_call>")
            append_turn("assistant", "<|im_start|>assistant\n" + "\n".join(body_parts) + "<|im_end|>\n")
        else:
            text = extract_text(msg.get("content"))
            append_turn("user", f"<|im_start|>user\n{text}<|im_end|>\n")
        i += 1

    generation = ASSISTANT_START + (CLOSED_THINK if disable_thinking else "")
    out.append(("generation", generation))
    return out, prefix.digest()


def format_qwen_prompt(messages, tools=None, disable_thinking=False, raw_assistant_cache=None,
                       with_cache_key=False):
    turns, prefix = _format_qwen_turns(messages, tools, disable_thinking, raw_assistant_cache)
    prompt = "".join(text for _, text in turns)
    return (prompt, prefix) if with_cache_key else prompt


def _coerce_param_value(raw_val, prop_schema=None):
    # Remove only the template delimiters, preserving blank lines in patches.
    delimiter = "\r\n" if raw_val.startswith("\r\n") and raw_val.endswith("\r\n") else "\n"
    value = raw_val.removeprefix(delimiter).removesuffix(delimiter)
    expected = (prop_schema or {}).get("type") if isinstance(prop_schema, dict) else None
    if expected == "string" or (isinstance(expected, list) and "string" in expected):
        return value
    val = value.strip()
    if expected in ("integer", "number", "boolean", "array", "object") or val in ("true", "false", "null") or (val and val[0] in "[{"):
        try:
            return json.loads(val)
        except json.JSONDecodeError:
            return value
    return value


def parse_tool_calls(text, tools=None):
    """Extract Qwen4 XML or JSON <tool_call> blocks into OpenAI tool_calls list + remaining text."""
    tool_schemas = {}
    for t in tools or []:
        fn = t.get("function") if isinstance(t, dict) else None
        if isinstance(fn, dict) and fn.get("name"):
            props = (fn.get("parameters") or {}).get("properties") or {}
            tool_schemas[fn["name"]] = props

    calls = []
    spans_to_remove = []
    for m in TOOL_CALL_RE.finditer(text):
        raw = m.group(1).strip()
        parsed_any = False
        # 1. Qwen4 native XML format: <function=name><parameter=k>v</parameter></function>
        for fm in XML_FN_RE.finditer(raw):
            fn_name = fm.group(1).strip()
            fn_body = fm.group(2)
            props = tool_schemas.get(fn_name, {})
            args_dict = {}
            for pm in XML_PARAM_RE.finditer(fn_body):
                pkey = pm.group(1).strip()
                pval = pm.group(2)
                args_dict[pkey] = _coerce_param_value(pval, props.get(pkey))
            calls.append({
                "index": len(calls),
                "id": f"call_{uuid.uuid4().hex[:12]}",
                "type": "function",
                "function": {"name": fn_name, "arguments": json.dumps(args_dict, ensure_ascii=False)},
            })
            parsed_any = True
        if parsed_any:
            spans_to_remove.append(m.span())
            continue
        # 2. Fallback JSON format: {"name": ..., "arguments": ...}
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        name = obj.get("name")
        if not name:
            continue
        args = obj.get("arguments", {})
        if not isinstance(args, str):
            args = json.dumps(args, ensure_ascii=False)
        calls.append({
            "index": len(calls),
            "id": f"call_{uuid.uuid4().hex[:12]}",
            "type": "function",
            "function": {"name": str(name), "arguments": args},
        })
        spans_to_remove.append(m.span())

    if not spans_to_remove:
        return [], text.strip()
    parts = []
    last = 0
    for s, e in spans_to_remove:
        parts.append(text[last:s])
        last = e
    parts.append(text[last:])
    cleaned = "".join(parts).strip()
    return calls, cleaned


_request_numbers = itertools.count(1)


class RequestCancellation:
    def __init__(self):
        self.event = threading.Event()
        self.lock = threading.Lock()
        self.writer = None
        self.number = 0

    def arm(self, writer):
        with self.lock:
            if self.event.is_set():
                return False
            self.writer = writer
            self.number = next(_request_numbers)
            return True

    def disarm(self):
        with self.lock:
            self.writer = None

    def disconnect(self):
        with self.lock:
            if self.event.is_set():
                return
            self.event.set()
            if self.writer is not None:
                try:
                    self.writer.write(struct.pack("=Q", self.number))
                except BrokenPipeError:
                    pass  # A failed worker will already wake its stdout reader.


@contextmanager
def worker_slot(lock, cancellation):
    if cancellation is None:
        with lock:
            yield True
        return
    while not cancellation.event.is_set():
        if lock.acquire(timeout=0.2):
            try:
                yield not cancellation.event.is_set()
            finally:
                lock.release()
            return
    yield False


class EngineBackend:
    def __init__(self, args):
        self.args = args
        self.lock = threading.Lock()
        self.tokenizer = run_a3b.QwenTokenizer(args.mlx_dir / "tokenizer.json")
        self.stop_ids = {
            self.tokenizer.added["<|im_end|>"],
            self.tokenizer.added["<|endoftext|>"],
        }
        self.think_start_id = self.tokenizer.added.get("<think>")
        self.think_end_id = self.tokenizer.added.get("</think>")
        self.tool_start_id = self.tokenizer.added.get("<tool_call>")
        self.max_context = args.max_context
        self.default_prefill_chunk = args.prefill_chunk
        self.prefill_chunk = self.default_prefill_chunk  # PREFILL overrides only the retry command.
        self.model_id = args.model_id
        self.raw_assistant_cache = ByteLimitedCache(16 << 20)
        self.turn_tokens = ByteLimitedCache(4 << 20)
        self.proc = self._start_engine()

    def _start_engine(self):
        cmd = [
            str(self.args.engine), "serve", "--stream",
            "--weights", str(self.args.weights),
            "--engram", str(self.args.engram),
            "--steps", str(self.args.default_max_tokens),
            "--max-context", str(self.args.max_context),
            "--kv-cache", str(self.args.kv_cache),
            "--prefill-chunk", str(self.prefill_chunk),
            "--spec", self.args.spec,
        ]
        if self.args.dflash2 is not None and self.args.spec == "dflash2":
            cmd.extend(["--dflash2", str(self.args.dflash2), "--draft-k", str(self.args.draft_k)])
        elif self.args.mtp is not None and self.args.spec == "mtp":
            cmd.extend(["--mtp", str(self.args.mtp), "--draft-k", str(self.args.draft_k)])
        elif self.args.spec == "ngram":
            cmd.extend(["--draft-k", str(self.args.draft_k)])
        if self.args.ane_ple:
            cmd.extend(["--ane-ple", str(self.args.ane_ple), "--ane-min-rows", str(self.args.ane_min_rows)])
        if self.args.draft_shortlist_prior:
            cmd.extend(["--draft-shortlist-prior", str(self.args.draft_shortlist_prior.resolve())])
        if self.args.ane_draft_context:
            cmd.extend(["--ane-draft-context", str(self.args.ane_draft_context),
                        "--ane-draft-min-rows", str(self.args.ane_draft_min_rows)])
        if self.args.prompt_lookup_width:
            cmd.extend(["--prompt-lookup-width", str(self.args.prompt_lookup_width)])
        if self.args.min_draft_confidence:
            cmd.extend(["--min-draft-confidence", str(self.args.min_draft_confidence)])
        if self.args.draft_screen:
            cmd.extend(["--draft-screen", str(self.args.draft_screen.resolve())])
        if self.args.approx_target_screen:
            cmd.append("--approx-target-screen")
        if self.args.consistent_verify:
            cmd.append("--consistent-verify")
        if self.args.matrix_delta_verify:
            cmd.append("--matrix-delta-verify")
        if self.args.parallel_verify:
            cmd.append("--parallel-verify")
        if self.args.shortlist is not None:
            cmd.extend(["--shortlist", str(self.args.shortlist)])
        cmd.extend([
            "--temp", str(self.args.temp),
            "--top-k", str(self.args.top_k),
            "--top-p", str(self.args.top_p),
            "--presence-penalty", str(self.args.presence_penalty),
            "--repeat-penalty", str(self.args.repeat_penalty),
            "--repeat-last-n", str(self.args.repeat_last_n),
            "--seed", str(self.args.seed),
        ])
        if self.args.think_loop_guard:
            cmd.append("--think-loop-guard")
        if self.args.max_think_tokens > 0:
            cmd.extend(["--max-think-tokens", str(self.args.max_think_tokens)])

        print(f"[serve_openai] launching: {' '.join(cmd)}", file=sys.stderr, flush=True)
        reader, writer = os.pipe()
        try:
            os.set_blocking(reader, False)
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1,
                                    pass_fds=(reader,), env={**os.environ, "QWEN4_SERVE_CANCEL_FD": str(reader)})
        except BaseException:
            os.close(writer)
            raise
        finally:
            os.close(reader)
        proc.cancel_writer = os.fdopen(writer, "wb", buffering=0)
        ready = proc.stdout.readline().strip()
        proc.supports_cancel = ready == "READY CANCEL"
        if not proc.supports_cancel and ready != "READY":
            proc.kill()
            proc.wait()
            proc.stdin.close()
            proc.stdout.close()
            proc.cancel_writer.close()
            raise RuntimeError(f"qwen4_m5 serve failed to start (got {ready!r})")
        print(f"[serve_openai] engine READY on http://{self.args.host}:{self.args.port}/v1 "
              f"(model={self.model_id}, ctx={self.args.max_context}, kv={self.args.kv_cache}, "
              f"chunk={self.prefill_chunk}, spec={self.args.spec}, temp={self.args.temp}, "
              f"top_k={self.args.top_k}, top_p={self.args.top_p}, pres={self.args.presence_penalty}, "
              f"rep={self.args.repeat_penalty}, think_guard={self.args.think_loop_guard}, "
              f"max_think={self.args.max_think_tokens})",
              file=sys.stderr, flush=True)
        return proc

    def close(self):
        with self.lock:
            if self.proc and self.proc.poll() is None:
                try:
                    self.proc.stdin.write("QUIT\n")
                    self.proc.stdin.flush()
                    self.proc.wait(timeout=5)
                except Exception:
                    self.proc.kill()
                    self.proc.wait()
            if self.proc:
                self.proc.cancel_writer.close()

    def remember_assistant(self, prefix, content, reasoning, tool_calls, raw_text):
        fp = assistant_fingerprint(content, reasoning, tool_calls)
        self.raw_assistant_cache[prefix, fp] = raw_text

    def _encode_turn(self, text):
        key = hashlib.sha256(text.encode("utf-8")).digest()
        ids = self.turn_tokens.get(key)
        if ids is None:
            ids = array("I", self.tokenizer.encode(text))
            self.turn_tokens[key] = ids
        return ids

    def encode_messages(self, messages, tools=None, disable_thinking=False, reserve_gen=1024,
                        with_cache_key=False, guard_tool_plans=True):
        turns, prefix = _format_qwen_turns(messages, tools, disable_thinking, self.raw_assistant_cache,
                                           guard_tool_plans)
        # Prefill predicts the first output, so one requested token needs no extra slot.
        reserve = min(max(0, reserve_gen - 1), 4096, self.max_context // 4)
        limit = self.max_context - reserve
        generation = self.tokenizer.encode(turns.pop()[1])
        system = list(self._encode_turn(turns.pop(0)[1])) if turns and turns[0][0] == "system" else []

        # Each exchange starts at a ChatML special token, so encoding each separately
        # is exactly equivalent to encoding their concatenation. Keep complete recent
        # exchanges, including tool calls and responses, and skip tokenizing older ones.
        exchanges = []
        for role, text in turns:
            if role == "user" or not exchanges:
                exchanges.append([])
            exchanges[-1].append(text)
        available = limit - len(system) - len(generation)
        selected = []
        for exchange in reversed(exchanges):
            tokens = []
            for text in exchange:
                tokens.extend(self._encode_turn(text))
            if len(tokens) > available:
                if not selected:
                    selected.append(tokens)  # Keep both ends of an oversized latest exchange below.
                break
            selected.append(tokens)
            available -= len(tokens)
        latest = selected[0] if selected else []
        if len(system) + len(latest) + len(generation) > limit:
            generation = generation[-limit:]
            space = limit - len(generation)
            system_space = min(len(system), max(space - len(latest), space // 2))
            marker = self.tokenizer.encode("\n... [context truncated] ...\n")

            def shorten(tokens, budget):
                if len(tokens) <= budget:
                    return tokens
                if not budget:
                    return []
                gap = marker if len(marker) <= budget // 4 else []
                head = min((budget - len(gap)) // 2, 2048)
                tail = budget - len(gap) - head
                return tokens[:head] + gap + tokens[-tail:]

            # Keep the system instructions and current exchange separately so both
            # retain their ChatML boundaries even when both bodies need shortening.
            system = shorten(system, system_space)
            selected = [shorten(latest, space - system_space)]
        ids = system
        for tokens in reversed(selected):
            ids.extend(tokens)
        ids.extend(generation)
        return (ids, prefix) if with_cache_key else ids

    def generate_stream(self, prompt_ids, max_tokens, sampling=None, allow_prefill_retry=True, cancellation=None):
        """Yield native token batches and statistics under exclusive ownership of the worker."""
        with worker_slot(self.lock, cancellation) as admitted:
            if not admitted:
                return
            avail = self.max_context - len(prompt_ids) + 1
            n = min(int(max_tokens), avail)
            if not prompt_ids or n < 1:
                raise ValueError("prompt and token limit must fit the model context")
            generation = f"{n} {','.join(map(str, prompt_ids))}\n"
            retry_chunk = None
            sample = ""
            if sampling is not None:
                sample = (f"SAMPLE {sampling['temp']} {sampling['top_k']} {sampling['top_p']} "
                          f"{sampling['presence_penalty']} {sampling['repeat_penalty']} {sampling['seed']}\n")
            for attempt in range(2):
                if cancellation is not None and cancellation.event.is_set():
                    return
                if self.proc.poll() is not None:
                    self.proc.cancel_writer.close()
                    self.proc = self._start_engine()
                control = cancellation if self.proc.supports_cancel else None
                if control is not None and not control.arm(self.proc.cancel_writer):
                    return
                complete = False
                sent_tokens = False
                try:
                    tag = f"REQUEST {control.number} " if control is not None else ""
                    if retry_chunk is not None:
                        tag += f"PREFILL {retry_chunk} "
                    self.proc.stdin.write(sample + tag + generation)
                    self.proc.stdin.flush()
                    while True:
                        line = self.proc.stdout.readline()
                        if not line:
                            raise RuntimeError("qwen4_m5 serve exited unexpectedly")
                        line = line.strip()
                        if line.startswith("TOK "):
                            batch = [int(x) for x in line[4:].split(",") if x]
                            sent_tokens = True
                            yield ("tok", batch)
                        elif line == "CANCELLED" and control is not None and control.event.is_set():
                            complete = True
                            return
                        elif line == "DONE":
                            stats = self.proc.stdout.readline().strip()
                            if not stats.startswith("STATS "):
                                raise RuntimeError("missing native generation statistics")
                            complete = True
                            yield ("stats", stats)
                            return
                        elif line.startswith("ERROR "):
                            message = line[6:]
                            if (allow_prefill_retry and attempt == 0 and not sent_tokens and self.prefill_chunk > 1
                                    and _PREFILL_TIMEOUT.fullmatch(message)):
                                chunk = max(1, min(64, self.prefill_chunk // 2, len(prompt_ids) // 2))
                                print(f"[serve_openai] native prefill timeout; retrying on a fresh worker "
                                      f"for {len(prompt_ids)} prompt tokens with chunk={chunk} (was {self.prefill_chunk})", file=sys.stderr, flush=True)
                                retry_chunk = chunk
                                break
                            raise ValueError(message)
                        else:
                            raise RuntimeError(f"unexpected native response: {line!r}")
                finally:
                    # A failed SAMPLE can leave a generation queued. Reap the worker and
                    # discard both pipes before a retry or another request takes ownership.
                    if control is not None:
                        control.disarm()
                    if not complete:
                        self.proc.kill()
                        self.proc.wait()
                        self.proc.stdin.close()
                        self.proc.stdout.close()
                        self.proc.cancel_writer.close()



class CodeFenceStop:
    """Recognize a complete closing line even across streamed token boundaries."""

    def __init__(self):
        self.open = False
        self.line = ""

    def consume(self, text):
        end = 0
        for part in text.splitlines(keepends=True):
            end += len(part)
            self.line += part
            if not part.endswith("\n"):
                continue
            line, self.line = self.line.rstrip("\r\n"), ""
            if self.open:
                if re.fullmatch(r" {0,3}```[ \t]*", line):
                    return end
            elif re.fullmatch(r" {0,3}```[^`]*", line):
                self.open = True
        return None


class Completion:
    """Decode each generated token once and keep the same stop rules for both response formats."""

    def __init__(self, backend, tools, stops, stop_after_code_block=False):
        self.backend = backend
        self.tools = tools
        self.cancellation = RequestCancellation()
        self.stops = stops
        self.code_fence = CodeFenceStop() if stop_after_code_block else None
        self.ids = []
        self.tool_ids = []
        self.content = []
        self.reasoning = []
        self.calls = []
        self.hit_eos = False
        self.hit_text_stop = False
        self.channel = "content"
        self.think_start = 0
        self.recovery_span = None
        self.decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self.pending = ""
        self.stats = []

    def _text(self, text, final=False):
        if self.channel == "reasoning_content":
            if text:
                self.reasoning.append(text)
                yield self.channel, text
            return
        if self.hit_text_stop:
            return
        text = self.pending + text
        self.pending = ""
        match = min((pos for stop in self.stops if (pos := text.find(stop)) >= 0), default=None)
        if match is not None:
            text = text[:match]
            self.hit_text_stop = True
            self.cancellation.disconnect()
        elif not final and self.stops:
            # Hold only suffixes that could become a complete stop string in the next token.
            cut = len(text)
            for stop in self.stops:
                start = max(0, len(text) - len(stop) + 1)
                for i in range(start, cut):
                    if text[i] == stop[0] and stop.startswith(text[i:]):
                        cut = i
                        break
            self.pending = text[cut:]
            text = text[:cut]
        if self.code_fence is not None:
            end = self.code_fence.consume(text)
            if end is not None:
                text = text[:end]
                self.hit_text_stop = True
                self.cancellation.disconnect()
        if text:
            self.content.append(text)
            yield "content", text

    def _flush(self):
        if self.channel != "tool":
            yield from self._text(self.decoder.decode(b"", final=True), final=True)
        self.decoder.reset()

    def consume(self, ids):
        for tid in ids:
            if self.hit_eos or self.hit_text_stop:
                break
            if tid in self.backend.stop_ids:
                self.hit_eos = True
                break
            self.ids.append(tid)
            if self.channel == "tool":
                self.tool_ids.append(tid)
            elif tid == self.backend.think_start_id or tid == self.backend.think_end_id:
                yield from self._flush()
                if tid == self.backend.think_start_id and self.channel != "reasoning_content":
                    self.think_start = len(self.ids) - 1
                self.channel = "reasoning_content" if tid == self.backend.think_start_id else "content"
            elif self.tools and self.channel == "content" and tid == self.backend.tool_start_id:
                yield from self._flush()
                self.channel = "tool"
                self.tool_ids.append(tid)
            else:
                text = self.decoder.decode(self.backend.tokenizer.token_bytes(tid))
                yield from self._text(text)

    def generate(self, prompt, max_tokens, sampling):
        input_ids = prompt
        for pass_index in range(2):
            stats = ""
            updates = with_keepalives(self.backend.generate_stream, input_ids, max_tokens - len(self.ids), sampling,
                                      allow_prefill_retry=(pass_index == 0), cancellation=self.cancellation)
            with closing(updates):
                for kind, payload in updates:
                    if kind == "tok":
                        yield from self.consume(payload)
                        if self.hit_text_stop:
                            # The producer still owns the pipe until CANCELLED or DONE/STATS.
                            break
                    elif kind == "stats":
                        stats = payload
                    else:
                        yield kind, payload
            self.stats.append(stats)
            if (pass_index or "loop_break=1" not in stats or self.channel != "reasoning_content"
                    or self.hit_eos or self.hit_text_stop):
                break
            close_ids = self.backend.tokenizer.encode("</think>\n")
            if len(self.ids) + len(close_ids) >= max_tokens:
                break
            yield from self._flush()
            self.channel = "content"
            self.ids.extend(close_ids)
            # Replaying the stalled reasoning can make the model continue it as
            # visible prose after </think>. Restart from the direct-answer template.
            # Preserve anything already emitted before this reasoning block.
            closed = self.backend.tokenizer.encode(CLOSED_THINK)
            before = self.ids[:self.think_start]
            was_closed = prompt[-len(closed):] == closed
            prefix = before if not before and was_closed else before + closed
            input_ids = prompt + prefix
            # A bare </think> can still elicit untagged planning. Give the model
            # a one-turn finalization instruction, keeping the original task and
            # tools intact. The instruction is internal and omitted from history.
            opening = self.backend.tokenizer.encode(ASSISTANT_START + (CLOSED_THINK if was_closed else ""))
            if prompt[-len(opening):] == opening:
                control = self.backend.tokenizer.encode("<|im_start|>user\n" + RECOVERY_INSTRUCTION
                                                        + "<|im_end|>\n" + ASSISTANT_START + CLOSED_THINK)
                size = len(prompt) - len(opening) + len(control) + len(before)
                if size + (max_tokens - len(self.ids)) - 1 <= self.backend.max_context:
                    input_ids = prompt[:-len(opening)] + control + before
                    prefix = before if was_closed else closed + before
            self.recovery_span = (prefix, len(self.ids))
            sampling = dict(sampling)
            if sampling["seed"]:
                sampling["seed"] = (sampling["seed"] + 1) & 0xFFFFFFFFFFFFFFFF

        yield from self._flush()
        if self.tool_ids:
            tool_text = self.backend.tokenizer.decode(self.tool_ids)
            self.calls, leftover = parse_tool_calls(tool_text, self.tools)
            if leftover:
                self.channel = "content"
                yield from self._text(leftover, final=True)
            if self.calls:
                yield "tool_calls", self.calls

    def finish_reason(self, max_tokens):
        if self.calls:
            return "tool_calls"
        if self.hit_eos or self.hit_text_stop or len(self.ids) < max_tokens:
            return "stop"
        return "length"

    def usage(self, prompt):
        return {"prompt_tokens": len(prompt), "completion_tokens": len(self.ids),
                "total_tokens": len(prompt) + len(self.ids)}

    def remember(self, prefix, disable_thinking):
        if self.hit_text_stop:
            return  # The final native token may contain hidden text after the user's stop.
        # Match the client-visible turn while keeping stalled reasoning and the
        # one-time recovery instruction out of subsequent model inputs.
        if self.recovery_span is None:
            raw = self.backend.tokenizer.decode(self.ids)
        else:
            prefix_ids, answer_start = self.recovery_span
            raw = self.backend.tokenizer.decode(prefix_ids + self.ids[answer_start:])
        if disable_thinking:
            raw = CLOSED_THINK + raw
        content = "".join(self.content)
        self.backend.remember_assistant(prefix, content, "".join(self.reasoning), self.calls, raw)
        if self.calls or self.recovery_span is not None:
            self.backend.remember_assistant(prefix, content, "", self.calls, raw)


def with_keepalives(generate, prompt, max_tokens, sampling, allow_prefill_retry, cancellation):
    events = queue.Queue()
    listening = threading.Event()
    listening.set()

    def produce():
        try:
            for item in generate(prompt, max_tokens, sampling=sampling, allow_prefill_retry=allow_prefill_retry,
                                 cancellation=cancellation):
                if listening.is_set():
                    events.put(item)
        except Exception as exc:
            events.put(("error", exc))
        finally:
            events.put(("eof", None))

    threading.Thread(target=produce, daemon=True).start()
    try:
        while True:
            try:
                kind, payload = events.get(timeout=1.0)
            except queue.Empty:
                yield "keepalive", None
                continue
            if kind == "eof":
                return
            if kind == "error":
                raise payload
            yield kind, payload
    finally:
        listening.clear()


class BodyTooLarge(ValueError):
    pass


def read_body(headers, stream):
    """Reject ambiguous framing and bound both decoded data and chunk metadata."""
    lengths = headers.get_all("Content-Length", [])
    encodings = headers.get_all("Transfer-Encoding", [])

    def read_exact(n):
        data = stream.read(n)
        if len(data) != n:
            raise ValueError("incomplete request body")
        return data

    if not encodings:
        if len(lengths) != 1 or not re.fullmatch(r"[0-9]+", lengths[0].strip()):
            raise ValueError("a single positive Content-Length is required")
        length = int(lengths[0])
        if not length:
            raise ValueError("empty request body")
        if length > MAX_BODY_BYTES:
            raise BodyTooLarge("request body too large")
        return read_exact(length)
    if lengths or len(encodings) != 1 or encodings[0].strip().lower() != "chunked":
        raise ValueError("unsupported or ambiguous request framing")

    remaining_headers = 1 << 20

    def line():
        nonlocal remaining_headers
        value = stream.readline(8193)
        remaining_headers -= len(value)
        if remaining_headers < 0 or len(value) > 8192 or not value.endswith(b"\r\n"):
            raise ValueError("invalid chunk framing")
        return value[:-2]

    body = bytearray()
    while True:
        size = line().partition(b";")[0]
        if not re.fullmatch(rb"[0-9a-fA-F]+", size):
            raise ValueError("invalid chunk size")
        n = int(size, 16)
        if n > MAX_BODY_BYTES - len(body):
            raise BodyTooLarge("request body too large")
        if not n:
            while line():  # Ignore bounded trailers.
                pass
            return body
        body.extend(read_exact(n))
        if read_exact(2) != b"\r\n":
            raise ValueError("invalid chunk terminator")


def peer_closed(connection):
    """Probe for FIN or reset without consuming a pipelined request."""
    if not select.select([connection], [], [], 0)[0]:
        return False
    try:
        return connection.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT) == b""
    except BlockingIOError:
        return False
    except ConnectionError:
        return True


def make_handler(backend):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            # Keep stderr clean except for request telemetry.
            pass

        def _send_json(self, code, payload):
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self):
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path in ("/v1/models", "/models"):
                self._send_json(200, {
                    "object": "list",
                    "data": [{
                        "id": backend.model_id,
                        "object": "model",
                        "created": int(time.time()),
                        "owned_by": "local-qwen4",
                    }],
                })
            elif path in ("/health", "/v1/health"):
                self._send_json(200, {
                    "status": "ok",
                    "model": backend.model_id,
                    "max_context": backend.max_context,
                    "kv_cache": backend.args.kv_cache,
                    "prefill_chunk": backend.prefill_chunk,
                    "spec": backend.args.spec,
                    "sampling": {
                        "temperature": backend.args.temp,
                        "top_k": backend.args.top_k,
                        "top_p": backend.args.top_p,
                        "presence_penalty": backend.args.presence_penalty,
                        "repeat_penalty": backend.args.repeat_penalty,
                        "repeat_last_n": backend.args.repeat_last_n,
                        "seed": backend.args.seed,
                    },
                    "think_loop_guard": backend.args.think_loop_guard,
                    "max_think_tokens": backend.args.max_think_tokens,
                })
            else:
                self._send_json(404, {"error": {"message": f"Not found: {path}", "type": "invalid_request_error"}})

        def _read_request(self):
            try:
                body = read_body(self.headers, self.rfile)
            except ValueError:
                self.close_connection = True
                raise
            req = json.loads(body)
            if not isinstance(req, dict):
                raise ValueError("expected a JSON request object")
            if req.get("model") is not None and req["model"] != backend.model_id:
                raise ValueError(f"requested model is unavailable; loaded model is {backend.model_id}")
            messages = req.get("messages")
            if not isinstance(messages, list) or not messages or not all(isinstance(m, dict) for m in messages):
                raise ValueError("messages must be a nonempty list of message objects")
            if any(m.get("role") not in ("system", "developer", "user", "assistant", "tool") for m in messages):
                raise ValueError("each message must provide a supported role")
            tools = req.get("tools") or None
            if tools is not None and (not isinstance(tools, list) or not all(isinstance(t, dict) for t in tools)):
                raise ValueError("tools must be a list of tool objects")
            stream_options = req.get("stream_options") or {}
            if not isinstance(stream_options, dict):
                raise ValueError("stream_options must be an object")
            max_tokens = req.get("max_completion_tokens")
            if max_tokens is None:
                max_tokens = req.get("max_tokens")
            if max_tokens is None:
                max_tokens = backend.args.default_max_tokens
            if type(max_tokens) is not int or max_tokens < 1:
                raise ValueError("max_tokens must be a positive integer")
            stops = req.get("stop")
            if stops is None:
                stops = []
            if isinstance(stops, str):
                stops = [stops]
            if not isinstance(stops, list) or not all(isinstance(s, str) and s for s in stops):
                raise ValueError("stop must contain nonempty strings")

            def option(key, default):
                return default if req.get(key) is None else req[key]

            sampling = {
                "temp": float(option("temperature", backend.args.temp)),
                "top_k": option("top_k", backend.args.top_k),
                "top_p": float(option("top_p", backend.args.top_p)),
                "presence_penalty": float(option("presence_penalty", backend.args.presence_penalty)),
                "repeat_penalty": float(option("repetition_penalty", option("repeat_penalty", backend.args.repeat_penalty))),
                "seed": option("seed", backend.args.seed),
            }
            if (type(sampling["top_k"]) is not int or not 0 <= sampling["top_k"] <= 0xFFFFFFFF
                    or type(sampling["seed"]) is not int):
                raise ValueError("top_k must be an unsigned 32-bit integer and seed must be an integer")
            sampling["seed"] &= 0xFFFFFFFFFFFFFFFF
            if (not all(math.isfinite(sampling[k]) and abs(sampling[k]) <= 3.4028234663852886e38
                        for k in ("temp", "top_p", "presence_penalty", "repeat_penalty"))
                    or sampling["temp"] < 0 or not 0 < sampling["top_p"] <= 1 or sampling["repeat_penalty"] <= 0):
                raise ValueError("invalid temperature, top_p or penalty")
            effort = str(req.get("reasoning_effort") or "").lower()
            disable_thinking = effort in ("none", "off", "disable")
            if not disable_thinking and tools and backend.args.think_loop_guard:
                disable_thinking = repeated_tool_plan(messages)
            if not disable_thinking and not tools:
                sys_text = " ".join(extract_text(m.get("content")) for m in messages
                                    if m.get("role") in ("system", "developer")).lower()
                disable_thinking = "summariz" in sys_text and any(
                    word in sys_text for word in ("conversation", "compaction", "checkpoint"))
            prompt, prefix = backend.encode_messages(messages, tools=tools, disable_thinking=disable_thinking,
                                                     reserve_gen=max_tokens, with_cache_key=True,
                                                     guard_tool_plans=backend.args.think_loop_guard)
            max_tokens = min(max_tokens, backend.max_context - len(prompt) + 1)
            single_block = req.get("stop_after_code_block", False)
            if type(single_block) is not bool:
                raise ValueError("stop_after_code_block must be a boolean")
            return (prompt, max_tokens, sampling, Completion(backend, tools, stops, single_block), prefix, disable_thinking,
                    backend.model_id, bool(req.get("stream")),
                    bool(stream_options.get("include_usage", True)))

        def do_POST(self):
            path = self.path.split("?", 1)[0]
            if path not in ("/v1/chat/completions", "/chat/completions"):
                self._send_json(404, {"error": {"message": f"Not found: {path}", "type": "invalid_request_error"}})
                return
            try:
                (prompt, max_tokens, sampling, completion, prefix, disable_thinking,
                 model, stream, include_usage) = self._read_request()
            except (ValueError, TypeError, AttributeError, OverflowError) as exc:
                status = 413 if isinstance(exc, BodyTooLarge) else 400
                self._send_json(status, {"error": {"message": str(exc), "type": "invalid_request_error"}})
                return

            header = {"id": f"chatcmpl-{uuid.uuid4().hex[:16]}", "created": int(time.time()), "model": model}
            try:
                if stream:
                    self._handle_stream(header, prompt, max_tokens, sampling, completion, include_usage,
                                        prefix, disable_thinking)
                else:
                    next_probe = time.monotonic() + 0.25
                    for kind, _ in completion.generate(prompt, max_tokens, sampling):
                        if kind == "keepalive" or time.monotonic() >= next_probe:
                            if peer_closed(self.connection):
                                self.close_connection = True
                                completion.cancellation.disconnect()
                                return
                            next_probe = time.monotonic() + 0.25
                    content = "".join(completion.content)
                    message = {"role": "assistant", "content": content or (None if completion.calls else "")}
                    if completion.reasoning:
                        message["reasoning_content"] = "".join(completion.reasoning)
                    if completion.calls:
                        message["tool_calls"] = [{k: v for k, v in tc.items() if k != "index"} for tc in completion.calls]
                    completion.remember(prefix, disable_thinking)
                    self._send_json(200, {
                        **header, "object": "chat.completion",
                        "choices": [{"index": 0, "message": message, "finish_reason": completion.finish_reason(max_tokens)}],
                        "usage": completion.usage(prompt),
                    })
                print(f"[serve_openai] prompt={len(prompt)} gen={len(completion.ids)} {' '.join(completion.stats)}",
                      file=sys.stderr, flush=True)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                completion.cancellation.disconnect()
            except Exception as exc:
                print(f"[serve_openai] error: {exc}", file=sys.stderr, flush=True)
                error = {"error": {"message": str(exc), "type": "server_error"}}
                if stream:
                    self._write_sse(error)
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                else:
                    self._send_json(500, error)

        def _write_sse(self, obj):
            self.wfile.write(f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8"))
            self.wfile.flush()

        def _handle_stream(self, header, prompt, max_tokens, sampling, completion, include_usage,
                           prefix, disable_thinking):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()

            def chunk(delta, finish_reason=None):
                return {**header, "object": "chat.completion.chunk",
                        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}]}

            self._write_sse(chunk({"role": "assistant"}))

            for kind, payload in completion.generate(prompt, max_tokens, sampling):
                if kind == "keepalive":
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
                else:
                    self._write_sse(chunk({kind: payload}))
            completion.remember(prefix, disable_thinking)
            final = chunk({}, completion.finish_reason(max_tokens))
            if include_usage:
                final["usage"] = completion.usage(prompt)
            self._write_sse(final)
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    return Handler


def default_serve_weights():
    if run_a3b.DEFAULT_WEIGHTS_HYBRID.is_file():
        return run_a3b.DEFAULT_WEIGHTS_HYBRID
    return run_a3b.default_weights_path()


def default_serve_mtp(weights_path):
    if "hybrid_q3e" in weights_path.name and run_a3b.DEFAULT_MTP_4BIT.is_file():
        return run_a3b.DEFAULT_MTP_4BIT
    if run_a3b.DEFAULT_MTP_Q2E.is_file():
        return run_a3b.DEFAULT_MTP_Q2E
    if run_a3b.DEFAULT_MTP_4BIT.is_file():
        return run_a3b.DEFAULT_MTP_4BIT
    return None


def default_serve_dflash2():
    if run_a3b.DEFAULT_DFLASH2_Q4.is_file():
        return run_a3b.DEFAULT_DFLASH2_Q4
    if run_a3b.DEFAULT_DFLASH2_F16.is_file():
        return run_a3b.DEFAULT_DFLASH2_F16
    return None


def parse_args(argv=None):
    preset = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    preset.add_argument("--profile", choices=("standard", "fast"), default="standard",
                        help="fast selects the fitted Kitani coding profile with both Neural Engine packages")
    profile, _ = preset.parse_known_args(argv)
    parser = argparse.ArgumentParser(description=__doc__, parents=[preset], allow_abbrev=False)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--model-id", default=None)
    parser.add_argument("--weights", type=Path, default=default_serve_weights())
    parser.add_argument("--engram", type=Path, default=run_a3b.default_engram_path())
    parser.add_argument("--mtp", type=Path, default=None)
    parser.add_argument("--dflash2", type=Path, default=None)
    parser.add_argument("--mlx-dir", type=Path, default=run_a3b.default_mlx_dir())
    parser.add_argument("--engine", type=Path, default=ROOT / "build/qwen4_m5")
    parser.add_argument("--spec", choices=("none", "ngram", "mtp", "dflash2"), default="dflash2")
    parser.add_argument("--ane-min-rows", type=int, default=64, help="minimum number of rows to project on the Neural Engine")
    parser.add_argument("--ane-ple", type=Path, help="Core ML Engram projection exported from these weights")
    parser.add_argument("--ane-draft-context", type=Path, help="Core ML context projections exported from the DFlash2 weights")
    parser.add_argument("--ane-draft-min-rows", type=int, default=1, help="minimum context rows for DFlash2 Neural Engine projection")
    parser.add_argument("--prompt-lookup-width", type=int, default=0,
                        help="maximum greedy prompt-copy verification width (0 disables it, 16..128 enables it)")
    parser.add_argument("--min-draft-confidence", type=float, default=0.0,
                        help="DFlash2 prefix confidence cutoff for parallel verification (0 disables it)")
    parser.add_argument("--consistent-verify", action="store_true",
                        help="use consistent router, attention and DeltaNet arithmetic across verifier widths")
    parser.add_argument("--approx-target-screen", action="store_true",
                        help="opt into approximate vocabulary selection in greedy parallel verification. "
                             "Can change outputs. Requires a fitted DFlash2 screen and --consistent-verify")
    parser.add_argument("--draft-screen", type=Path, help="projected vocabulary catalog for greedy DFlash2 drafts")
    parser.add_argument("--matrix-delta-verify", action="store_true",
                        help="use SIMD matrix projection for seven or eight DeltaNet verifier rows")
    parser.add_argument("--parallel-verify", action="store_true", help="faster batched target; may differ from greedy decode")
    parser.add_argument("--draft-k", type=int, default=None)
    parser.add_argument("--draft-shortlist-prior", type=Path, help="optional DFlash2 draft token ID prior")
    parser.add_argument("--shortlist", type=int, default=32768)
    parser.add_argument("--kv-cache", choices=("q4", "fp16"), default="q4")
    parser.add_argument("--max-context", type=int, default=262144)
    parser.add_argument("--prefill-chunk", type=int, default=512)
    parser.add_argument("--default-max-tokens", type=int, default=4096)
    parser.add_argument("--temp", type=float, default=0.6)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--presence-penalty", type=float, default=1.0)
    parser.add_argument("--repeat-penalty", type=float, default=1.05)
    parser.add_argument("--repeat-last-n", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-think-tokens", type=int, default=3072)
    parser.add_argument("--think-loop-guard", action="store_true", default=True)
    parser.add_argument("--no-think-loop-guard", dest="think_loop_guard", action="store_false")
    if profile.profile == "fast":
        models = ROOT / "models"
        parser.set_defaults(
            weights=models / "qwen4_a3b_kitani_uncensored_hybrid_q3e.q4m5",
            dflash2=models / "qwen4_a3b_dflash2_q4_coding_affine.q4m5",
            draft_screen=models / "qwen4_a3b_kitani_draft_screen_coding_affine.q4ds",
            draft_shortlist_prior=models / "qwen4_a3b_coding_syntax_2048.ids",
            ane_ple=models / "qwen4_a3b_kitani_ple.mlpackage", ane_min_rows=128,
            ane_draft_context=models / "qwen4_a3b_dflash2_context.mlpackage",
            draft_k=7, parallel_verify=True, matrix_delta_verify=True, consistent_verify=True,
            min_draft_confidence=0.45, prompt_lookup_width=128,
            temp=0.0, presence_penalty=0.0, repeat_penalty=1.0,
        )
    args = parser.parse_args(argv)
    if args.profile == "fast":
        if args.spec != "dflash2":
            parser.error("--profile fast requires --spec dflash2")
        missing = [path for path in (args.weights, args.dflash2, args.draft_screen, args.draft_shortlist_prior)
                   if not path.is_file()]
        missing.extend(path for path in (args.ane_ple, args.ane_draft_context) if not path.exists())
        if missing:
            parser.error("missing fast profile artifacts: " + ", ".join(map(str, missing)))

    if args.model_id is None:
        if args.weights.name == "qwen4_a3b_kitani_uncensored_hybrid_q3e.q4m5":
            args.model_id = "qwen4-35b-a3b-kitani-uncensored"
        elif "obliterated" in args.weights.name.lower():
            args.model_id = "qwen4-35b-a3b-obliterated"
        else:
            args.model_id = MODEL_ID
    if args.dflash2 is None:
        args.dflash2 = default_serve_dflash2()
    if args.mtp is None:
        args.mtp = default_serve_mtp(args.weights)
    if args.spec == "dflash2" and (args.dflash2 is None or not args.dflash2.is_file()):
        args.spec = "mtp"
    if args.spec == "mtp" and (args.mtp is None or not args.mtp.is_file()):
        args.spec = "none"
    if args.approx_target_screen and not (args.spec == "dflash2" and args.draft_screen
                                          and args.parallel_verify and args.consistent_verify):
        parser.error("--approx-target-screen requires DFlash2, --draft-screen, --parallel-verify and --consistent-verify")
    if args.draft_k is None:
        args.draft_k = 3 if args.spec == "dflash2" else 2

    return args


def main():
    args = parse_args()
    # Reserve the port before allocating a second full model. During warmup
    # connections can wait in the listen backlog until the worker is ready.
    server = ThreadingHTTPServer((args.host, args.port), BaseHTTPRequestHandler)
    serve_on(server, args)


def serve_on(server, args):
    """Serve a pre-bound listener, taking ownership of listener and worker."""
    try:
        backend = EngineBackend(args)
    except BaseException:
        server.server_close()
        raise
    server.RequestHandlerClass = make_handler(backend)

    def shutdown_handler(_signum, _frame):
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, shutdown_handler)
    signal.signal(signal.SIGTERM, shutdown_handler)
    try:
        server.serve_forever()
    finally:
        server.server_close()
        backend.close()


if __name__ == "__main__":
    main()
