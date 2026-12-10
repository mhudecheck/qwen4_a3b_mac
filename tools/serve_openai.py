#!/usr/bin/env python3
"""OpenAI-compatible HTTP server wrapping the native Metal 4 Qwen4-35B-A3B engine."""

import argparse
import codecs
from contextlib import closing
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import queue
import re
import signal
import subprocess
import sys
import threading
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import run_a3b  # noqa: E402

MODEL_ID = "qwen4-35b-a3b"
TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
XML_FN_RE = re.compile(r"<function=([^>\s]+)>\s*(.*?)\s*</function>", re.DOTALL)
XML_PARAM_RE = re.compile(r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>", re.DOTALL)


def assistant_fingerprint(content, reasoning, tool_calls):
    tc_key = []
    for tc in tool_calls or []:
        fn = tc.get("function") or {}
        tc_key.append((tc.get("id"), str(fn.get("name", "")), str(fn.get("arguments", ""))))
    return ((content or "").strip(), (reasoning or "").strip(), tuple(tc_key))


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


def format_qwen_prompt(messages, tools=None, disable_thinking=False, raw_assistant_cache=None,
                       with_cache_key=False):
    """Format OpenAI messages + optional tools into Qwen4 ChatML."""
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

    def append_turn(text):
        out.append(text)
        prefix.update(text.encode("utf-8"))

    if sys_parts:
        append_turn("<|im_start|>system\n" + "\n\n".join(sys_parts) + "<|im_end|>\n")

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
            append_turn("<|im_start|>user\n" + "\n".join(tool_chunks) + "<|im_end|>\n")
            continue

        if role == "assistant":
            text = extract_text(msg.get("content"))
            reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
            tcs = msg.get("tool_calls") or []
            fp = assistant_fingerprint(text, reasoning, tcs)
            cached = raw_assistant_cache.get((prefix.digest(), fp)) if raw_assistant_cache else None
            if cached is not None:
                append_turn("<|im_start|>assistant\n" + cached + "<|im_end|>\n")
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
            append_turn("<|im_start|>assistant\n" + "\n".join(body_parts) + "<|im_end|>\n")
        else:
            text = extract_text(msg.get("content"))
            append_turn(f"<|im_start|>user\n{text}<|im_end|>\n")
        i += 1

    if disable_thinking:
        out.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    else:
        out.append("<|im_start|>assistant\n")
    prompt = "".join(out)
    return (prompt, prefix.digest()) if with_cache_key else prompt


def _coerce_param_value(raw_val, prop_schema=None):
    val = raw_val.strip()
    expected = (prop_schema or {}).get("type") if isinstance(prop_schema, dict) else None
    if expected == "string":
        return val
    if expected in ("integer", "number", "boolean", "array", "object") or val in ("true", "false", "null") or (val and val[0] in "[{"):
        try:
            return json.loads(val)
        except json.JSONDecodeError:
            return val
    return val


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
        self.model_id = args.model_id
        self.raw_assistant_cache = {}
        self.proc = self._start_engine()

    def _start_engine(self):
        cmd = [
            str(self.args.engine), "serve", "--stream",
            "--weights", str(self.args.weights),
            "--engram", str(self.args.engram),
            "--steps", str(self.args.default_max_tokens),
            "--max-context", str(self.args.max_context),
            "--kv-cache", str(self.args.kv_cache),
            "--prefill-chunk", str(self.args.prefill_chunk),
            "--spec", self.args.spec,
        ]
        if self.args.dflash2 is not None and self.args.spec == "dflash2":
            cmd.extend(["--dflash2", str(self.args.dflash2), "--draft-k", str(self.args.draft_k)])
        elif self.args.mtp is not None and self.args.spec == "mtp":
            cmd.extend(["--mtp", str(self.args.mtp), "--draft-k", str(self.args.draft_k)])
        elif self.args.spec == "ngram":
            cmd.extend(["--draft-k", str(self.args.draft_k)])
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
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        ready = proc.stdout.readline().strip()
        if ready != "READY":
            proc.kill()
            raise RuntimeError(f"qwen4_m5 serve failed to start (got {ready!r})")
        print(f"[serve_openai] engine READY on http://{self.args.host}:{self.args.port}/v1 "
              f"(model={self.model_id}, ctx={self.args.max_context}, kv={self.args.kv_cache}, "
              f"chunk={self.args.prefill_chunk}, spec={self.args.spec}, temp={self.args.temp}, "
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

    def remember_assistant(self, prefix, content, reasoning, tool_calls, raw_text):
        fp = assistant_fingerprint(content, reasoning, tool_calls)
        if len(self.raw_assistant_cache) > 64:
            self.raw_assistant_cache.clear()
        self.raw_assistant_cache[prefix, fp] = raw_text

    def encode_messages(self, messages, tools=None, disable_thinking=False, reserve_gen=1024,
                        with_cache_key=False):
        prompt, prefix = format_qwen_prompt(messages, tools=tools, disable_thinking=disable_thinking,
                                            raw_assistant_cache=self.raw_assistant_cache, with_cache_key=True)
        ids = self.tokenizer.encode(prompt)
        reserve = min(max(int(reserve_gen), 512), min(4096, self.max_context // 4))
        limit = max(1, self.max_context - reserve)
        if len(ids) <= limit:
            return (ids, prefix) if with_cache_key else ids

        # Step 1: Truncate oversized tool/user message bodies (preserving system+tools prefix for KV cache hits!).
        work = [dict(m) for m in messages]
        for cap_chars in (32000, 16000, 6000, 3000, 1500, 600):
            if len(ids) <= limit:
                break
            changed = False
            for m in work:
                if m.get("role") in ("tool", "user"):
                    txt = extract_text(m.get("content"))
                    if len(txt) > cap_chars:
                        keep = cap_chars // 2
                        m["content"] = (
                            txt[:keep]
                            + f"\n... [truncated {len(txt) - cap_chars} chars to fit {self.max_context}-tok local context] ...\n"
                            + txt[-keep:]
                        )
                        changed = True
            if changed:
                prompt = format_qwen_prompt(work, tools=tools, disable_thinking=disable_thinking,
                                            raw_assistant_cache=self.raw_assistant_cache)
                ids = self.tokenizer.encode(prompt)

        # Step 2: Drop oldest non-system turns while keeping system+tools + latest turn.
        sys_msgs = [m for m in work if m.get("role") in ("system", "developer")]
        rest = [m for m in work if m.get("role") not in ("system", "developer")]
        while len(rest) > 1 and len(ids) > limit:
            rest.pop(0)
            prompt = format_qwen_prompt(sys_msgs + rest, tools=tools, disable_thinking=disable_thinking,
                                        raw_assistant_cache=self.raw_assistant_cache)
            ids = self.tokenizer.encode(prompt)

        # Step 3: Last-resort hard token cap, preserving full generation headroom.
        if len(ids) > limit:
            keep_head = min(limit // 2, 2048)
            keep_tail = limit - keep_head
            ids = ids[:keep_head] + ids[-keep_tail:]
        return (ids, prefix) if with_cache_key else ids

    def generate_stream(self, prompt_ids, max_tokens, sampling=None):
        """Yields ('tok', [ids]) chunks, then ('stats', stats_str)."""
        with self.lock:
            if self.proc.poll() is not None:
                self.proc = self._start_engine()
            avail = self.max_context - len(prompt_ids) + 1
            n = min(int(max_tokens), avail)
            if not prompt_ids or n < 1:
                raise ValueError("prompt and token limit must fit the model context")
            complete = False
            try:
                if sampling is not None:
                    self.proc.stdin.write(
                        f"SAMPLE {sampling['temp']} {sampling['top_k']} {sampling['top_p']} "
                        f"{sampling['presence_penalty']} {sampling['repeat_penalty']} {sampling['seed']}\n"
                    )
                self.proc.stdin.write(f"{n} {','.join(map(str, prompt_ids))}\n")
                self.proc.stdin.flush()
                while True:
                    line = self.proc.stdout.readline()
                    if not line:
                        raise RuntimeError("qwen4_m5 serve exited unexpectedly")
                    line = line.strip()
                    if line.startswith("TOK "):
                        batch = [int(x) for x in line[4:].split(",") if x]
                        yield ("tok", batch)
                    elif line == "DONE":
                        stats = self.proc.stdout.readline().strip()
                        if not stats.startswith("STATS "):
                            raise RuntimeError("missing native generation statistics")
                        complete = True
                        yield ("stats", stats)
                        return
                    elif line.startswith("ERROR "):
                        raise ValueError(line[6:])
                    else:
                        raise RuntimeError(f"unexpected native response: {line!r}")
            finally:
                # A failed SAMPLE can leave a whole queued generation in the pipe.
                # Abandon this process before another request can read its output.
                if not complete:
                    self.proc.kill()
                    self.proc.wait()
                    self.proc.stdin.close()
                    self.proc.stdout.close()



class Completion:
    """Decode each generated token once and keep the same stop rules for both response formats."""

    def __init__(self, backend, tools, stops):
        self.backend = backend
        self.tools = tools
        self.stops = stops
        self.ids = []
        self.tool_ids = []
        self.content = []
        self.reasoning = []
        self.calls = []
        self.hit_eos = False
        self.hit_text_stop = False
        self.channel = "content"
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
            updates = with_keepalives(self.backend.generate_stream, input_ids, max_tokens - len(self.ids), sampling)
            with closing(updates):
                for kind, payload in updates:
                    if kind == "tok":
                        yield from self.consume(payload)
                        if self.hit_text_stop:
                            # The native worker drains through STATS while the client finishes immediately.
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
            yield "guard_notice", "\n[closing thinking to respond]"
            self.ids.extend(close_ids)
            input_ids = prompt + self.ids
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
        raw = self.backend.tokenizer.decode(self.ids)
        if disable_thinking:
            raw = "<think>\n\n</think>\n\n" + raw
        content = "".join(self.content)
        self.backend.remember_assistant(prefix, content, "".join(self.reasoning), self.calls, raw)
        if self.calls:
            self.backend.remember_assistant(prefix, content, "", self.calls, raw)


def with_keepalives(generate, prompt, max_tokens, sampling):
    events = queue.Queue()
    listening = threading.Event()
    listening.set()

    def produce():
        try:
            for item in generate(prompt, max_tokens, sampling=sampling):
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
                kind, payload = events.get(timeout=3.0)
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
                    "prefill_chunk": backend.args.prefill_chunk,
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
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = -1
            if length < 1:
                self.close_connection = True
                raise ValueError("a positive Content-Length is required")
            req = json.loads(self.rfile.read(length))
            if not isinstance(req, dict):
                raise ValueError("expected a JSON request object")
            messages = req.get("messages")
            if not isinstance(messages, list) or not messages or not all(isinstance(m, dict) for m in messages):
                raise ValueError("messages must be a nonempty list of message objects")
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
            if not disable_thinking and not tools:
                sys_text = " ".join(extract_text(m.get("content")) for m in messages
                                    if m.get("role") in ("system", "developer")).lower()
                disable_thinking = "summariz" in sys_text and any(
                    word in sys_text for word in ("conversation", "compaction", "checkpoint"))
            prompt, prefix = backend.encode_messages(messages, tools=tools, disable_thinking=disable_thinking,
                                                     reserve_gen=max_tokens, with_cache_key=True)
            max_tokens = min(max_tokens, backend.max_context - len(prompt) + 1)
            return (prompt, max_tokens, sampling, Completion(backend, tools, stops), prefix, disable_thinking,
                    req.get("model") or backend.model_id, bool(req.get("stream")),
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
                self._send_json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
                return

            header = {"id": f"chatcmpl-{uuid.uuid4().hex[:16]}", "created": int(time.time()), "model": model}
            try:
                if stream:
                    self._handle_stream(header, prompt, max_tokens, sampling, completion, include_usage)
                else:
                    for _ in completion.generate(prompt, max_tokens, sampling):
                        pass
                    content = "".join(completion.content)
                    message = {"role": "assistant", "content": content or (None if completion.calls else "")}
                    if completion.reasoning:
                        message["reasoning_content"] = "".join(completion.reasoning).strip()
                    if completion.calls:
                        message["tool_calls"] = [{k: v for k, v in tc.items() if k != "index"} for tc in completion.calls]
                    self._send_json(200, {
                        **header, "object": "chat.completion",
                        "choices": [{"index": 0, "message": message, "finish_reason": completion.finish_reason(max_tokens)}],
                        "usage": completion.usage(prompt),
                    })
                completion.remember(prefix, disable_thinking)
                print(f"[serve_openai] prompt={len(prompt)} gen={len(completion.ids)} {' '.join(completion.stats)}",
                      file=sys.stderr, flush=True)
            except (BrokenPipeError, ConnectionResetError):
                pass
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

        def _handle_stream(self, header, prompt, max_tokens, sampling, completion, include_usage):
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
                    field = "reasoning_content" if kind == "guard_notice" else kind
                    self._write_sse(chunk({field: payload}))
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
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
    parser.add_argument("--parallel-verify", action="store_true", help="faster batched target; may differ from greedy decode")
    parser.add_argument("--draft-k", type=int, default=None)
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
    args = parser.parse_args()

    if args.model_id is None:
        args.model_id = "qwen4-35b-a3b-obliterated" if "obliterated" in args.weights.name.lower() else MODEL_ID
    if args.dflash2 is None:
        args.dflash2 = default_serve_dflash2()
    if args.mtp is None:
        args.mtp = default_serve_mtp(args.weights)
    if args.spec == "dflash2" and (args.dflash2 is None or not args.dflash2.is_file()):
        args.spec = "mtp"
    if args.spec == "mtp" and (args.mtp is None or not args.mtp.is_file()):
        args.spec = "none"
    if args.draft_k is None:
        args.draft_k = 3 if args.spec == "dflash2" else 2

    backend = EngineBackend(args)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(backend))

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
