#!/usr/bin/env python3
"""OpenAI-compatible HTTP server wrapping the native Metal 4 Qwen4-35B-A3B engine."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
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
        tc_key.append((str(fn.get("name", "")), str(fn.get("arguments", ""))))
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


def format_qwen_prompt(messages, tools=None, disable_thinking=False, raw_assistant_cache=None):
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
    if sys_parts:
        out.append("<|im_start|>system\n" + "\n\n".join(sys_parts) + "<|im_end|>\n")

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
            out.append("<|im_start|>user\n" + "\n".join(tool_chunks) + "<|im_end|>\n")
            continue

        if role == "assistant":
            text = extract_text(msg.get("content"))
            reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
            tcs = msg.get("tool_calls") or []
            fp = assistant_fingerprint(text, reasoning, tcs)
            if raw_assistant_cache and fp in raw_assistant_cache:
                out.append("<|im_start|>assistant\n" + raw_assistant_cache[fp] + "<|im_end|>\n")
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
            out.append("<|im_start|>assistant\n" + "\n".join(body_parts) + "<|im_end|>\n")
        else:
            text = extract_text(msg.get("content"))
            out.append(f"<|im_start|>user\n{text}<|im_end|>\n")
        i += 1

    if disable_thinking:
        out.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    else:
        out.append("<|im_start|>assistant\n")
    return "".join(out)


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

    def remember_assistant(self, content, reasoning, tool_calls, raw_text):
        fp = assistant_fingerprint(content, reasoning, tool_calls)
        if len(self.raw_assistant_cache) > 64:
            self.raw_assistant_cache.clear()
        self.raw_assistant_cache[fp] = raw_text

    def encode_messages(self, messages, tools=None, disable_thinking=False, reserve_gen=1024):
        prompt = format_qwen_prompt(messages, tools=tools, disable_thinking=disable_thinking,
                                    raw_assistant_cache=self.raw_assistant_cache)
        ids = self.tokenizer.encode(prompt)
        reserve = min(max(int(reserve_gen), 512), min(4096, self.max_context // 4))
        limit = max(256, self.max_context - reserve)
        if len(ids) <= limit:
            return ids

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
        return ids

    def generate_stream(self, prompt_ids, max_tokens, sampling=None):
        """Yields ('tok', [ids]) chunks, then ('stats', stats_str)."""
        with self.lock:
            if self.proc.poll() is not None:
                self.proc = self._start_engine()
            avail = self.max_context - len(prompt_ids)
            n = max(1, min(int(max_tokens), avail))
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
                    yield ("stats", stats)
                    return
                elif line.startswith("ERROR "):
                    raise ValueError(line[6:])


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

        def do_POST(self):
            path = self.path.split("?", 1)[0]
            if path not in ("/v1/chat/completions", "/chat/completions"):
                self._send_json(404, {"error": {"message": f"Not found: {path}", "type": "invalid_request_error"}})
                return

            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            try:
                req = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                self._send_json(400, {"error": {"message": f"Invalid JSON: {exc}", "type": "invalid_request_error"}})
                return

            messages = req.get("messages") or []
            tools = req.get("tools") or None
            stream = bool(req.get("stream", False))
            stream_options = req.get("stream_options") or {}
            include_usage = bool(stream_options.get("include_usage", True))
            max_tokens = req.get("max_completion_tokens") or req.get("max_tokens") or backend.args.default_max_tokens
            max_tokens = int(max_tokens)
            stop_seqs = req.get("stop")
            if isinstance(stop_seqs, str):
                stop_seqs = [stop_seqs]
            elif not isinstance(stop_seqs, list):
                stop_seqs = []
            effort = str(req.get("reasoning_effort") or "").lower()
            disable_thinking = (effort in ("none", "off", "disable"))
            # Pi's internal auto-compaction summarization calls have no tools and can exhaust max_tokens inside <think>.
            if not disable_thinking and not tools:
                sys_text = " ".join(extract_text(m.get("content")) for m in messages if m.get("role") in ("system", "developer")).lower()
                if "summariz" in sys_text and ("conversation" in sys_text or "compaction" in sys_text or "checkpoint" in sys_text):
                    disable_thinking = True

            prompt_ids = backend.encode_messages(messages, tools=tools, disable_thinking=disable_thinking,
                                                 reserve_gen=max_tokens)
            avail = max(1, backend.max_context - len(prompt_ids))
            if max_tokens <= 4 and avail >= 32:
                # Guard against client char-based token estimators clamping max_tokens=1 on dense Qwen4 BPE prompts.
                max_tokens = min(backend.args.default_max_tokens, avail)
            cid = f"chatcmpl-{uuid.uuid4().hex[:16]}"
            created = int(time.time())
            req_model = req.get("model") or backend.model_id

            req_temp = req.get("temperature")
            req_top_k = req.get("top_k")
            req_top_p = req.get("top_p")
            req_pres = req.get("presence_penalty")
            req_rep = req.get("repetition_penalty")
            if req_rep is None:
                req_rep = req.get("repeat_penalty")
            req_seed = req.get("seed")
            sampling = {
                "temp": max(0.0, float(backend.args.temp if req_temp is None else req_temp)),
                "top_k": max(0, int(backend.args.top_k if req_top_k is None else req_top_k)),
                "top_p": min(1.0, max(1e-6, float(backend.args.top_p if req_top_p is None else req_top_p))),
                "presence_penalty": float(backend.args.presence_penalty if req_pres is None else req_pres),
                "repeat_penalty": max(1e-4, float(backend.args.repeat_penalty if req_rep is None else req_rep)),
                "seed": int(backend.args.seed if req_seed is None else req_seed) & 0xFFFFFFFFFFFFFFFF,
            }

            try:
                if stream:
                    self._handle_stream(cid, created, req_model, prompt_ids, int(max_tokens),
                                        tools, stop_seqs, include_usage, sampling)
                else:
                    self._handle_non_stream(cid, created, req_model, prompt_ids, int(max_tokens),
                                            tools, stop_seqs, sampling)
            except BrokenPipeError:
                pass
            except Exception as exc:
                print(f"[serve_openai] error: {exc}", file=sys.stderr, flush=True)
                if not stream:
                    self._send_json(500, {"error": {"message": str(exc), "type": "server_error"}})

        def _write_sse(self, obj):
            data = f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8")
            self.wfile.write(data)
            self.wfile.flush()

        def _handle_stream(self, cid, created, model, prompt_ids, max_tokens, tools, stop_seqs, include_usage, sampling):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()

            # Initial role delta
            self._write_sse({
                "id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
            })

            all_ids = []
            in_think = False
            in_tool_call = False
            think_ids = []
            content_ids = []
            tool_ids = []
            emitted_think_len = 0
            emitted_content_len = 0
            hit_stop = False
            stats_parts = []

            def run_stream_pass(pass_prompt_ids, pass_max_tokens, pass_sampling):
                nonlocal in_think, in_tool_call, emitted_think_len, emitted_content_len, hit_stop
                ev_q = queue.Queue()
                pass_stats = ""

                def producer():
                    try:
                        for item in backend.generate_stream(pass_prompt_ids, pass_max_tokens, sampling=pass_sampling):
                            ev_q.put(item)
                        ev_q.put(("eof", None))
                    except Exception as exc:
                        ev_q.put(("err", str(exc)))

                threading.Thread(target=producer, daemon=True).start()

                while True:
                    try:
                        kind, payload = ev_q.get(timeout=3.0)
                    except queue.Empty:
                        self.wfile.write(b": keepalive\n\n")
                        self.wfile.flush()
                        continue
                    if kind == "eof":
                        break
                    if kind == "err":
                        self._write_sse({
                            "id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                            "choices": [{"index": 0, "delta": {"content": f"\n[engine error: {payload}]"}, "finish_reason": None}],
                        })
                        self._write_sse({
                            "id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                        })
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                        return None
                    if kind == "stats":
                        pass_stats = payload
                        continue
                    for tid in payload:
                        if tid in backend.stop_ids:
                            hit_stop = True
                            break
                        all_ids.append(tid)
                        if tid == backend.think_start_id:
                            in_think = True
                            continue
                        if tid == backend.think_end_id:
                            if think_ids:
                                full_t = backend.tokenizer.decode(think_ids)
                                delta_t = full_t[emitted_think_len:]
                                if delta_t:
                                    self._write_sse({
                                        "id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                                        "choices": [{"index": 0, "delta": {"reasoning_content": delta_t}, "finish_reason": None}],
                                    })
                                    emitted_think_len = len(full_t)
                            in_think = False
                            continue
                        if tools and tid == backend.tool_start_id:
                            in_tool_call = True
                            tool_ids.append(tid)
                            continue
                        if in_tool_call:
                            tool_ids.append(tid)
                            continue
                        if in_think:
                            think_ids.append(tid)
                        else:
                            content_ids.append(tid)

                    if in_think and think_ids:
                        full_t = backend.tokenizer.decode(think_ids)
                        safe_t = full_t[:-1] if full_t.endswith("\ufffd") else full_t
                        delta_t = safe_t[emitted_think_len:]
                        if delta_t:
                            self._write_sse({
                                "id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                                "choices": [{"index": 0, "delta": {"reasoning_content": delta_t}, "finish_reason": None}],
                            })
                            emitted_think_len = len(safe_t)
                    elif not in_tool_call and content_ids:
                        full_c = backend.tokenizer.decode(content_ids)
                        safe_c = full_c[:-1] if full_c.endswith("\ufffd") else full_c
                        for s in stop_seqs:
                            pos = safe_c.find(s)
                            if pos != -1:
                                safe_c = safe_c[:pos]
                                hit_stop = True
                                break
                        delta_c = safe_c[emitted_content_len:]
                        if delta_c:
                            self._write_sse({
                                "id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                                "choices": [{"index": 0, "delta": {"content": delta_c}, "finish_reason": None}],
                            })
                            emitted_content_len = len(safe_c)
                return pass_stats

            stats_p1 = run_stream_pass(prompt_ids, max_tokens, sampling)
            if stats_p1 is None:
                return
            stats_parts.append(stats_p1)

            # Seamless <think> repetition-loop breaker -> close </think>\n + instant prefill_continue!
            if "loop_break=1" in stats_p1 and in_think and not hit_stop:
                if think_ids:
                    full_t = backend.tokenizer.decode(think_ids)
                    delta_t = full_t[emitted_think_len:]
                    if delta_t:
                        self._write_sse({
                            "id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                            "choices": [{"index": 0, "delta": {"reasoning_content": delta_t}, "finish_reason": None}],
                        })
                        emitted_think_len = len(full_t)
                self._write_sse({
                    "id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                    "choices": [{"index": 0, "delta": {"reasoning_content": "\n[stopped repetitive thinking]"}, "finish_reason": None}],
                })
                in_think = False
                close_ids = backend.tokenizer.encode("</think>\n")
                all_ids.extend(close_ids)
                rem_tokens = max_tokens - len(all_ids)
                if rem_tokens > 0:
                    cont_sampling = dict(sampling)
                    if cont_sampling["seed"]:
                        cont_sampling["seed"] = (cont_sampling["seed"] + 1) & 0xFFFFFFFFFFFFFFFF
                    stats_p2 = run_stream_pass(prompt_ids + all_ids, rem_tokens, cont_sampling)
                    if stats_p2 is None:
                        return
                    stats_parts.append(f"cont[{stats_p2}]")

            stats_str = " ".join(p for p in stats_parts if p)

            # Final flush of any held-back bytes or parsed tool calls
            if not in_tool_call and content_ids:
                full_c = backend.tokenizer.decode(content_ids)
                for s in stop_seqs:
                    pos = full_c.find(s)
                    if pos != -1:
                        full_c = full_c[:pos]
                        hit_stop = True
                        break
                delta_c = full_c[emitted_content_len:]
                if delta_c:
                    self._write_sse({
                        "id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                        "choices": [{"index": 0, "delta": {"content": delta_c}, "finish_reason": None}],
                    })
                    emitted_content_len = len(full_c)

            finish_reason = "stop" if (hit_stop or len(all_ids) < max_tokens) else "length"
            emitted_calls = []
            if tool_ids:
                tool_text = backend.tokenizer.decode(tool_ids)
                calls, leftover = parse_tool_calls(tool_text, tools=tools)
                if calls:
                    emitted_calls = calls
                    finish_reason = "tool_calls"
                    self._write_sse({
                        "id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                        "choices": [{"index": 0, "delta": {"tool_calls": calls}, "finish_reason": None}],
                    })
                elif leftover:
                    self._write_sse({
                        "id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                        "choices": [{"index": 0, "delta": {"content": leftover}, "finish_reason": None}],
                    })
            # Cache verbatim generated assistant text so Turn 2+ replayed prefixes hit prefill_continue bit-exactly!
            full_raw = backend.tokenizer.decode(all_ids)
            full_think = backend.tokenizer.decode(think_ids) if think_ids else ""
            full_content = backend.tokenizer.decode(content_ids) if content_ids else ""
            backend.remember_assistant(full_content, full_think, emitted_calls, full_raw)
            if emitted_calls:
                backend.remember_assistant(full_content, "", emitted_calls, full_raw)

            final_chunk = {
                "id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
            }
            if include_usage:
                final_chunk["usage"] = {
                    "prompt_tokens": len(prompt_ids),
                    "completion_tokens": len(all_ids),
                    "total_tokens": len(prompt_ids) + len(all_ids),
                }
            self._write_sse(final_chunk)
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            print(f"[serve_openai] stream prompt={len(prompt_ids)} max_tok={max_tokens} gen={len(all_ids)} finish={finish_reason} {stats_str}",
                  file=sys.stderr, flush=True)

        def _handle_non_stream(self, cid, created, model, prompt_ids, max_tokens, tools, stop_seqs, sampling):
            all_ids = []
            hit_stop = False
            stats_parts = []
            stats_p1 = ""
            for kind, payload in backend.generate_stream(prompt_ids, max_tokens, sampling=sampling):
                if kind == "stats":
                    stats_p1 = payload
                    continue
                for tid in payload:
                    if tid in backend.stop_ids:
                        hit_stop = True
                        break
                    all_ids.append(tid)
            stats_parts.append(stats_p1)

            if ("loop_break=1" in stats_p1 and not hit_stop and
                    backend.think_end_id is not None and backend.think_end_id not in all_ids):
                all_ids.extend(backend.tokenizer.encode("</think>\n"))
                rem_tokens = max_tokens - len(all_ids)
                if rem_tokens > 0:
                    cont_sampling = dict(sampling)
                    if cont_sampling["seed"]:
                        cont_sampling["seed"] = (cont_sampling["seed"] + 1) & 0xFFFFFFFFFFFFFFFF
                    stats_p2 = ""
                    for kind, payload in backend.generate_stream(prompt_ids + all_ids, rem_tokens, sampling=cont_sampling):
                        if kind == "stats":
                            stats_p2 = payload
                            continue
                        for tid in payload:
                            if tid in backend.stop_ids:
                                hit_stop = True
                                break
                            all_ids.append(tid)
                    stats_parts.append(f"cont[{stats_p2}]")

            stats_str = " ".join(p for p in stats_parts if p)

            raw_text = backend.tokenizer.decode(all_ids)
            reasoning = ""
            content = raw_text
            m_think = re.search(r"<think>(.*?)</think>", raw_text, re.DOTALL)
            if m_think:
                reasoning = m_think.group(1).strip()
                content = (raw_text[:m_think.start()] + raw_text[m_think.end():]).strip()
            elif "<think>" in raw_text:
                reasoning = raw_text.split("<think>", 1)[1].strip()
                content = ""

            for s in stop_seqs:
                pos = content.find(s)
                if pos != -1:
                    content = content[:pos]
                    hit_stop = True
                    break

            tool_calls = []
            if tools and "<tool_call>" in content:
                tool_calls, content = parse_tool_calls(content, tools=tools)

            finish_reason = "tool_calls" if tool_calls else ("stop" if (hit_stop or len(all_ids) < max_tokens) else "length")
            msg = {"role": "assistant", "content": content or None if tool_calls else content}
            if reasoning:
                msg["reasoning_content"] = reasoning
            if tool_calls:
                msg["tool_calls"] = [{k: v for k, v in tc.items() if k != "index"} for tc in tool_calls]

            self._send_json(200, {
                "id": cid,
                "object": "chat.completion",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
                "usage": {
                    "prompt_tokens": len(prompt_ids),
                    "completion_tokens": len(all_ids),
                    "total_tokens": len(prompt_ids) + len(all_ids),
                },
            })
            print(f"[serve_openai] req prompt={len(prompt_ids)} gen={len(all_ids)} {stats_str}",
                  file=sys.stderr, flush=True)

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
    parser.add_argument("--max-think-tokens", type=int, default=0)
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
