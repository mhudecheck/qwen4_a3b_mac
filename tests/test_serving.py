import io
import json
import os
import socket
import struct
from http.client import HTTPMessage
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import run_a3b
import serve_openai as server


class Tokenizer:
    tags = {256: "<think>", 257: "</think>", 258: "<tool_call>"}

    def token_bytes(self, token):
        return self.tags[token].encode() if token in self.tags else bytes([token])

    def decode(self, ids):
        return b"".join(self.token_bytes(token) for token in ids).decode(errors="replace")

    def encode(self, text):
        if text == "</think>\n":
            return [257, 10]
        return list(text.encode())


class Backend(server.EngineBackend):
    def __init__(self, passes=(), max_context=1024):
        self.tokenizer = Tokenizer()
        self.stop_ids = {259}
        self.think_start_id, self.think_end_id, self.tool_start_id = 256, 257, 258
        self.max_context = max_context
        self.model_id = "test"
        self.args = SimpleNamespace(default_max_tokens=512, temp=0, top_k=20, top_p=1,
                                    presence_penalty=0, repeat_penalty=1, seed=1, think_loop_guard=True)
        self.raw_assistant_cache = server.ByteLimitedCache(16 << 20)
        self.turn_tokens = server.ByteLimitedCache(4 << 20)
        self.passes = iter(passes)
        self.prompts = []
        self.limits = []
        self.prefill_retries = []

    def generate_stream(self, prompt, max_tokens, sampling=None, allow_prefill_retry=True, cancellation=None):
        self.prompts.append(prompt)
        self.limits.append(max_tokens)
        self.prefill_retries.append(allow_prefill_retry)
        batches, stats = next(self.passes)
        for batch in batches:
            yield "tok", batch
        yield "stats", stats


def request(backend, body):
    handler_type = server.make_handler(backend)
    handler = handler_type.__new__(handler_type)
    data = json.dumps(body).encode()
    handler.rfile = io.BytesIO(b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: "
                               + str(len(data)).encode() + b"\r\n\r\n" + data)
    handler.wfile = io.BytesIO()
    handler.handle_one_request()
    headers, result = handler.wfile.getvalue().split(b"\r\n\r\n", 1)
    status = int(headers.split()[1])
    if "text/event-stream" in headers.decode():
        records = result.decode().split("\n\n")
        assert "data: [DONE]" in records
        return status, [json.loads(r[6:]) for r in records if r.startswith("data: {")]
    return status, json.loads(result)


def chat(**kwargs):
    return {"messages": [{"role": "user", "content": "hello"}], **kwargs}


def launch_args():
    return SimpleNamespace(
        engine="engine", weights="weights", engram="engram", default_max_tokens=32, max_context=1024,
        kv_cache="q4", prefill_chunk=512, spec="none", dflash2=None, mtp=None, ane_ple=None,
        ane_draft_context=None, draft_shortlist_prior=Path("prior.ids"), prompt_lookup_width=0,
        min_draft_confidence=0, matrix_delta_verify=True, parallel_verify=True,
        consistent_verify=True, draft_screen=Path("draft.q4ds"), approx_target_screen=False,
        shortlist=None, temp=0, top_k=20, top_p=1, presence_penalty=0, repeat_penalty=1,
        repeat_last_n=256, seed=17, think_loop_guard=False, max_think_tokens=0, host="localhost", port=8080)


class PrefillRecoveryTests(unittest.TestCase):
    timeout = ("ERROR Metal 4: submission 158 ('Qwen4 prefill chunk'): The operation couldn’t be completed. "
               "(MTL4CommandQueueErrorDomain error 1.) [MTL4CommandQueueErrorDomain 1]\n")
    sampling = {"temp": 0.7, "top_k": 20, "top_p": 0.95, "presence_penalty": 0, "repeat_penalty": 1, "seed": 17}

    def worker(self, response):
        proc = Mock()
        proc.supports_cancel = True
        proc.stdout = io.StringIO(response)
        proc.poll.side_effect = lambda: -9 if proc.kill.called else None
        return proc

    def backend(self, first, second):
        backend = server.EngineBackend.__new__(server.EngineBackend)
        backend.max_context = 1024
        backend.default_prefill_chunk = backend.prefill_chunk = 512
        backend.lock = threading.Lock()
        backend.proc = first

        def start():
            self.assertTrue(backend.lock.locked())
            first.wait.assert_called_once_with()
            first.stdin.close.assert_called_once_with()
            self.assertTrue(first.stdout.closed)
            return second

        backend._start_engine = Mock(side_effect=start)
        return backend

    def test_retries_once_with_identical_prompt_sampling_and_new_worker(self):
        first = self.worker(self.timeout + "TOK 999\n")
        second = self.worker("TOK 81,82\nDONE\nSTATS ok\nTOK 99\nDONE\nSTATS next\n")
        backend = self.backend(first, second)
        prompt = list(range(200))
        with patch.object(sys, "stderr", io.StringIO()) as log:
            self.assertEqual(list(backend.generate_stream(prompt, 10, self.sampling)),
                             [("tok", [81, 82]), ("stats", "STATS ok")])
        self.assertIn("200 prompt tokens with chunk=64", log.getvalue())
        self.assertNotIn("0,1,2,3", log.getvalue())
        command = f"SAMPLE 0.7 20 0.95 0 1 17\n10 {','.join(map(str, prompt))}\n"
        first.stdin.write.assert_called_once_with(command)
        second.stdin.write.assert_called_once_with(command.replace("\n10 ", "\nPREFILL 64 10 "))
        self.assertEqual(backend.prefill_chunk, 512)
        self.assertEqual(list(backend.generate_stream([42], 1)), [("tok", [99]), ("stats", "STATS next")])
        self.assertEqual(second.stdin.write.call_args.args, ("1 42\n",))
        backend._start_engine.assert_called_once_with()
        second.kill.assert_not_called()

    def test_fresh_native_launch_limits_only_the_retried_prompt(self):
        first = self.worker(self.timeout)
        second = self.worker("READY\nTOK 81\nDONE\nSTATS ok\n")
        backend = self.backend(first, second)
        del backend._start_engine
        backend.model_id = "test"
        backend.args = launch_args()
        with patch.object(server.subprocess, "Popen", return_value=second) as launch, patch.object(sys, "stderr", io.StringIO()):
            self.assertEqual(list(backend.generate_stream(list(range(128)), 10))[0], ("tok", [81]))
        self.addCleanup(second.cancel_writer.close)
        command = launch.call_args.args[0]
        self.assertEqual(command[command.index("--prefill-chunk") + 1], "512")
        self.assertTrue(second.stdin.write.call_args.args[0].startswith("PREFILL 64 10 "))
        self.assertEqual(command[command.index("--weights") + 1], "weights")
        self.assertEqual(command[command.index("--draft-shortlist-prior") + 1], str(Path("prior.ids").resolve()))
        self.assertEqual(command[command.index("--draft-screen") + 1], str(Path("draft.q4ds").resolve()))
        self.assertNotIn("--approx-target-screen", command)
        self.assertIn("--consistent-verify", command)
        self.assertIn("--matrix-delta-verify", command)
        self.assertIn("--parallel-verify", command)
        self.assertEqual(backend.args.prefill_chunk, 512)

    def test_short_retry_does_not_limit_next_prefill(self):
        second = self.worker("DONE\nSTATS ok\nDONE\nSTATS next\n")
        backend = self.backend(self.worker(self.timeout), second)
        with patch.object(sys, "stderr", io.StringIO()):
            list(backend.generate_stream(list(range(20)), 1))
        self.assertTrue(second.stdin.write.call_args.args[0].startswith("PREFILL 10 "))
        self.assertEqual(backend.prefill_chunk, backend.default_prefill_chunk)
        list(backend.generate_stream(list(range(512)), 1))
        self.assertNotIn("PREFILL", second.stdin.write.call_args.args[0])

    def test_second_timeout_reaps_worker_and_ends_request(self):
        first, second = self.worker(self.timeout), self.worker(self.timeout)
        backend = self.backend(first, second)
        with self.assertRaisesRegex(ValueError, "MTL4CommandQueueErrorDomain"), patch.object(sys, "stderr", io.StringIO()):
            list(backend.generate_stream(list(range(20)), 10))
        self.assertTrue(second.stdin.write.call_args.args[0].startswith("PREFILL 10 10 "))
        self.assertEqual(backend.prefill_chunk, 512)
        backend._start_engine.assert_called_once_with()
        second.wait.assert_called_once_with()
        self.assertTrue(second.stdout.closed)

    def test_no_replay_after_tokens_or_on_other_native_errors(self):
        responses = (("TOK 123\n" + self.timeout, True),
                     (self.timeout.replace("prefill chunk", "decode"), False),
                     (self.timeout.replace("[MTL4CommandQueueErrorDomain 1]", "[MTL4CommandQueueErrorDomain 2]"), False))
        for response, partial in responses:
            with self.subTest(response=response):
                first = self.worker(response)
                backend = self.backend(first, None)
                stream = backend.generate_stream([10, 20], 5)
                if partial:
                    self.assertEqual(next(stream), ("tok", [123]))
                with self.assertRaises(ValueError):
                    next(stream)
                backend._start_engine.assert_not_called()
                self.assertEqual(backend.prefill_chunk, 512)
                first.wait.assert_called_once_with()

    def test_no_retry_when_chunk_is_already_one_or_this_is_a_continuation(self):
        for size, allowed in ((1, True), (512, False)):
            with self.subTest(size=size):
                backend = self.backend(self.worker(self.timeout), None)
                backend.prefill_chunk = size
                with self.assertRaises(ValueError):
                    list(backend.generate_stream([10, 20], 5, allow_prefill_retry=allowed))
                backend._start_engine.assert_not_called()


class CancellationTests(unittest.TestCase):
    def test_startup_negotiates_cancellation_and_plain_ready_drains_legacy_request(self):
        fixture = PrefillRecoveryTests()
        for ready in ("READY", "READY CANCEL"):
            with self.subTest(ready=ready):
                proc = fixture.worker(ready + "\nTOK 4\nTOK 5\nDONE\nSTATS first\nTOK 8\nDONE\nSTATS second\n")
                backend = fixture.backend(proc, None)
                del backend._start_engine
                backend.model_id, backend.args = "test", launch_args()
                with patch.object(server.subprocess, "Popen", return_value=proc), patch.object(sys, "stderr", io.StringIO()):
                    backend.proc = backend._start_engine()
                self.addCleanup(proc.cancel_writer.close)
                cancel = server.RequestCancellation()
                first = backend.generate_stream([3], 2, cancellation=cancel)
                self.assertEqual(next(first), ("tok", [4]))
                if ready == "READY":
                    self.assertIsNone(cancel.writer)
                    cancel.disconnect()
                self.assertEqual(list(first), [("tok", [5]), ("stats", "STATS first")])
                following = server.RequestCancellation()
                self.assertEqual(list(backend.generate_stream([7], 1, cancellation=following)),
                                 [("tok", [8]), ("stats", "STATS second")])
                first_command, next_command = [call.args[0] for call in proc.stdin.write.call_args_list]
                if ready == "READY":
                    self.assertEqual((first_command, next_command), ("2 3\n", "1 7\n"))
                else:
                    self.assertEqual((first_command, next_command),
                                     (f"REQUEST {cancel.number} 2 3\n", f"REQUEST {following.number} 1 7\n"))
                proc.kill.assert_not_called()

    def test_abandoned_queue_skips_command_before_lock_is_free(self):
        fixture = PrefillRecoveryTests()
        backend = fixture.backend(fixture.worker(""), None)
        cancel = server.RequestCancellation()
        result = []
        with backend.lock:
            background = threading.Thread(target=lambda: result.extend(backend.generate_stream([1], 3, cancellation=cancel)))
            background.start()
            cancel.disconnect()
            background.join(1)
            self.assertFalse(background.is_alive())
            backend.proc.stdin.write.assert_not_called()
        self.assertEqual(result, [])

    def test_active_cancel_drains_own_terminal_and_next_request_uses_same_worker(self):
        fixture = PrefillRecoveryTests()
        data = fixture.worker("")
        backend = fixture.backend(data, None)
        reader, writer = os.pipe()
        self.addCleanup(os.close, reader)
        data.cancel_writer = os.fdopen(writer, "wb", buffering=0)
        self.addCleanup(data.cancel_writer.close)
        cancel = server.RequestCancellation()
        admitted = threading.Event()
        done = threading.Event()
        def native_line():
            admitted.set()
            self.assertTrue(done.wait(1))
            return "CANCELLED\n"
        data.stdout = Mock()
        data.stdout.readline.side_effect = native_line
        output = []
        bg = threading.Thread(target=lambda: output.extend(backend.generate_stream([2], 7, cancellation=cancel)))
        bg.start()
        self.assertTrue(admitted.wait(1))
        cancel.disconnect()
        cancel.disconnect()
        self.assertEqual(os.read(reader, 8), struct.pack("=Q", cancel.number))
        os.set_blocking(reader, False)
        with self.assertRaises(BlockingIOError):
            os.read(reader, 8)
        done.set()
        bg.join(1)
        self.assertFalse(bg.is_alive())
        self.assertEqual(output, [])
        data.stdout.readline.side_effect = ["TOK 3\n", "DONE\n", "STATS ok\n"]
        following = server.RequestCancellation()
        self.assertEqual(list(backend.generate_stream([9], 1, cancellation=following))[0], ("tok", [3]))
        self.assertGreater(following.number, cancel.number)
        self.assertEqual(data.stdin.write.call_args_list[-1].args, (f"REQUEST {following.number} 1 9\n",))
        following.disconnect()  # Already finished; a later owner must see no signal.
        with self.assertRaises(BlockingIOError):
            os.read(reader, 8)
        data.kill.assert_not_called()
        backend._start_engine.assert_not_called()

    def test_text_stop_cancels_active_generation_before_returning(self):
        backend = Backend()
        cancelled = threading.Event()
        def native(prompt, count, *, sampling, allow_prefill_retry, cancellation):
            yield "tok", list(b"answer ST")
            yield "tok", list(b"OP ignored")
            if cancellation.event.wait(1):
                cancelled.set()
        backend.generate_stream = native
        completion = server.Completion(backend, [], ["STOP"])
        parts = [value for kind, value in completion.generate([1], 32, {}) if kind == "content"]
        self.assertEqual("".join(parts), "answer ")
        self.assertTrue(completion.hit_text_stop)
        self.assertTrue(completion.cancellation.event.is_set())
        self.assertTrue(cancelled.wait(1))

    def test_clean_nonstreaming_disconnect_cancels_without_an_http_write(self):
        backend = Backend()
        cancelled = threading.Event()
        def native(prompt, count, *, sampling, allow_prefill_retry, cancellation):
            yield "keepalive", None
            if cancellation.event.wait(1):
                cancelled.set()
        backend.generate_stream = native
        handler_type = server.make_handler(backend)
        handler = handler_type.__new__(handler_type)
        data = json.dumps(chat()).encode()
        handler.rfile = io.BytesIO(b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: "
                                   + str(len(data)).encode() + b"\r\n\r\n" + data)
        handler.wfile = io.BytesIO()
        handler.connection, client = socket.socketpair()
        self.addCleanup(handler.connection.close)
        client.close()
        handler.handle_one_request()
        self.assertTrue(cancelled.wait(1))
        self.assertEqual(handler.wfile.getvalue(), b"")
        self.assertTrue(handler.close_connection)

    def test_probe_preserves_pipelined_data_and_does_not_block(self):
        conn, client = socket.socketpair()
        with conn, client:
            self.assertFalse(server.peer_closed(conn))
            client.sendall(b"POST")
            self.assertFalse(server.peer_closed(conn))
            self.assertEqual(conn.recv(4), b"POST")

    def test_failed_sse_write_cancels_just_this_generation(self):
        backend = Backend()
        disconnected = threading.Event()
        def native(prompt, count, *, sampling, allow_prefill_retry, cancellation):
            yield "keepalive", None
            if cancellation.event.wait(1):
                disconnected.set()
        backend.generate_stream = native
        handler_type = server.make_handler(backend)
        handler = handler_type.__new__(handler_type)
        data = json.dumps(chat(stream=True)).encode()
        handler.rfile = io.BytesIO(b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: "
                                   + str(len(data)).encode() + b"\r\n\r\n" + data)
        class ClosedClient(io.BytesIO):
            def write(self, msg):
                if msg.startswith(b": keepalive"):
                    raise BrokenPipeError()
                return super().write(msg)
        handler.wfile = ClosedClient()
        handler.handle_one_request()
        self.assertTrue(disconnected.wait(1))


class ServingTests(unittest.TestCase):
    def test_occupied_port_never_launches_second_worker(self):
        with socket.socket() as held, patch.object(server, "EngineBackend") as backend:
            held.bind(("127.0.0.1", 0))
            held.listen()
            args = SimpleNamespace(host="127.0.0.1", port=held.getsockname()[1])
            with patch.object(server, "parse_args", return_value=args), self.assertRaises(OSError):
                server.main()
            backend.assert_not_called()

    def test_failed_warmup_releases_listener(self):
        args = SimpleNamespace(host="127.0.0.1", port=0)
        with patch.object(server, "parse_args", return_value=args), patch.object(
            server, "ThreadingHTTPServer"
        ) as listener, patch.object(server, "EngineBackend", side_effect=RuntimeError("warmup failed")):
            with self.assertRaisesRegex(RuntimeError, "warmup failed"):
                server.main()
            listener.return_value.server_close.assert_called_once()

    def test_xml_parameters_keep_indentation_and_blank_lines(self):
        schema = {"type": "function", "function": {"name": "edit", "parameters": {"properties": {
            "old": {"type": "string"}, "new": {"type": "string"}, "count": {"type": "integer"},
        }}}}
        old = "    if a:\n        b()  \n"
        new = "\n\tif a:\n\t    c()\n\n"
        xml = (f"<tool_call><function=edit><parameter=old>\n{old}\n</parameter>"
               f"<parameter=new>\n{new}\n</parameter><parameter=count> 2 </parameter>"
               "<parameter=inline>   space  </parameter></function></tool_call>")
        calls, extra = server.parse_tool_calls(xml, [schema])
        self.assertEqual(extra, "")
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]),
                         {"old": old, "new": new, "count": 2, "inline": "   space  "})
        for value in ("", "    ", "true", "null", "[]", " 42\n"):
            self.assertEqual(server._coerce_param_value("\n" + value + "\n", {"type": "string"}), value)

    def test_string_parameter_newline_framing(self):
        schema = {"type": "string"}
        self.assertEqual(server._coerce_param_value("\r\ntext\r\n", schema), "text")
        self.assertEqual(server._coerce_param_value("\ntext\r\n", schema), "text\r")

    def test_xml_python_patch_preserves_indentation(self):
        patch_text = "    if x:\n        return y"
        for nl in ("\n", "\r\n"):
            xml = (f"<tool_call><function=edit><parameter=old_text>{nl}{patch_text}{nl}"
                   "</parameter></function></tool_call>")
            calls, _ = server.parse_tool_calls(xml)
            self.assertEqual(json.loads(calls[0]["function"]["arguments"])["old_text"], patch_text)

    def test_body_limits_and_chunked_framing(self):
        headers = HTTPMessage()
        headers["Transfer-Encoding"] = "chunked"
        data = io.BytesIO(b"2;ext=x\r\nab\r\n1\r\nc\r\n0\r\nX-Trailer: ok\r\n\r\nPOST")
        self.assertEqual(server.read_body(headers, data), b"abc")
        self.assertEqual(data.read(), b"POST")
        for invalid in (b"1\r\nX", b"z\r\n", b"-1\r\n", b"0\n\n", b"1\r\nxzz"):
            with self.assertRaises(ValueError):
                server.read_body(headers, io.BytesIO(invalid))
        with patch.object(server, "MAX_BODY_BYTES", 2), self.assertRaises(server.BodyTooLarge):
            server.read_body(headers, io.BytesIO(b"2\r\nab\r\n1\r\n"))
        headers["Content-Length"] = "1"
        with self.assertRaises(ValueError):
            server.read_body(headers, io.BytesIO(b"x"))
        del headers["Transfer-Encoding"]
        headers["Content-Length"] = "1"
        with self.assertRaises(ValueError):
            server.read_body(headers, io.BytesIO(b"x"))

    def test_large_request_rejected_before_body_read(self):
        cls = server.make_handler(Backend())
        handler = cls.__new__(cls)
        head = f"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: {server.MAX_BODY_BYTES + 1}\r\n\r\n"
        handler.rfile = io.BytesIO(head.encode() + b"unread")
        handler.wfile = io.BytesIO()
        handler.handle_one_request()
        headers, body = handler.wfile.getvalue().split(b"\r\n\r\n", 1)
        self.assertIn(b" 413 ", headers.splitlines()[0])
        self.assertEqual(json.loads(body)["error"]["message"], "request body too large")
        self.assertTrue(handler.close_connection)
        self.assertEqual(handler.rfile.read(), b"unread")

    def test_fast_profile_uses_fitted_pair_and_respects_explicit_values(self):
        with patch.object(Path, "is_file", return_value=True), patch.object(Path, "exists", return_value=True):
            args = server.parse_args(["--profile", "fast"])
            self.assertEqual((args.temp, args.presence_penalty, args.repeat_penalty), (0, 0, 1))
            self.assertEqual((args.draft_k, args.prompt_lookup_width, args.min_draft_confidence), (7, 128, 0.45))
            self.assertTrue(args.parallel_verify and args.consistent_verify and args.matrix_delta_verify)
            self.assertFalse(args.approx_target_screen)
            self.assertTrue(server.parse_args(["--profile", "fast", "--approx-target-screen"]).approx_target_screen)
            with patch.object(sys, "stderr", io.StringIO()), self.assertRaises(SystemExit):
                server.parse_args(["--approx-target-screen"])
            self.assertTrue(args.ane_ple and args.ane_draft_context)
            self.assertEqual(args.dflash2.name, "qwen4_a3b_dflash2_q4_coding_affine.q4m5")
            self.assertEqual(args.draft_screen.name, "qwen4_a3b_kitani_draft_screen_coding_affine.q4ds")
            custom = server.parse_args(["--temp", "0.25", "--profile", "fast", "--draft-k", "4"])
            self.assertEqual((custom.temp, custom.draft_k), (0.25, 4))
            standard = server.parse_args([])
            self.assertEqual((standard.temp, standard.draft_k, standard.parallel_verify), (0.6, 3, False))
        with patch.object(Path, "is_file", return_value=False), patch.object(sys, "stderr", io.StringIO()):
            with self.assertRaises(SystemExit):
                server.parse_args(["--profile", "fast"])

    def test_request_must_match_loaded_checkpoint(self):
        status, result = request(Backend(), chat(model="different-checkpoint"))
        self.assertEqual(status, 400)
        self.assertIn("loaded model is test", result["error"]["message"])

    def test_ascii_tokenizer_piece_boundaries(self):
        self.assertEqual(list(run_a3b.pretokenize("I'm  fine!!\r\n A02 !\t\tX\x1cZ  ")),
                         ["I", "'m", " ", " fine", "!!\r\n", " A", "0", "2", " !", "\t", "\tX", "\x1cZ", "  "])

    def test_cli_reuses_exact_generated_ids_and_resets(self):
        tokenizer = Tokenizer()
        tokenizer.added = {"<|im_end|>": 259, "<|endoftext|>": 260}
        tokenizer.tags = {**tokenizer.tags, 261: "ok"}
        proc = SimpleNamespace(stdin=io.StringIO(), stdout=io.StringIO(
            "READY\n" + "TOKENS 261,259\nSTATS ok\n" * 3), wait=lambda timeout: None)
        args = SimpleNamespace(engine="engine", weights="weights", engram="engram", steps=2, spec="none",
                               max_context=1024, ignore_eos=False, matrix_delta_verify=False, parallel_verify=False, consistent_verify=False, draft_screen=None, min_draft_confidence=0.0, prompt_lookup_width=0, ane_ple=None, ane_draft_context=None, draft_shortlist_prior=None,
                               **dict.fromkeys(("dflash2", "mtp", "draft_k", "kv_cache", "prefill_chunk",
                                                "shortlist", "temp", "top_k", "top_p", "presence_penalty",
                                                "repeat_penalty", "repeat_last_n", "seed")))
        with patch.object(run_a3b.subprocess, "Popen", return_value=proc), \
             patch.object(sys, "stdin", io.StringIO("one\ntwo\n/reset\nthree\n")), \
             patch.object(sys, "stdout", io.StringIO()):
            run_a3b.run_chat(args, tokenizer)
        prompts = [[int(t) for t in line.split()[1].split(",")]
                   for line in proc.stdin.getvalue().splitlines() if line != "QUIT"]
        self.assertEqual(prompts[1], prompts[0] + [261] + tokenizer.encode("<|im_end|>\n")
                         + tokenizer.encode(run_a3b.chat_prompt("two")))
        self.assertEqual(prompts[2], tokenizer.encode(run_a3b.chat_prompt("three")))

    def test_small_user_limit_survives_request_parsing(self):
        backend = Backend([([[65]], "STATS")])
        status, result = request(backend, chat(max_tokens=1))
        self.assertEqual((status, backend.limits, result["choices"][0]["finish_reason"]), (200, [1], "length"))

    def test_small_context_caps_prompt(self):
        backend = Backend(max_context=16)
        self.assertLessEqual(len(backend.encode_messages(chat()["messages"])), 16)

    def test_one_token_request_can_keep_a_full_context(self):
        messages = chat()["messages"]
        expected = Backend().tokenizer.encode(server.format_qwen_prompt(messages))
        backend = Backend(max_context=len(expected))
        self.assertEqual(backend.encode_messages(messages, reserve_gen=1), expected)

    def test_context_trimming_keeps_whole_recent_exchanges(self):
        old = [{"role": "user", "content": "old " * 200}, {"role": "assistant", "content": "old reply"}]
        system = [{"role": "system", "content": "keep system"}]
        recent = [{"role": "user", "content": "question"}, {"role": "assistant", "content": "calling"},
                  {"role": "tool", "content": "result"}, {"role": "user", "content": "followup"}]
        expected = Backend().tokenizer.encode(server.format_qwen_prompt(system + recent))
        # There is space for the old reply alone, but it belongs to a discarded exchange.
        backend = Backend(max_context=len(expected) + 50)
        self.assertEqual(backend.encode_messages(system + old + recent, reserve_gen=1), expected)

    def test_invalid_request_is_json_error(self):
        for body in ([], chat(max_tokens=0), chat(max_tokens="5"), chat(stop=[""]), chat(top_p=0)):
            status, result = request(Backend(), body)
            self.assertEqual((status, result["error"]["type"]), (400, "invalid_request_error"))

    def test_stop_and_unicode_across_batches(self):
        # The stop prefix and a three-byte UTF-8 codepoint each straddle native batches.
        batches = [b"before ", bytes([0xE2]), bytes([0x82]), bytes([0xAC]) + b" E", b"N", b"Dmore", b"tail"]
        for stream in (False, True):
            backend = Backend([(batches, "STATS")])
            status, result = request(backend, chat(stream=stream, stop=["more", "END"]))
            self.assertEqual(status, 200)
            if stream:
                text = "".join(c["choices"][0]["delta"].get("content", "") for c in result)
                finish = result[-1]["choices"][0]["finish_reason"]
            else:
                text = result["choices"][0]["message"]["content"]
                finish = result["choices"][0]["finish_reason"]
            self.assertEqual((text, finish), ("before € ", "stop"))
            self.assertEqual(backend.raw_assistant_cache.bytes, 0)

    def test_opt_in_code_block_stop(self):
        chunks = [b"``", b"`python\r", b"\nx = '```'\n`", b"``\r", b"\nextra", b"\n```sql\ninvalid"]
        for stream in (True, False):
            backend = Backend([(chunks, "STATS")])
            status, response = request(backend, chat(stream=stream, stop_after_code_block=True))
            self.assertEqual(status, 200)
            if stream:
                text = "".join(c["choices"][0]["delta"].get("content", "") for c in response)
            else:
                text = response["choices"][0]["message"]["content"]
            self.assertEqual(text, "```python\r\nx = '```'\n```\r\n")
            self.assertEqual(backend.raw_assistant_cache.bytes, 0)
        _, default = request(Backend([(chunks, "STATS")]), chat())
        self.assertIn("extra", default["choices"][0]["message"]["content"])
        self.assertEqual(request(Backend(), chat(stop_after_code_block="yes"))[0], 400)

    def test_final_incomplete_utf8_and_stop_prefix_are_flushed(self):
        for ids, expected in ((b"hello E", "hello E"), (b"a\xe2", "a\ufffd")):
            _, chunks = request(Backend([([ids], "STATS")]), chat(stream=True, stop="END"))
            text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
            self.assertEqual(text, expected)

    def test_mixed_reasoning_content_and_tool_in_one_native_batch(self):
        ids = [256, *b"think", 257, *b"text", 258, *b'{"name":"f","arguments":{}}</tool_call>']
        _, chunks = request(Backend([([ids], "STATS")]),
                            chat(stream=True, tools=[{"type": "function", "function": {"name": "f"}}]))
        deltas = [c["choices"][0]["delta"] for c in chunks]
        self.assertEqual("".join(d.get("reasoning_content", "") for d in deltas), "think")
        self.assertEqual("".join(d.get("content", "") for d in deltas), "text")
        self.assertEqual([c["function"]["name"] for d in deltas for c in d.get("tool_calls", [])], ["f"])

    def test_guard_continuation_and_budget(self):
        for stream in (False, True):
            backend = Backend([([[256, 65]], "STATS loop_break=1"), ([[66]], "STATS")])
            status, result = request(backend, chat(stream=stream, max_tokens=5))
            self.assertEqual((status, backend.limits), (200, [5, 1]))
            self.assertEqual(backend.prefill_retries, [True, False])
            if stream:
                reasoning = "".join(c["choices"][0]["delta"].get("reasoning_content", "") for c in result)
                answer = "".join(c["choices"][0]["delta"].get("content", "") for c in result)
            else:
                reasoning = result["choices"][0]["message"]["reasoning_content"]
                answer = result["choices"][0]["message"]["content"]
            self.assertEqual((reasoning, answer), ("A", "B"))
            controls = {"role": "user", "content": server.RECOVERY_INSTRUCTION}
            expected = backend.encode_messages(chat()["messages"] + [controls], disable_thinking=True)
            self.assertEqual(backend.prompts[1], expected)
            for history in ({"content": "B", "reasoning_content": "A"}, {"content": "B"}):
                turns = chat()["messages"] + [{"role": "assistant", **history}]
                replay = server.format_qwen_prompt(turns, raw_assistant_cache=backend.raw_assistant_cache)
                self.assertIn(server.CLOSED_THINK + "B<|im_end|>", replay)
                self.assertNotIn(server.RECOVERY_INSTRUCTION, replay)
            backend = Backend([([[256, 65]], "STATS loop_break=1")])
            status, result = request(backend, chat(stream=stream, max_tokens=2))
            final = result[-1] if stream else result
            self.assertEqual((status, backend.limits, final["usage"]["completion_tokens"]), (200, [2], 2))

    def test_repeated_tool_plan_uses_direct_answer_on_this_request(self):
        def rounds(last_result="same", last_reasoning=None, shared=True):
            messages = chat()["messages"]
            for i in range(3):
                reasoning = "Check the two inventories, compare their counts and report the difference. " * 2
                calls = [{"id": f"{i}-{j}", "function": {"name": "inspect", "arguments": json.dumps(arg)}}
                         for j, arg in enumerate([{"step": i}, {"aisle": 1 if shared else i}])]
                messages.append({"role": "assistant", "reasoning_content": (last_reasoning or reasoning)
                                 if i == 2 else reasoning, "content": "Checking both.", "tool_calls": calls})
                messages.extend({"role": "tool", "tool_call_id": call["id"],
                                 "content": last_result if i == 2 and j == 1 else "same"}
                                for j, call in enumerate(calls))
            return messages
        loop = rounds()
        self.assertTrue(server.repeated_tool_plan(loop))
        for ordinary in (loop[:-3], rounds(last_result="changed"), rounds(last_reasoning="new plan" * 20),
                         rounds(shared=False), loop + [{"role": "user", "content": "Try again"}]):
            self.assertFalse(server.repeated_tool_plan(ordinary))
        for enabled in (True, False):
            backend = Backend([([[66]], "STATS")])
            backend.args.think_loop_guard = enabled
            _, result = request(backend, {"messages": loop, "reasoning_effort": "low",
                                          "tools": [{"type": "function", "function": {"name": "inspect"}}]})
            self.assertEqual(result["choices"][0]["message"]["content"], "B")
            prompt = backend.tokenizer.decode(backend.prompts[0])
            self.assertEqual(prompt.endswith(server.CLOSED_THINK), enabled)
            self.assertEqual("three rounds repeated the same plan" in prompt, enabled)

    def test_recovery_keeps_prior_content_and_tool_calls(self):
        tool = {"type": "function", "function": {"name": "f"}}
        ids = [258, *b'{"name":"f","arguments":{}}</tool_call>']
        backend = Backend([([[*b"pre", 256, *b"stalled"]], "STATS loop_break=1"), ([ids], "STATS")],
                          max_context=2048)
        _, result = request(backend, chat(tools=[tool]))
        msg = result["choices"][0]["message"]
        self.assertEqual((msg["content"], msg["tool_calls"][0]["function"]["name"]), ("pre", "f"))
        self.assertTrue(backend.tokenizer.decode(backend.prompts[1]).endswith(server.CLOSED_THINK + "pre"))
        self.assertIn(server.RECOVERY_INSTRUCTION, backend.tokenizer.decode(backend.prompts[1]))
        turns = chat()["messages"] + [msg]
        replay = server.format_qwen_prompt(turns, tools=[tool], raw_assistant_cache=backend.raw_assistant_cache)
        self.assertIn(server.CLOSED_THINK + "pre<tool_call>", replay)
        self.assertNotIn("stalled", replay)

    def test_recovery_keeps_single_closed_block_when_thinking_was_disabled(self):
        backend = Backend([([[256, 65]], "STATS loop_break=1"), ([[66]], "STATS")])
        _, result = request(backend, chat(reasoning_effort="none"))
        retry_prompt = backend.tokenizer.decode(backend.prompts[1])
        self.assertEqual(retry_prompt.count(server.CLOSED_THINK), 1)
        self.assertIn(server.RECOVERY_INSTRUCTION, retry_prompt)
        turns = chat()["messages"] + [result["choices"][0]["message"]]
        replay = server.format_qwen_prompt(turns, raw_assistant_cache=backend.raw_assistant_cache)
        self.assertIn("assistant\n" + server.CLOSED_THINK + "B<|im_end|>", replay)

    def test_recovery_preserves_input_when_instruction_would_exceed_context(self):
        backend = Backend([([[256, 65]], "STATS loop_break=1"), ([[66]], "STATS")], max_context=128)
        _, result = request(backend, chat(reasoning_effort="none", max_tokens=5))
        self.assertEqual(backend.prompts[1], backend.prompts[0])
        self.assertEqual(result["choices"][0]["message"]["content"], "B")

    def test_replay_uses_matching_conversation_prefix(self):
        backend = Backend()
        a = [{"role": "user", "content": "one"}]
        b = [{"role": "user", "content": "two"}]
        _, key = backend.encode_messages(a, with_cache_key=True)
        backend.remember_assistant(key, "ok", "", [], " ok ")
        assistant = {"role": "assistant", "content": "ok"}
        for messages, expected in ((a, " ok "), (b, "ok")):
            prompt = server.format_qwen_prompt(messages + [assistant], raw_assistant_cache=backend.raw_assistant_cache)
            self.assertIn("<|im_start|>assistant\n" + expected + "<|im_end|>", prompt)

    def test_pi_tool_argument_round_trip_keeps_exact_prompt_prefix(self):
        backend = Backend()
        history = [{"role": "user", "content": "Read the file"}]
        _, key = backend.encode_messages(history, with_cache_key=True)
        def call(arguments):
            return {"id": "call_a", "function": {"name": "read", "arguments": arguments}}
        raw = '<think>plan</think>\n<tool_call>\n{"name":"read","arguments":{"path":"a  b","lines":[2,3]}}\n</tool_call>'
        backend.remember_assistant(key, "", "", [call('{"path": "a  b", "lines": [2, 3]}')], raw)
        for args, matches in (('{"path":"a  b","lines":[2,3]}', True),
                              ({"lines": [2, 3], "path": "a  b"}, True),
                              ('{"path":"a b","lines":[2,3]}', False),
                              ('{"path":', False)):
            with self.subTest(args=args):
                msg = {"role": "assistant", "content": None, "tool_calls": [call(args)]}
                prompt = server.format_qwen_prompt(history + [msg], raw_assistant_cache=backend.raw_assistant_cache)
                self.assertEqual(raw in prompt, matches)

    def test_replay_cache_retains_long_chats_and_evicts_by_bytes(self):
        backend = Backend()
        for i in range(80):
            backend.remember_assistant(i.to_bytes(32, "big"), "ok", "", [], f"raw turn {i}")
        for i in (0, 63, 64, 79):
            key = (i.to_bytes(32, "big"), server.assistant_fingerprint("ok", "", []))
            self.assertEqual(backend.raw_assistant_cache.get(key), f"raw turn {i}")

        cache = server.ByteLimitedCache(max_bytes=2 * (sys.getsizeof("x") + server.ByteLimitedCache.entry_bytes))
        cache[1] = cache[2] = "x"
        self.assertEqual(cache.get(1), "x")
        cache[3] = "y"
        self.assertIsNone(cache.get(2))
        self.assertEqual(cache.get(1), "x")
        cache[1] = "a" * cache.max_bytes
        self.assertIsNone(cache.get(1))
        self.assertEqual(cache.get(3), "y")

    def test_repeated_turns_reuse_tokens_without_mutating_cached_inputs(self):
        backend = Backend()
        turns = [{"role": "system", "content": "Keep whitespace"},
                 {"role": "user", "content": "héllo\n"},
                 {"role": "assistant", "content": "  ok"}]
        with patch.object(backend.tokenizer, "encode", wraps=backend.tokenizer.encode) as encode:
            first = backend.encode_messages(turns, reserve_gen=1)
            first.clear()
            encode.reset_mock()
            turns.append({"role": "user", "content": "next"})
            second = backend.encode_messages(turns, reserve_gen=1)
            self.assertEqual(encode.call_count, 2)  # generation prefix and appended user turn
        self.assertEqual(second, backend.tokenizer.encode(server.format_qwen_prompt(turns)))

    def test_repeated_tool_feedback_requires_identical_completed_rounds(self):
        def round_trip(i, args='{"x": 1}', result="same", paired=True):
            key = str(i)
            return [{"role": "assistant", "tool_calls": [{"id": key, "function": {"name": "get", "arguments": args}}]},
                    {"role": "tool", "tool_call_id": key if paired else "other", "content": result}]

        two = round_trip(1) + round_trip(2, '{"x":1}')
        self.assertNotIn("calls used the same tool", server.format_qwen_prompt(two))
        repeated = two + round_trip(3)
        rendered, _ = server._format_qwen_turns(repeated, [], False, None)
        self.assertIn("</tool_response>\n\nThe last 3 calls", rendered[-2][1])
        extended, _ = server._format_qwen_turns(repeated + round_trip(4), [], False, None)
        self.assertEqual(extended[:len(rendered) - 1], rendered[:-1])
        self.assertIn("last 4 calls", extended[-2][1])
        for tail in (round_trip(3, result="changed"), round_trip(3, '{"x":true}'),
                     round_trip(3, paired=False), [{"role": "user", "content": "again"}] + round_trip(3)):
            with self.subTest(tail=tail):
                self.assertNotIn("calls used the same tool", server.format_qwen_prompt(two + tail))


if __name__ == "__main__":
    unittest.main()
