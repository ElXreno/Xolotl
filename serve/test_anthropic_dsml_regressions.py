from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import strata_tokenizer as ST  # noqa: E402
from serve.dsml import DsmlOutputParser  # noqa: E402
from serve.frontend import CACHE_MARK, ChatTemplate, anthropic_to_messages  # noqa: E402
from serve.server import ByteTokenizer, Service, Vision, serve  # noqa: E402
from serve.test_dsv41 import DsEngine, TEMPLATE, call, mini_tokenizer  # noqa: E402
from serve.test_image_ids import KeyedVision, RefEngine, png  # noqa: E402


class AnthropicProtocolRegressions(unittest.TestCase):
    def test_tool_results_reorder_by_tool_use_id(self):
        msgs, _, _ = anthropic_to_messages({
            "messages": [
                {"role": "user", "content": "read a and b"},
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "tu_a", "name": "Read", "input": {"path": "a"}},
                    {"type": "tool_use", "id": "tu_b", "name": "Read", "input": {"path": "b"}},
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "tu_b", "content": "CONTENT_B"},
                    {"type": "tool_result", "tool_use_id": "tu_a", "content": "CONTENT_A"},
                ]},
            ]
        })
        tools = [m for m in msgs if m["role"] == "tool"]
        self.assertEqual([m["content"] for m in tools], ["CONTENT_A", "CONTENT_B"])
        self.assertTrue(all("_call_id" not in m for m in msgs))
        self.assertTrue(all("_call_id" not in c for c in msgs[1]["tool_calls"]))

    def test_tool_result_is_error_marks_string_empty_and_multimodal(self):
        msgs, _, _ = anthropic_to_messages({
            "messages": [
                {"role": "user", "content": "run"},
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "t1", "name": "Bash", "input": {"cmd": "x"}},
                    {"type": "tool_use", "id": "t2", "name": "Bash", "input": {"cmd": "y"}},
                    {"type": "tool_use", "id": "t3", "name": "Read", "input": {"path": "p.png"}},
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "t1", "is_error": True, "content": "permission denied"},
                    {"type": "tool_result", "tool_use_id": "t2", "is_error": True, "content": ""},
                    {"type": "tool_result", "tool_use_id": "t3", "is_error": True, "content": [
                        {"type": "text", "text": "bad image"},
                        {"type": "image", "source": {"type": "url", "url": "p.png"}},
                    ]},
                ]},
            ]
        })
        tools = [m["content"] for m in msgs if m["role"] == "tool"]
        self.assertEqual(tools[0], "[Tool Error]\npermission denied")
        self.assertEqual(tools[1], "[Tool Error]")
        self.assertEqual(tools[2][0], {"type": "text", "text": "[Tool Error]\n"})
        self.assertEqual(tools[2][1], {"type": "text", "text": "bad image"})

    def test_multi_text_blocks_are_separated_without_breaking_cache_marks(self):
        msgs, _, _ = anthropic_to_messages({
            "system": [
                {"type": "text", "text": "x-anthropic-billing-header: cc_version=2.1.170.bf4; cch=b145e;"},
                {"type": "text", "text": "Base system.", "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": "Appended system."},
            ],
            "tools": [
                {"name": "ToolSearch", "description": "search", "input_schema": {"type": "object"}},
                {"name": "mcp__x", "description": "desc", "defer_loading": True, "input_schema": {"type": "object"}},
            ],
            "messages": [
                {"role": "user", "content": [
                    {"type": "text", "text": "<system-reminder>note</system-reminder>"},
                    {"type": "text", "text": "real question"},
                ]},
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "t1", "name": "ToolSearch", "input": {}},
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "t1", "content": [
                        {"type": "text", "text": "found"},
                        {"type": "tool_reference", "tool_name": "mcp__x"},
                    ]},
                ]},
            ],
        })
        sys_text = msgs[0]["content"]
        self.assertIn("cch=fffff;\n\nBase system.", sys_text)
        self.assertIn("\n\nAppended system.", sys_text)
        self.assertIn(CACHE_MARK, sys_text)
        self.assertEqual(msgs[1]["content"], "<system-reminder>note</system-reminder>\n\nreal question")
        self.assertTrue(msgs[3]["content"].startswith("found\n\n### Available Tool Schemas"))


class DsmlPerCallSchemaRegressions(unittest.TestCase):
    TOOLS = [{"name": "lookup", "description": "", "parameters": {"type": "object", "properties": {"id": {}}}}]

    def run_parser(self, text: str, step: int, deferred: bool = False):
        p = DsmlOutputParser(thinking=False, tools=self.TOOLS, stream_tools=True, deferred=deferred)
        evs = []
        for i in range(0, len(text), step):
            evs += p.feed(text[i:i + step])
        evs += p.finish("stop")
        return p, evs

    def test_string_true_does_not_corrupt_subsequent_string_false_in_same_reply(self):
        raw = call(
            ("lookup", [("id", "007", True)]),
            ("lookup", [("id", "7", False)]),
            ("lookup", [("id", '{"k": 1}', False)]),
        )
        for step in (1, 5, 1000):
            with self.subTest(step=step):
                p, evs = self.run_parser(raw, step)
                args = [e.call.arguments for e in evs if e.kind == "tool_call"]
                self.assertEqual(args, [{"id": "007"}, {"id": 7}, {"id": {"k": 1}}])
                self.assertEqual(p.schemas["lookup"]["parameters"]["properties"]["id"], {})

    def test_string_true_applies_to_deferred_undeclared_tool(self):
        raw = call(("mcp__ghidra__get_fn", [("addr", "007", True), ("depth", "3", False)]))
        for step in (1, 7, 1000):
            with self.subTest(step=step):
                _, evs = self.run_parser(raw, step, deferred=True)
                args = [e.call.arguments for e in evs if e.kind == "tool_call"]
                self.assertEqual(args, [{"addr": "007", "depth": 3}])

    def test_missing_gt_on_parameter_recovers_and_never_splits_anthropic_tool_json(self):
        from serve.server import anthropic_events

        tools = [{"name": "bash", "description": "", "parameters": {
            "type": "object",
            "properties": {"command": {"type": "string"}, "notify_after_s": {"type": "integer"}},
        }}]

        class DummySvc:
            def model_for(self, req):
                return "ds41"

        cases = [
            (
                "ok</think>\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"bash\">\n"
                "<｜DSML｜ parameter name=\"command\" string=\"true\">echo hi</｜DSML｜ parameter>\n"
                "<｜DSML｜ parameter name=\"notify_after_s\" 240</｜DSML｜ parameter>\n"
                "</｜DSML｜ invoke>\n</｜DSML｜ calls>",
                {"command": "echo hi", "notify_after_s": 240},
            ),
            (
                "ok</think>\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"bash\">\n"
                "<｜DSML｜ parameter name=\"command\" string=\"true\">echo hi</｜DSML｜ parameter>\n"
                "<｜DSML｜ parameter name=\"notify_after_s\" string=\"false\" 240</｜DSML｜ parameter>\n"
                "</｜DSML｜ invoke>\n</｜DSML｜ calls>",
                {"command": "echo hi", "notify_after_s": 240},
            ),
            (
                "ok</think>\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"bash\">\n"
                "<｜DSML｜ parameter name=\"command\" string=\"true\">echo hi</｜DSML｜ parameter>\n"
                "<｜DSML｜ parameter broken>240</｜DSML｜ parameter>\n"
                "</｜DSML｜ invoke>\n</｜DSML｜ calls>",
                {"command": "echo hi"},
            ),
        ]

        for sample, expected_args in cases:
            for step in (1, 3, 7, 1000):
                with self.subTest(sample=sample[:90], step=step):
                    p = DsmlOutputParser(thinking=True, tools=tools, stream_tools=True)
                    evs = []
                    for i in range(0, len(sample), step):
                        evs += p.feed(sample[i:i + step])
                    evs += p.finish("stop")
                    calls = [e.call for e in evs if e.kind == "tool_call"]
                    self.assertEqual([(c.name, c.arguments) for c in calls], [("bash", expected_args)])
                    self.assertEqual("".join(e.text for e in evs if e.kind == "content").strip(), "")

                    def fake_run():
                        for e in evs:
                            yield ("event", e)
                        yield ("done", {"finish": "stop", "prompt_tokens": 10, "reused": 0, "completion_tokens": 20})

                    blocks = {}
                    for ev_type, payload in anthropic_events(
                        DummySvc(), {"model": "ds41"}, [1] * 10, True, tools, 100, None, run=fake_run()
                    ):
                        if ev_type == "content_block_start":
                            blocks[payload["index"]] = {"type": payload["content_block"]["type"], "json": []}
                        elif ev_type == "content_block_delta":
                            d = payload["delta"]
                            if d["type"] == "input_json_delta":
                                self.assertEqual(blocks[payload["index"]]["type"], "tool_use")
                                blocks[payload["index"]]["json"].append(d["partial_json"])
                    tool_blocks = [b for b in blocks.values() if b["type"] == "tool_use"]
                    self.assertEqual(len(tool_blocks), 1)
                    self.assertEqual(json.loads("".join(tool_blocks[0]["json"])), expected_args)


class ServerRegressions(unittest.TestCase):
    def test_reasoning_close_retry_skips_when_rescued_tool_call_is_pending(self):
        class CountingDsEngine(DsEngine):
            def __init__(self, tok, script, max_context=8192):
                super().__init__(tok, script, max_context=max_context)
                self.generate_calls = 0

            def generate(self, ids, max_new, sampling, cancel, embeddings=None):
                self.generate_calls += 1
                yield from super().generate(ids, max_new, sampling, cancel, embeddings)

        tok = mini_tokenizer()
        script = "need to check" + call(("get_weather", [("city", "Zagreb", True)]))
        engine = CountingDsEngine(tok, script, max_context=8192)
        svc = Service(engine, tok, ChatTemplate(TEMPLATE))
        svc.set_family("deepseek41")
        svc.reasoning_close_retry = True
        tools = [{"name": "get_weather", "description": "w",
                  "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}]
        ids, thinking, max_new = svc.prepare([{"role": "user", "content": "weather?"}], tools, {}, 400)
        from threading import Event as Cancel
        evs = [x for kind, x in svc.run(ids, thinking, tools, max_new, {}, Cancel()) if kind == "event"]
        calls = [(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"]
        self.assertEqual(calls, [("get_weather", {"city": "Zagreb"})])
        self.assertEqual(engine.generate_calls, 1)

    def test_dsml_user_defined_literal_stays_plain_in_user_text(self):
        tok = mini_tokenizer()
        dsml_id = tok.special_tokens["｜DSML｜"]
        svc = Service(DsEngine(tok, "ok", max_context=8192), tok, ChatTemplate(TEMPLATE))
        svc.set_family("deepseek41")
        ids = svc.encode_prompt([{"role": "user", "content": "quote ｜DSML｜ here"}], None, {"enable_thinking": False})
        self.assertNotIn(dsml_id, ids)
        self.assertIn("quote ｜DSML｜ here", tok.decode(ids))

    def test_restore_reasoning_ignores_cache_marks(self):
        svc = Service.__new__(Service)
        svc.recent_reasoning = __import__("collections").OrderedDict()
        svc.reasoning_mu = __import__("threading").Lock()
        mark = CACHE_MARK + "a" * 32
        key = svc._answer_key("the answer")
        svc.recent_reasoning[key] = [("<|im_start|>user\nhello world<|im_end|><|im_start|>assistant\n", "my thought")]
        msgs = [
            {"role": "user", "content": "hello world" + mark},
            {"role": "assistant", "content": "the answer" + mark},
            {"role": "user", "content": "next"},
        ]
        svc._restore_reasoning_locked(msgs, False)
        self.assertEqual(msgs[1].get("reasoning_content"), "my thought")

    def test_tool_image_uses_keyed_path_without_double_encode_and_calls_turn_done(self):
        class CountingKeyedVision(KeyedVision):
            def __init__(self, d):
                super().__init__(d)
                self.turns_done = 0
                self.persistent_images = True

            def persistence_namespace(self):
                return "ns1"

            def turn_done(self):
                self.turns_done += 1

        with tempfile.TemporaryDirectory() as tmp:
            vision = CountingKeyedVision(tmp)
            tok = ByteTokenizer()
            engine = RefEngine(tok, "ok", max_context=32768)
            svc = Service(engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"), vision=vision)
            messages = [
                {"role": "user", "content": "look"},
                {"role": "tool", "content": [{"type": "image", "source": png(1)}]},
            ]
            svc.prepare(messages, None, {"enable_thinking": False}, max_new=16)
            svc.drop_embeddings()
            self.assertEqual(vision.encodes, 1)
            self.assertEqual(vision.turns_done, 1)

    def test_ds41_image_placeholder_does_not_collide_with_many_control_tokens(self):
        b2u = ST.bytes_to_unicode()
        many_controls = [(f"<|ctrl_{i}|>", 3) for i in range(25)]
        specials = [("<｜begin▁of▁sentence｜>", 3), ("<｜end▁of▁sentence｜>", 3)] + many_controls
        tok = ST.Tokenizer([s for s, _ in specials] + [b2u[b] for b in range(256)], [],
                           [t for _, t in specials] + [1] * 256, "deepseek3", {"bos": 0, "eos": 1})
        from serve.frontend import CONTROL_MARK0, literal_tags
        lits = literal_tags(tok.special_tokens)
        self.assertIn(chr(CONTROL_MARK0 + 16), lits.values())
        placeholder = "<｜deepseek_image｜>"
        mark = chr(max((ord(v) for v in lits.values()), default=CONTROL_MARK0 - 1) + 1)
        merged = {**lits, placeholder: mark}
        self.assertEqual(len(set(merged.values())), len(merged))

    def test_conversation_slots_defaults_to_64_for_ds41(self):
        from serve.server import conversation_slots

        class DummyEngine:
            def __init__(self, spawn):
                self.spawn = spawn
                self.info = {}

        self.assertEqual(conversation_slots(DummyEngine(("/bin/ds41_generate", ["--serve", "--ctx", "524288"]))), 64)
        self.assertEqual(conversation_slots(DummyEngine(("/bin/ds41_generate", ["--serve", "--conv-slots", "16"]))), 16)
        self.assertIsNone(conversation_slots(DummyEngine(("/bin/ds41_generate", ["--serve", "--no-conv-cache"]))))
        self.assertIsNone(conversation_slots(DummyEngine(("/bin/ds41_generate", ["--serve", "--conv-cache", "0"]))))

    def test_anthropic_preserve_thinking_and_ds41_template(self):
        sys.path.insert(0, str(ROOT / "tools/v41"))
        import dsv41_encoding as E
        _, _, kw = anthropic_to_messages({
            "messages": [{"role": "user", "content": "hi"}],
            "chat_template_kwargs": {"preserve_thinking": True},
        })
        self.assertTrue(kw.get("preserve_thinking"))
        msgs = [
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "a1", "reasoning_content": "thought-1"},
            {"role": "user", "content": "q2"},
        ]
        dropped = E.encode_messages(msgs, thinking_mode="thinking", drop_thinking=True)
        kept = E.encode_messages(msgs, thinking_mode="thinking", drop_thinking=False)
        self.assertNotIn("thought-1", dropped)
        self.assertIn("thought-1", kept)

    def test_keep_tool_prefix_header_with_tool_choice_none(self):
        import http.server
        import json
        import threading
        import urllib.request
        from serve.server import make_handler

        class RecordingDsEngine(DsEngine):
            def __init__(self, tok, script):
                super().__init__(tok, script, max_context=8192)
                self.seen_ids = []

            def generate(self, ids, max_new, sampling, cancel, embeddings=None):
                self.seen_ids.append(list(ids))
                yield from super().generate(ids, max_new, sampling, cancel, embeddings)

        tok = mini_tokenizer()
        engine = RecordingDsEngine(tok, "Final summary.")
        svc = Service(engine, tok, ChatTemplate(TEMPLATE))
        svc.set_family("deepseek41")
        httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), make_handler(svc))
        th = threading.Thread(target=httpd.serve_forever, daemon=True)
        th.start()
        try:
            url = f"http://127.0.0.1:{httpd.server_address[1]}/v1/messages"
            tools = [{"name": "Read", "description": "Read a file",
                      "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}}}]
            base_body = {
                "model": "deepseek-v4.1-flash",
                "max_tokens": 64,
                "stream": False,
                "tools": tools,
                "messages": [{"role": "user", "content": "summarize"}],
            }
            req1 = urllib.request.Request(url, data=json.dumps(base_body).encode(),
                                          headers={"Content-Type": "application/json", "anthropic-version": "2023-06-01"})
            with urllib.request.urlopen(req1, timeout=10) as r1:
                self.assertEqual(r1.status, 200)
            req2 = urllib.request.Request(
                url,
                data=json.dumps({**base_body, "tool_choice": {"type": "none"}}).encode(),
                headers={
                    "Content-Type": "application/json",
                    "anthropic-version": "2023-06-01",
                    "X-Strata-Keep-Tool-Prefix": "1",
                },
            )
            with urllib.request.urlopen(req2, timeout=10) as r2:
                self.assertEqual(r2.status, 200)
                body2 = json.loads(r2.read().decode())
            self.assertEqual(engine.seen_ids[0], engine.seen_ids[1])
            self.assertEqual([b["type"] for b in body2["content"]], ["text"])
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_keep_tool_prefix_tool_choice_none_blocks_dsml_and_deferred(self):
        import http.server
        import json
        import threading
        import urllib.request
        from serve.server import make_handler

        tok = mini_tokenizer()
        script = '<think>plan</think>Answer only.\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="Read">\n<｜DSML｜ parameter name="path" string="true">/etc/hosts</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>'
        engine = DsEngine(tok, script, max_context=8192)
        svc = Service(engine, tok, ChatTemplate(TEMPLATE))
        svc.set_family("deepseek41")
        httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), make_handler(svc))
        th = threading.Thread(target=httpd.serve_forever, daemon=True)
        th.start()
        try:
            url = f"http://127.0.0.1:{httpd.server_address[1]}/v1/messages"
            tools = [
                {"name": "Read", "description": "Read a file",
                 "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}}},
                {"name": "DeferredTool", "description": "Hidden", "defer_loading": True,
                 "input_schema": {"type": "object", "properties": {}}},
            ]
            body = {
                "model": "deepseek-v4.1-flash",
                "max_tokens": 128,
                "stream": False,
                "tools": tools,
                "tool_choice": {"type": "none"},
                "messages": [{"role": "user", "content": "summarize"}],
            }
            req = urllib.request.Request(
                url,
                data=json.dumps(body).encode(),
                headers={
                    "Content-Type": "application/json",
                    "anthropic-version": "2023-06-01",
                    "X-Strata-Keep-Tool-Prefix": "1",
                },
            )
            with urllib.request.urlopen(req, timeout=10) as r:
                self.assertEqual(r.status, 200)
                resp = json.loads(r.read().decode())
            types = [b["type"] for b in resp["content"]]
            self.assertNotIn("tool_use", types)
            self.assertEqual(resp["stop_reason"], "stop_sequence")
            text = "".join(b.get("text", "") for b in resp["content"] if b["type"] == "text")
            self.assertIn("Answer only.", text)
            self.assertNotIn("DSML", text)
        finally:
            httpd.shutdown()
            httpd.server_close()


if __name__ == "__main__":
    unittest.main()
