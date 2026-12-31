#!/usr/bin/env python3
"""The server end to end against tests/fake_engine.py.   TRIDEM_TEST_GGUF=model.gguf python tests/test_server.py"""
import base64, http.client, io, json, os, re, shutil, signal, socket, subprocess, sys, tempfile, threading, time, unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "server"))
from PIL import Image
from tridem_server import chat, launch
from tridem_server.lifetime import Lifetime
from tridem_server.gguf_meta import read_metadata
from tridem_server.tokenizer import TekkenTokenizer
GGUF = os.environ["TRIDEM_TEST_GGUF"]; TOK = TekkenTokenizer(read_metadata(GGUF)); C = TOK.control; KEY = "test-key"
E = TOK.encode
TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "d", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]
def port():
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); return s.getsockname()[1]
def png(w, h, mode="RGB", color=(1, 2, 3)):
    b = io.BytesIO(); Image.new(mode, (w, h), color).save(b, "PNG"); return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()

class T(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp(); cls.port = port(); cls.err = open(cls.dir + "/server.log", "w")
        cls.reply(ids=[2])
        cls.p = subprocess.Popen([sys.executable, "-m", "tridem_server", "-m", GGUF, "--engine", str(ROOT / "tests/fake_engine.py"), "--mmproj", GGUF, "--port", str(cls.port),
                                  "--max-queue", "2", "--totals-file", cls.dir + "/totals.json"], cwd=ROOT / "server", env={**os.environ, "FAKE_DIR": cls.dir, "TMPDIR": cls.dir, "TRIDEM_API_KEY": KEY}, stderr=cls.err)
        for _ in range(100):
            try:
                if cls.get("/health")[0] == 200: return
            except OSError: pass
            time.sleep(.1)
        raise RuntimeError(open(cls.dir + "/server.log").read())
    @classmethod
    def tearDownClass(cls):
        cls.p.send_signal(signal.SIGTERM); assert cls.p.wait(15) == 0, cls.p.returncode
        assert cls.seen()[-1] == {"quit": True}, cls.seen()[-1]
    @classmethod
    def reply(cls, **k):
        with open(cls.dir + "/reply.tmp", "w") as f: json.dump(k, f)
        os.replace(cls.dir + "/reply.tmp", cls.dir + "/reply.json")
    @classmethod
    def seen(cls): return [json.loads(l) for l in open(cls.dir + "/seen.jsonl")]
    def last(self): return [s for s in self.seen() if "ids" in s][-1]
    @classmethod
    def get(cls, path, key=KEY):
        c = http.client.HTTPConnection("127.0.0.1", cls.port, timeout=20); c.request("GET", path, headers={"Authorization": "Bearer " + key} if key else {})
        r = c.getresponse(); return r.status, json.loads(r.read())
    def post(self, body, path="/v1/chat/completions", key=KEY, raw=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=20)
        c.request("POST", path, raw if raw is not None else json.dumps(body), {"Authorization": "Bearer " + key, "Content-Type": "application/json"})
        r = c.getresponse(); return r.status, json.loads(r.read())
    def stream(self, body, path="/v1/chat/completions"):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=20)
        c.request("POST", path, json.dumps({**body, "stream": True}), {"Authorization": "Bearer " + KEY}); r = c.getresponse()
        self.assertEqual(r.status, 200); self.assertIn("text/event-stream", r.headers["Content-Type"])
        data = r.read().decode(); self.assertTrue(data.endswith("data: [DONE]\n\n"))
        return [json.loads(l[6:]) for l in data.split("\n") if l.startswith("data: {")], data
    def ask(self, text="hi", **k): return {"messages": [{"role": "user", "content": text}], **k}

    def test_auth_and_cards(self):
        self.assertEqual(self.get("/v1/models", key=None)[0], 401); self.assertEqual(self.post(self.ask(), key="wrong")[0], 401)
        self.assertEqual(self.get("/health", key=None)[0], 200); self.assertEqual(self.get("/nope")[0], 404)
        s, d = self.get("/v1/models"); m = d["data"][0]
        self.assertEqual((s, m["id"], m["context_length"], m["max_output_tokens"]), (200, "mistral-5-nano", 4096, 4096))
        self.assertEqual(m["architecture"]["input_modalities"], ["text", "image"]); self.assertEqual(m["capabilities"]["thinking_modes"], ["low", "high", "max"])
        self.assertEqual(m["default_parameters"], {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}); self.assertEqual(self.get("/v1/models/mistral-5-nano")[0], 200)
        self.assertFalse(self.seen()[0]["key"], "the engine must not get the API key")
    def other(self, d, **env):
        """another server, with an engine that behaves differently -> (process, get(path))"""
        with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
        p = subprocess.Popen([sys.executable, "-m", "tridem_server", "-m", GGUF, "--engine", str(ROOT / "tests/fake_engine.py"), "--port", str(port)], cwd=ROOT / "server", stderr=open(d + "/log", "w"), env={**os.environ, "FAKE_DIR": d, **env})
        def get(path):
            for _ in range(100):
                try: c = http.client.HTTPConnection("127.0.0.1", port, timeout=20); c.request("GET", path); r = c.getresponse(); return r.status, json.loads(r.read())
                except OSError: time.sleep(.1)
            raise RuntimeError(open(d + "/log").read())
        get.port, get.cards = port, lambda: get("/status")[1]["cards"]; return p, get
    def test_the_speed_test(self):
        """tests/bench.py finds everything it needs in this server; the stand-in for the engine cannot know the codes in the texts"""
        with tempfile.TemporaryDirectory() as d:
            Path(d, "reply.json").write_text(json.dumps({"ids": E("one two three four"), "repeat": True, "delay": .0002})); p, get = self.other(d, FAKE_CTX="131072")
            while get("/health")[0] != 200: time.sleep(.1)
            cards = get.cards()
            r = subprocess.run([sys.executable, str(ROOT / "tests/bench.py"), "http://127.0.0.1:%d" % get.port, "--out", d + "/out"], capture_output=True, text=True, timeout=120); p.send_signal(signal.SIGTERM); p.wait(15)
            self.assertEqual(re.findall(r"^  (.*)$", r.stdout, re.M), ["%d tokens of text: 0 of 3 codes found" % n for n in (8000, 16000, 93000)] + ([] if cards else ["no cards or no CPU"]), r.stdout + r.stderr)
            x = json.loads(next(Path(d, "out").iterdir()).read_text()); self.assertEqual(([w["tokens"] for w in x["writing"].values()], x["chats"]["tokens"], x["settings"]["context"]), ([3000] * 3, 2400, 131072))
    def test_loading(self):
        with tempfile.TemporaryDirectory() as d:
            p, get = self.other(d, FAKE_LOAD="2")
            try:
                seen = []
                while not seen or seen[-1][0] != 200 and len(seen) < 150:
                    a, b = get("/v1/models"), get("/v1/models/mistral-5-nano"); time.sleep(.1)
                    seen.append((a[0], a[1]["data"][0]["status"]["value"])); self.assertEqual((a[1]["data"][0]["id"], b[1]["id"]), ("mistral-5-nano",) * 2)
                self.assertEqual(sorted(set(seen)), [(200, "loaded"), (503, "loading")])
            finally: p.terminate(); p.wait(15)
    def no_ram(self, **env):
        with tempfile.TemporaryDirectory() as d:
            p, get = self.other(d, FAKE_LOAD="0.5", **env)
            try:
                for _ in range(60):
                    s = get("/status")[1]
                    if s["state"] == "failed": break
                    time.sleep(.1)
                self.assertEqual(s["state"], "failed"); self.assertIn("RAM ran out", s["why"]); time.sleep(3)
                self.assertIsNone(p.poll()); self.assertEqual(get("/health"), (503, {"status": "failed", "active": 0, "slots": 1})); self.assertEqual(get("/v1/models")[1]["data"][0]["status"]["value"], "failed")
                self.assertEqual(open(d + "/log").read().count("the engine ended"), 1)
            finally: p.terminate(); p.wait(15)
    def test_no_ram_while_loading(self):
        """killed, or ended for lack of RAM, before it was ready: say why and stay, do not load again and again"""
        self.no_ram(FAKE_KILL="1"); self.no_ram(FAKE_EXIT="12")
    def test_plain_and_thinking(self):
        ids = [C["[THINK]"]] + E("Let me see… 日本") + [C["[/THINK]"]] + E("Hello 👩‍💻!") + [2]; self.reply(ids=ids)
        s, d = self.post(self.ask(temperature=0.5, seed=7, max_tokens=100)); m = d["choices"][0]["message"]
        self.assertEqual((s, m["content"], m["reasoning_content"], d["choices"][0]["finish_reason"]), (200, "Hello 👩‍💻!", "Let me see… 日本", "stop"))
        self.assertEqual(d["usage"]["completion_tokens"], len(ids)); self.assertEqual(d["usage"]["prompt_tokens_details"]["cached_tokens"], 5)
        self.assertEqual(d["usage"]["completion_tokens_details"]["reasoning_tokens"], len(E("Let me see… 日本"))); self.assertEqual(d["timings"]["draft_n_accepted"], 3)
        l = self.last(); self.assertEqual(l["max_new"], 100); self.assertEqual({k: l["kv"][k] for k in ("temperature", "top_p", "min_p", "seed")}, {"temperature": "0.5", "top_p": "1.0", "min_p": "0.005", "seed": "7"})
    def test_stream_equals_plain(self):
        self.reply(ids=[C["[THINK]"]] + E("thinking é") + [C["[/THINK]"]] + E("done 👍🏽 ok") + [2], delay=.002, pp=3)
        ev, _ = self.stream(self.ask(stream_options={"include_usage": True}, return_progress=True)); ch = [e["choices"][0] for e in ev if e["choices"]]
        self.assertEqual("".join(c["delta"].get("content") or "" for c in ch), "done 👍🏽 ok"); self.assertEqual("".join(c["delta"].get("reasoning_content", "") for c in ch), "thinking é")
        self.assertEqual([c["finish_reason"] for c in ch if c["finish_reason"]], ["stop"]); self.assertIn("usage", ev[-1]); self.assertEqual(ev[-1]["choices"], [])
        ev2, _ = self.stream(self.ask(stream_options={"include_usage": True, "continuous_usage_stats": True})); n = [e["usage"]["completion_tokens"] for e in ev2]; self.assertEqual(n, sorted(n)); self.assertEqual(n[-1], ev[-1]["usage"]["completion_tokens"])
        pr = [e["prompt_progress"] for e in ev if "prompt_progress" in e]; self.assertEqual(pr[0]["cache"], 5); self.assertEqual(pr[0]["processed"], 8)
    def test_tool_calls(self):
        args = '{"city": "Zürich"}'
        self.reply(ids=E("Checking.") + [C["[TOOL_CALLS]"]] + E("get_weather") + [C["[ARGS]"]] + E(args) + [C["[TOOL_CALLS]"]] + E("get_weather") + [C["[ARGS]"]] + E("{}") + [2])
        s, d = self.post(self.ask(tools=TOOLS)); c = d["choices"][0]
        self.assertEqual((c["finish_reason"], c["message"]["content"]), ("tool_calls", "Checking.")); self.assertEqual([t["function"]["arguments"] for t in c["message"]["tool_calls"]], [args, "{}"])
        self.assertEqual(len({t["id"] for t in c["message"]["tool_calls"]}), 2)
        ev, _ = self.stream(self.ask(tools=TOOLS)); calls = {}
        for e in ev:
            for t in e["choices"][0]["delta"].get("tool_calls", []) if e["choices"] else []:
                q = calls.setdefault(t["index"], {"a": ""}); q["a"] += t["function"].get("arguments", ""); q.update({k: t[k] for k in ("id",) if k in t}); q["n"] = t["function"].get("name", q.get("n"))
        self.assertEqual([(calls[i]["n"], calls[i]["a"]) for i in (0, 1)], [("get_weather", args), ("get_weather", "{}")])
    def test_tool_choice(self):
        think = [C["[THINK]"]] + E("weather, so") + [C["[/THINK]"]]; named = {"type": "function", "function": {"name": "get_weather"}}
        def both(body):   # the same answer plain and streamed
            s, d = self.post(body); m = d["choices"][0]["message"]; ev, _ = self.stream(body); ds = [e["choices"][0]["delta"] for e in ev if e["choices"]]
            self.assertEqual("".join(t["function"].get("arguments", "") for x in ds for t in x.get("tool_calls", [])), m["tool_calls"][0]["function"]["arguments"])
            self.assertEqual(("".join(x.get("content") or "" for x in ds), "".join(x.get("reasoning_content", "") for x in ds)), ("", "weather, so")); return m, d
        args = '{"city": "Oslo"}'
        self.reply(ids=think + E("It is cold.") + [2], delay=.003, after={"ids": E("get_weather") + [C["[ARGS]"]] + E(args) + [2]})      # would answer in text
        m, d = both(self.ask(tools=TOOLS, tool_choice="required")); self.assertEqual((m["tool_calls"][0]["function"], m["content"], m["reasoning_content"]), ({"name": "get_weather", "arguments": args}, None, "weather, so"))
        self.assertEqual(self.last()["ids"][-len(think) - 1:], think + [C["[TOOL_CALLS]"]]); self.assertEqual(d["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual(d["usage"]["completion_tokens"], len(think) + len(E("get_weather")) + len(E(args)) + 2)
        self.reply(ids=think + E("It is cold.") + [2], delay=.003, after={"ids": E(args) + [2]})
        m, d = both(self.ask(tools=TOOLS, tool_choice=named)); self.assertEqual(m["tool_calls"][0]["function"], {"name": "get_weather", "arguments": args})
        self.assertEqual(self.last()["ids"][-len(think) - len(E("get_weather")) - 2:], think + [C["[TOOL_CALLS]"]] + E("get_weather") + [C["[ARGS]"]])
        self.reply(ids=think + [C["[TOOL_CALLS]"]] + E("get_weather") + [C["[ARGS]"]] + E("{}") + [2]); n = len([x for x in self.seen() if "ids" in x])     # calls by itself: one generation
        m, d = both(self.ask(tools=TOOLS, tool_choice="required")); self.assertEqual(m["tool_calls"][0]["function"], {"name": "get_weather", "arguments": "{}"}); self.assertEqual(len([x for x in self.seen() if "ids" in x]), n + 2)
        self.reply(ids=think, repeat=True); s, d = self.post(self.ask(tools=TOOLS, tool_choice="required", max_tokens=3)); self.assertEqual(d["choices"][0]["finish_reason"], "length")
        self.reply(ids=E("x") + [2]); self.post(self.ask(tools=TOOLS, tool_choice="none")); self.assertNotIn(C["[AVAILABLE_TOOLS]"], self.last()["ids"])
        self.assertEqual(self.post(self.ask(tools=TOOLS, tool_choice={"type": "function", "function": {"name": "x"}}))[0], 400)
    def test_effort(self):
        self.reply(ids=[2])
        for body, want in (({}, "high"), ({"reasoning_effort": "none"}, "low"), ({"reasoning_effort": "xhigh"}, "max"), ({"reasoning": {"effort": "medium"}}, "high"), ({"reasoning": {"enabled": False}}, "low"),
                           ({"thinking": {"type": "disabled"}}, "low"), ({"enable_thinking": False}, "low"), ({"chat_template_kwargs": {"enable_thinking": False}}, "low"), ({"reasoning_effort": "weird"}, "high")):
            self.assertEqual(self.post(self.ask(**body))[0], 200); self.assertIn('{"reasoning_effort": "%s"}' % want, TOK.decode(self.last()["ids"]), body)
    def test_reply_tokens_come_back(self):
        odd = [t for c in "strange" for t in E(c)]; self.assertNotEqual(odd, E("strange")); self.reply(ids=[C["[THINK]"]] + E("r") + [C["[/THINK]"]] + odd + [2])
        self.post(self.ask("first")); first = self.last()["ids"]; hist = [{"role": "user", "content": "first"}, {"role": "assistant", "content": "strange", "reasoning_content": "r"}, {"role": "user", "content": "second"}]
        self.post({"messages": hist}); self.assertEqual(self.last()["ids"][:len(first) + len(odd) + 4], first + [C["[THINK]"]] + E("r") + [C["[/THINK]"]] + odd + [2])
    def test_stop_string(self):
        self.reply(ids=E("one two three four five six"), repeat=True, delay=.005); s, d = self.post(self.ask(stop=["ree f"]))
        self.assertEqual((d["choices"][0]["message"]["content"], d["choices"][0]["finish_reason"]), ("one two th", "stop")); self.assertEqual(self.seen()[-1]["end"], "cancel")
        self.reply(ids=E("abc thr") + [2]); self.assertEqual(self.post(self.ask(stop="three"))[1]["choices"][0]["message"]["content"], "abc thr")
    def test_length(self):
        self.reply(ids=E("word "), repeat=True); s, d = self.post(self.ask(max_tokens=9)); self.assertEqual((d["choices"][0]["finish_reason"], d["usage"]["completion_tokens"]), ("length", 9))
    def test_client_leaves(self):
        for stream in (True, False):
            self.reply(ids=E("word "), repeat=True, delay=.02); b = json.dumps(self.ask(stream=stream)).encode(); s = socket.create_connection(("127.0.0.1", self.port))
            s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer %s\r\nContent-Length: %d\r\n\r\n" % (KEY.encode(), len(b)) + b); time.sleep(.4); rid = self.last()["rid"]; s.close()
            for _ in range(60):
                if any(x.get("rid") == rid and x.get("end") == "cancel" for x in self.seen()): break
                time.sleep(.1)
            else: self.fail("not cancelled, stream=%s" % stream)
    def test_pictures(self):
        self.reply(ids=E("ok") + [2]); body = {"messages": [{"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "image_url", "image_url": {"url": png(60, 30)}}, {"type": "text", "text": "b"}, {"type": "image_url", "image_url": {"url": png(8, 8, "RGBA", (9, 9, 9, 0))}}]}]}
        self.assertEqual(self.post(body)[0], 200); l = self.last(); I, B, N = C["[IMG]"], C["[IMG_BREAK]"], C["[IMG_END]"]
        st, w, h, px = l["pics"][0]; self.assertEqual((w, h, px), (60, 30, [1, 2, 3])); self.assertEqual(l["ids"][st:st + 8], [I, I, I, B, I, I, I, N]); self.assertEqual(l["pics"][1][1:], [8, 8, [255] * 3]); self.assertEqual(l["ids"][l["pics"][1][0]:][:2], [I, N])
        for url in ("http://127.0.0.1/x.png", "file:///etc/passwd", "data:image/png;base64,AAAA", "data:image/png;base64,***", None):
            self.assertEqual(self.post({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}]}]})[0], 400, url)
        self.assertEqual(len(list(Path(self.dir).glob("tridem-*"))), 1); self.assertEqual(list(Path(self.dir).glob("tridem-*/*.pictures")), [])
    def test_chat_page(self):
        page = [("/", "text/html"), ("/app.js", "text/javascript"), ("/early.js", "text/javascript"), ("/app.css", "text/css"), ("/icon.svg", "image/svg+xml")]
        for path, kind in page + [("/fonts/" + f.name, "font/woff2") for f in (ROOT / "server/tridem_server/web/fonts").glob("*.woff2")]:
            c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=20); c.request("GET", path); r = c.getresponse(); b = r.read()
            self.assertEqual(r.status, 200); self.assertTrue(r.headers["Content-Type"].startswith(kind)); self.assertIn("script-src 'self'", r.headers["Content-Security-Policy"]); self.assertGreater(len(b), 250)
        self.assertIn("immutable", r.headers["Cache-Control"]); css = (ROOT / "server/tridem_server/web/app.css").read_text(); self.assertEqual({"/" + u for u in re.findall(r"url\(([^)]+)\)", css)}, {p for p, k in [("/fonts/" + f.name, 0) for f in (ROOT / "server/tridem_server/web/fonts").glob("*.woff2")]})
        self.assertEqual(self.get("/app.py", key=None)[0], 401); self.assertEqual(self.get("/../app.py")[0], 404)
    def test_status(self):
        self.assertEqual(self.get("/status", key=None)[0], 401); self.reply(ids=E("word "), repeat=True, delay=.02, pp=3); n = self.get("/status")[1]["totals"]["requests"]
        t = threading.Thread(target=self.post, args=(self.ask("a secret", max_tokens=60),)); t.start(); time.sleep(.6); s = self.get("/status")[1]
        self.assertEqual((s["state"], s["slots"], s["context"], s["running"][0]["phase"]), ("ready", 4, 4096, "writing")); self.assertGreater(s["running"][0]["written"], 5); self.assertGreater(s["memory"]["total"], 0); t.join()
        s = self.get("/status")[1]; r = s["recent"][0]; self.assertEqual((s["running"], s["totals"]["requests"], r["written"], r["cached"], r["end"]), ([], n + 1, 60, 5, "length")); self.assertNotIn("secret", json.dumps(s))
        self.assertEqual(s["experts"], {"total": 14336, "ram": 24000 << 20}); self.assertEqual([c.get("experts") for c in s["cards"][:3]], [2760, 2760, 2740][:len(s["cards"])]); self.assertTrue(s["cpu_name"])
    def test_cpu_temperature(self):
        from tridem_server.status import Computer
        with tempfile.TemporaryDirectory() as d:
            for i, (name, value) in enumerate((("nvme", "71000"), ("k10temp", "64625"), ("coretemp", "not a number"))):
                h = Path(d, "hwmon%d" % i); h.mkdir(); (h / "name").write_text(name + "\n"); (h / "temp1_input").write_text(value + "\n")
            self.assertEqual(Computer().temperature(d), 65); self.assertIsNone(Computer().temperature(d + "/none"))
    def test_lifetime(self):
        read = lambda: self.get("/status")[1]["lifetime"]; gone = lambda a: {k: v - a[k] for k, v in read().items()}
        def leave(first, **k):       # a client that goes away after `first` seconds
            self.reply(ids=E("word "), repeat=True, delay=.02, **k); c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=20)
            c.request("POST", "/v1/chat/completions", json.dumps(self.ask("one two three four", max_tokens=900, stream=True)), {"Authorization": "Bearer " + KEY}); r = c.getresponse(); time.sleep(first); r.close(); c.close()
            for _ in range(100):
                time.sleep(.05)
                if not self.get("/status")[1]["running"]: break
            time.sleep(.2); return len(self.last()["ids"])
        a = read(); self.reply(ids=E("a b c") + [2]); u = self.post(self.ask())[1]["usage"]; self.assertEqual(gone(a), {"since": 0, "requests": 1, "prompt": u["prompt_tokens"], "cached": 5, "written": u["completion_tokens"]})
        a = read(); n = leave(.6, pp=3); d = gone(a); self.assertEqual((d["requests"], d["prompt"], d["cached"]), (1, n, 5)); self.assertGreater(d["written"], 5)         # left while it wrote: the whole prompt was used
        self.assertEqual(json.load(open(self.dir + "/totals.json")), read())
        f = self.dir + "/t.json"; t = Lifetime(f); t.add(requests=1, prompt=7, cached=2, written=3); self.assertEqual(Lifetime(f).read(), t.read()); self.assertEqual(t.read()["prompt"], 7)      # kept
        for broken in ("", "[1", '{"since": 1}', '{"since": 1, "requests": -1, "prompt": 0, "cached": 0, "written": 0}', '{"since": 1, "requests": "2", "prompt": 0, "cached": 0, "written": 0}'):
            Path(f).write_text(broken); t = Lifetime(f); self.assertEqual(t.read()["requests"], 0); t.add(requests=2); self.assertEqual(Lifetime(f).read()["requests"], 2)
        t = Lifetime(self.dir + "/no/such/t.json"); t.add(written=4); self.assertEqual(t.read()["written"], 4); self.assertEqual(Lifetime().read()["written"], 0)                               # counts anyway
    def test_context(self):
        self.reply(ids=[C["[THINK]"]] + E("why") + [C["[/THINK]"]] + E("because") + [2])
        body = {"messages": [{"role": "system", "content": "be brief"}, {"role": "user", "content": [{"type": "image_url", "image_url": {"url": png(60, 30)}}, {"type": "text", "text": "one two"}]},
                             {"role": "assistant", "content": "three", "reasoning_content": "four five six"}, {"role": "user", "content": "seven"}], "return_context": True, "tools": TOOLS}
        s, d = self.post(body); x = d["context"]; ids = self.last()["ids"]
        self.assertEqual((x.pop("limit"), sum(x.values())), (4096, d["usage"]["prompt_tokens"])); self.assertEqual((x["pictures"], x["messages"], x["answers"], x["thinking"]), (8, len(E("one two")) + len(E("seven")) + 4, len(E("three")) + 1, len(E("four five six")) + 2))
        self.assertGreater(x["instructions"], len(E("be brief"))); self.assertEqual(len(ids), sum(x.values()))
        ev, _ = self.stream({**body, "stream_options": {"include_usage": True, "continuous_usage_stats": True}}); self.assertEqual([e["context"] for e in ev if "context" in e], [{"limit": 4096, **x}])
        self.assertEqual(ev[-2]["usage"]["completion_tokens_details"], ev[-1]["usage"]["completion_tokens_details"]); self.assertNotIn("context", self.post(self.ask())[1])
    def test_cpu_name(self):
        from tridem_server.status import short_name
        for name, want in (("Intel(R) Core(TM) i9-7920X CPU @ 2.90GHz", "i9-7920X"), ("AMD Ryzen 9 5950X 16-Core Processor", "Ryzen 9 5950X"), ("12th Gen Intel(R) Core(TM) i7-12700K", "i7-12700K"), ("Intel(R) Xeon(R) CPU E5-2696 v4 @ 2.20GHz", "Xeon E5-2696 v4"), ("AMD Ryzen 7 7840HS w/ Radeon 780M Graphics", "Ryzen 7 7840HS")):
            self.assertEqual(short_name(name), want)
    def test_bad_requests(self):
        self.reply(ids=[2])
        for b in ({}, {"messages": []}, {"messages": [{"role": "x", "content": "y"}]}, {"messages": "x"}, self.ask(temperature="hot"), self.ask(top_p=3), self.ask(max_tokens=0), self.ask(max_tokens="a"), self.ask(n=2), self.ask(logprobs=True), self.ask(tools=[{"type": "function"}]), self.ask(stop=5), self.ask(seed="a"), [1]):
            s, d = self.post(b); self.assertEqual(s, 400, b); self.assertIn("message", d["error"])
        self.assertEqual(self.post(None, raw=b"{nope")[0], 400); s, d = self.post(self.ask("word " * 5000)); self.assertEqual((s, d["error"]["code"]), (400, "context_length_exceeded"))
        self.assertEqual(self.post(self.ask(), path="/v1/other")[0], 404)
    def test_engine_error_and_queue(self):
        self.reply(err="the context pool is full (other conversations hold it)"); s, d = self.post(self.ask(stream=True)); self.assertEqual((s, d["error"]["code"]), (503, "context_pool_full"))
        self.reply(ids=E("word "), repeat=True, delay=.05); out = []; ts = [threading.Thread(target=lambda: out.append(self.post(self.ask(max_tokens=30))[0])) for _ in range(9)]
        [t.start() for t in ts]; [t.join() for t in ts]; self.assertEqual((out.count(200), out.count(429)), (6, 3))
    def test_parallel_streams_do_not_mix(self):
        self.reply(ids=E("alpha beta gamma delta ") * 10 + [2], delay=.001); want = "alpha beta gamma delta " * 10; res = []
        ts = [threading.Thread(target=lambda: res.append("".join(e["choices"][0]["delta"].get("content", "") for e in self.stream(self.ask())[0] if e["choices"]))) for _ in range(5)]; [t.start() for t in ts]; [t.join() for t in ts]; self.assertEqual(res, [want] * 5)
    def test_completions(self):
        self.reply(ids=E(" world") + [2]); s, d = self.post({"prompt": "hello", "max_tokens": 5}, "/v1/completions"); self.assertEqual((s, d["choices"][0]["text"], self.last()["ids"]), (200, " world", [1] + E("hello")))
        ev, _ = self.stream({"prompt": [1, 2000, 3000]}, "/v1/completions"); self.assertEqual("".join(e["choices"][0]["text"] for e in ev), " world"); self.assertEqual(self.last()["ids"], [1, 2000, 3000])
    def test_odd_requests_get_an_answer(self):
        self.reply(ids=[2])
        for b in ({"tools": 5}, {"response_format": {"type": "json_schema", "json_schema": "x"}}, {"tools": TOOLS, "tool_choice": {"type": "function", "function": "x"}}):
            self.assertEqual(self.post(self.ask(**b))[0], 400, b)
        self.assertEqual(self.post(None, raw="[" * 200000)[0], 400); self.assertEqual(self.post(self.ask(" " * 1000000))[0], 400)
        self.assertEqual(self.post({"prompt": [True, 5]}, "/v1/completions")[0], 400)
        self.assertEqual(self.post(self.ask(temperature=1e-40))[0], 200); self.assertEqual(self.last()["kv"]["temperature"], "0.0")      # the engine reads 32-bit numbers
    def test_long_digits(self):
        for a, b in (("", ""), ("  ", " x"), ("a", ".5")):
            for n in (600, 601, 902, 1201): s = a + "1234567890" * 130; s = s[:len(a) + n] + b; self.assertEqual(E(s), TOK._enc.encode_ordinary(s))
        t = time.time(); E("7" * 200000); self.assertLess(time.time() - t, 5)
    def test_picture_bomb(self):
        s, d = self.post({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": png(8000, 8000)}}] * 3}]}); self.assertEqual((s, d["error"]["code"]), (400, "request_too_large"))
    def test_z_engine_crash_recovers(self):
        self.reply(crash=True); s, d = self.post(self.ask()); self.assertEqual(s, 500); self.reply(ids=E("back") + [2])
        for _ in range(60):
            if self.get("/health")[0] == 200: break
            time.sleep(.1)
        self.assertEqual(self.post(self.ask())[1]["choices"][0]["message"]["content"], "back")

class Launch(unittest.TestCase):
    def test_pick_engine(self):
        d = Path(tempfile.mkdtemp()); a5, a2 = launch._AVX512 | launch._AVX2, launch._AVX2
        for n in ("avx512", "avx2"): (d / ("tridem-engine." + n)).touch()
        self.assertEqual(launch.pick_engine(d, a5).name, "tridem-engine.avx512"); self.assertEqual(launch.pick_engine(d, a2).name, "tridem-engine.avx2")
        with self.assertRaises(SystemExit): launch.pick_engine(d, {"sse2"})
        from tridem_server.__main__ import options
        for n, want in (("1", "2"), ("4", "4")): v = launch.command(options(["-m", "x", "--engine", "x", "--parallel", n]))[0]; self.assertEqual(v[v.index("--parallel") + 1], want); self.assertEqual("--bank-hot" in v, n == "4")
        self.assertEqual(launch._cpu_set("0-3,8,10-11"), {0, 1, 2, 3, 8, 10, 11}); self.assertTrue(launch.worker_cores())
    def test_cache_type(self):
        from tridem_server.__main__ import options
        for more, want in (([], "q8"), (["--cache-type", "f16", "--share-context"], "f16")):
            v = launch.command(options(["-m", "x", "--engine", "x", *more]))[0]; self.assertEqual(v[v.index("--kv") + 1], want)
    def test_wrong_start_says_why(self):
        cut = tempfile.NamedTemporaryFile(suffix=".gguf"); self.addCleanup(cut.close); cut.write(open(GGUF, "rb").read(1 << 16)); cut.flush()      # a download that broke off
        for more, want in ((["-m", str(ROOT)], "is a folder"), (["-m", "nothing.gguf"], "no such file"), (["-m", str(ROOT / "README.md")], "not a GGUF file"), (["-m", cut.name], "download it again"), (["-m", GGUF, "--cache-type", "f16"], "needs --share-context")):
            p = subprocess.run([sys.executable, "-m", "tridem_server", *more], cwd=ROOT / "server", capture_output=True, text=True); self.assertEqual(p.returncode, 1); self.assertIn(want, p.stderr); self.assertNotIn("Traceback", p.stderr)
    def test_no_key_refuses_other_sites(self):
        from tridem_server.app import Handler
        sent = []; h = type("H", (Handler,), {"__init__": lambda s: None, "_fail": lambda s, *a: sent.append(a[0])})(); h.command = "POST"
        for headers, ok in (({"Host": "127.0.0.1:8080"}, True), ({"Host": "a:8080", "Origin": "http://a:8080"}, True), ({"Host": "a:8080", "Origin": "https://evil.example"}, False), ({"Host": "a", "Origin": "null"}, False),
                            ({"Host": "evil.example:8080", "Origin": "http://evil.example:8080"}, False), ({"Host": "127.0.0.1.evil.example"}, False), ({"Host": "[::1]:8080"}, True), ({"Host": "pc.local"}, True)):
            h.headers = headers; self.assertEqual(h._allowed(), ok, headers)
        self.assertEqual(sent, [403] * 4)
    def test_which_key(self):
        """the options before the environment, never an empty key by mistake, and a warning when other computers can come in without one"""
        from tridem_server.__main__ import api_key, options
        f = Path(tempfile.mkdtemp()) / "key"; f.write_text(" from-file\n"); keep = os.environ.get("TRIDEM_API_KEY")
        try:
            for args, env, want in (([], "", ""), ([], "e", "e"), (["--api-key", "k"], "e", "k"), (["--api-key-file", str(f)], "e", "from-file"), (["--no-api-key"], "e", ""), (["--api-key", ""], "e", None), (["--api-key", "k", "--no-api-key"], "", None),
                                    (["--api-key", "k", "--api-key-file", str(f)], "", None), (["--api-key-file", "/nothing"], "e", None)):
                os.environ["TRIDEM_API_KEY"] = env
                if want is None:
                    with self.assertRaises(SystemExit, msg=args): api_key(options(["-m", "x", *args]))
                else: self.assertEqual(api_key(options(["-m", "x", *args])), want, args)
                self.assertNotIn("TRIDEM_API_KEY", os.environ)
        finally: shutil.rmtree(f.parent); os.environ.update({"TRIDEM_API_KEY": keep} if keep else {})
        for args, warned in ((["--host", "0.0.0.0"], True), (["--host", "0.0.0.0", "--no-api-key"], False), (["--host", "0.0.0.0", "--api-key", "k"], False), ([], False)):
            p = subprocess.run([sys.executable, "-m", "tridem_server", "-m", "/nothing.gguf", *args], cwd=ROOT / "server", capture_output=True, text=True, env={k: v for k, v in os.environ.items() if k != "TRIDEM_API_KEY"}); self.assertEqual("everyone who can reach" in p.stderr, warned, args); self.assertIn("no such file", p.stderr)
if __name__ == "__main__": unittest.main(warnings="ignore")
