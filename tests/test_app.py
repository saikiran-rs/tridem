#!/usr/bin/env python3
"""The terminal app without cards or models: a stand-in docker, a stand-in server.   python tests/test_app.py (needs app/requirements.txt)"""
import asyncio, hashlib, http.server, json, os, re, shutil, stat, subprocess, sys, tempfile, threading, time, unittest
from dataclasses import replace
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; TMP = Path(tempfile.mkdtemp())
os.environ.update(XDG_CONFIG_HOME=str(TMP / "cfg"), APPDATA=str(TMP / "cfg"), FAKE=str(TMP)); os.environ.pop("TRIDEM_GPU_ARGS", None); sys.path.insert(0, str(ROOT / "app"))
from tridem_app import machine as pc, plan as plans, runner, screens
from textual.widgets import Button, Select, SelectionList, Static
GIB = pc.GIB

def computer(n=3, ram=64, **d): return pc.Machine([pc.Card(i, "RTX 3060", 12288 << 20, 0, "PCIe 3 x16", "595") for i in range(n)], ram * GIB, ram * GIB, "CPU", 12, True, pc.Docker("ok", ram * GIB, **d))
STATUS = {"version": "0.1.0", "state": "ready", "seconds": 5, "model": "mistral-5-nano", "file": "x-UD-Q8_K_XL.gguf", "context": 262144, "slots": 4, "share_context": False, "pictures": True, "writing_per_second": 101.0,
          "running": [{"id": 1, "phase": "reading", "prompt": 9000, "read": 4000, "read_per_second": 2000.0, "written": 0, "seconds": 2}, {"id": 2, "phase": "writing", "prompt": 10, "read": 0, "read_per_second": 0.0, "written": 50, "seconds": 1}],
          "recent": [{"time": 1, "prompt": 2000, "cached": 0, "read_per_second": 2100.0, "written": 10, "written_per_second": 99.5, "seconds": 1.1, "end": "stop"}, {"time": 1, "prompt": 5, "end": "left", "written": 3}, {"time": 1, "prompt": 9000, "end": "left", "written": 0}][::-1], "totals": {}, "lifetime": {"since": 1766700000, "requests": 9, "prompt": 1250000, "cached": 1000000, "written": 34567},
          "cards": [{"index": i, "name": "NVIDIA GeForce RTX 3060", "memory_total": 12 * GIB, "memory_used": 11 * GIB, "load": 90, "temperature": None if i else 60, "power": None if i else 150.0, "power_limit": 170.0} for i in range(3)],
          "memory": {"used": 30 * GIB, "available": 30 * GIB, "total": 64 * GIB}, "cpu": None}
DATA = os.urandom(3 << 20)

class Web(http.server.BaseHTTPRequestHandler):
    cut = 0; seen = []
    def log_message(self, *a): pass
    def do_GET(self):
        Web.seen.append((self.path, self.headers.get("Range"), self.headers.get("Authorization")))
        if self.path.startswith("/file"):
            at = int(re.match(r"bytes=(\d+)-", self.headers["Range"])[1]); body = DATA[at:]; self.send_response(206); self.send_header("Content-Length", str(len(body))); self.end_headers()
            if Web.cut: Web.cut -= 1; body = body[:len(body) // 2]; self.close_connection = True
            return self.wfile.write(body)
        b = json.dumps(STATUS).encode(); self.send_response(200 if self.path == "/status" else 404); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
web = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Web); threading.Thread(target=web.serve_forever, daemon=True).start(); URL = "http://127.0.0.1:%d" % web.server_port

class Plans(unittest.TestCase):
    def test_suggestions_fit(self):
        for cards, ram, want in ((1, 32, "UD-IQ2_XXS"), (1, 48, "UD-IQ3_XXS"), (1, 64, "UD-Q8_K_XL"), (2, 48, "UD-Q8_K_XL"), (3, 16, "UD-IQ2_XXS"), (3, 64, "UD-Q8_K_XL")):
            m = computer(cards, ram); p = plans.suggest(m); self.assertEqual((p.model, p.verdict(m), len(p.cards)), (want, "fits", cards), (cards, ram))
        self.assertEqual(plans.suggest(computer(1, 16)).verdict(computer(1, 16)), "too big")
    def test_shown_ram_agrees_with_the_verdict(self):
        for ram in range(30, 90):
            m = computer(1, ram)
            for f in plans.MODELS:
                p = plans.suggest(m); p.model = f.key; have = int(m.usable / plans.GIB)
                (self.assertGreater if p.verdict(m) == "too big" else self.assertLessEqual)(int(p.shown(m)), have, (ram, f.key))
    def test_ram_never_below_measured(self):       # GiB from docs/benchmarks.md: (model, cards, chats, together, parking, pictures)
        for key, n, chats, together, park, pictures, used in (("UD-IQ2_XXS", 1, 2, False, 0, False, 24.88), ("UD-IQ3_XXS", 1, 2, False, 0, False, 38.18), ("UD-Q8_K_XL", 1, 2, False, 0, False, 47.19), ("UD-IQ2_XXS", 1, 2, True, 0, True, 23.9), ("UD-IQ2_XXS", 1, 2, True, 0, False, 23.36),
                                                              ("UD-IQ3_XXS", 1, 2, True, 0, False, 36.65), ("UD-Q8_K_XL", 1, 2, True, 0, False, 45.66), ("UD-Q8_K_XL", 2, 2, True, 0, False, 38.76), ("UD-Q8_K_XL", 2, 4, False, 4, True, 51.68), ("UD-Q8_K_XL", 2, 8, False, 4, True, 63.32),
                                                              ("UD-Q8_K_XL", 3, 4, False, 4, True, 48.25), ("UD-Q8_K_XL", 3, 8, False, 4, True, 66.84), ("UD-Q8_K_XL", 3, 8, False, 16, True, 77.18), ("UD-Q8_K_XL", 3, 8, True, 0, False, 31.65),
                                                              ("UD-IQ2_XXS", 3, 2, True, 0, False, 8.85), ("UD-IQ3_XXS", 3, 2, True, 0, False, 22.28), ("UD-IQ2_XXS", 2, 2, True, 0, False, 16.38), ("UD-IQ3_XXS", 2, 2, True, 0, False, 29.74), ("UD-Q8_K_XL", 3, 2, True, 0, False, 31.3),
                                                              ("UD-IQ3_XXS", 3, 4, False, 4, True, 40.91)):
            p = plans.Plan(model=key, cards=list(range(n)), chats=chats, share_context=together, park_gib=park, pictures=pictures); m = computer(n); self.assertGreater(p.ram(m), used - 0.2, (key, n)); self.assertLess(p.ram(m), used + 4, (key, n))
    def test_command(self):
        m = computer(2, 64); p = plans.Plan(model="UD-Q8_K_XL", cards=[2, 0], folder=str(TMP / "m x"), chats=4, share_context=True, network=True, port=9000, key="secret"); c = p.command(m)
        self.assertNotIn("secret", " ".join(c)); self.assertIn("TRIDEM_API_KEY", c); self.assertIn("0.0.0.0:9000:8080", c); self.assertIn("type=bind,src=%s,dst=/models,readonly" % (TMP / "m x"), c); self.assertIn("type=volume,src=tridem-data,dst=/data", c)
        self.assertEqual(c[c.index("--gpus", 8) + 1], "0,2"); self.assertEqual(c[c.index("--memory") + 1], str(62 * 1024) + "m"); self.assertIn("--share-context", c); self.assertNotIn("--no-api-key", c)
        p.network = False; c = p.command(m); self.assertIn("127.0.0.1:9000:8080", c); self.assertIn("--no-api-key", c); self.assertNotIn("TRIDEM_API_KEY", c)
        p.network = p.no_key = True; c = p.command(m); self.assertIn("0.0.0.0:9000:8080", c); self.assertIn("--no-api-key", c); self.assertNotIn("TRIDEM_API_KEY", c); self.assertFalse(p.locked)
    def test_10_gb_card(self):
        m = computer(1, 64); m.cards = pc.read_cards("0, NVIDIA GeForce RTX 3080, 10240, 900, 4, 16, 610.1\n"); self.assertEqual((m.cards[0].problem, m.cards[0].small), ("", True))
        p = plans.suggest(m); self.assertEqual((p.cards, p.context, p.share_context, p.crowded(m)), ([0], 131072, True, False)); o = p.server_options(m); self.assertEqual(o[o.index("--prompt-chunk") + 1], "2048")
        p.share_context = False; self.assertTrue(p.crowded(m)); p.context = 65536; self.assertFalse(p.crowded(m)); p.share_context, p.context = True, 262144; self.assertTrue(p.crowded(m))
        big = computer(1, 64); self.assertFalse(p.crowded(big)); self.assertNotIn("--prompt-chunk", p.server_options(big)); self.assertEqual(plans.suggest(big, p).context, 262144); self.assertEqual(m.docker_share, 50)
    def test_8_gb_cards(self):
        line = "%d, NVIDIA GeForce RTX 4060, 8188, 300, 4, 8, 610.1\n"
        for n, chats, context, together, drafter in ((1, 2, 131072, True, False), (2, 2, 262144, False, True), (3, 4, 262144, False, True), (4, 4, 262144, False, True)):
            m = computer(1, 96); m.cards = pc.read_cards("".join(line % i for i in range(n))); self.assertEqual([(c.problem, c.small, c.tiny) for c in m.cards], [("", True, True)] * n)
            p = plans.suggest(m); self.assertEqual((p.model, len(p.cards), p.chats, p.context, p.share_context, p.crowded(m)), ("UD-Q8_K_XL", n, chats, context, together, False), n)
            o = p.server_options(m); self.assertEqual("--mtp" in o, drafter, n); self.assertEqual("--prompt-chunk" in o, n == 1); self.assertEqual(plans.DRAFTER in p.files(m), drafter)
        p.chats = 8; self.assertTrue(p.crowded(m)); p.share_context = True; self.assertFalse(p.crowded(m))
        self.assertEqual(pc.read_cards("0, NVIDIA GeForce RTX 3050, 6144, 300, 4, 8, 610.1\n")[0].problem, "less than 8 GB")
    def test_files_found_anywhere_in_the_folder(self):
        d = TMP / "found"; (d / "sub").mkdir(parents=True); part = plans.DRAFTER; f = d / "sub" / part.path
        with open(f, "wb") as h: h.truncate(part.size)
        p = plans.Plan(model="UD-IQ2_XXS", cards=[0], folder=str(d), pictures=False); self.assertEqual(p.missing(), list(plans.model("UD-IQ2_XXS").parts)); self.assertIn("/models/sub/" + part.path, p.server_options(computer(1)))
    def test_only_free_memory_counts(self):
        m = computer(1, 128); m.free = 33 * GIB; self.assertEqual(m.usable, 32 * GIB if os.name != "nt" else m.usable); m.own = 20 * GIB; self.assertEqual(m.usable, 52 * GIB if os.name != "nt" else m.usable)
        m.own = 0; p = plans.suggest(m); self.assertEqual((p.model, p.verdict(m)), ("UD-IQ2_XXS", "fits") if os.name != "nt" else (p.model, p.verdict(m)))
    def test_saved_plan(self):
        p = plans.Plan(model="UD-IQ3_XXS", cards=[1], port=8123, key="k"); plans.save(p); self.assertEqual(plans.load(), p)
        if os.name != "nt": self.assertEqual(stat.S_IMODE(plans.settings_file().stat().st_mode), 0o600)
        plans.settings_file().write_text('{"model": "UD-IQ3_XXS", "port": "x", "cards": 3, "other": 1}'); self.assertEqual((plans.load().port, plans.load().cards), (8080, [])); plans.settings_file().write_text("[1"); self.assertIsNone(plans.load()); plans.settings_file().unlink()
    def test_cards(self):
        c = pc.read_cards("0, NVIDIA GeForce RTX 3060, 12288, 300, 4, 16, 595.1\n1, NVIDIA GeForce GTX 1060 6GB, 6144, [N/A], 3, 16, 595.1\nbroken\n"); self.assertEqual([(x.name, x.problem) for x in c], [("RTX 3060", ""), ("GTX 1060 6GB", "less than 8 GB")]); self.assertEqual(c[0].link, "PCIe 4 x16")

class Downloads(unittest.TestCase):
    def setUp(self): self.loaded = []                                 # progress of the download itself; seen: of the check after it
    def part(self, sha=None): return replace(plans.DRAFTER, path="d/file.gguf", size=len(DATA), sha256=sha or hashlib.sha256(DATA).hexdigest())
    def fetch(self, part, folder, stop=None):
        old, seen = plans.REPO, []; plans.REPO = URL + "/file/"
        try: return runner.fetch(part, folder, seen.append, stop or threading.Event(), lambda: self.loaded.append(list(seen)) or seen.clear()), seen
        finally: plans.REPO = old
    def test_continues_after_a_break(self):
        Web.cut = 2; d = TMP / "dl1"; f, seen = self.fetch(self.part(), d); self.assertEqual(f.read_bytes(), DATA); self.assertFalse(list(d.rglob("*.part")))
        for x in (self.loaded[0], seen): self.assertEqual(x[-1], len(DATA)); self.assertEqual(x, sorted(x))
    def test_damaged_file_is_not_kept(self):
        with self.assertRaisesRegex(runner.Failed, "damaged"): self.fetch(self.part("0" * 64), TMP / "dl2")
        self.assertFalse([p for p in (TMP / "dl2").rglob("*") if p.is_file()])
    def test_stop_then_continue(self):
        s = threading.Event(); s.set()
        with self.assertRaisesRegex(runner.Failed, "continues"): self.fetch(self.part(), TMP / "dl3", s)
        n = next((TMP / "dl3").rglob("*.part")).stat().st_size; self.assertGreater(n, 0); Web.seen.clear(); self.fetch(self.part(), TMP / "dl3"); self.assertEqual(Web.seen[0][1], "bytes=%d-" % n)

class Space(unittest.TestCase):
    def test_before_anything_is_downloaded_or_built(self):
        """one sentence when the disk is too small, with the image on the same disk or on another one; what is there already counts"""
        d, old, G = TMP / "space", runner.shutil, 10**9; d.mkdir(); part = replace(plans.DRAFTER, path="x.gguf", size=40 * G); free = [50 * G]
        class Disk: disk_usage = staticmethod(lambda p: type("U", (), {"free": free[0]}))
        try:
            runner.shutil = Disk; self.assertEqual(runner.no_space(d / "not/yet", [part], 0), []); free[0] = 39 * G; t, = runner.no_space(d / "not/yet", [part], 0); self.assertIn("40 GB needed", t); self.assertIn("39 GB free", t); self.assertIn("smaller file", t)
            with open(d / "x.gguf.part", "wb") as f: f.truncate(5 * G)
            self.assertEqual(runner.no_space(d, [part], 0), []); free[0] = 13 * G; self.assertEqual(runner.no_space(d, [], 0), [])
            if Path("/var/lib/docker").exists(): self.assertIn("image", runner.no_space(d, [], runner.IMAGE_SPACE)[0]); self.assertEqual(runner.no_space(d, [], runner.FINISHED_SPACE), [])
        finally: runner.shutil = old

class Image(unittest.TestCase):
    def test_built_again_after_an_update(self):
        """the image carries a fingerprint of the folder it was made from"""
        d, old, label = TMP / "copy", (runner.ROOT, runner.run), [""]; d.mkdir()
        for x in ("docker", "engine", "server", "LICENSE", "NOTICE"): (shutil.copytree(ROOT / x, d / x, ignore=shutil.ignore_patterns("build", "tridem-engine*", "__pycache__")) if (ROOT / x).is_dir() else shutil.copy(ROOT / x, d / x))
        try:
            runner.ROOT = d; runner.run = lambda *a, **k: subprocess.CompletedProcess(a, 0, label[0] + "\n", ""); self.assertEqual(runner.image_state(), "old"); label[0] = runner.sources(); self.assertEqual(runner.image_state(), "ready")
            (d / "server/tridem_server/__pycache__").mkdir(); (d / "server/tridem_server/__pycache__/x.pyc").write_text("x"); self.assertEqual(runner.image_state(), "ready")
            (d / "server/tridem_server/app.py").write_text("new"); self.assertEqual(runner.image_state(), "old"); runner.run = lambda *a, **k: subprocess.CompletedProcess(a, 1, "", ""); self.assertEqual(runner.image_state(), "missing")
        finally: runner.ROOT, runner.run = old

    def test_the_same_fingerprint_on_windows(self):
        """Windows sorts paths without looking at capital letters; its app must still find the image that Linux made"""
        class AsOnWindows(type(ROOT)): __lt__ = lambda self, other: str(self).lower() < str(other).lower()
        old, here = runner.ROOT, runner.sources()
        try: runner.ROOT = AsOnWindows(ROOT); self.assertEqual(sorted(runner.ROOT / x for x in ("LICENSE", "engine"))[0].name, "engine"); self.assertEqual(runner.sources(), here)
        finally: runner.ROOT = old

    def test_a_finished_one(self):
        """only the image made from exactly these files is taken, and what came is looked at"""
        old, seen, there, label = (runner.run, runner._docker), [], [1], [""]
        def run(*a, **k): seen.append(a); return subprocess.CompletedProcess(a, there[0] if a[1] == "manifest" else 0, label[0] + "\n", "")
        try:
            runner.run, runner._docker = run, lambda command, *a: seen.append(tuple(command)); self.assertEqual(runner.finished_image(), ""); there[0] = 0; name = runner.finished_image()
            self.assertEqual(name, "ghcr.io/saikiran-rs/tridem:sources-" + runner.sources()); self.assertEqual(seen[-1], ("docker", "manifest", "inspect", name)); label[0] = "other files"
            with self.assertRaisesRegex(runner.Failed, "made from other files"): runner.download(name, print, threading.Event())
            label[0] = runner.sources(); runner.download(name, print, threading.Event()); self.assertIn(("pull", name), seen); self.assertIn(("docker", "tag", name, runner.IMAGE), seen)
        finally: runner.run, runner._docker = old

class Remove(unittest.TestCase):
    def test_docker_gives_up_first(self):
        """docker rm -f fails while 60 GB of locked memory are freed: ask again until the name is free"""
        answers, calls, old = [(1, "could not kill container"), (1, "could not kill container"), (0, "")], [], (runner.run, runner.time.sleep)
        def run(*argv, **k): calls.append(argv); return subprocess.CompletedProcess(argv, *(answers.pop(0)[:1]), "", "could not kill container")
        try: runner.run, runner.time.sleep = run, lambda s: None; runner._remove()
        finally: runner.run, runner.time.sleep = old
        self.assertEqual(calls, [("docker", "rm", "-f", "tridem")] * 3)

class Refused(unittest.TestCase):
    def test_reason_not_the_hint(self):
        tail = "\n\nRun 'docker run --help' for more information\n"
        self.assertIn("another program uses port 8080", runner.refused("docker: Error response from daemon: failed to bind host port 127.0.0.1:8080/tcp: address already in use" + tail, 8080))
        self.assertIn("toolkit", runner.refused('docker: Error response from daemon: could not select device driver "" with capabilities: [[gpu]]' + tail, 8080))
        self.assertEqual(runner.refused("docker: something new" + tail, 8080), "docker: something new"); self.assertEqual(runner.refused("", 1), "docker run failed")

class Screens(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.calls, self.state = [], ""; self.old = {k: getattr(runner, k) for k in ("run", "image_state", "finished_image", "container", "log", "start", "stop", "no_space")}; runner.no_space = lambda *a: []; self.look = pc.look; pc.look = lambda: computer()
        runner.image_state = lambda: "ready"; runner.container = lambda: self.state; runner.log = lambda n=0: ["INFO loading", "ERR something"]
        def start(plan, machine): self.calls.append(("start", plan.model, plan.cards)); self.state = "running"
        def stop(): self.calls.append(("stop",)); self.state = ""
        runner.start, runner.stop = start, stop
    def tearDown(self):
        for k, v in self.old.items(): setattr(runner, k, v)
        pc.look = self.look
    async def until(self, pilot, test, what):
        for _ in range(100):
            await pilot.pause(.05)
            if test(): return
        self.fail("never: " + what)
    async def test_setup_start_monitor_stop(self):
        app = screens.Tridem()
        async with app.run_test(size=(110, 44)) as p:
            await self.until(p, lambda: isinstance(app.screen, screens.Setup) and not app.screen.filling, "setup"); s = app.screen; self.assertEqual((s.plan.cards, s.plan.chats, s.plan.model), ([0, 1, 2], 4, "UD-Q8_K_XL"))
            s.query_one("#cards", SelectionList).deselect(1); s.query_one("#chats", Select).value = 8; s.query_one("#share", Select).value = True; await p.pause(.2); self.assertEqual((s.plan.cards, s.plan.chats, s.plan.share_context), ([0, 2], 8, True))
            self.assertEqual(["X" in "".join(x.text for x in list(s.query_one("#cards", SelectionList).render_line(i))[:3]) for i in range(3)], [True, False, True])      # (an empty box, not only another color)
            s.query_one("#port").value = "80"; await p.pause(.2); self.assertTrue(s.query_one("#start", Button).disabled); s.query_one("#port").value = str(web.server_port); s.query_one("#folder").value = str(TMP); await p.pause(.2)
            plans.Plan.missing, keep = lambda self, machine=None: [], plans.Plan.missing
            try:
                await p.press("ctrl+s"); await self.until(p, lambda: isinstance(app.screen, screens.Monitor), "monitor")
            finally: plans.Plan.missing = keep
            self.assertEqual(self.calls, [("start", "UD-Q8_K_XL", [0, 2])]); self.assertEqual(plans.load().chats, 8)
            m = app.screen; await self.until(p, lambda: "ready" in str(m.query_one("#top", Static).render()), "ready"); self.assertIn("101 tokens/s", str(m.query_one("#writing", Static).render())); self.assertIn("2,000", str(m.query_one("#reading", Static).render())); self.assertFalse(m.query_one("#log").display)
            t = str(m.query_one("#lifetime", Static).render()); self.assertTrue(all(x in t for x in ("input 250,000", "cached input 1,000,000", "output 34,567", "Dec 2025")), t); self.assertEqual({b.key for b in m.BINDINGS}, set("lkseq") | {"ctrl+q"})
            await p.press("s"); await p.pause(.1); await p.press("n"); await p.pause(.1); self.assertEqual(len(self.calls), 1); await p.press("s"); await p.pause(.1); await p.press("y"); await self.until(p, lambda: isinstance(app.screen, screens.Setup), "setup again"); self.assertEqual(self.calls[-1], ("stop",))
        plans.settings_file().unlink()
    async def test_reachable_from(self):
        app, keep, address = screens.Tridem(), plans.Plan.missing, runner.network_address; plans.Plan.missing = lambda self, machine=None: []; runner.network_address = lambda: "10.1.2.3"
        try:
            for choice, network, key, says in (("open", True, False, "no key needed"), ("key", True, True, "with the key"), ("own", False, False, None)):
                self.state = ""; app = screens.Tridem()
                async with app.run_test(size=(120, 44)) as p:
                    await self.until(p, lambda: isinstance(app.screen, screens.Setup) and not app.screen.filling, "setup"); s = app.screen; s.query_one("#network", Select).value = choice; s.query_one("#port").value = str(web.server_port); s.query_one("#folder").value = str(TMP); await p.pause(.2)
                    self.assertEqual((s.plan.network, s.plan.locked), (network, key)); hint = str(s.query_one("#hint-network").render()); self.assertEqual(("everyone" in hint, "makes the key" in hint), (choice == "open", key))
                    await p.press("ctrl+s"); await self.until(p, lambda: isinstance(app.screen, screens.Monitor) and "ready" in str(app.screen.query_one("#top", Static).render()), "monitor"); t = str(app.screen.query_one("#top", Static).render())
                    self.assertEqual("http://10.1.2.3:%d/v1" % web.server_port in t, network); self.assertTrue(says is None or says in t, t); self.assertEqual(bool(app.screen.server.key), key); self.assertEqual(plans.load().no_key, choice == "open")
                    if key: self.assertNotIn(app.screen.server.key, t)
        finally: plans.Plan.missing, runner.network_address = keep, address; plans.settings_file().unlink()
    async def test_settings_and_back(self):
        """from a running Tridem to the settings and back without stopping it; a full disk blocks Start; the chosen file shows without color"""
        self.state, old = "running", runner.container_address; runner.container_address = lambda: URL; app = screens.Tridem()
        try:
            async with app.run_test(size=(120, 44)) as p:
                await self.until(p, lambda: isinstance(app.screen, screens.Monitor) and "ready" in str(app.screen.query_one("#top", Static).render()), "monitor"); await p.press("e"); await p.pause(.1); await p.press("y")
                await self.until(p, lambda: isinstance(app.screen, screens.Setup) and not app.screen.filling, "settings"); marks = [str(b._button) for b in app.screen.query(screens.Choice)]; self.assertEqual(["●" in x for x in marks], [b.value for b in app.screen.query(screens.Choice)]); self.assertEqual(sum("●" in x for x in marks), 1)
                runner.no_space = lambda *a: ["not enough disk space"]; app.screen.refresh_need(); self.assertTrue(app.screen.query_one("#start", Button).disabled); self.assertIn("not enough disk space", str(app.screen.query_one("#need", Static).render()))
                await p.press("escape"); await self.until(p, lambda: isinstance(app.screen, screens.Monitor) and "ready" in str(app.screen.query_one("#top", Static).render()), "back"); self.assertEqual(self.calls, [])
        finally: runner.container_address = old
    async def test_leaving_a_screen_at_work(self):
        """a thread has news for a screen in the moment it closes, when its widgets are gone already: the app must go on"""
        for name, make in (("Monitor", lambda: screens.Monitor(runner.Server(URL), True)), ("Setup", screens.Setup), ("Prepare", lambda: screens.Prepare(plans.Plan(model="UD-IQ2_XXS", cards=[0], folder=str(TMP)), computer()))):
            with self.subTest(name):
                closing, waiting, app = threading.Event(), threading.Event(), screens.Tridem(); old = runner.Server.status, pc.look, runner.build; self.state = ""
                def late(result):
                    def f(*a): waiting.set(); closing.wait(10); return result(*a)
                    return f
                async with app.run_test(size=(120, 44)) as p:
                    await self.until(p, lambda: isinstance(app.screen, screens.Setup) and not app.screen.filling, "setup"); close = app._replace_screen
                    async def closes(screen): await screen.remove_children(); closing.set(); await asyncio.sleep(.2); return await close(screen)
                    runner.Server.status, pc.look, runner.build, runner.image_state, runner.finished_image = late(old[0]), late(computer), late(lambda say, stopping: say("still building")), lambda: "missing", lambda: ""
                    try:
                        app.switch_screen(make()); await self.until(p, waiting.is_set, "at work"); app._replace_screen = closes; pc.look = computer; app.switch_screen(screens.Setup()); await self.until(p, closing.is_set, "closing"); await p.pause(.4)
                        self.assertIsInstance(app.screen, screens.Setup)
                    finally: closing.set(); runner.Server.status, pc.look, runner.build = old
    async def test_looks_again(self):
        """more memory for Docker: the suggestion follows, but never over a setting the user changed"""
        ram = [32]; pc.look = lambda: computer(1, ram[0]); app = screens.Tridem()
        async with app.run_test(size=(110, 44)) as p:
            s = lambda: app.screen.plan.model; await self.until(p, lambda: isinstance(app.screen, screens.Setup) and s() == "UD-IQ2_XXS" and not app.screen.filling, "small file")
            ram[0] = 64; await p.press("f5"); await self.until(p, lambda: s() == "UD-Q8_K_XL" and not app.screen.filling, "large file")
            app.screen.query_one("#effort", Select).value = "low"; await p.pause(.2); ram[0] = 32; await p.press("f5"); await p.pause(.5); self.assertEqual((s(), app.screen.plan.effort), ("UD-Q8_K_XL", "low"))
    async def test_failure_is_shown(self):
        def start(*a): raise runner.Failed("port is already allocated")
        runner.start = start; app = screens.Tridem()
        async with app.run_test(size=(100, 30)) as p:
            await p.pause(.2); app.switch_screen(screens.Prepare(plans.Plan(model="UD-IQ2_XXS", cards=[0], folder=str(TMP)), computer())); plans.Plan.missing, keep = lambda self, machine=None: [], plans.Plan.missing
            try: await self.until(p, lambda: "already allocated" in str(app.screen.query_one("#step", Static).render()), "message")
            finally: plans.Plan.missing = keep
            self.assertIn("did not start", str(app.screen.query_one("#top", Static).render())); await p.press("escape"); await self.until(p, lambda: isinstance(app.screen, screens.Setup), "back"); self.assertIsNone(app.screen.back)
    async def test_connect_only(self):
        app = screens.Tridem(runner.Server(URL + "/v1", "abc")); Web.seen.clear()
        async with app.run_test(size=(120, 36)) as p:
            await self.until(p, lambda: "ready" in str(app.screen.query_one("#top", Static).render()), "ready"); await p.press("s"); await p.pause(.1); self.assertIsInstance(app.screen, screens.Monitor); self.assertEqual(Web.seen[0][2], "Bearer abc")
            self.assertNotIn("abc", str(app.screen.query_one("#top", Static).render())); await p.press("k"); await self.until(p, lambda: "abc" in str(app.screen.query_one("#top", Static).render()), "key")
    async def test_small_terminal(self):
        app = screens.Tridem()
        async with app.run_test(size=(60, 18)) as p: await self.until(p, lambda: isinstance(app.screen, screens.Setup) and not app.screen.filling, "setup"); self.assertTrue(app.screen.query_one("#start").region.height >= 3)

if __name__ == "__main__": unittest.main(warnings="ignore")
