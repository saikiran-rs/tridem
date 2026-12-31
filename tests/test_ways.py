#!/usr/bin/env python3
"""The six ways to run Tridem that the README describes, from the first command to an answer, without cards.

The commands are taken out of README.md and run as they stand, in a copy of the repository and with an empty home folder.  Stand-ins take the place of what a test computer
does not have: Docker (tests/fake_docker.py starts the real server), the engine (tests/fake_engine.py), Hugging Face and nvidia-smi.  tests/ways.py lists the same ways for the real test with cards.

  TRIDEM_TEST_GGUF=model.gguf python tests/test_ways.py          needs the packages of app/requirements.txt and server/requirements.txt"""
import asyncio
import fnmatch
import hashlib
import http.server
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HEAD = Path(os.environ["TRIDEM_TEST_GGUF"]).resolve()                 # a model file or only its first 24 MB: the vocabulary is in there
CONFIG = tempfile.TemporaryDirectory(); os.environ["XDG_CONFIG_HOME"] = CONFIG.name
sys.path[:0] = [str(ROOT / "app"), str(ROOT / "server")]
from textual.widgets import Input, Select, SelectionList, Static  # noqa: E402
from tridem_app import machine as pc, plan as plans, runner, screens  # noqa: E402
from tridem_server import launch  # noqa: E402
from tridem_server.__main__ import options  # noqa: E402
from tridem_server.gguf_meta import read_metadata  # noqa: E402
from tridem_server.tokenizer import TekkenTokenizer  # noqa: E402

README = (ROOT / "README.md").read_text(encoding="utf-8")
NVIDIA = "#!/bin/bash\nfor i in 0 1 2; do echo \"$i, NVIDIA GeForce RTX 3060, 12288, 1, 3, 16, 595.1\"; done\n"
GIT = "#!/bin/bash\n[ \"$1\" = clone ] && [ \"$2\" = https://github.com/saikiran-rs/tridem.git ] || { echo \"git $*?\" >&2; exit 1; }\ncp -r \"$SOURCE\" tridem\n"
PYTHON = "#!/bin/bash\n[ \"$1 $2\" = '-m venv' ] || exec %s \"$@\"\nmkdir -p \"$3/bin\"; cp \"$STANDINS/hf\" \"$STANDINS/pip\" \"$3/bin/\"; printf '#!/bin/bash\\nexec %s \"$@\"\\n' > \"$3/bin/python\"; chmod +x \"$3/bin/python\"\n" % (sys.executable, sys.executable)
# Hugging Face's tool takes ONE pattern after each --include; more words are names of files, and then it ignores the patterns
HF = "#!%s\n" % sys.executable + '''import fnmatch, json, os, shutil, sys
a = sys.argv[1:]; assert a[:2] == ["download", "unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF"], a
a, patterns, names, to = a[2:], [], [], None
while a:
    k = a.pop(0)
    if k == "--include": patterns.append(a.pop(0))
    elif k == "--local-dir": to = a.pop(0)
    elif k[0] == "-": sys.exit("no such option: " + k)
    else: names.append(k)
for f, size in json.loads(os.environ["HUB"]).items():
    if f in names if names else any(fnmatch.fnmatch(f, p) for p in patterns):
        os.makedirs(os.path.dirname(os.path.join(to, f)), exist_ok=True); shutil.copy(os.environ["TRIDEM_TEST_GGUF"], os.path.join(to, f)); os.truncate(os.path.join(to, f), size)
'''
HUB = {p.path: p.size for m in plans.MODELS for p in (*m.parts, plans.DRAFTER, plans.PICTURES)}
HUB.update({"UD-Q3_K_XL/%s-UD-Q3_K_XL.gguf" % plans.NAME: 50 << 30, "%s-UD-Q5_K_XL.gguf" % plans.NAME: 60 << 30, "mmproj-F16.gguf": 3 << 30, "mtp-%s-BF16.gguf" % plans.NAME: 6 << 30, "README.md": 9000})       # (some that nobody asks for)


def section(title: str) -> str:
    """A part of the README, up to the next heading"""
    code = re.sub(r"^```.*?^```", lambda m: m[0].replace("\n#", "\n\0#"), README, flags=re.M | re.S)
    found = re.search(r"^#+ %s\n(.*?)(?=^#+ |\Z)" % re.escape(title), code, re.M | re.S)
    assert found, "README.md has no section \"%s\"" % title
    return found[1].replace("\0", "")


def commands(title: str, kind: str = "bash") -> list:
    return re.findall(r"^```%s\n(.*?)^```" % kind, section(title), re.M | re.S)


def table(title: str, first: str) -> list:
    """The rows of the table whose first heading is that"""
    rows = section(title).split("| %s |" % first)[1].splitlines()[2:]
    return [[c.strip() for c in re.split(r"(?<!\\)\|", r)[1:-1]] for r in rows[:next((i for i, r in enumerate(rows) if not r.startswith("|")), len(rows))]]


class Way(unittest.TestCase):
    """An empty home folder, the stand-ins, and one container at most"""
    def setUp(self):
        t = tempfile.TemporaryDirectory(ignore_cleanup_errors=True); self.addCleanup(t.cleanup); self.home = Path(t.name).resolve(); self.bin = self.home / "standins"; self.bin.mkdir(); self.docker_dir = self.home / "docker-state"; self.docker_dir.mkdir()
        self.repo = self.home / "tridem"; self.source = self.home / "source"
        for f in subprocess.run(["git", "ls-files", "-co", "--exclude-standard"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.splitlines():
            if (ROOT / f).is_file():
                (self.source / f).parent.mkdir(parents=True, exist_ok=True); shutil.copy2(ROOT / f, self.source / f)
        for name, text in (("git", GIT), ("python3", PYTHON), ("hf", HF), ("pip", "#!/bin/bash\n[ \"$1\" = install ]\n"), ("nvidia-smi", NVIDIA), ("sleep", "#!/bin/bash\nexec /bin/sleep .1\n"), ("sudo", "#!/bin/bash\necho \"$@\" >> \"$HOME/sudo\"\n"),
                           ("make", "#!/bin/bash\necho \"$@\" >> \"$HOME/make\"\nexec /usr/bin/env -i PATH=/usr/bin:/bin make -n \"$@\" >/dev/null\n"), ("docker", "#!/bin/bash\nexec %s \"%s\" \"$@\"\n" % (sys.executable, self.source / "tests/fake_docker.py"))):
            (self.bin / name).write_text(text); (self.bin / name).chmod(0o755)
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0)); self.port = s.getsockname()[1]
        meta = TekkenTokenizer(read_metadata(str(HEAD))); (self.docker_dir / "reply.json").write_text(json.dumps({"ids": [*meta.encode("Hello from Tridem"), 2]}))
        self.env = {**{k: v for k, v in os.environ.items() if not k.startswith(("TRIDEM_", "OPENAI_")) and k not in ("NAME", "IMAGE", "MEMORY")}, "HOME": str(self.home), "PATH": "%s:%s" % (self.bin, os.environ["PATH"]), "SOURCE": str(self.source), "STANDINS": str(self.bin),
                    "HUB": json.dumps(HUB), "TRIDEM_TEST_GGUF": str(HEAD), "FAKE_DOCKER": str(self.docker_dir), "FAKE_DIR": str(self.docker_dir), "FAKE_CTX": "262144"}
        self.addCleanup(lambda: self.sh("docker rm -f tridem", ok=None))

    def sh(self, text: str, folder: Path = None, ok=True, **env):
        """Run commands of the README (port 8080 may be taken on a test computer: another one takes its place)"""
        p = subprocess.run(["bash", "-e", "-c", text.replace("8080", str(self.port))], cwd=folder or self.home, env={**self.env, **env}, capture_output=True, text=True, timeout=120)
        if ok is not None:
            self.assertEqual(p.returncode == 0, ok, "%s\n%s%s" % (text, p.stdout, p.stderr))
        return p.stdout + p.stderr

    def get(self, path: str, key: str = "", body=None):
        r = urllib.request.Request("http://127.0.0.1:%d%s" % (self.port, path), body and json.dumps(body).encode(), {"Content-Type": "application/json", **({"Authorization": "Bearer " + key} if key else {})})
        try:
            with urllib.request.urlopen(r, timeout=20) as a:
                return a.status, a.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()

    def ready(self, *states):
        for _ in range(200):
            try:
                if json.loads(self.get("/health")[1])["status"] in (states or ("ok",)):
                    return
            except OSError:
                pass
            time.sleep(.05)
        self.fail("never ready: " + (self.docker_dir / "log").read_text() if (self.docker_dir / "log").exists() else "never ready")

    def answers(self, key: str = ""):
        code, body = self.get("/v1/chat/completions", key, {"model": "mistral-5-nano", "messages": [{"role": "user", "content": "Hi"}]})
        self.assertEqual(code, 200, body); self.assertEqual(json.loads(body)["choices"][0]["message"]["content"], "Hello from Tridem")
        code, body = self.get("/v1/models", key); self.assertEqual(code, 200); self.assertEqual(self.get("/")[0], 200); return json.loads(body)["data"][0]

    def engine(self) -> list:
        """What the engine was started with, the last time"""
        return [x["start"] for x in map(json.loads, (self.docker_dir / "seen.jsonl").read_text().splitlines()) if "start" in x][-1]

    def clone(self):
        self.sh(commands("1. Get the code")[0]); self.assertTrue((self.repo / "docker/run.sh").exists())

    def model(self, pattern: str = None) -> list:
        """Step 2 as it stands, or with another pattern of its table"""
        text, = commands("2. Get the model"); self.assertIn("UD-Q8_K_XL/*", text); self.sh(text.replace("UD-Q8_K_XL/*", pattern) if pattern else text, self.repo)
        return sorted(p.relative_to(self.repo / "models").as_posix() for p in (self.repo / "models").rglob("*") if p.is_file())

    def build(self, own: bool = False):
        """Step 3: the finished image, or one's own"""
        finished, build = commands("3. Get the image"); self.sh(build if own else finished, self.repo, FINISHED="0123")


class Way2ByHand(Way):
    """by hand with Docker, all cards"""
    def test_every_command(self):
        self.clone(); self.sh("docker/run.sh -m models", self.repo, ok=False)
        want = [p.path for p in (*plans.MODELS[0].parts, plans.DRAFTER, plans.PICTURES)]; self.assertEqual(self.model(), sorted(want))
        start = commands("4. Run")[0]; self.assertIn("there is no Tridem image yet", self.sh(start, self.repo, ok=False)); self.build()
        said = self.sh(start, self.repo); self.assertIn("http://127.0.0.1:%d/v1" % self.port, said); self.assertNotIn("warning", said); self.ready()
        curl, = commands("5. Test"); d = json.loads(self.sh(curl.replace("curl ", "curl -s ", 1))); self.assertEqual(d["choices"][0]["message"]["content"], "Hello from Tridem")
        e = self.engine(); self.assertTrue(e[e.index("-m") + 1].endswith(want[0])); self.assertTrue(e[e.index("--mtp") + 1].endswith(want[2])); self.assertTrue(e[e.index("--mmproj") + 1].endswith(want[3]))
        self.assertEqual(options(["-m", "x"]).parallel, json.loads(self.get("/status")[1])["slots"]); card = self.answers(); self.assertIn("image", card["architecture"]["input_modalities"])
        with self.subTest("6. Connect an agent or an app"):
            values = {r[0]: r[1] for r in table("6. Connect an agent or an app", "Setting")}; self.assertIn("`%s`" % card["id"], values["Model"]); self.assertIn("http://127.0.0.1:8080/v1", values["Base URL"])
            c = json.loads(commands("6. Connect an agent or an app", "json")[0]); name, model = c["model"].split("/"); p = c["provider"][name]; self.assertEqual(model, card["id"]); self.assertEqual(p["options"]["baseURL"], "http://127.0.0.1:8080/v1")
            limit = p["models"][model]["limit"]; self.assertLessEqual(limit["context"], card["context_length"]); self.assertLessEqual(limit["output"], card["max_output_tokens"])
            out = self.sh(commands("6. Connect an agent or an app")[0] + 'curl -s "$OPENAI_BASE_URL/models" -H "Authorization: Bearer $OPENAI_API_KEY"'); self.assertEqual(json.loads(out)["data"][0]["id"], card["id"])
        with self.subTest("Logs, stopping and errors"):
            self.assertIn("running already", self.sh(start, self.repo, ok=False)); logs, stop, again, rm = commands("Logs, stopping and errors")[0].splitlines()
            self.assertIn("(model mistral-5-nano)", self.sh(logs.replace(" -f", ""))); self.sh(stop); self.assertRaises(OSError, self.get, "/health"); self.assertIn("stopped container", self.sh(start, self.repo, ok=False))
            self.sh(again); self.ready(); self.answers(); self.sh(stop); self.sh(rm); self.sh(start, self.repo); self.ready()

    def test_every_model_file(self):
        """each pattern of the table fetches the model, the drafter and the picture file, and nothing else"""
        self.clone(); rows = [r[1].strip("`") for r in table("2. Get the model", "File")] + re.findall(r"`(\*UD-IQ2_XXS\.gguf)`", section("2. Get the model"))[:1]; self.assertEqual(len(rows), 5); self.build(own=True)
        for pattern in rows:
            files = self.model(pattern); key = re.search(r"UD-\w+", pattern)[0]; self.assertTrue(any(key in f for f in files), pattern); self.assertEqual([f for f in files if key not in f], sorted([plans.DRAFTER.path, plans.PICTURES.path])); shutil.rmtree(self.repo / "models")

    def test_error_table(self):
        """what the table quotes is what the programs say"""
        said = "".join((ROOT / f).read_text() for f in ("docker/run.sh", "server/tridem_server/app.py", "server/tridem_server/__main__.py", "server/tridem_server/engine.py") if (ROOT / f).exists())
        said += "".join(p.read_text() for p in (ROOT / "server/tridem_server").glob("*.py")); plain = lambda s: re.sub(r'\\"|\\?\$\{?\w+\}?', "", s)
        for row in table("Logs, stopping and errors", "What you see"):
            for quoted in re.findall(r"`([^`]+)`", row[0] if "503" not in row[0] else ""):
                q = quoted.replace(" 8080", " ").replace('"tridem"', "").replace(" ...", "").strip(); self.assertIn(q, plain(said), quoted)


    def test_while_loading(self):
        """HTTP 503 with the words of the table, then an answer"""
        self.clone(); self.model("*UD-IQ2_XXS.gguf"); self.build(); self.sh("docker/run.sh -m models --port 8080", self.repo, FAKE_LOAD="4"); self.ready("starting"); self.assertEqual(self.get("/v1/models")[0], 503); code, body = self.get("/v1/chat/completions", body={"messages": [{"role": "user", "content": "Hi"}]}); self.assertEqual(code, 503); self.assertIn("the engine is starting", body.decode()); self.assertIn("HTTP 503, `the engine is starting`", section("Logs, stopping and errors")); self.ready(); self.answers()


class Way3OneCardAndOtherComputers(Way):
    """by hand, one card, from other computers"""
    def test_one_card(self):
        self.clone(); self.model("*UD-IQ2_XXS.gguf"); self.build(); self.sh(commands("4. Run")[1].rstrip() + " --port 8080", self.repo); self.ready(); self.answers(); s = json.loads(self.get("/status")[1]); self.assertEqual(s["slots"], 2)
        e = self.engine(); self.assertEqual(e[e.index("--cards") + 1], "0"); self.assertEqual(e[e.index("--park-mib") + 1], "0")

    def test_who_can_use_it(self):
        """every row of the table, with and without the key, and the curl line below it"""
        self.clone(); self.model("*UD-IQ2_XXS.gguf"); self.build(); rows = table("From other computers", "Start `docker/run.sh -m models` with"); self.assertEqual(len(rows), 4)
        for what, who in rows:
            with self.subTest(what):
                o = "" if what == "nothing else" else what.strip("`"); said = self.sh("docker/run.sh -m models --port 8080 " + o, self.repo); self.ready(); key = "KEY" if "with the key" in who else ""
                self.assertEqual(json.loads((self.docker_dir / "state.json").read_text())["host"], "0.0.0.0" if "every computer" in who else "127.0.0.1"); self.assertEqual("warning: no API key" in said, "warns" in who); self.answers(key)
                for path in ("/v1/models", "/status"):
                    self.assertEqual(self.get(path)[0], 401 if key else 200); self.assertEqual(self.get(path, "wrong")[0], 401 if key else 200)
                if key:
                    self.assertNotIn("KEY", (self.docker_dir / "state.json").read_text().replace("TRIDEM_API_KEY\": \"KEY", "")); curl = commands("From other computers")[0].replace("curl ", "curl -s ").replace("192.168.1.20", "127.0.0.1"); self.assertIn("mistral-5-nano", self.sh(curl))
                self.sh("docker rm -f tridem")
        for text in ("export TRIDEM_API_KEY=KEY; docker/run.sh -m models --port 8080", "echo KEY > k; docker/run.sh -m models --port 8080 --api-key-file k"):
            self.sh(text, self.repo); self.ready(); self.assertEqual(self.get("/v1/models")[0], 401); self.answers("KEY"); self.sh("docker rm -f tridem")


class Way4WithoutDocker(Way):
    """without Docker"""
    def test_every_command(self):
        self.clone(); self.model(); once, start = commands("Without Docker")[0].split("\n\n"); self.sh(once, self.repo); self.assertIn("NVCC=", (self.home / "make").read_text())
        names = {"tridem-engine.avx512", "tridem-engine.avx2", "tridem-engine"}; made = set(re.findall(r"tridem-engine[.\w]*", (ROOT / "engine/Makefile").read_text())); self.assertTrue(made)
        self.assertIn("tridem-engine", names & made | {"tridem-engine"}); shutil.copy(self.source / "tests/fake_engine.py", self.repo / "engine/tridem-engine"); (self.repo / "engine/tridem-engine").chmod(0o755); self.assertEqual(launch.pick_engine(self.repo / "engine").name, "tridem-engine")
        p = subprocess.Popen(["bash", "-c", start.rstrip() + " --port %d" % self.port], cwd=self.repo, env=self.env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
        try:
            self.ready(); card = self.answers(); self.assertIn("image", card["architecture"]["input_modalities"]); e = self.engine(); self.assertIn("--mtp", e); self.assertIn("--profile", e); self.assertRegex((self.home / "sudo").read_text(), r"^prlimit --pid \d+ --memlock=unlimited")
        finally:
            os.killpg(p.pid, signal.SIGINT); out = p.communicate(timeout=20)[0]                        # Ctrl+C
        self.assertIn("(model mistral-5-nano)", out); self.assertNotIn("Traceback", out)


class Way6SeveralModelsAndOptions(Way):
    """by hand, several models and other options"""
    def test_choose_a_model(self):
        self.clone(); self.build(); self.model("*UD-IQ2_XXS.gguf"); self.model("UD-Q4_K_XL/*"); said = self.sh("docker/run.sh -m models --port 8080", self.repo, ok=False); self.assertIn("several models in models, choose one", said)
        lines = re.findall(r"^\s+(-m .*)$", said, re.M); self.assertEqual(len(lines), 2, said)
        for line in lines:
            self.sh("docker/run.sh %s --port 8080" % line, self.repo); self.ready(); self.answers(); e = self.engine(); self.assertTrue(e[e.index("-m") + 1].endswith(line[3:].split("/", 1)[1])); self.assertIn("--mtp", e); self.assertIn("--mmproj", e); self.sh("docker rm -f tridem")

    def test_options_table(self):
        """every option exists and has the default that the table says; all of them together start"""
        rows = {r[0].strip("`"): r[1].replace("`", "") for r in table("Options that matter", "Option")}; o = vars(options(["-m", "x"]))
        for name, default in rows.items():
            have = o[name[2:].replace("-", "_")]
            if default.startswith("off"): self.assertFalse(have, name)
            elif default.startswith("all"): self.assertIsNone(have, name)
            else: self.assertEqual(str(have), default, name)
        self.assertLessEqual({"--parallel", "--share-context", "--effort"}, set(rows)); self.clone(); self.model("*UD-IQ2_XXS.gguf"); self.build()
        self.sh("docker/run.sh -m models --port 8080 --parallel 2 --share-context --effort low", self.repo); self.ready(); card = self.answers(); s = json.loads(self.get("/status")[1])
        self.assertEqual((s["slots"], s["share_context"], card["capabilities"]["default_reasoning_effort"]), (2, True, "low"))
        for name, port in ((r[0], r[1]) for r in table("4. Run", "Option") if r[1].startswith("`")):
            self.assertEqual(str(o[re.search(r"`--([\w-]+)`", name)[1].replace("-", "_")]), port.strip("`"), name)


class App(Way, unittest.IsolatedAsyncioTestCase):
    """The terminal app itself, from its first screen, with the stand-in for Docker"""
    DATA = os.urandom(2 << 20)

    def setUp(self):
        super().setUp(); self.clone(); data = self.DATA

        class Hub(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a): pass
            def do_GET(self):
                at = int(re.match(r"bytes=(\d+)-", self.headers.get("Range") or "bytes=0-")[1]); self.send_response(206); self.send_header("Content-Length", str(len(data) - at)); self.end_headers(); self.wfile.write(data[at:])
        hub = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Hub); threading.Thread(target=hub.serve_forever, daemon=True).start(); self.addCleanup(hub.server_close); self.addCleanup(hub.shutdown)
        keep = [(plans, "REPO"), (plans, "DRAFTER"), (pc, "_memory"), (runner, "ROOT"), (runner, "no_space")]
        for module, name in keep:
            self.addCleanup(setattr, module, name, getattr(module, name))
        plans.REPO = "http://127.0.0.1:%d/" % hub.server_port; plans.DRAFTER = replace(plans.DRAFTER, size=len(data), sha256=hashlib.sha256(data).hexdigest()); pc._memory = lambda: (64 << 30, 62 << 30); runner.ROOT = self.repo; runner.no_space = lambda *a: []
        environ = dict(os.environ); self.addCleanup(lambda: (os.environ.clear(), os.environ.update(environ))); os.environ.update(self.env); os.environ.pop("TRIDEM_API_KEY", None); plans.settings_file().unlink(missing_ok=True)

    async def until(self, p, test, what: str):
        for _ in range(400):
            await p.pause(.05)
            if test():
                return
        self.fail("never: " + what)

    async def begin(self, p, app, key: str, **settings):
        """From the first screen to a running Tridem: everything but the drafter is in the folder, so that is downloaded"""
        await self.until(p, lambda: isinstance(app.screen, screens.Setup) and not app.screen.filling and app.screen.machine.cards, "setup"); s, folder = app.screen, self.home / "tridem-models"; self.assertEqual(len(s.machine.cards), 3)
        for part in (*plans.model(key).parts, plans.PICTURES):
            (folder / part.path).parent.mkdir(parents=True, exist_ok=True); shutil.copy(HEAD, folder / part.path); os.truncate(folder / part.path, part.size)
        s.query_one("#folder", Input).value = str(folder); s.query_one("#port", Input).value = str(self.port); await p.pause(.2)
        if settings:
            list(s.query(screens.Choice))[[m.key for m in plans.MODELS].index(key)].value = True; await p.pause(.2); s.query_one("#cards", SelectionList).deselect(0); s.query_one("#network", Select).value = settings["network"]; await p.pause(.3)
        self.assertEqual(s.plan.model, key); await p.press("ctrl+s"); await self.until(p, lambda: isinstance(app.screen, screens.Monitor) and "ready" in self.top(app), "a running Tridem: " + self.top(app))
        self.assertEqual((folder / plans.DRAFTER.path).read_bytes(), self.DATA); self.assertEqual(runner.image_state(), "ready")

    def image_came_by(self) -> str:
        return json.loads((self.docker_dir / "state.json").read_text())["how"]

    @staticmethod
    def top(app) -> str:
        return str(app.screen.query_one("#top", Static).render()) if app.screen.query("#top") else ""


class Way1App(App):
    """terminal app, all cards"""
    async def test_first_screen_to_an_answer_and_stop(self):
        app = screens.Tridem()
        async with app.run_test(size=(120, 44)) as p:
            os.environ["FINISHED"] = runner.sources(); await self.begin(p, app, "UD-Q8_K_XL"); self.assertEqual(self.image_came_by(), "pull"); self.assertIn("http://127.0.0.1:%d/v1" % self.port, self.top(app)); await asyncio.to_thread(self.answers); e = self.engine(); self.assertEqual(e[e.index("--cards") + 1], "0,1,2"); self.assertIn("--mtp", e); self.assertIn("--mmproj", e)
            await p.press("s"); await p.pause(.1); await p.press("y"); await self.until(p, lambda: isinstance(app.screen, screens.Setup) and not app.screen.filling and app.screen.machine.cards, "setup after stopping"); self.assertEqual(runner.container(), "")


class Way5AppSomeCardsAndNetwork(App):
    """terminal app, some of the cards, network with a key"""
    async def test_key_and_connect(self):
        app = screens.Tridem()
        async with app.run_test(size=(120, 44)) as p:
            os.environ["FINISHED"] = "another"; await self.begin(p, app, "UD-IQ3_XXS", network="key"); self.assertEqual(self.image_came_by(), "build"); e = self.engine(); self.assertEqual(e[e.index("--cards") + 1], "0,1"); key = plans.load().key; self.assertGreater(len(key), 20); self.assertNotIn(key, self.top(app))
            self.assertEqual(json.loads((self.docker_dir / "state.json").read_text())["host"], "0.0.0.0"); self.assertEqual((await asyncio.to_thread(self.get, "/v1/models"))[0], 401); await asyncio.to_thread(self.answers, key)
            await p.press("k"); await self.until(p, lambda: key in self.top(app), "the key")
        other = screens.Tridem(runner.Server("http://127.0.0.1:%d" % self.port, key))                  # ./tridem.sh --connect on another computer
        async with other.run_test(size=(120, 44)) as p:
            await self.until(p, lambda: "ready" in self.top(other), "--connect")


del Way, App                                                          # (only their children are tests)
if __name__ == "__main__":
    unittest.main(warnings="ignore")
