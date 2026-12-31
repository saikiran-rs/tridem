"""docker/run.sh with a stand-in for Docker that only writes down its arguments.   python tests/test_run.py"""
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

RUN = Path(__file__).resolve().parents[1] / "docker" / "run.sh"
DOCKER = """#!/bin/bash
case $1 in
  inspect) [ -s "$STATE" ] && cat "$STATE" ;;
  run) [ -z "$REFUSE" ] || { echo "$REFUSE" >&2; exit 125; }; printf '%s\\n' "$@" > "$ARGS"; printf %s "$TRIDEM_API_KEY" > key; echo "${AFTER:-running 0}" > "$STATE" ;;
  rm) echo "$@" > removed ;;
  logs) echo "the reason" ;;
esac
"""


class Run(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory(); self.addCleanup(t.cleanup)
        self.dir = Path(t.name)
        for name, text in (("docker", DOCKER), ("sleep", "#!/bin/bash\n")):       # (nothing to wait for)
            (self.dir / name).write_text(text); (self.dir / name).chmod(0o755)
        for f in ("my models/big/m-00001-of-00002.gguf", "my models/big/m-00002-of-00002.gguf", "my models/mtp-m-Q8_0.gguf", "my models/mmproj-m.gguf", "bare/x.gguf"):
            (self.dir / f).parent.mkdir(parents=True, exist_ok=True); (self.dir / f).touch()
        (self.dir / "empty").mkdir()

    def run_sh(self, *args, state="", **env):
        (self.dir / "state").write_text(state); (self.dir / "args").write_text("")
        base = {k: v for k, v in os.environ.items() if k not in ("TRIDEM_API_KEY", "NAME", "IMAGE", "MEMORY")}
        p = subprocess.run([str(RUN), *args], cwd=self.dir, capture_output=True, text=True,
                           env={**base, "PATH": "%s:%s" % (self.dir, os.environ["PATH"]), "STATE": str(self.dir / "state"), "ARGS": str(self.dir / "args"), **env})
        return p, (self.dir / "args").read_text().splitlines()

    def test_ways_to_name_the_model(self):
        for args in (["-m", "my models"], ["--model=my models/"], ["my models"], ["--gpus", "0", "--model", "my models/big/m-00001-of-00002.gguf"]):
            p, a = self.run_sh(*args)
            self.assertEqual((p.returncode, p.stderr), (0, ""), args)
            for want in ("127.0.0.1:8080:8080", "/models/big/m-00001-of-00002.gguf", "/models/mtp-m-Q8_0.gguf", "/models/mmproj-m.gguf", "%s:/models:ro" % (self.dir / "my models").resolve()):
                self.assertIn(want, a, args)

    def test_port_and_the_rest(self):
        for args in (["-m", "bare", "--port", "9000", "--parallel", "2", "--", "--spec", "3"], ["--port=9000", "-m", "bare", "--parallel", "2", "--", "--spec", "3"]):
            p, a = self.run_sh(*args)
            self.assertIn("127.0.0.1:9000:8080", a); self.assertEqual(a[-5:], ["--parallel", "2", "--", "--spec", "3"]); self.assertNotIn("--port", a)
            self.assertIn("http://127.0.0.1:9000", p.stdout); self.assertIn("no drafter", p.stderr)

    def test_key(self):
        """a key from an option or the environment reaches the server, but never Docker's command line or the screen"""
        (self.dir / "key file").write_text("k-secret\n")
        for args, env in ((["--api-key", "k-secret"], {}), (["--api-key=k-secret"], {}), (["--api-key-file", "key file"], {}), ([], {"TRIDEM_API_KEY": "k-secret"}), (["--api-key", "k-secret"], {"TRIDEM_API_KEY": "other"})):
            for host in ("127.0.0.1", "0.0.0.0"):
                p, a = self.run_sh("-m", "my models", "--host", host, *args, **env)
                self.assertEqual((p.returncode, p.stderr), (0, ""), args); self.assertIn(host + ":8080:8080", a); self.assertNotIn("--no-api-key", a); self.assertNotIn("--api-key", " ".join(a))
                self.assertEqual((self.dir / "key").read_text(), "k-secret"); self.assertNotIn("k-secret", " ".join(a) + p.stdout); self.assertIn("with your API key", p.stdout)

    def test_no_key(self):
        """this computer only: fine; other computers too: a warning, unless --no-api-key says that it is meant"""
        for args, env, warned, flag in (([], {}, False, True), (["--host", "0.0.0.0"], {}, True, False), (["--host", "192.168.1.20"], {}, True, False), (["--host", "0.0.0.0"], {"TRIDEM_API_KEY": " "}, True, False),
                                        (["--host", "0.0.0.0", "--no-api-key"], {}, False, True), (["--host", "0.0.0.0", "--no-api-key"], {"TRIDEM_API_KEY": "k"}, False, True), (["--host", "::1"], {}, False, True)):
            p, a = self.run_sh("-m", "my models", *args, **env)
            self.assertEqual((p.returncode, "everyone in your network" in p.stderr, "--no-api-key" in a), (0, warned, flag), args); self.assertEqual((self.dir / "key").read_text(), ""); self.assertIn("no key needed", p.stdout)
        for args, want in ((["--api-key", ""], "--api-key needs a value"), (["--api-key", " "], "is empty"), (["--api-key", "k", "--no-api-key"], "exclude each other"), (["--api-key-file", "nothing"], "cannot read the key file")):
            p, a = self.run_sh("-m", "my models", *args); self.assertEqual((p.returncode, a), (1, []), args); self.assertIn(want, p.stderr)

    def test_addresses(self):
        (self.dir / "ip").write_text("#!/bin/bash\necho '192.0.2.1 via 10.1.2.1 dev eth0 src 10.1.2.3 uid 1000'\n"); (self.dir / "ip").chmod(0o755)
        out = lambda *args: self.run_sh("-m", "my models", *args)[0].stdout
        t = out("--port", "9000"); self.assertIn("http://127.0.0.1:9000\n", t); self.assertIn("http://127.0.0.1:9000/v1  (OpenAI API, model mistral-5-nano, no key needed)", t); self.assertNotIn("other computers", t)
        t = out("--host", "0.0.0.0", "--model-name", "nano"); self.assertIn("http://10.1.2.3:8080/v1\n", t); self.assertIn("http://127.0.0.1:8080/v1", t); self.assertIn("model nano", t); self.assertNotIn("0.0.0.0", t)
        t = out("--host", "10.1.2.3"); self.assertIn("http://10.1.2.3:8080/v1", t); self.assertNotIn("127.0.0.1", t); self.assertNotIn("other computers", t)
        for f in ("ip", "hostname"): (self.dir / f).write_text("#!/bin/bash\nexit 1\n"); (self.dir / f).chmod(0o755)
        p, _ = self.run_sh("-m", "my models", "--host", "0.0.0.0"); self.assertEqual(p.returncode, 0); self.assertIn("http://ADDRESS-OF-THIS-COMPUTER:8080/v1", p.stdout)

    def test_errors_say_why(self):
        (self.dir / "bare/y z.gguf").touch()
        for args, want in ((["-m", "modles"], "no such file or folder: modles"), (["-m", "empty"], "no model file"), (["-m", "bare"], "-m bare/y\\ z.gguf"), (["--port", "9000"], "no model given"),
                           (["-m", "empty", "--port", "x"], "--port needs a number"), (["-m", "empty", "--port", "70000"], "--port needs a number"), (["-m"], "-m needs a value"), ([], "docker/run.sh -m MODELS")):
            p, a = self.run_sh(*args)
            self.assertEqual((p.returncode, a), (1, []), args); self.assertIn(want, p.stderr)

    def test_container_states(self):
        p, a = self.run_sh("-m", "my models", state="exited")
        self.assertEqual((p.returncode, a), (1, [])); self.assertIn("docker start tridem", p.stderr)
        p, a = self.run_sh("-m", "my models", state="running")
        self.assertEqual((p.returncode, a), (1, [])); self.assertIn("running already", p.stderr)
        p, a = self.run_sh("-m", "my models", state="created")
        self.assertEqual((p.returncode, a), (1, [])); self.assertIn("never started", p.stderr); self.assertNotIn("docker start", p.stderr)
        p, a = self.run_sh("-m", "my models", REFUSE="docker: no toolkit")
        self.assertEqual((p.returncode, p.stdout), (1, "")); self.assertIn("no toolkit", p.stderr); self.assertIn("rm tridem", (self.dir / "removed").read_text())

    def test_docker_refuses(self):
        """the reason in plain words, Docker's own line below it, and nothing left behind that blocks the next try"""
        tail = "\n\nRun 'docker run --help' for more information"
        for said, want in (("docker: Error response from daemon: failed to bind host port 127.0.0.1:9000/tcp: address already in use", "another program uses port 9000"), ("Bind for 0.0.0.0:9000 failed: port is already allocated", "another program uses port 9000"),
                           ('docker: Error response from daemon: could not select device driver "" with capabilities: [[gpu]]', "container toolkit"), ("Unable to find image 'tridem:latest' locally\ndocker: Error response from daemon: pull access denied", "docker pull ghcr.io/saikiran-rs/tridem && docker tag ghcr.io/saikiran-rs/tridem tridem"),
                           ("permission denied while trying to connect to the docker API at unix:///var/run/docker.sock", "usermod -aG docker $USER"), ("something new", "could not start Tridem")):
            p, a = self.run_sh("-m", "my models", "--port", "9000", REFUSE=said + tail)
            self.assertEqual((p.returncode, p.stdout), (1, ""), said); self.assertIn(want, p.stderr); self.assertIn("Docker says: " + said.splitlines()[-1], p.stderr); self.assertNotIn("--help", p.stderr)
            self.assertIn("rm tridem", (self.dir / "removed").read_text()); (self.dir / "removed").unlink()
        p, a = self.run_sh("-m", "my models", AFTER="restarting 1")
        self.assertEqual(p.returncode, 1); self.assertIn("the reason", p.stderr)


if __name__ == "__main__":
    unittest.main()
