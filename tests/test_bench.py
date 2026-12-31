#!/usr/bin/env python3
"""tests/bench.py against a small stand-in for the server, and every result in docs/results.   python tests/test_bench.py"""
import contextlib, copy, io, json, os, re, sys, tempfile, threading, time, unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
import bench

class Stand(BaseHTTPRequestHandler):
    """Answers like Tridem's server: 3,000 tokens in a moment, and the codes that are in the text"""
    protocol_version, wrong, others, running, context, slots = "HTTP/1.1", False, 0, [], 262144, 4
    asked, bodies = 0, []
    def log_message(self, *a): pass
    def _send(self, d, code=200):
        b = json.dumps(d).encode(); self.send_response(code); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        if self.headers.get("Authorization") != "Bearer test-key": return self._send({"error": "key"}, 401)
        self._send({"version": "0.1.0", "state": "ready", "file": "NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf", "context": self.context, "slots": self.slots, "share_context": False, "pictures": True, "running": self.running,
                    "cards": [{"index": i, "name": "NVIDIA GeForce RTX 3060", "memory_total": 12 << 30} for i in (90, 91)], "cpu_name": "Intel(R) Core(TM) i9-7920X CPU @ 2.90GHz", "memory": {"used": 48 << 30, "total": 94 << 30, "available": 9 << 30},
                    "totals": {"requests": type(self).asked + (type(self).others if type(self).asked else 0)}})
    def do_POST(self):
        b = json.loads(self.rfile.read(int(self.headers["Content-Length"]))); Stand.asked += 1; Stand.bodies.append(b); said = b["messages"][0]["content"]
        if b.get("stream"):
            self.send_response(200); self.send_header("Connection", "close"); self.end_headers(); n = b["max_tokens"]
            for i in range(1, 11):
                time.sleep(.002); self.wfile.write(b"data: " + json.dumps({"choices": [{"delta": {"content": "x"}}], "usage": {"completion_tokens": n * i // 10}}).encode() + b"\n\n")
            self.wfile.write(b"data: [DONE]\n\n"); self.close_connection = True; return
        codes = re.findall(r"the code of the [\w ]+ is (\d{5})", said); n = len(said) // 4
        self._send({"choices": [{"message": {"content": " ".join(codes[:2] if self.wrong else codes)}}], "usage": {"completion_tokens": b["max_tokens"]}, "timings": {"prompt_n": n, "cache_n": 9, "prompt_per_second": 2000.4}})

class T(unittest.TestCase):
    def setUp(self):
        for k in ("wrong", "others", "running", "context", "slots"): 
            if k in Stand.__dict__: setattr(Stand, k, {"wrong": False, "others": 0, "running": [], "context": 262144, "slots": 4}[k])
        Stand.asked, Stand.bodies = 0, []; self.dir = tempfile.TemporaryDirectory(); self.addCleanup(self.dir.cleanup)
        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Stand); threading.Thread(target=self.http.serve_forever, daemon=True).start()
        self.addCleanup(self.http.server_close); self.addCleanup(self.http.shutdown)
    def run_it(self, *a, key="test-key"):
        os.environ["TRIDEM_API_KEY"] = key; out = io.StringIO()
        with contextlib.redirect_stdout(out): code = bench.main(["http://127.0.0.1:%d" % self.http.server_port, "--out", self.dir.name, *a])
        return code, out.getvalue(), sorted(Path(self.dir.name).iterdir())

    def test_a_result(self):
        code, out, files = self.run_it("--ram", "4x DDR4-2133", "--by", "somebody"); self.assertEqual(code, 0, out)
        self.assertRegex(files[0].name, r"^\d{4}-\d\d-\d\d-2x-rtx-3060-12-gb-ud-q4_k_xl\.json$"); r = json.loads(files[0].read_text()); self.assertEqual(bench.problems(r), [])
        self.assertEqual((r["computer"]["cpu"], r["computer"]["ram"], r["ram_used_gib"], r["chats"]["at_once"], r["chats"]["tokens"]), ("Intel Core i9-7920X", "4x DDR4-2133", 48.0, 4, 2400))
        self.assertEqual({k: v["codes_found"] for k, v in r["reading"].items()}, {"8000": 3, "16000": 3, "93000": 3}); self.assertEqual([w["tokens"] for w in r["writing"].values()], [3000] * 3)
        self.assertIn("| 2x RTX 3060 12 GB", out); self.assertRegex(out, r", \d+ GB \(4x DDR4-2133\)"); self.assertIn("| UD-Q4_K_XL |", out); self.assertNotIn("test-key", files[0].read_text())
        self.assertEqual([p.suffix for p in self.run_it()[2]], [".json", ".json"], "a second run must not replace the first")
    def test_the_work_is_always_the_same(self):
        self.run_it(); a = Stand.bodies; Stand.bodies = []; self.run_it(); b = Stand.bodies; fresh = [i for i, (x, y) in enumerate(zip(a, b)) if x != y and "inventory" in x["messages"][0]["content"]]
        self.assertEqual(len(a), len(b)); self.assertEqual(len(fresh), 3, "the texts to read must be new every time"); key = lambda x: json.dumps(x, sort_keys=True)
        self.assertEqual(sorted(key(x) for i, x in enumerate(a) if i not in fresh), sorted(key(x) for i, x in enumerate(b) if i not in fresh))
    def test_what_does_not_count(self):
        for change, said in (({"wrong": True}, "2 of 3 codes found"), ({"others": 2}, "2 other requests ran"), ({"others": -90}, "started again")):
            self.setUp(); [setattr(Stand, k, v) for k, v in change.items()]; code, out, files = self.run_it(); self.assertEqual(code, 1); self.assertIn(said, out); self.assertEqual([p.suffix for p in files], [".wrong"])
        self.setUp(); Stand.running = [{}]
        with self.assertRaisesRegex(SystemExit, "somebody is using"): self.run_it()
        with self.assertRaisesRegex(SystemExit, "TRIDEM_API_KEY"): self.run_it(key="wrong")
    def test_a_small_context_and_one_chat(self):
        Stand.context, Stand.slots = 32768, 1; code, out, files = self.run_it(); self.assertEqual(code, 0, out); r = json.loads(files[0].read_text())
        self.assertEqual((sorted(r["reading"]), r["chats"]), (["16000", "8000"], None)); self.assertIn("/ - | - |", bench.row(r))
    def test_the_memory_is_shown_as_installed(self):
        self.run_it(); r = json.loads(next(Path(self.dir.name).iterdir()).read_text())
        for seen, installed in ((94, 96), (62, 64), (31, 32), (64, 64)): r["computer"]["ram_gib"] = seen; self.assertIn(", %d GB," % installed, bench.row(r))
    def test_speeds(self):
        self.assertEqual(bench.speeds([(i, i * 100) for i in range(11)]), (100.0, 100.0)); self.assertEqual(bench.speeds([]), (0.0, 0.0)); self.assertEqual(bench.speeds([(0, 0), (1, 50)]), (50.0, 50.0))
        marks = [(i / 10, i * 5) for i in range(101)] + [(10 + i / 10, 500 + i * 20) for i in range(1, 101)]; average, best = bench.speeds(marks); self.assertEqual((average, best), (125.0, 200.0))
    def test_problems(self):
        self.run_it(); r = json.loads(next(Path(self.dir.name).iterdir()).read_text())
        def wrong(f): x = copy.deepcopy(r); f(x); return " ".join(bench.problems(x))
        self.assertIn("standard 2", wrong(lambda x: x.update(standard=2))); self.assertIn("unknown entry", wrong(lambda x: x.update(host="pc"))); self.assertIn("missing", wrong(lambda x: x["reading"].pop("93000")))
        self.assertIn("only 10 tokens", wrong(lambda x: x["writing"]["snake"].update(tokens=10))); self.assertIn("no speed", wrong(lambda x: x["writing"]["snake"].update(average=0))); self.assertIn("slower than the average", wrong(lambda x: x["writing"]["snake"].update(best_5s=1)))
        self.assertIn("came from the cache", wrong(lambda x: x["reading"]["8000"].update(from_cache=5000))); self.assertIn("not a result", wrong(lambda x: x.pop("computer"))); self.assertIn("snake is missing", wrong(lambda x: x["writing"].pop("snake")))
        for private in ("/home/anna/tridem", "C:\\Users\\anna", "192.168.1.5", "anna@example.com"): self.assertIn("private", wrong(lambda x: x.update(note="see " + private)))
    def test_compare(self):
        self.run_it(); r = json.loads(next(Path(self.dir.name).iterdir()).read_text()); names = []
        for i, speed in enumerate((100, 102, 110, 113)):
            [w.update(average=speed, best_5s=speed + 20) for w in r["writing"].values()]; r["reading"]["8000"]["per_second"] = (2000, 2100, 2050, 2060)[i]; names.append(self.dir.name + "/%d" % i); Path(names[-1]).write_text(json.dumps(r))
        out = io.StringIO()
        with contextlib.redirect_stdout(out): self.assertEqual(bench.main(["compare", "--before", *names[:2], "--after", *names[2:]]), 0)
        self.assertRegex(out.getvalue(), r"writing, average \| 101\.0 \| 111\.5 \| \+10\.4 % \| clear"); self.assertRegex(out.getvalue(), r"reading 8,000 tokens .* within the spread")
        r["file"] = "other.gguf"; Path(names[3]).write_text(json.dumps(r))
        with self.assertRaisesRegex(SystemExit, "different computers, model files"): bench.main(["compare", "--before", names[0], "--after", names[3]])
    def test_the_results_in_docs(self):
        page, bad = bench.table(); self.assertEqual(bad, [], "a result in docs/results cannot be used"); self.assertEqual(page, (bench.RESULTS / "README.md").read_text(encoding="utf-8"), "run  python tests/bench.py table  and commit docs/results/README.md")
        self.assertEqual([p.name for p in bench.RESULTS.iterdir() if p.suffix != ".json" and p.name != "README.md"], [], "only result files belong into docs/results")

if __name__ == "__main__": unittest.main()
