#!/usr/bin/env python3
"""The standard speed test: the same work on every computer, so that results can be compared.

  python tests/bench.py [http://127.0.0.1:8080] [--ram "4x DDR4-2133"] [--by NAME] [--note TEXT]     measure a running Tridem
  python tests/bench.py compare --before a1.json a2.json --after b1.json b2.json                     two versions on one computer
  python tests/bench.py table                                                                        write the table of docs/results again

Needs only Python 3.10 or newer; the key goes into TRIDEM_API_KEY.  Two minutes with three RTX 3060s, four with one; slower computers take longer.  Nothing else may use Tridem or the cards meanwhile.

  writing    three coding requests, one after the other, thinking level max, up to 3,000 tokens each: the average and the fastest 5 seconds
  reading    about 8,000, 16,000 and 93,000 tokens of new text, three codes hidden in each that the answer must have
  chats      as many as the server takes at once, 600 tokens each: all tokens together divided by the time

The result is one file in docs/results.  It holds the cards, CPU, memory, system, settings and speeds, and no names, addresses or keys.  Nothing is sent anywhere.
No option changes the work: a different test is a different standard and gets a new number."""
import argparse
import json
import os
import platform
import random
import re
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "docs" / "results"
STANDARD = 1
REQUESTS = {"snake": "Build a snake game in one HTML file.", "flappy": "Build a flappy bird game in one HTML file.", "organizer": "Write a Python script that sorts the files of a folder into subfolders by type."}
WRITE, SIZES, EACH = 3000, (8000, 16000, 93000), 600
TOPICS = "tomatoes roses bicycles bread bridges violins glaciers lighthouses".split()
START, END = "<!-- table: python tests/bench.py table -->", "<!-- end of the table -->"


def text(tokens: int, seed: int):
    """An inventory of about that many tokens with three codes hidden at 10, 50 and 90 percent -> (question, codes)"""
    r = random.Random(seed); n = int(tokens / 24.7); pick = lambda s: r.choice(s.split())
    lines = ["Entry %d: a %s %s in the %s, bought in %d for %d dollars, condition %s." % (i, pick("copper wooden small heavy blue old plain round spare narrow"), pick("kettle ladder lantern wheel basket mirror hammer saddle barrel cabinet"),
             pick("cellar attic garage pantry workshop office barn hallway"), r.randint(1950, 2020), r.randint(3, 900), pick("good fair poor")) for i in range(n)]
    codes = [str(r.randint(10000, 99999)) for _ in range(3)]
    for name, code, part in zip(("north gate", "boat house", "bell tower"), codes, (.1, .5, .9)):
        lines[int(n * part)] += " Note: the code of the %s is %s." % (name, code)
    return "This is an inventory list.\n" + "\n".join(lines) + "\n\nQuestion: what are the codes of the north gate, the boat house and the bell tower? Answer with the three codes only.", codes


def speeds(marks: list) -> tuple:
    """[(seconds, tokens so far)] -> tokens/s over all of it, and in its fastest 5 seconds"""
    if len(marks) < 2 or marks[-1][0] <= marks[0][0]:
        return 0.0, 0.0
    average = best = (marks[-1][1] - marks[0][1]) / (marks[-1][0] - marks[0][0]); j = 0
    for t, n in marks:
        while t - marks[j][0] > 5:
            j += 1
        if t - marks[j][0] >= 4:
            best = max(best, (n - marks[j][1]) / (t - marks[j][0]))
    return round(average, 1), round(best, 1)


class Server:
    def __init__(self, url: str):
        self.url, key = url.rstrip("/").removesuffix("/v1"), os.environ.get("TRIDEM_API_KEY", "")
        self.head = {"Content-Type": "application/json", **({"Authorization": "Bearer " + key} if key else {})}
        self.here = urllib.parse.urlsplit(self.url).hostname in ("127.0.0.1", "localhost", "::1")

    def get(self, path: str) -> dict:
        return json.load(urllib.request.urlopen(urllib.request.Request(self.url + path, headers=self.head), timeout=20))

    def post(self, content: str, **more):
        body = {"model": "mistral-5-nano", "messages": [{"role": "user", "content": content}], **more}
        return urllib.request.urlopen(urllib.request.Request(self.url + "/v1/chat/completions", json.dumps(body).encode(), self.head), timeout=3600)

    def write(self, content: str, tokens: int, seed: int) -> dict:
        marks = []
        for line in self.post(content, max_tokens=tokens, reasoning_effort="max", seed=seed, stream=True, stream_options={"include_usage": True, "continuous_usage_stats": True}):
            d = json.loads(line[6:]) if line.startswith(b"data: {") else {}
            if d.get("error"):
                sys.exit("the server reports: %s" % d["error"])
            if d.get("choices") and d.get("usage"):
                marks.append((time.monotonic(), d["usage"]["completion_tokens"]))
        average, best = speeds(marks)
        return {"tokens": marks[-1][1] if marks else 0, "average": average, "best_5s": best}

    def read(self, tokens: int, seed: int) -> dict:
        question, codes = text(tokens, seed)
        d = json.load(self.post(question, max_tokens=2000, reasoning_effort="low", temperature=0, seed=1)); t = d["timings"]; said = d["choices"][0]["message"].get("content") or ""
        return {"tokens": t["prompt_n"] + t["cache_n"], "from_cache": t["cache_n"], "per_second": round(t["prompt_per_second"], 1), "codes_found": sum(c in said for c in codes)}

    def together(self, chats: int) -> dict:
        def one(i):
            return json.load(self.post("Write a detailed guide about %s, part %d." % (TOPICS[i % len(TOPICS)], i + 1), max_tokens=EACH, reasoning_effort="low", seed=i + 1))["usage"]["completion_tokens"]
        start = time.monotonic()
        with ThreadPoolExecutor(chats) as x:
            tokens = sum(x.map(one, range(chats)))
        return {"at_once": chats, "tokens": tokens, "per_second": round(tokens / (time.monotonic() - start), 1)}


def computer(server: Server, status: dict, ram: str) -> dict:
    """The cards Tridem uses and the computer around them; None for what cannot be seen from another computer"""
    c = {"cards": [{"name": x["name"].replace("NVIDIA ", "").replace("GeForce ", ""), "gib": round(x["memory_total"] / 2**30), "link": None} for x in status["cards"]], "driver": None, "gpu_unlock": None,
         "cpu": re.sub(r"\((R|TM)\)| CPU| @.*|\s+\d+-Core Processor", "", status["cpu_name"] or "").strip(), "cores": None, "ram_gib": round(status["memory"]["total"] / 2**30), "ram": ram, "system": None}
    if server.here:
        sys.path.insert(0, str(ROOT / "app"))
        from tridem_app import machine
        found = {x.index: x for x in machine.cards()}
        for card, x in zip(c["cards"], status["cards"]):
            card["link"] = found[x["index"]].link if x["index"] in found else None
        c.update(driver=next((x.driver for x in found.values()), None), cores=machine._cpu()[1], ram_gib=round(machine._memory()[0] / 2**30))
        if machine.WINDOWS:
            c.update(system="Windows " + platform.release(), gpu_unlock=False)
        else:
            c.update(system=platform.freedesktop_os_release().get("PRETTY_NAME", "Linux"), gpu_unlock=Path("/sys/module/gpu_unlock").exists())
    return c


def commit() -> str:
    """The version of this folder; "+" when files of the engine, the server or the image were changed"""
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    try:
        return git("rev-parse", "--short=9", "HEAD") + ("+" if git("status", "--porcelain", "--", "engine", "server", "docker") else "")
    except OSError:
        return ""


def problems(r: dict) -> list:
    """What is wrong with a result file; an empty list when it can go into the table"""
    try:
        bad = [] if r["standard"] == STANDARD else ["standard %s, this script measures %d" % (r["standard"], STANDARD)]
        bad += ["unknown entry: " + k for k in r.keys() - {"standard", "date", "by", "note", "version", "file", "settings", "computer", "writing", "reading", "chats", "ram_used_gib"}]
        bad += ["%s: wrote only %d tokens" % (n, w["tokens"]) for n, w in r["writing"].items() if w["tokens"] < WRITE // 3]
        bad += ["%s: no speed, the answer came in one piece" % n for n, w in r["writing"].items() if not w["average"] > 0]
        bad += ["%s: the fastest 5 seconds are slower than the average" % n for n, w in r["writing"].items() if w["best_5s"] < w["average"]]
        bad += ["the request %s is missing" % n for n in REQUESTS.keys() - r["writing"].keys()]
        bad += ["%s tokens of text: %d of 3 codes found" % (n, x["codes_found"]) for n, x in r["reading"].items() if x["codes_found"] != 3]
        bad += ["%s tokens of text: %d came from the cache" % (n, x["from_cache"]) for n, x in r["reading"].items() if x["from_cache"] > x["tokens"] / 50]
        bad += ["%s tokens of text are missing" % n for n in map(str, SIZES) if n not in r["reading"] and r["settings"]["context"] > int(n) + 8000]
        bad += [] if r["computer"]["cards"] and r["computer"]["cpu"] else ["no cards or no CPU"]
        bad += [] if re.fullmatch(r"\d{4}-\d\d-\d\d", r["date"]) else ["the date is not like 2026-12-30"]
        bad += ["looks like a private path, address or key: " + x for x in re.findall(r"/home/\w+|[A-Z]:\\\\Users\\\\\w+|\b\d+\.\d+\.\d+\.\d+\b|[\w.]+@[\w.]+\.\w+|\b(?:sk|hf|ghp)[-_]\w{8,}", json.dumps(r))]
        row(r)
        return bad
    except (KeyError, TypeError, AttributeError, ValueError) as e:
        return ["not a result of this script (%s: %s)" % (type(e).__name__, e)]


def cards_of(r: dict) -> str:
    names = ["%s %d GB" % (c["name"].removesuffix(" %d GB" % c["gib"]), c["gib"]) for c in r["computer"]["cards"]]
    return " + ".join("%dx %s" % (names.count(n), n) for n in dict.fromkeys(names))


def writing(r: dict) -> tuple:
    return tuple(statistics.mean(w[k] for w in r["writing"].values()) for k in ("average", "best_5s"))


def row(r: dict, name: str = "") -> str:
    c = r["computer"]; reading = " / ".join(format(round(r["reading"][n]["per_second"]), ",") if n in r["reading"] else "-" for n in map(str, SIZES))
    several = "%d in %d chats" % (round(r["chats"]["per_second"]), r["chats"]["at_once"]) if r["chats"] else "-"
    # (the system reports a little less memory than is installed)
    clean = lambda s: str(s or "").replace("|", "/").replace("\n", " ").replace("<", "")
    return "| %s | %s, %d GB%s, %s | %s | %.0f / %.0f | %s | %s | %s GiB | %s%s |" % (
        cards_of(r) + ("" if c["gpu_unlock"] is None else ", gpu-unlock" if c["gpu_unlock"] else ""), clean(c["cpu"]), -(-c["ram_gib"] // 8) * 8, " (%s)" % clean(c["ram"]) if c["ram"] else "", clean(c["system"] or "system not given"),
        re.sub(r".*?(UD-\w+?)(-\d+-of-\d+)?\.gguf$", r"\1", clean(r["file"])), *writing(r), reading, several, r["ram_used_gib"], "[%s](%s)" % (r["date"], name) if name else r["date"], ", " + clean(r["by"]) if r["by"] else "")


HEADER = "| Cards | Computer | File | Writing, average / at its best | Reading 8K / 16K / 93K | Several chats, together | RAM used | Measured |\n|---|---|---|---:|---:|---:|---:|---|"


def table(folder: Path = RESULTS) -> tuple:
    """The page of docs/results with the rows of all result files -> (page, problems)"""
    found = [(p.name, json.loads(p.read_text(encoding="utf-8"))) for p in sorted(folder.glob("*.json"))]
    bad = ["%s: %s" % (name, x) for name, r in found for x in problems(r)]
    page = (folder / "README.md").read_text(encoding="utf-8")
    if not bad:
        rows = [row(r, name) for name, r in sorted(found, key=lambda x: (-writing(x[1])[0], x[0]))]
        page = page[:page.index(START)] + "\n".join([START, "", HEADER, *rows, "", ""]) + page[page.index(END):]
    return page, bad


def compare(before: list, after: list) -> int:
    """Runs of two versions side by side.  A difference counts only when no run of one side reaches the other side"""
    one, two = ([json.loads(Path(p).read_text(encoding="utf-8")) for p in side] for side in (before, after))
    for r in one + two:
        if problems(r):
            sys.exit("this result cannot be compared: " + "; ".join(problems(r)))
    if len({json.dumps([r["computer"], r["file"], r["settings"]], sort_keys=True) for r in one + two}) > 1:
        sys.exit("these results come from different computers, model files or settings")
    what = {"writing, average": lambda r: writing(r)[0], "writing, at its best": lambda r: writing(r)[1], **{"reading %s tokens" % format(n, ","): lambda r, n=str(n): r["reading"][n]["per_second"] for n in SIZES if str(n) in one[0]["reading"]}}
    if one[0]["chats"]:
        what["%d chats together" % one[0]["chats"]["at_once"]] = lambda r: r["chats"]["per_second"]
    print("%s, %s, %d runs before (%s), %d after (%s)\n\n| Tokens/s | Before | After | Change | |\n|---|---:|---:|---:|---|" % (cards_of(one[0]), one[0]["file"], len(one), one[0]["version"]["commit"], len(two), two[0]["version"]["commit"]))
    for name, f in what.items():
        a, b = [f(r) for r in one], [f(r) for r in two]; clear = min(b) > max(a) or max(b) < min(a)
        print("| %s | %.1f | %.1f | %+.1f %% | %s |" % (name, statistics.mean(a), statistics.mean(b), 100 * (statistics.mean(b) / statistics.mean(a) - 1), "too few runs" if min(len(a), len(b)) < 2 else "clear" if clear else "within the spread of the runs"))
    return 0


def measure(o) -> int:
    server = Server(o.url)
    try:
        s = server.get("/status")
    except (OSError, ValueError) as e:
        sys.exit("no Tridem at %s: %s" % (server.url, "it wants the key, put it into TRIDEM_API_KEY" if getattr(e, "code", 0) == 401 else e))
    if s.get("state") != "ready":
        sys.exit("Tridem has not loaded yet (%s)" % s.get("state"))
    if s["running"]:
        sys.exit("somebody is using this Tridem right now: %d requests" % len(s["running"]))
    say = lambda *a: print(*a, flush=True); start, asked = time.monotonic(), 0
    say("%s, context %s, %d chats at once" % (s["file"], format(s["context"], ","), s["slots"]))
    server.write("Say hello.", 200, 1); asked += 1                      # the first request after a start is slower
    r = {"standard": STANDARD, "date": time.strftime("%Y-%m-%d", time.gmtime()), "by": o.by, "note": o.note, "version": {"tridem": s["version"], "commit": commit()}, "file": s["file"],
         "settings": {"context": s["context"], "chats": s["slots"], "share_context": s["share_context"], "pictures": s["pictures"]}, "computer": computer(server, s, o.ram), "writing": {}, "reading": {}, "chats": None}
    for name, content in REQUESTS.items():
        w = r["writing"][name] = server.write(content, WRITE, 1); asked += 1
        say("writing   %-10s %6.1f tokens/s, at its best %.1f   (%d tokens)" % (name, w["average"], w["best_5s"], w["tokens"]))
    for n in SIZES:
        if s["context"] <= n + 8000:
            say("reading   %-10s left out, the context is too small" % format(n, ",")); continue
        x = r["reading"][str(n)] = server.read(n, random.SystemRandom().randrange(1 << 40)); asked += 1
        say("reading   %-10s %6.0f tokens/s, %d of 3 codes found" % (format(x["tokens"], ","), x["per_second"], x["codes_found"]))
    if s["slots"] > 1:
        c = r["chats"] = server.together(s["slots"]); asked += s["slots"]
        say("chats     %-10d %6.1f tokens/s together" % (c["at_once"], c["per_second"]))
    e = server.get("/status"); r["ram_used_gib"] = round(e["memory"]["used"] / 2**30, 1) if e["memory"]["used"] else None
    others = e["totals"]["requests"] - s["totals"]["requests"] - asked
    bad = problems(r) + (["%d other requests ran at the same time" % others if others > 0 else "Tridem was started again during the test"] if others else [])
    folder = Path(o.out) if o.out else RESULTS; folder.mkdir(parents=True, exist_ok=True)
    base = re.sub(r"[^\w.]+", "-", "%s %s %s" % (r["date"], cards_of(r), re.sub(r".*?(UD-\w+?)(-\d+-of-\d+)?\.gguf$", r"\1", r["file"]))).lower()
    path = next(p for p in (folder / (base + ("-%d" % i if i > 1 else "") + ".json") for i in range(1, 1000)) if not p.exists())
    path = path.with_suffix(".wrong") if bad else path
    path.write_text(json.dumps(r, indent=1) + "\n", encoding="utf-8")
    say("\n%s\n%s\n\n%.0f seconds, written to %s" % (HEADER, row(r), time.monotonic() - start, path))
    if bad:
        say("NOT a valid result:\n  " + "\n  ".join(bad)); return 1
    say("To share it: python tests/bench.py table, then CONTRIBUTING.md, \"Share your speeds\"."); return 0


def main(a: list) -> int:
    if a[:1] == ["table"]:
        page, bad = table()
        if bad:
            sys.exit("\n".join(bad))
        (RESULTS / "README.md").write_text(page, encoding="utf-8", newline="\n"); print("written to docs/results/README.md"); return 0
    ap = argparse.ArgumentParser(prog="bench.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    if a[:1] == ["compare"]:
        ap.add_argument("--before", nargs="+", required=True); ap.add_argument("--after", nargs="+", required=True); o = ap.parse_args(a[1:]); return compare(o.before, o.after)
    ap.add_argument("url", nargs="?", default="http://127.0.0.1:8080"); ap.add_argument("--ram", default="", help="sticks and speed, which the script cannot see")
    ap.add_argument("--by", default="", help="your name in the table"); ap.add_argument("--note", default="", help="anything unusual"); ap.add_argument("--out", help="folder for the result (default: docs/results)")
    return measure(ap.parse_args(a))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
