#!/usr/bin/env python3
"""The ways to run Tridem that the README describes, and whether each was tested with the files as they are now.

  python tests/ways.py                      the list; exit code 1 when a way has to be tested again
  python tests/ways.py show 3               what to do for way 3
  python tests/ways.py done 3 result.json   write down that way 3 passed (result.json comes from tests/live.py --out)

The record is tests/ways.json.  A way counts as tested until a file or a README section it depends on changes.  docs/testing.md explains when to use this."""
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RECORD = ROOT / "tests" / "ways.json"
ENGINE = ["engine", "server"]                                   # in every way
IMAGE = ["docker", ".dockerignore"]
APP = ["app", "tridem.sh"]
WAYS = {                                                        # number: (name, what it depends on ("# ..." is a README section), what to do)
    "1": ("terminal app, all cards", ENGINE + IMAGE + APP + ["# What you need", "# Start", "# The chat page"],
          "./tridem.sh, the suggested settings, Start. Let it build and download. Try the chat page, the log, the settings and back, stop and start."),
    "2": ("by hand with Docker, all cards", ENGINE + IMAGE + ["# What you need", "# 1. Get the code", "# 2. Get the model", "# 3. Build", "# 4. Run", "# 5. Test", "# 6. Connect an agent or an app", "# Logs, stopping and errors"],
          "Steps 1 to 6 of \"Start by hand\", with one of the agents of step 6. Then the commands and the error messages of \"Logs, stopping and errors\"."),
    "3": ("by hand, one card, from other computers", ENGINE + IMAGE + ["# 4. Run", "# From other computers"],
          "docker/run.sh with --gpus 0 --parallel 2 --park-gib 0. Then --host 0.0.0.0 with a key and without one, each time asked from a second computer."),
    "4": ("without Docker", ENGINE + ["# Without Docker"],
          "The commands of \"Without Docker\" as they stand, then Ctrl+C."),
    "5": ("terminal app, some of the cards, network with a key", ENGINE + IMAGE + APP + ["# Start", "# From other computers"],
          "./tridem.sh, untick a card, another model file, \"my network, with a key\". Watch it from a second computer with ./tridem.sh --connect, open the chat page there."),
    "6": ("by hand, several models and other options", ENGINE + IMAGE + ["# 2. Get the model", "# 4. Run", "# Options that matter"],
          "Two models in the folder: docker/run.sh -m models must say which one to choose. Then --parallel 2 --share-context --effort low."),
    "7": ("Windows", ENGINE + IMAGE + ["app", "tridem.bat", "docs/windows.md", "# Windows"],
          "docs/windows.md from the start, with tridem.bat."),
}


def digest(what: str) -> str:
    """A checksum of a file, of every file in a folder, or of a section of the README"""
    h = hashlib.sha256()
    if what.startswith("# "):
        found = re.search(r"^#+ %s\n(.*?)(?=^#+ |\Z)" % re.escape(what[2:]), text_outside_code((ROOT / "README.md").read_text(encoding="utf-8")), re.M | re.S)
        if not found:
            sys.exit("README.md has no section \"%s\" any more: change the list in tests/ways.py" % what[2:])
        h.update(found[1].encode())
    else:
        # the files that Git knows or would add: what a build leaves behind does not count
        names = subprocess.run(["git", "ls-files", "-z", "-co", "--exclude-standard", "--", what], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split("\0")
        for name in sorted(n for n in names if n and (ROOT / n).is_file()):
            h.update(name.encode() + b"\0" + (ROOT / name).read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()[:16]


def text_outside_code(s: str) -> str:
    """Comments in code blocks start with # like headings: indent them"""
    return re.sub(r"^```.*?^```", lambda m: m[0].replace("\n#", "\n #"), s, flags=re.M | re.S)


def main(a) -> int:
    record = json.loads(RECORD.read_text()) if RECORD.exists() else {}
    if a[:1] in (["show"], ["done"]) and (len(a) < 2 or a[1] not in WAYS):
        sys.exit("which way? 1 to %d" % len(WAYS))
    if a[:1] == ["show"]:
        print("%s. %s\n%s\nAt the end: python tests/live.py --out result.json, then python tests/ways.py done %s result.json" % (a[1], WAYS[a[1]][0], WAYS[a[1]][2], a[1])); return 0
    if a[:1] == ["done"]:
        r = json.loads(Path(a[2]).read_text()) if len(a) > 2 else sys.exit("the result file of tests/live.py is missing")
        wrong = [c["check"] for c in r["checks"] if not c["ok"]]
        if wrong or not r["checks"]:
            sys.exit("not written down, these checks failed: " + ", ".join(wrong))
        record[a[1]] = {"way": WAYS[a[1]][0], "date": r["date"], "checks": len(r["checks"]), "cards": r["cards"], "file": r["file"], "with": {d: digest(d) for d in WAYS[a[1]][1]}}
        RECORD.write_text(json.dumps(dict(sorted(record.items())), indent=1) + "\n"); print("written to tests/ways.json"); return 0
    if a:
        print(__doc__); return 2
    again = 0
    for n, (name, needs, _) in WAYS.items():
        r = record.get(n); changed = [d for d in needs if not r or r["with"].get(d) != digest(d)]; again += bool(changed)
        state = "tested %s" % r["date"] if r and not changed else "TEST AGAIN, changed since %s: %s" % (r["date"], ", ".join("README \"%s\"" % d[2:] if d.startswith("# ") else d for d in changed)) if r else "NOT TESTED yet"
        print("%s  %-52s %s" % (n, name, state))
    return bool(again)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
