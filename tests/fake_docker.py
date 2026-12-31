#!/usr/bin/env python3
"""A stand-in for Docker, for tests/test_ways.py: it keeps one container's state in the folder $FAKE_DOCKER, checks what a build would copy, and really starts the
server that the command describes, with tests/fake_engine.py in place of the engine.  So a command from the README runs as it stands, without cards or an image."""
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT, D, A = Path(__file__).resolve().parent.parent, Path(os.environ["FAKE_DOCKER"]), sys.argv[1:]
S = D / "state.json"
state = json.loads(S.read_text()) if S.exists() else {"image": None, "status": "", "command": [], "pid": 0, "port": ""}


def fail(text: str, code: int = 1):
    print(text, file=sys.stderr); sys.exit(code)


def save():
    S.write_text(json.dumps(state)); sys.exit(0)


def alive() -> bool:
    try:
        return state["pid"] > 0 and Path("/proc/%d/stat" % state["pid"]).read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


def entry() -> list:
    """The image's own command, read from the Dockerfile"""
    return json.loads(re.search(r"^ENTRYPOINT (.*)$", (ROOT / "docker/Dockerfile").read_text(), re.M)[1])


def launch():
    """Run the container's command on this computer: its paths and its port replaced by the ones outside"""
    models, inner = Path(state["models"]), entry()[1:] + state["command"]
    outside = {"/opt/tridem/engine": str(ROOT / "tests/fake_engine.py"), "/opt/tridem/expert-profile.txt": str(ROOT / "server/expert-profile.txt"), "/data/totals.json": str(D / "totals.json")}
    argv = [outside.get(a, str(models / a[8:]) if a.startswith("/models/") else a) for a in inner]
    if "--host" in state["command"]:
        argv[argv.index("--host") + 1] = "127.0.0.1"                    # (inside a container 0.0.0.0 only reaches what -p opened)
    env = {**{k: v for k, v in os.environ.items() if k != "TRIDEM_API_KEY"}, "PYTHONPATH": str(ROOT / "server"), **state["env"]}
    p = subprocess.Popen([sys.executable, *argv[:2], "--port", state["port"], *argv[2:]], env=env, stdout=subprocess.DEVNULL, stderr=open(D / "log", "ab"), stdin=subprocess.DEVNULL, start_new_session=True)
    state.update(pid=p.pid, status="running")


def run():
    if not state["image"]:
        fail("Unable to find image 'tridem:latest' locally\ndocker: Error response from daemon: pull access denied for tridem", 125)
    if state["status"]:
        fail("docker: Error response from daemon: Conflict. The container name \"/tridem\" is already in use", 125)
    state.update(env={}, models="", volumes=[]); a = A[1:]; flags = {"-d", "--read-only"}
    while a[0].startswith("-"):
        k = a.pop(0)
        if k in flags:
            continue
        k, v = k.split("=", 1) if "=" in k else (k, a.pop(0))
        if k == "-p":
            state["host"], state["port"], inside = v.rsplit(":", 2); inside == "8080" or fail("the server listens on 8080")
        elif k == "-e":
            state["env"][v.split("=")[0]] = v.split("=", 1)[1] if "=" in v else os.environ.get(v, "")
        elif k == "-v":
            src, dst = v.split(":")[:2]; dst == "/models" and state.update(models=src); dst != "/models" and state["volumes"].append(src)
        elif k == "--mount":
            m = dict(x.split("=", 1) if "=" in x else (x, "") for x in v.split(",")); m["dst"] == "/models" and state.update(models=m["src"]); m["type"] == "volume" and state["volumes"].append(m["src"])
        elif k not in ("--name", "--gpus", "--restart", "--stop-timeout", "--cap-drop", "--security-opt", "--tmpfs", "--ulimit", "--memory", "--memory-swap", "--shm-size"):
            fail("unknown flag: " + k, 125)                              # a new option in the start scripts: does Docker have it?  Then add it here
    a.pop(0); state["command"] = a; Path(state["models"]).is_dir() or fail("no such folder: " + state["models"]); launch(); print("0123456789ab"); save()


def build():
    """Every COPY of the Dockerfile must exist and must not be shut out by .dockerignore; a models folder must stay out"""
    f, ctx = A[A.index("-f") + 1], Path(A[-1]); text = Path(f).read_text(); rules = [x for x in (ctx / ".dockerignore").read_text().splitlines() if x and x[0] != "#"]
    for line in re.findall(r"^COPY (?!--from)(.*)$", text, re.M):
        for src in line.split()[:-1]:
            (ctx / src).exists() or fail("COPY failed: file not found: " + src)
            rules[0] != "*" or "!" + src.split("/")[0] in rules or fail("COPY failed: %s is excluded by .dockerignore" % src)
    rules[0] == "*" and "!models" not in rules or fail("the models folder would be copied to Docker")
    label = [x.split("=", 1)[1] for x in A if x.startswith("tridem.sources=")]; print("Successfully tagged " + A[A.index("-t") + 1]); state.update(image=(label or [""])[0] or "none", how="build"); save()


def pull():
    """The finished image: published for the files in $FINISHED (a fingerprint), so its other names are not there"""
    ref, _, tag = A[-1].partition(":"); ref == "ghcr.io/saikiran-rs/tridem" or fail("pull access denied for " + A[-1])
    there = os.environ.get("FINISHED", ""); there and tag in ("", "latest", "sources-" + there) or fail("manifest unknown")
    if A[0] == "pull": state.update(pulled=there, how="pull"); print("Status: Downloaded newer image for " + A[-1]); save()


c, name = A[0], A[-1]
if state["status"] == "running" and not alive():
    state["status"] = "exited"
if c == "build": build()
elif c == "run": run()
elif c == "pull" or A[:2] == ["manifest", "inspect"]: pull()
elif c == "tag": state.get("pulled") and A[1].startswith("ghcr.io/saikiran-rs/tridem") and A[2] == "tridem" or fail("No such image: " + A[1]); state["image"] = state["pulled"]; save()
elif c == "info": print(json.dumps({"ServerVersion": "29", "OSType": "linux", "NCPU": 12, "MemTotal": 64 << 30, "Runtimes": {"nvidia": {}, "runc": {}}, "OperatingSystem": "Linux"}))
elif c == "image": state["image"] or fail("No such image"); print("" if state["image"] == "none" else state["image"])
elif c == "stats": print("1GiB / 64GiB")
elif not state["status"]: fail("Error response from daemon: No such container: " + name)
elif c == "inspect": print({"{{.State.Status}}": state["status"], "{{.State.Status}} {{.RestartCount}}": state["status"] + " 0"}[A[A.index("-f") + 1]] if "-f" in A else "[]")
elif c == "port": print("%s:%s" % (state["host"], state["port"]))
elif c == "logs": print((D / "log").read_text())
elif c == "start": state["status"] == "running" or launch(); print(name); save()
elif c == "stop" or (c == "rm" and "-f" in A):
    if alive():
        os.kill(state["pid"], signal.SIGTERM)
        for _ in range(200):
            if not alive(): break
            time.sleep(.05)
    state["status"] = "exited" if c == "stop" else ""; print(name); save()
elif c == "rm": state["status"] != "running" or fail("cannot remove container: container is running: stop the container before removing"); state["status"] = ""; save()
else: fail("the stand-in does not know: docker " + " ".join(A))
