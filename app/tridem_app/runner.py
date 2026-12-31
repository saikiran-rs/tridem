"""Docker and downloads: build the image, fetch model files, start, stop, read the log, ask the server."""
import hashlib
import json
import os
import shutil
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from .machine import _HIDE, run
from .plan import Part, Plan

ROOT = Path(__file__).resolve().parents[2]                          # the Tridem folder
IMAGE, NAME = os.environ.get("TRIDEM_IMAGE", "tridem"), "tridem"
IMAGE_SPACE = 18 * 10**9                                            # what building it takes on the disk


class Failed(RuntimeError):
    pass


def sources() -> str:
    """A fingerprint of everything that goes into the image."""
    h = hashlib.sha256()
    files = [ROOT / "docker" / "Dockerfile", ROOT / "LICENSE", ROOT / "NOTICE", ROOT / "server" / "requirements.txt", ROOT / "server" / "expert-profile.txt", ROOT / "engine" / "Makefile"]
    files += [p for p in (ROOT / "engine").iterdir() if p.suffix in (".cu", ".cuh", ".cpp", ".hpp", ".inc")]
    files += [p for p in (ROOT / "server" / "tridem_server").rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    for p in sorted(files):
        h.update(p.relative_to(ROOT).as_posix().encode() + b"\0" + hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()[:16]


def image_state() -> str:
    """missing | old (made from another version of this folder) | ready"""
    r = run("docker", "image", "inspect", "-f", '{{index .Config.Labels "tridem.sources"}}', IMAGE)
    if r.returncode:
        return "missing"
    return "ready" if "TRIDEM_IMAGE" in os.environ or r.stdout.strip() == sources() else "old"      # (an image chosen by hand is taken as it is)


def container() -> str:
    """running | exited | ... ; empty when there is none."""
    r = run("docker", "inspect", "-f", "{{.State.Status}}", NAME)
    return r.stdout.strip() if r.returncode == 0 else ""


def container_address() -> str:
    """Where a running container listens on this computer."""
    r = run("docker", "port", NAME, "8080/tcp")
    line = r.stdout.strip().splitlines()[:1]
    return "http://127.0.0.1:" + line[0].rsplit(":", 1)[1] if line else ""


def network_address() -> str:
    """This computer's address in its network: the one it would use towards the outside (192.0.2.1 is reserved for examples; nothing is sent)."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.0.2.1", 9))
            return s.getsockname()[0]
    except OSError:
        return ""


def build(say, stop: threading.Event):
    """docker build, line by line to say()."""
    p = subprocess.Popen(["docker", "build", "-f", str(ROOT / "docker" / "Dockerfile"), "-t", IMAGE, "--label", "tridem.sources=" + sources(), str(ROOT)],
                         stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                         env={**os.environ, "BUILDKIT_PROGRESS": "plain"}, **_HIDE)          # (a --progress flag would fail with Ubuntu's own Docker)
    for line in p.stdout:
        if not any(x in line for x in ("legacy builder", "buildx")):   # (Docker's advice about its own builder; both builders work)
            say(line.rstrip())
        if stop.is_set():
            p.terminate()
            raise Failed("stopped")
    if p.wait():
        raise Failed("the image could not be built (the messages above say why)")


def _remove() -> None:
    """Remove the container.  Docker gives up on a kill after 12 s, but freeing 60 GB of locked memory takes longer: ask again."""
    for _ in range(12):
        r = run("docker", "rm", "-f", NAME, timeout=60)
        if not r.returncode or "No such container" in r.stderr:
            return
        time.sleep(3)


def start(plan: Plan, machine) -> None:
    _remove()
    env = {**os.environ, "TRIDEM_API_KEY": plan.key} if plan.locked else None
    r = run(*plan.command(machine, IMAGE, NAME), timeout=120, env=env)
    if r.returncode:
        _remove()                                                   # (it never started)
        raise Failed(refused(r.stderr, plan.port))


def refused(said: str, port: int) -> str:
    """Why `docker run` failed, in one sentence.  Its last line is only a hint at --help."""
    for sign, why in (("already in use", "another program uses port %d, choose another one" % port), ("already allocated", "another program uses port %d, choose another one" % port),
                      ("select device driver", "containers cannot see the cards: install the NVIDIA container toolkit and restart Docker")):
        if sign in said:
            return why
    return ([x for x in said.splitlines() if x.strip() and "--help" not in x] or ["docker run failed"])[-1][:300]


def stop() -> None:
    r = run("docker", "stop", "-t", "30", NAME, timeout=60)
    _remove()
    if r.returncode and "No such container" not in r.stderr and run("docker", "inspect", NAME, timeout=20).returncode == 0:
        raise Failed(r.stderr.strip()[:300])


def log(lines: int = 200) -> list:
    r = run("docker", "logs", "--tail", str(lines), NAME)
    return (r.stdout + r.stderr).splitlines()


def no_space(folder: Path, missing: list, build: bool) -> list:
    """What is wrong with the free disk space for these downloads and, with build, the image: no sentence or one."""
    def disk(p: Path):
        while not p.exists():
            p = p.parent
        return p.stat().st_dev, shutil.disk_usage(p).free
    need = sum(p.size - (t.stat().st_size if (t := folder / (p.path + ".part")).exists() else 0) for p in missing)
    images, words = Path("/var/lib/docker"), "for the model"         # (Docker Desktop keeps its images in a disk of its own)
    try:
        where, free = disk(folder)
        if build and images.exists():
            there, room = disk(images)
            if there == where:
                need, words = need + IMAGE_SPACE, "for the model and the image" if missing else "for the image"
            elif room < IMAGE_SPACE:
                return ["not enough disk space for the image: it takes %.0f GB in %s, %.0f GB are free" % (IMAGE_SPACE / 1e9, images, room / 1e9)]
    except OSError:
        return []                                                   # (cannot look: the download or the build will say it)
    return ["not enough disk space %s: %.0f GB needed in %s, %.0f GB free. Make room%s" % (
        words, need / 1e9, folder, free / 1e9, ", or choose a smaller file or another folder" if missing else "")] if need > free else []


def fetch(part: Part, folder: Path, progress, stop: threading.Event, checking=lambda: None) -> Path:
    """One model file, continued where an earlier download ended, checked against its SHA-256.  progress(bytes so far); checking() when that starts, progress() then counts again"""
    to = folder / part.path
    temp = to.with_name(to.name + ".part")
    to.parent.mkdir(parents=True, exist_ok=True)
    tries = 0
    while True:
        have = temp.stat().st_size if temp.exists() else 0
        if have > part.size:
            temp.unlink()
            have = 0
        if have == part.size:
            break
        try:
            req = urllib.request.Request(part.url, headers={"Range": "bytes=%d-" % have, "User-Agent": "tridem"})
            with urllib.request.urlopen(req, timeout=60) as r, open(temp, "ab" if r.status == 206 else "wb") as f:
                have = have if r.status == 206 else 0
                while block := r.read(1 << 20):
                    f.write(block)
                    have += len(block)
                    tries = 0
                    progress(have)
                    if stop.is_set():
                        raise Failed("stopped; the next start continues this download")
        except (OSError, urllib.error.URLError) as e:              # (a broken connection: wait, continue)
            if isinstance(e, urllib.error.HTTPError) and e.code in (401, 403, 404, 410) or isinstance(e, OSError) and e.errno == 28:
                raise Failed("%s: %s" % (to.name, e))
            tries += 1
            if tries > 8:
                raise Failed("%s: %s" % (to.name, e))
            if stop.wait(min(60, 2 ** tries)):
                raise Failed("stopped; the next start continues this download")
    h, have = hashlib.sha256(), 0
    checking()
    with open(temp, "rb") as f:
        while block := f.read(1 << 22):
            h.update(block)
            have += len(block)
            progress(have)
            if stop.is_set():
                raise Failed("stopped")
    if h.hexdigest() != part.sha256:
        temp.unlink()
        raise Failed("%s arrived damaged and was deleted; start again" % to.name)
    os.replace(temp, to)
    return to


class Server:
    """A running Tridem, here or on another machine."""
    def __init__(self, url: str, key: str = ""):
        self.url, self.key = url.rstrip("/").removesuffix("/v1"), key

    def status(self) -> dict:
        """The server's /status; {"state": ...} with a reason when there is no answer."""
        try:
            with urllib.request.urlopen(urllib.request.Request(self.url + "/status", headers={"Authorization": "Bearer " + self.key} if self.key else {}), timeout=4) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            return {"state": "refused", "why": "it wants an API key" if e.code == 401 else "this server has no status page (HTTP %d)" % e.code}
        except (OSError, ValueError) as e:
            return {"state": "unreachable", "why": str(getattr(e, "reason", e))}
