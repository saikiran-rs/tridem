"""What this computer has: cards, memory, CPU, Docker.  Linux and Windows, standard library only."""
import ctypes
import json
import os
import platform
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

WINDOWS = os.name == "nt"
GIB = 1 << 30
_HIDE = {"creationflags": 0x08000000} if WINDOWS else {}          # no console window flashes up for a helper program


def run(*argv, timeout: float = 20, **k) -> subprocess.CompletedProcess:
    """A helper program's result; code 127 when it is not installed, 124 when it hangs."""
    try:
        return subprocess.run(argv, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout, **_HIDE, **k)
    except FileNotFoundError:
        return subprocess.CompletedProcess(argv, 127, "", "%s is not installed" % argv[0])
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(argv, 124, "", "%s did not answer" % argv[0])


@dataclass
class Card:
    index: int
    name: str
    total: int                          # bytes
    used: int
    link: str
    driver: str

    @property
    def problem(self) -> str:
        """Why Tridem cannot (or may not) use this card; empty when it should work."""
        if self.total < 7.5 * GIB:
            return "less than 8 GB"
        if re.search(r"\b(GTX|RTX 20|GT |TITAN|Quadro|Tesla [KMPV])", self.name):
            return "older than RTX 30"
        return ""

    @property
    def small(self) -> bool:
        """Less than 12 GB: one alone has room for half the context (measured on an RTX 3080 10 GB)."""
        return self.total < 11.5 * GIB

    @property
    def tiny(self) -> bool:
        """An 8 GB card: one alone has no room for the drafter (measured on RTX 3060s with 4 GB left unused)."""
        return self.total < 9.5 * GIB


@dataclass
class Docker:
    state: str                          # ok | missing | stopped | denied
    memory: int = 0                     # bytes Docker may use (on Windows: the WSL machine's)
    cards: bool = True                  # containers can use the cards
    detail: str = ""


@dataclass
class Machine:
    cards: list = field(default_factory=list)
    memory: int = 0
    free: int = 0
    cpu: str = ""
    cores: int = 0
    avx2: bool = True
    docker: Docker = field(default_factory=lambda: Docker("missing"))
    own: int = 0                        # bytes a Tridem that runs now would give back

    @property
    def docker_share(self) -> int:
        """Windows: the GB Docker should be allowed to use.  Windows itself needs about 14, and hangs when Docker gets nearly everything."""
        return max(8, round(self.memory / GIB) - 14)

    @property
    def usable(self) -> int:
        """Memory Tridem can have: what is free now, less a little for the rest.  Its memory is locked, so more than that would freeze the computer."""
        have = min(self.memory - 2 * GIB, self.free + self.own - GIB)
        if WINDOWS and self.docker.memory:                        # Docker Desktop's own machine has a fixed size, and only Docker lives there
            have = self.docker.memory - GIB
        return max(0, have)


def read_cards(text: str) -> list:
    """nvidia-smi's CSV lines -> cards."""
    out = []
    for line in text.strip().splitlines():
        f = [x.strip() for x in line.split(",")]
        if len(f) == 7 and f[0].isdigit():
            total, used = (int(x) << 20 if x.isdigit() else 0 for x in f[2:4])
            out.append(Card(int(f[0]), f[1].replace("NVIDIA ", "").replace("GeForce ", ""), total, used, "PCIe %s x%s" % (f[4], f[5]), f[6]))
    return out


def cards() -> list:
    r = run("nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,pcie.link.gen.max,pcie.link.width.current,driver_version",
            "--format=csv,noheader,nounits")
    return read_cards(r.stdout) if r.returncode == 0 else []


def _memory() -> tuple:
    if WINDOWS:
        class Status(ctypes.Structure):
            _fields_ = [("size", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in "total free a b c d e".split()]
        s = Status(); s.size = ctypes.sizeof(s)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
        return s.total, s.free
    m = dict(re.findall(r"^(\w+):\s+(\d+)", Path("/proc/meminfo").read_text(), re.M))
    return int(m["MemTotal"]) << 10, int(m["MemAvailable"]) << 10


def _windows_cores() -> int:
    """Physical cores (os.cpu_count() counts each twice with SMT): one 32-byte record for each has relationship 0."""
    n = ctypes.c_ulong(0)
    ctypes.windll.kernel32.GetLogicalProcessorInformation(None, ctypes.byref(n))
    b = (ctypes.c_ubyte * n.value)()
    if not n.value or not ctypes.windll.kernel32.GetLogicalProcessorInformation(b, ctypes.byref(n)):
        return 0
    return sum(int.from_bytes(bytes(b[i + 8:i + 12]), "little") == 0 for i in range(0, n.value, 32))


def _cpu() -> tuple:
    if WINDOWS:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
            name = winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        return name, _windows_cores() or os.cpu_count() or 0, bool(ctypes.windll.kernel32.IsProcessorFeaturePresent(40))
    t = Path("/proc/cpuinfo").read_text()
    name = re.search(r"^model name\s*:\s*(.*)$", t, re.M)
    cores = len(set(re.findall(r"^physical id\s*:\s*(\d+)$.*?^core id\s*:\s*(\d+)$", t, re.M | re.S)))
    return name[1] if name else platform.machine(), cores or os.cpu_count() or 0, " avx2 " in t.replace("\n", " ")


def docker() -> Docker:
    if not shutil.which("docker"):
        return Docker("missing", detail="Docker is not installed")
    r = run("docker", "info", "--format", "{{json .}}")
    try:
        info = json.loads(r.stdout or "{}")
    except ValueError:
        info = {}
    errors = " ".join(info.get("ServerErrors") or []) + r.stderr
    if not info.get("MemTotal"):
        denied = "permission denied" in errors.lower()
        return Docker("denied" if denied else "stopped", detail="you may not use Docker yet: run  sudo usermod -aG docker $USER  then log out and in again" if denied else "Docker is not running")
    # Docker Desktop brings its own card support; Docker on Linux needs NVIDIA's toolkit
    desktop = "desktop" in str(info.get("OperatingSystem", "")).lower()
    devices = info.get("DiscoveredDevices") or []
    cards_ok = desktop or WINDOWS or "nvidia" in (info.get("Runtimes") or {}) or any("nvidia" in str(d.get("ID")) for d in devices) or bool(os.environ.get("TRIDEM_GPU_ARGS"))
    return Docker("ok", int(info["MemTotal"]), cards_ok, "" if cards_ok else "containers cannot see the cards: install the NVIDIA container toolkit")


def _own() -> int:
    """What a running Tridem container uses ("8.46GiB / 12GiB")."""
    r = run("docker", "stats", "--no-stream", "--format", "{{.MemUsage}}", "tridem")
    m = re.match(r"([\d.]+)([KMG])iB", r.stdout.strip()) if r.returncode == 0 else None
    return int(float(m[1]) * (1 << {"K": 10, "M": 20, "G": 30}[m[2]])) if m else 0


def look() -> Machine:
    total, free = _memory()
    name, cores, avx2 = _cpu()
    d = docker()
    return Machine(cards(), total, free, name, cores, avx2, d, _own() if d.state == "ok" else 0)
