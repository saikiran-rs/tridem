"""Live numbers for GET /status: cards (from the driver's own library), memory and CPU.  No prompt or answer text."""
import ctypes
import re
import threading
from pathlib import Path


class _Memory(ctypes.Structure):
    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]


class _Load(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


class Cards:
    """NVML through ctypes, numbered as in nvidia-smi.  An empty list when the library is missing."""
    def __init__(self, only: str = None):
        self.only, self.lib = {int(i) for i in only.split(",")} if only else None, None
        try:
            lib = ctypes.CDLL("libnvidia-ml.so.1")
            if lib.nvmlInit_v2() == 0:
                self.lib = lib
        except (OSError, AttributeError):
            pass

    def _number(self, call: str, card, *args):
        v = ctypes.c_uint()
        return v.value if getattr(self.lib, call)(card, *args, ctypes.byref(v)) == 0 else None

    def read(self) -> list:
        n, out = ctypes.c_uint(), []
        if self.lib is None or self.lib.nvmlDeviceGetCount_v2(ctypes.byref(n)):
            return out
        for i in range(n.value):
            card, name, mem, load = ctypes.c_void_p(), ctypes.create_string_buffer(96), _Memory(), _Load()
            if self.only is not None and i not in self.only or self.lib.nvmlDeviceGetHandleByIndex_v2(i, ctypes.byref(card)):
                continue
            self.lib.nvmlDeviceGetName(card, name, 96)
            self.lib.nvmlDeviceGetMemoryInfo(card, ctypes.byref(mem))
            busy = load.gpu if self.lib.nvmlDeviceGetUtilizationRates(card, ctypes.byref(load)) == 0 else None
            power, limit = self._number("nvmlDeviceGetPowerUsage", card), self._number("nvmlDeviceGetEnforcedPowerLimit", card)
            out.append({"index": i, "name": name.value.decode("utf-8", "replace"), "memory_total": mem.total, "memory_used": mem.used, "load": busy,
                        "temperature": self._number("nvmlDeviceGetTemperature", card, 0),
                        "power": power and power / 1000, "power_limit": limit and limit / 1000})
        return out


def _numbers(path: str) -> dict:
    """"key value" lines, with or without a colon."""
    try:
        return {m[1]: int(m[2]) for m in re.finditer(r"^(\w+):?\s+(\d+)", Path(path).read_text(), re.M)}
    except OSError:
        return {}


def short_name(cpu: str) -> str:
    """"Intel(R) Core(TM) i9-7920X CPU @ 2.90GHz" -> "i9-7920X";  "AMD Ryzen 9 5950X 16-Core Processor" -> "Ryzen 9 5950X"."""
    s = re.sub(r"\((R|TM)\)|@.*|\bCPU\b|\b\d+-Core\b|\bProcessor\b|\bw(ith|/) Radeon.*|\b(Intel|AMD|\d+th Gen)\b", " ", cpu, flags=re.I)
    return re.sub(r"^Core (?=i\d)", "", " ".join(s.split())) or cpu.strip()


class Computer:
    def __init__(self):
        self._last, self._lock = (0, 0), threading.Lock()
        try:
            name = re.search(r"^model name\s*:\s*(.+)$", Path("/proc/cpuinfo").read_text(), re.M)
        except OSError:
            name = None
        self.name = short_name(name[1]) if name else None

    def memory(self, pid: int = None) -> dict:
        """Bytes.  used: what Tridem holds (its container's share, else the engine process's)."""
        m, own = _numbers("/proc/meminfo"), None
        if Path("/.dockerenv").exists():
            c = _numbers("/sys/fs/cgroup/memory.stat")
            own = c["anon"] + c["shmem"] if "shmem" in c else None
        if own is None and pid:
            p = _numbers("/proc/%d/status" % pid)
            own = 1024 * (p.get("RssAnon", 0) + p.get("RssShmem", 0))
        return {"used": own, "available": 1024 * m.get("MemAvailable", 0), "total": 1024 * m.get("MemTotal", 0)}

    def temperature(self, sensors: str = "/sys/class/hwmon"):
        """The CPU's own sensor in °C (the hottest one with several CPUs); None where the system hides it, as WSL does."""
        found = []
        for d in Path(sensors).glob("hwmon*"):
            try:
                if (d / "name").read_text().strip() in ("coretemp", "k10temp", "zenpower"):
                    found.append(int((d / "temp1_input").read_text()) / 1000)
            except (OSError, ValueError):
                pass
        return round(max(found)) if found else None

    def cpu(self):
        """Percent of all threads busy since the last call."""
        try:
            f = [int(x) for x in Path("/proc/stat").read_text().split("\n", 1)[0].split()[1:9]]
        except (OSError, ValueError):
            return None
        with self._lock:
            idle, total = f[3] + f[4], sum(f)
            (i0, t0), self._last = self._last, (idle, total)
        return round(100 * (1 - (idle - i0) / (total - t0)), 1) if t0 and total > t0 else None
