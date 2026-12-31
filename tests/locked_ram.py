#!/usr/bin/env python3
"""How much RAM may a program lock for the graphics card here, and how fast are copies to the card?   Standard library only, nothing is installed or kept.

  Windows itself:       py locked_ram.py
  Docker on Windows:    docker run --rm --gpus all --ulimit memlock=-1:-1 -v "%cd%:/t" python:3.13-slim python /t/locked_ram.py

Tridem keeps its share of the model in one locked block.  This tries blocks from large to small and leaves 4 GB of RAM free.
In Docker or WSL that is 4 GB of what they may use, not of the computer's: name a largest block that leaves Windows about 6 GB, e.g.  locked_ram.py 40"""
import ctypes, os, platform, re, sys, time

GB, KEEP = 1 << 30, 4 << 30
WINDOWS = os.name == "nt"


def memory():
    """(all, free) RAM in bytes."""
    if WINDOWS:
        class Status(ctypes.Structure):
            _fields_ = [("size", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in "total free a b c d e".split()]
        s = Status(); s.size = ctypes.sizeof(s)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
        return s.total, s.free
    with open("/proc/meminfo") as f:
        m = dict(re.findall(r"^(\w+):\s+(\d+)", f.read(), re.M))
    return int(m["MemTotal"]) << 10, int(m["MemAvailable"]) << 10


def main():
    try:
        cuda = ctypes.WinDLL("nvcuda.dll") if WINDOWS else ctypes.CDLL("libcuda.so.1")
    except OSError:
        return print("No NVIDIA driver is visible here (in Docker: --gpus all missing?)")

    def ok(name, *args):
        return getattr(cuda, name)(*args) == 0
    dev, ctx, name, vram = ctypes.c_int(), ctypes.c_void_p(), ctypes.create_string_buffer(96), ctypes.c_size_t()
    if not (ok("cuInit", 0) and ok("cuDeviceGet", ctypes.byref(dev), 0) and ok("cuCtxCreate_v2", ctypes.byref(ctx), 0, dev)):
        return print("The card does not start")
    cuda.cuDeviceGetName(name, 96, dev); cuda.cuDeviceTotalMem_v2(ctypes.byref(vram), dev)
    kernel = platform.release().lower()
    print("Where:     %s%s" % (platform.platform(), " (WSL)" if "microsoft" in kernel or "wsl" in kernel else ""))
    print("Card:      %s, %.1f GB" % (name.value.decode("utf-8", "replace"), vram.value / GB))
    total, free = memory()
    print("RAM:       %.1f GB, %.1f GB free" % (total / GB, free / GB), flush=True)

    def lock(size):
        p = ctypes.c_void_p()
        return p if ok("cuMemHostAlloc", ctypes.byref(p), ctypes.c_size_t(size), 3) else None      # 3: portable + mapped, as Tridem asks for it

    one, most = 0, max(0, int((free - KEEP) // GB))
    if len(sys.argv) > 1:
        most = min(most, int(sys.argv[1]))
    for n in range(most, 0, -1):
        p = lock(n * GB)
        if p:
            one = n; cuda.cuMemFreeHost(p); break
    print("One block: %d GB locked%s" % (one, " (all this test tries)" if one == most else ", %d GB refused" % (one + 1)), flush=True)
    held = []
    while len(held) < most and memory()[1] > KEEP:
        p = lock(GB)
        if not p:
            break
        held.append(p)
    print("Together:  %d blocks of 1 GB%s" % (len(held), "" if len(held) < most else " (all this test tries)"), flush=True)
    for p in held:
        cuda.cuMemFreeHost(p)

    size, card, plain = 256 << 20, ctypes.c_ulonglong(), None
    if not ok("cuMemAlloc_v2", ctypes.byref(card), ctypes.c_size_t(size)):
        return print("Copies:    no room on the card")
    plain = ctypes.create_string_buffer(size); ctypes.memset(plain, 1, size)
    for what, p in (("locked", lock(size)), ("normal", ctypes.cast(plain, ctypes.c_void_p))):
        if p:
            best = 0
            for _ in range(5):
                t = time.perf_counter()
                if ok("cuMemcpyHtoD_v2", card, p, ctypes.c_size_t(size)):
                    best = max(best, size / GB / max(1e-9, time.perf_counter() - t))
            print("Copies:    %.1f GB/s from %s RAM" % (best, what))


if __name__ == "__main__":
    main()
