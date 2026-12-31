"""Which engine build this CPU runs, which cores its workers use, and the engine's command line."""
import os
from pathlib import Path

_AVX512 = {"avx512f", "avx512bw", "avx512dq", "avx512vl", "avx512cd"}
_AVX2 = {"avx2", "fma", "f16c", "bmi2"}


def cpu_flags() -> set:
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("flags"):
            return set(line.split(":", 1)[1].split())
    return set()


def pick_engine(folder: Path, flags: set = None) -> Path:
    """The fastest build in a folder that this CPU can run: tridem-engine.avx512, tridem-engine.avx2, tridem-engine."""
    flags = cpu_flags() if flags is None else flags
    names = (["tridem-engine.avx512"] if _AVX512 <= flags else []) + (["tridem-engine.avx2"] if _AVX2 <= flags else []) + ["tridem-engine"]
    for name in names:
        if (folder / name).is_file():
            return folder / name
    if not _AVX2 <= flags:
        raise SystemExit("this CPU has no AVX2: the engine needs at least a Haswell (2013) or Zen CPU")
    raise SystemExit("no engine in %s (looked for %s): build it with `make -C engine`" % (folder, ", ".join(names)))


def _cpu_set(text: str) -> set:
    out = set()
    for part in text.strip().split(","):
        if part:
            a, _, b = part.partition("-")
            out.update(range(int(a), int(b or a) + 1))
    return out


def worker_cores() -> list:
    """One hardware thread of every physical core this process may use (performance cores only on hybrid Intel CPUs)."""
    allowed = os.sched_getaffinity(0)
    fast = Path("/sys/devices/cpu_core/cpus")
    if fast.is_file():
        allowed = (allowed & _cpu_set(fast.read_text())) or allowed
    cores, seen = [], set()
    for cpu in sorted(allowed):
        try:
            twins = frozenset(_cpu_set(Path("/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list" % cpu).read_text()))
        except OSError:
            twins = frozenset({cpu})
        if not twins & seen:
            cores.append(cpu)
        seen |= twins
    return cores


def command(o) -> tuple:
    """Parsed server options -> (engine argv, engine environment)."""
    exe = Path(o.engine)
    if exe.is_dir():
        exe = pick_engine(exe)
    cores = worker_cores()
    n = o.cpu_threads or max(1, len(cores) - 1)          # one core stays free for the engine's own thread and the server
    # one chat: two slots that share its context.  (The engine's own one-chat mode is for tests: other output lines, no pictures.)
    argv = [str(exe), "--serve", "-m", o.model, "--ctx", str(o.ctx), "--parallel", str(max(2, o.parallel)), "--kv", o.cache_type.removesuffix("_0"),
            "--pf-chunk", str(o.prompt_chunk or "auto"), "--park-mib", str(int(o.park_gib * 1024)),
            "--reserve-mib", str(o.reserve_mib), "--cpu-threads", str(n)]
    if not o.share_context and o.parallel > 1:            # (one chat has the context to itself anyway)
        argv += ["--bank-hot", str(o.ctx)]               # --ctx tokens for every chat; the pool's first --ctx stay in VRAM
    if n <= len(cores):
        argv += ["--cpu-list", ",".join(map(str, cores[:n]))]
    if o.mtp:
        argv += ["--mtp", o.mtp, "--spec", "4"]    # the most guesses in a row; the engine picks how many are worth it
    if o.expert_profile:
        argv += ["--profile", o.expert_profile]
    if o.mmproj:
        argv += ["--mmproj", o.mmproj]
    cards = o.gpus.split(",") if o.gpus else []
    env = {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "NC_ADAPT_EVERY": "4", "NC_ADAPT_SWAPS": "32", "NC_ADAPT_INFLIGHT": "64"}
    env = {k: os.environ.get(k, v) for k, v in env.items()}
    if cards:
        env["CUDA_VISIBLE_DEVICES"] = ",".join(cards)
        argv += ["--cards", ",".join(str(i) for i in range(len(cards)))]
    return argv + o.engine_args, env
