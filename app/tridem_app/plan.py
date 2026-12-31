"""Model files, what a setup needs, and the command that starts it.  The numbers were measured on RTX 3060s (docs/benchmarks.md)."""
import json
import math
import os
import secrets
import shlex
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from .machine import GIB, WINDOWS, Machine

REPO = "https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/resolve/"
NAME, NEW, OLD = "NemoChonk-Nano-95B-A7B-Preview", "230bd63684ec5070de38c6feecec8ce2767de429", "25d0e9572ce7fec24a70273d1b1e745f5f052290"
FULL, HALF = 262144, 131072


@dataclass(frozen=True)
class Part:
    path: str                           # inside the model folder, as on Hugging Face
    size: int
    sha256: str
    revision: str = NEW

    @property
    def url(self) -> str:
        return REPO + self.revision + "/" + self.path


@dataclass(frozen=True)
class ModelFile:
    key: str
    title: str
    note: str
    parts: tuple
    ram: dict                           # cards -> GiB with two chats sharing 262,144 tokens, nothing parked, no pictures
    speed: dict                         # cards -> tokens/s, RTX 3060, where measured: one card with a context for each chat, two and three sharing it

    @property
    def size(self) -> int:
        return sum(p.size for p in self.parts)


def _split(q: str, *parts) -> tuple:
    return tuple(Part("%s/%s-%s-%05d-of-%05d.gguf" % (q, NAME, q, i + 1, len(parts)), *p) for i, p in enumerate(parts))


MODELS = (
    ModelFile("UD-Q8_K_XL", "8-bit", "best answers",
              _split("UD-Q8_K_XL", (49963182176, "6ec65a7884ab65aa334d30bdfd8f918a779ee9d35745221f1950abf883701392", OLD),
                     (8061577568, "9186494fce5b6b12c1dd8a3dfc8ce05d28cc10bd8b6d5e82c95be21d1b286c26", OLD)),
              {1: 45.7, 2: 38.8, 3: 31.7}, {1: 71, 2: 107, 3: 135}),
    ModelFile("UD-Q4_K_XL", "4-bit", "as fast as 8-bit, fits 10 GB cards",
              _split("UD-Q4_K_XL", (49524185280, "acaa1922b5c5ec587179a7781ae1d144a985b7929406e9a21c4d59dc0a594c8d", NEW),
                     (3858659584, "c874ab8b2eac25887ac94889ef1bf966f91945e35f107f020d1f1b84b94ff5c4", NEW)),
              {1: 45.7, 2: 38.8, 3: 31.7}, {1: 73, 2: 109, 3: 131}),
    ModelFile("UD-IQ3_XXS", "3-bit", "as good in our test, less RAM",
              (Part(NAME + "-UD-IQ3_XXS.gguf", 41400149536, "188ff74867fc4e4658269c961164232537bb8a7bc1666b6d91a780c1a5861e29"),),
              {1: 36.7, 2: 29.7, 3: 22.3}, {1: 72, 2: 107, 3: 133}),
    ModelFile("UD-IQ2_XXS", "2-bit", "weaker answers, least RAM",
              (Part(NAME + "-UD-IQ2_XXS.gguf", 26760020512, "72a642e0b534291b6af359d08813d31d674d33cd0c5312ee035c0dc081b55839"),),
              {1: 23.4, 2: 16.4, 3: 8.8}, {1: 86, 2: 121, 3: 150}),
)
DRAFTER = Part("mtp-%s-Q8_0.gguf" % NAME, 3530492736, "634a6f417421b99bc16e02e1844e55b352406de3adbbd84e4df6fbb536ba69ce", OLD)
PICTURES = Part("mmproj-BF16.gguf", 3375479264, "6bbdcc3e5c69bc909d19fbd9f7eaaf35096018354398ec723198d932b0b1087b", OLD)


def model(key: str) -> ModelFile:
    return next((m for m in MODELS if m.key == key), MODELS[0])


@dataclass
class Plan:
    """Everything the setup screen asks for; kept between runs."""
    model: str = ""
    cards: list = field(default_factory=list)
    folder: str = str(Path.home() / "tridem-models")
    chats: int = 2
    context: int = FULL
    share_context: bool = False
    park_gib: int = 0
    pictures: bool = True
    effort: str = "high"
    network: bool = False               # reachable from other computers
    no_key: bool = False                # ... without a key
    port: int = 8080
    key: str = ""

    # ---- what it needs
    def small(self, machine: Machine) -> bool:
        """Whether a chosen card has less than 12 GB."""
        return any(c.small for c in machine.cards if c.index in self.cards)

    def tiny(self, machine: Machine) -> bool:
        """Whether a chosen card has only 8 GB."""
        return any(c.tiny for c in machine.cards if c.index in self.cards)

    def drafter(self, machine: Machine) -> bool:
        """Whether there is room for the drafter; a single 8 GB card has none."""
        return len(self.cards) != 1 or not self.tiny(machine)

    def room(self, machine: Machine) -> int:
        """The context tokens that small cards have room for, all chats together; 0 = no limit."""
        return 0 if not self.small(machine) else {1: HALF, 2: 2 * FULL}.get(len(self.cards), 4 * FULL)

    def crowded(self, machine: Machine) -> bool:
        room = self.room(machine)
        return bool(room) and self.context * (1 if self.share_context else max(2, self.chats)) > room

    def ram(self, machine: Machine) -> float:
        """GiB of RAM Tridem will use, from the measured setups; a little high rather than low."""
        m, n = model(self.model), max(1, len(self.cards))
        need = m.ram[min(n, 3)] * (1.035 if self.small(machine) else 1) + self.park_gib + (0.5 if self.pictures else 0)      # (smaller cards hold fewer experts)
        if self.tiny(machine):
            need += {1: 0.5, 2: 4.5}.get(n, 7)
        if not self.share_context and self.chats > 1:             # every chat has a context of its own
            need += 1.55 * n * (self.chats - 1) * self.context / FULL   # measured 1.3 to 1.55 GiB a card for each further context
        return need

    def verdict(self, machine: Machine) -> str:
        have, need = machine.usable / GIB, self.ram(machine)
        return "fits" if need <= have - 2 else "tight" if need <= have else "too big"

    def shown(self, machine: Machine) -> str:
        """The need as a whole number that never contradicts the verdict (not "48 of 48: too big")."""
        need = self.ram(machine)
        return "%d" % (math.ceil(need) if self.verdict(machine) == "too big" else min(round(need), int(machine.usable / GIB)))

    def files(self, machine: Machine = None) -> list:
        return [*model(self.model).parts] + ([DRAFTER] if not machine or self.drafter(machine) else []) + ([PICTURES] if self.pictures else [])

    def find(self, part: Part):
        """Where a file is: at its place in the folder, or with the same name anywhere below it (three levels)."""
        root, name = Path(self.folder).expanduser(), part.path.rsplit("/", 1)[-1]
        for p in (root / part.path, root / name, *(q for d in ("*", "*/*") for q in root.glob(d + "/" + name))):
            try:
                if p.stat().st_size == part.size:
                    return p
            except OSError:
                pass
        return None

    def missing(self, machine: Machine = None) -> list:
        return [p for p in self.files(machine) if self.find(p) is None]

    # ---- how it starts
    def server_options(self, machine: Machine) -> list:
        root = Path(self.folder).expanduser()
        inside = lambda part: "/models/" + (self.find(part) or root / part.path).relative_to(root).as_posix()
        o = ["--host", "0.0.0.0", "-m", inside(model(self.model).parts[0]), "--gpus", ",".join(map(str, sorted(self.cards))),
             "--parallel", str(self.chats), "--ctx", str(self.context), "--park-gib", str(self.park_gib), "--effort", self.effort]
        if self.drafter(machine):
            o += ["--mtp", inside(DRAFTER)]
        if self.pictures:
            o += ["--mmproj", inside(PICTURES)]
        if self.share_context:
            o.append("--share-context")
        if self.small(machine) and len(self.cards) == 1:
            o += ["--prompt-chunk", "2048"]                       # its VRAM has no room to read 4096 tokens at once (several cards: the engine chooses)
        return o if self.locked else o + ["--no-api-key"]

    def command(self, machine: Machine, image: str = "tridem", name: str = "tridem") -> list:
        """The docker command.  The same limits as docker/run.sh, plus a memory limit: locked memory that outgrows the computer would freeze it."""
        c = ["docker", "run", "-d", "--name", name, *shlex.split(os.environ.get("TRIDEM_GPU_ARGS", "--gpus all")), "--restart", "on-failure:3",
             "-p", "%s:%d:8080" % ("0.0.0.0" if self.network else "127.0.0.1", self.port),
             "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--read-only", "--tmpfs", "/tmp:rw,size=2g,mode=1777", "--ulimit", "memlock=-1:-1"]
        if machine.usable:
            c += ["--memory", "%dm" % (machine.usable >> 20), "--memory-swap", "%dm" % (machine.usable >> 20)]
        if self.locked:
            c += ["-e", "TRIDEM_API_KEY"]                         # its value travels in the environment, not on the command line
        return c + ["--mount", "type=volume,src=%s-data,dst=/data" % name,               # (the lifetime token counts)
                    "--mount", "type=bind,src=%s,dst=/models,readonly" % Path(self.folder).expanduser(), image, *self.server_options(machine)]

    @property
    def locked(self) -> bool:
        """Whether clients must send the key."""
        return self.network and not self.no_key

    @property
    def url(self) -> str:
        return "http://127.0.0.1:%d" % self.port


def suggest(machine: Machine, plan: Plan = None) -> Plan:
    """The best setup for this computer: the best file that fits, then more chats while there is room."""
    p = plan or Plan()
    p.cards = [c.index for c in machine.cards if not c.problem][:4]
    p.context = HALF if p.small(machine) and len(p.cards) == 1 else FULL
    tries = ({"chats": 4, "share_context": False, "park_gib": 4}, {"chats": 2, "share_context": False, "park_gib": 0}, {"chats": 2, "share_context": True, "park_gib": 0})
    for m in MODELS:
        for t in tries[len(p.cards) < 2:]:                         # one card serves one chat at a time best
            p.model = m.key
            for k, v in t.items():
                setattr(p, k, v)
            if p.verdict(machine) == "fits" and not p.crowded(machine):
                return p
    return p                                                       # (nothing fits comfortably: the smallest)


# ---- kept between runs
def settings_file() -> Path:
    base = os.environ.get("APPDATA") if WINDOWS else os.environ.get("XDG_CONFIG_HOME")
    return (Path(base) if base else Path.home() / ("AppData/Roaming" if WINDOWS else ".config")) / "tridem" / "app.json"


def save(plan: Plan):
    f = settings_file()
    f.parent.mkdir(parents=True, exist_ok=True)
    with open(os.open(f, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w", encoding="utf-8") as h:      # (it holds the key)
        json.dump(asdict(plan), h, indent=1)


def load():
    """The saved plan, or None.  A value of the wrong kind falls back to its default."""
    try:
        d, base = json.loads(settings_file().read_text(encoding="utf-8")), Plan()
    except (OSError, ValueError):
        return None
    if not isinstance(d, dict):
        return None
    good = {f.name: d[f.name] for f in fields(Plan) if f.name in d and type(d[f.name]) is type(getattr(base, f.name))}
    p = Plan(**good)
    return p if p.model in {m.key for m in MODELS} else None


def new_key() -> str:
    return "tridem-" + secrets.token_urlsafe(24)
