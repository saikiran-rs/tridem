"""tridem-server: start the engine and answer OpenAI-style requests for it."""
import argparse
import ipaddress
import os
import signal
import struct
import sys
import tempfile
import threading
from pathlib import Path

from . import __version__, launch
from .app import Service, serve
from .chat import EFFORTS
from .engine import Engine
from .gguf_meta import read_metadata
from .tokenizer import TekkenTokenizer


class Help(argparse.ArgumentDefaultsHelpFormatter):
    """Each default once, and none where there is none."""
    def _get_help_string(self, action):
        return action.help if action.default in (None, False) or "default:" in (action.help or "") else super()._get_help_string(action)


def options(argv=None):
    ap = argparse.ArgumentParser(prog="tridem-server", description=__doc__, formatter_class=Help)
    ap.add_argument("--version", action="version", version=__version__)
    m = ap.add_argument_group("model files")
    m.add_argument("--model", "-m", required=True, help="the model's GGUF (the first part of a split one); docker/run.sh takes the folder too")
    m.add_argument("--mtp", help="the drafter GGUF (MTP head): about 1.8x faster answers; left out when a single card has no room for it")
    m.add_argument("--mmproj", help="the vision GGUF: lets requests carry pictures")
    m.add_argument("--expert-profile", help="which experts start in VRAM, most used first")
    e = ap.add_argument_group("engine")
    e.add_argument("--engine", default=str(Path(__file__).resolve().parents[2] / "engine"), help="the engine, or the folder with its builds")
    e.add_argument("--gpus", help="cards to use, as nvidia-smi numbers them, e.g. 0,1,2 (default: all, up to four)")
    e.add_argument("--ctx", type=int, default=262144, help="context tokens one conversation may use")
    e.add_argument("--parallel", type=int, default=4, help="conversations at once")
    e.add_argument("--share-context", action="store_true", help="all chats together use --ctx tokens, all in VRAM: needs the least RAM")
    e.add_argument("--cache-type", choices=("q8_0", "f16"), default="q8_0", help="format of the K/V cache; f16 takes twice the VRAM and needs --share-context")
    e.add_argument("--park-gib", type=float, default=4, help="RAM for conversations that left their slot (0 = none)")
    e.add_argument("--cpu-threads", type=int, default=0, help="CPU expert workers (0 = physical cores - 1)")
    e.add_argument("--prompt-chunk", type=int, help="prompt tokens read at once (default: 12288 with three cards or more, 10496 with two, 8192 with one, less when VRAM is short)")
    e.add_argument("--reserve-mib", type=int, default=280, help="VRAM left free on every card")
    e.add_argument("--engine-log", help="write the engine's log to this file instead of stderr")
    s = ap.add_argument_group("server")
    s.add_argument("--host", default="127.0.0.1", help="address to listen on; 0.0.0.0 lets other computers in")
    s.add_argument("--port", type=int, default=8080, help="port to listen on")
    s.add_argument("--api-key", metavar="KEY", help="key that clients must send (or the environment variable TRIDEM_API_KEY, which other users of this computer cannot see)")
    s.add_argument("--api-key-file", metavar="FILE", help="read the key from this file")
    s.add_argument("--no-api-key", action="store_true", help="no key, also for other computers, and no warning about it")
    s.add_argument("--model-name", default="mistral-5-nano", help="the model id clients see")
    s.add_argument("--effort", choices=EFFORTS, default="high", help="thinking level when a request names none")
    s.add_argument("--max-output", type=int, default=131072, help="most tokens one reply may have")
    s.add_argument("--max-queue", type=int, default=64, help="requests that may wait for a slot before new ones get HTTP 429")
    s.add_argument("--totals-file", help="keep the lifetime token counts in this file (default: they start at zero with every start)")
    ap.add_argument("engine_args", nargs="*", metavar="-- engine option", help="anything after -- goes to the engine as it is")
    return ap.parse_args(argv)


def api_key(o) -> str:
    """The key that clients must send; "" = none."""
    key = os.environ.pop("TRIDEM_API_KEY", "").strip()                  # (popped: the engine has no use for it)
    if o.api_key is None and not o.api_key_file:
        return "" if o.no_api_key else key
    if o.no_api_key or (o.api_key is not None and o.api_key_file):
        raise SystemExit("choose one of --api-key, --api-key-file and --no-api-key")
    try:
        key = (Path(o.api_key_file).read_text() if o.api_key_file else o.api_key).strip()
    except OSError as e:
        raise SystemExit("cannot read the key file: %s" % e)
    return key or sys.exit("the API key is empty")


def main(argv=None) -> int:
    o = options(argv)
    key = api_key(o)
    try:
        local = o.host == "localhost" or ipaddress.ip_address(o.host).is_loopback
    except ValueError:
        local = False
    if not key and not local and not o.no_api_key:
        print("tridem: warning: no API key: everyone who can reach this computer can use the model (--api-key sets a key, --no-api-key hides this warning)", file=sys.stderr, flush=True)
    for path in filter(None, (o.model, o.mtp, o.mmproj, o.expert_profile)):
        if Path(path).is_dir():
            raise SystemExit("%s is a folder: name the .gguf file in it" % path)
        if not Path(path).is_file():
            raise SystemExit("no such file: " + path)
    if o.cache_type == "f16" and o.parallel > 1 and not o.share_context:
        raise SystemExit("--cache-type f16 needs --share-context")
    try:
        meta = read_metadata(o.model)
    except (ValueError, struct.error, OSError) as e:
        raise SystemExit("cannot read the model, download it again: %s" % e)
    if meta.get("general.architecture") != "nemochonk":
        raise SystemExit("%s is a %s model; this engine runs nemochonk (Mistral 5 Nano)" % (o.model, meta.get("general.architecture")))
    tok = TekkenTokenizer(meta)
    sampling = {"temperature": round(meta.get("general.sampling.temp", 1.0), 4), "top_p": round(meta.get("general.sampling.top_p", 1.0), 4),
                "min_p": round(meta.get("general.sampling.min_p", 0.005), 4)}
    command, env = launch.command(o)
    print("tridem: " + " ".join(command), file=sys.stderr, flush=True)
    log = open(o.engine_log, "ab", buffering=0) if o.engine_log else None
    engine = Engine(command, env, log)
    with tempfile.TemporaryDirectory(prefix="tridem-") as o.picture_dir:
        stop = threading.Event()
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, lambda *_: stop.set())
        server = serve(Service(engine, tok, o, sampling), o.host, o.port, key)
        engine.start()
        everywhere = o.host in ("0.0.0.0", "::")                     # (not an address to open; in Docker the outer port can be another one)
        print("tridem: %s (model %s)" % ("listening on port %d" % o.port if everywhere else "http://%s:%d/v1" % (o.host, o.port), o.model_name), file=sys.stderr, flush=True)
        while not stop.wait(1.0) and not engine.failed.is_set():
            pass
        server.shutdown()
        engine.close()
    return 1 if engine.failed.is_set() else 0


if __name__ == "__main__":
    sys.exit(main())
