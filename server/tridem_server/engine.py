"""The engine process and its line protocol.

  to the engine:    GEN <max new> key=value ... rid=<id> <ids>     GENI ... <picture file> <ids>     STOP <id>     QUIT
  from the engine:  INFO key=value ...     READY <context> stop multi=<slots>
                    PP <id> <done> <total> <ms> <tok/s>     T <id> <token>     ERR <id> <message>
                    DONE <id> <made> <prompt> <prompt ms> <decode ms> <stop|length|cancel> <accepted> <drafted> <reused> 0 0

The engine picks the slot, finds the longest conversation it can continue and parks idle ones; this side only names each
request and routes its lines to it.  If the engine ends, its requests fail and it is started again.
"""
import collections
import itertools
import os
import queue
import signal
import subprocess
import sys
import threading
import time


class EngineError(RuntimeError):
    pass


class Request:
    """One generation.  events: ("progress", done, total, ms)  ("token", id)  ("done", stats)  ("error", message)"""
    def __init__(self, engine, rid: int):
        self.engine, self.rid, self.events, self.ended = engine, rid, queue.SimpleQueue(), False
        self.prompt, self.read, self.read_speed, self.made, self.born = 0, 0, 0.0, 0, time.time()     # for /status

    def progress(self) -> dict:
        phase = "writing" if self.made else "reading" if self.read else "waiting"
        return {"id": self.rid, "phase": phase, "prompt": self.prompt, "read": self.read, "read_per_second": self.read_speed, "written": self.made,
                "seconds": round(time.time() - self.born, 1)}

    def cancel(self):
        if not self.ended:
            self.engine.send("STOP %d" % self.rid)


class Engine:
    RESTARTS, WINDOW = 4, 600            # give up after this many ends within this many seconds, or this many failed starts in a row
    NO_RAM = 12                          # the engine's exit code for "too little RAM"

    def __init__(self, argv: list, env: dict = None, log=None):
        self.argv, self.env, self.log = argv, {**os.environ, **(env or {})}, log or sys.stderr
        self.state, self.info, self.context, self.slots = "starting", {}, 0, 1
        self.started = time.time()
        self._proc, self._requests, self._ends, self._unloaded = None, {}, [], 0
        self._rids, self._lock, self._write = itertools.count(1), threading.Lock(), threading.Lock()
        self._closing = False
        self._written = collections.deque(maxlen=64)       # [second, tokens] for the speed right now
        self.ready, self.failed = threading.Event(), threading.Event()
        self.why = ""                       # the reason, when there is no point in starting again

    def start(self):
        threading.Thread(target=self._run, name="engine", daemon=True).start()

    # ---- process
    def _run(self):
        while not self._closing:
            self.state, self.started = "starting", time.time()
            try:
                # its own session: a Ctrl-C in the terminal reaches the server, which then ends the engine in order
                self._proc = subprocess.Popen(self.argv, env=self.env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log,
                                              start_new_session=True)
            except OSError as e:
                self._say("cannot start the engine: %s" % e)
                break
            for raw in self._proc.stdout:
                try:
                    self._line(raw.decode("utf-8", "replace").rstrip("\n"))
                except (ValueError, IndexError) as e:
                    self._say("engine line not understood (%s): %r" % (e, raw[:200]))
            code, loaded = self._proc.wait(), self.ready.is_set()
            self.ready.clear()
            self.state = "down"
            with self._lock:
                lost, self._requests = list(self._requests.values()), {}
            for r in lost:
                r.ended = True
                r.events.put(("error", "the engine stopped during this request"))
            if self._closing:
                return
            now = time.time()
            self._ends = [t for t in self._ends if now - t < self.WINDOW] + [now]
            self._unloaded = 0 if loaded else self._unloaded + 1
            self._say("the engine ended with code %s (%d requests lost)" % (code, len(lost)))
            if code in (-signal.SIGKILL, self.NO_RAM) and not loaded:       # loading again takes minutes and ends the same way
                self.why = "the RAM ran out while the model was loading: choose a smaller file, fewer chats, no pictures or no RAM for paused chats"
                self._say(self.why)
                self.state = "failed"                             # (the server stays, to say so)
                return
            if max(len(self._ends), self._unloaded) >= self.RESTARTS:
                self._say("%d ends within %d s, %d failed starts in a row: giving up" % (len(self._ends), self.WINDOW, self._unloaded))
                break
            time.sleep(2)
        self.state = "failed"
        self.failed.set()

    def _say(self, text: str):
        print("tridem: " + text, file=sys.stderr, flush=True)

    def close(self, wait: float = 20):
        self._closing = True
        p = self._proc
        if p is None or p.poll() is not None:
            return
        try:
            self.send("QUIT")
            p.wait(wait)
        except (EngineError, subprocess.TimeoutExpired):
            p.send_signal(signal.SIGTERM)
            try:
                p.wait(5)
            except subprocess.TimeoutExpired:
                p.kill()

    # ---- lines
    def send(self, line: str):
        with self._write:
            try:
                self._proc.stdin.write(line.encode() + b"\n")
                self._proc.stdin.flush()
            except (AttributeError, OSError, ValueError) as e:
                raise EngineError("the engine is not running: %s" % e)

    def _route(self, rid: str, event: tuple, last: bool = False):
        with self._lock:
            r = self._requests.pop(int(rid), None) if last else self._requests.get(int(rid))
        if r is not None:
            r.ended = last
            r.events.put(event)

    def _line(self, line: str):
        kind, _, rest = line.partition(" ")
        if kind == "T":
            rid, token = rest.split()
            now = int(time.time())
            if not self._written or self._written[-1][0] != now:
                self._written.append([now, 0])
            self._written[-1][1] += 1
            r = self._requests.get(int(rid))
            if r is not None:
                r.made += 1
            self._route(rid, ("token", int(token)))
        elif kind == "PP":
            f = rest.split()
            r = self._requests.get(int(f[0]))
            if r is not None:
                r.read, r.prompt, r.read_speed = int(f[1]), int(f[2]), float(f[4])
            self._route(f[0], ("progress", int(f[1]), int(f[2]), float(f[3])))
        elif kind == "DONE":
            f = rest.split()
            self._route(f[0], ("done", {"made": int(f[1]), "prompt": int(f[2]), "prompt_ms": float(f[3]), "decode_ms": float(f[4]),
                                        "why": f[5], "accepted": int(f[6]), "drafted": int(f[7]), "reused": int(f[8])}), last=True)
        elif kind == "ERR":
            rid, _, message = rest.partition(" ")
            if rid.lstrip("-").isdigit():
                self._route(rid, ("error", message), last=True)
            self._say("engine error: " + rest[:300])
        elif kind == "INFO":
            self.info.update(p.split("=", 1) for p in rest.split() if "=" in p)
        elif kind == "READY":
            f = rest.split()
            self.context = int(f[0])
            self.slots = next((int(p[6:]) for p in f if p.startswith("multi=")), 1)
            self.state = "ready"
            self.ready.set()
            self._say("engine ready after %.0f s: %d tokens of context, %d conversations at once" % (time.time() - self.started, self.context, self.slots))

    def writing_speed(self, seconds: int = 3) -> float:
        """Tokens per second of all chats together over the last whole seconds."""
        now = int(time.time())
        return round(sum(n for t, n in list(self._written) if now - seconds <= t < now) / seconds, 1)

    def running(self) -> list:
        with self._lock:
            return [r.progress() for r in self._requests.values()]

    # ---- requests
    @property
    def active(self) -> int:
        return len(self._requests)

    @property
    def pid(self):
        return self._proc.pid if self._proc else None

    def generate(self, ids: list, max_new: int, sampling: dict, picture_file: str = None) -> Request:
        if self.state != "ready":
            raise EngineError(self.why or "the engine is %s" % self.state)
        r = Request(self, next(self._rids))
        r.prompt = len(ids)
        with self._lock:
            self._requests[r.rid] = r
        settings = " ".join("%s=%s" % (k, v) for k, v in sampling.items() if v is not None)
        line = "%s %d %s rid=%d %s%s" % ("GENI" if picture_file else "GEN", max_new, settings, r.rid,
                                          picture_file + " " if picture_file else "", ",".join(map(str, ids)))
        try:
            self.send(line)
        except EngineError:
            with self._lock:
                self._requests.pop(r.rid, None)
            raise
        return r
