"""The HTTP side: OpenAI's /v1/chat/completions, /v1/completions and /v1/models over one engine."""
import collections
import hmac
import ipaddress
import json
import os
import queue
import secrets
import select
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import __version__, chat, pictures
from .chat import BadRequest, ChatEncoder, ReplyMemory, ReplyParser
from .engine import Engine, EngineError
from .lifetime import KEYS, Lifetime
from .status import Cards, Computer

MAX_BODY = 256 << 20
WEB = {name: (kind, (Path(__file__).parent / "web" / name).read_bytes()) for name, kind in (       # the chat page
    ("index.html", "text/html; charset=utf-8"), ("app.css", "text/css; charset=utf-8"), ("early.js", "text/javascript; charset=utf-8"), ("app.js", "text/javascript; charset=utf-8"),
    ("icon.svg", "image/svg+xml"), *(("fonts/%s.woff2" % f, "font/woff2") for f in ("inter-4.1", "inter-italic-4.1", "jetbrains-mono-2.304", "jetbrains-mono-600-2.304")))}
WEB_HEADERS = {"Content-Security-Policy": "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:; font-src 'self'; connect-src 'self'; base-uri 'none'; "
               "form-action 'self'; frame-ancestors 'none'", "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer", "Cache-Control": "no-cache"}
FONT_HEADERS = {**WEB_HEADERS, "Cache-Control": "public, max-age=31536000, immutable"}       # (their names carry the version)
PARAMETERS = ["temperature", "top_p", "top_k", "min_p", "seed", "max_tokens", "max_completion_tokens", "stop", "stream", "stream_options",
              "tools", "tool_choice", "response_format", "reasoning", "reasoning_effort", "chat_template_kwargs"]


class Busy(RuntimeError):
    pass


def number(req: dict, key: str, low: float, high: float, kind=float):
    v = req.get(key)
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)) or v != v:
        raise BadRequest("%s must be a number" % key)
    if not low <= v <= high:
        raise BadRequest("%s must be between %g and %g" % (key, low, high))
    return kind(v) if abs(v) > 1e-30 else kind(0)           # (smaller ones do not fit the engine's 32-bit numbers)


def local_name(host: str) -> bool:
    """Whether a Host header names this computer or one on the home network: an address, a name without a dot, or a local ending.
    A public name can be pointed at this computer by a web site (DNS rebinding), which would make its requests look like our own page's."""
    name = (host[1:].split("]")[0] if host.startswith("[") else host.rsplit(":", 1)[0] if host.count(":") == 1 else host).lower().rstrip(".")
    try:
        return bool(ipaddress.ip_address(name))
    except ValueError:
        return "." not in name or name.endswith((".localhost", ".local", ".lan", ".internal", ".home.arpa"))


class Service:
    """Everything between a parsed request and the engine; no HTTP in here."""
    def __init__(self, engine: Engine, tok, o, sampling: dict):
        self.engine, self.tok, self.o, self.sampling = engine, tok, o, sampling
        self.memory = ReplyMemory()
        self.encoder = ChatEncoder(tok, self.memory)
        self.started = int(time.time())
        self.recent, self.totals, self.lifetime = collections.deque(maxlen=20), dict.fromkeys(KEYS, 0), Lifetime(o.totals_file)
        self.cards, self.computer = Cards(o.gpus), Computer()
        self._counting = threading.Lock()

    # ---- what the server is
    @property
    def reads_pictures(self) -> bool:
        return self.engine.info.get("images") == "1" if self.engine.info else bool(self.o.mmproj)

    @property
    def context(self) -> int:
        return self.engine.context or self.o.ctx

    def card(self) -> dict:
        inputs = ["text", "image"] if self.reads_pictures else ["text"]
        ctx, out = self.context, min(self.o.max_output, self.context)
        return {"id": self.o.model_name, "object": "model", "created": self.started, "owned_by": "tridem",
                "status": {"value": {"ready": "loaded", "starting": "loading"}.get(self.engine.state, "failed")},
                "context_length": ctx, "max_model_len": ctx, "max_output_tokens": out,
                "top_provider": {"context_length": ctx, "max_completion_tokens": out},
                "architecture": {"modality": "+".join(inputs) + "->text", "input_modalities": inputs, "output_modalities": ["text"]},
                "supported_parameters": PARAMETERS, "default_parameters": self.sampling,
                "capabilities": {"vision": len(inputs) > 1, "audio": False, "video": False, "tools": True, "attachments": inputs[1:],
                                 "reasoning": True, "thinking_toggle": False, "thinking_modes": list(chat.EFFORTS),
                                 "reasoning_efforts": list(chat.EFFORTS), "default_reasoning_effort": self.o.effort, "preserve_thinking": True},
                "metadata_version": 1}

    def status(self) -> dict:
        e, cards = self.engine, self.cards.read()
        held, order = e.info.get("experts_vram", ""), [int(i) for i in self.o.gpus.split(",")] if self.o.gpus else [c["index"] for c in cards]
        for i, n in zip(order, filter(None, held.split(","))):              # (the engine numbers its cards in the order of --gpus)
            for c in cards:
                if c["index"] == i:
                    c["experts"] = int(n)
        return {"version": __version__, "state": e.state, "why": e.why, "seconds": round(time.time() - e.started), "model": self.o.model_name,
                "file": os.path.basename(self.o.model), "context": self.context, "slots": e.slots if e.state == "ready" else self.o.parallel,
                "share_context": self.o.share_context, "pictures": self.reads_pictures, "writing_per_second": e.writing_speed(),
                "running": e.running(), "recent": list(self.recent), "totals": self.totals, "lifetime": self.lifetime.read(), "cards": cards,
                "experts": {"total": int(e.info["experts"]), "ram": int(e.info["experts_ram_mib"]) << 20} if held else None,
                "memory": self.computer.memory(e.pid), "cpu": self.computer.cpu(), "cpu_name": self.computer.name, "cpu_temperature": self.computer.temperature()}

    def note(self, run):
        """One finished request for /status: numbers only."""
        t, row = run.stats and run.timings(), {"time": int(time.time()), "prompt": run.n_prompt, "end": run.finish or ("error" if run.error else "left")}
        row.update({"cached": t["cache_n"], "read_per_second": t["prompt_per_second"], "written": t["predicted_n"], "written_per_second": t["predicted_per_second"],
                    "seconds": round((t["prompt_ms"] + t["predicted_ms"]) / 1000, 1)} if t else {"written": len(run.ids)})
        self.recent.appendleft(row)
        prompt, cached = run.taken()
        counts = {"requests": 1, "prompt": prompt, "cached": cached, "written": row["written"]}
        with self._counting:
            for k, n in counts.items():
                self.totals[k] += n
        self.lifetime.add(**counts)

    # ---- requests
    def _settings(self, req: dict) -> dict:
        s = {"temperature": number(req, "temperature", 0, 10), "top_p": number(req, "top_p", 0, 1), "min_p": number(req, "min_p", 0, 1),
             "top_k": number(req, "top_k", -1, 1 << 20, int)}
        s = {k: self.sampling.get(k) if v is None else v for k, v in s.items()}
        seed = req.get("seed")
        if seed is not None:
            if isinstance(seed, bool) or not isinstance(seed, int):
                raise BadRequest("seed must be an integer")
            if seed >= 0:
                s["seed"] = seed & ((1 << 64) - 1)
        return s

    @staticmethod
    def _stops(req: dict) -> list:
        stop = req.get("stop")
        stop = [stop] if isinstance(stop, str) else stop or []
        if not isinstance(stop, list) or not all(isinstance(s, str) for s in stop) or len(stop) > 16:
            raise BadRequest("stop must be a string or a list of at most 16 strings")
        return stop

    def _room(self):
        if self.engine.active >= self.engine.slots + self.o.max_queue:
            raise Busy("%d requests are waiting already" % self.o.max_queue)

    def _submit(self, req: dict, ids: list, pics: list, parser: ReplyParser, force: str = None):
        room = self.context - len(ids) - 4
        if room < 1:
            raise BadRequest("the prompt has %d tokens; this server's context is %d" % (len(ids), self.context), "context_length_exceeded")
        want = req.get("max_completion_tokens")
        want = req.get("max_tokens") if want is None else want
        if want is not None and (isinstance(want, bool) or not isinstance(want, int)):
            raise BadRequest("max_tokens must be an integer")
        if want is not None and want < -1 or want == 0:
            raise BadRequest("max_tokens must be at least 1")
        max_new = min(room, self.o.max_output if want in (None, -1) else want)
        self._room()
        path = pictures.write_file(pics, self.o.picture_dir) if pics else None
        try:
            return Run(self, parser, ids, max_new, self._settings(req), path, force)
        except BaseException:
            if path:
                os.unlink(path)
            raise

    def chat(self, req: dict):
        self._refuse(req)
        self._room()                      # (before any picture is unpacked)
        tools, force = chat.tool_specs(req.get("tools")), None
        choice = req.get("tool_choice")
        if choice == "none":
            tools = []
        elif tools and choice in ("required", "any"):
            force = ""
        elif tools and isinstance(choice, dict):
            force = (choice.get("function") or {}).get("name") or choice.get("name")
            if force not in [t["function"]["name"] for t in tools]:
                raise BadRequest("tool_choice names a tool that is not in tools")
        info = self.engine.info
        reader = pictures.PictureReader(int(info.get("vision_max_size", 1540)), int(info.get("vision_patch", 14)) * int(info.get("vision_merge", 2))) \
            if self.reads_pictures else None
        ids, pics = self.encoder.encode(chat.normalize(req.get("messages")), tools, chat.effort_of(req, self.o.effort), chat.response_schema(req), reader)
        return self._submit(req, ids, pics, ReplyParser(self.tok, self._stops(req)), force)

    def complete(self, req: dict):
        self._refuse(req)
        prompt = req.get("prompt")
        if isinstance(prompt, list) and len(prompt) == 1 and isinstance(prompt[0], (str, list)):
            prompt = prompt[0]
        if isinstance(prompt, str):
            ids = [self.tok.bos] + self.tok.encode(prompt)
        elif isinstance(prompt, list) and prompt and all(type(i) is int and 0 <= i < self.tok.n_vocab for i in prompt):
            ids = prompt
        else:
            raise BadRequest("prompt must be one string or one list of token ids")
        return self._submit(req, ids, [], ReplyParser(self.tok, self._stops(req), raw=True))

    @staticmethod
    def _refuse(req: dict):
        if req.get("n") not in (None, 1):
            raise BadRequest("n must be 1")
        if req.get("logprobs") or req.get("top_logprobs"):
            raise BadRequest("logprobs are not supported")


class Run:
    """One running request: parsed events until the end, then usage and timings.

    force: the reply has to be a tool call ("" = any tool, else that one).  The model thinks first, as it always does; if
    it then starts anything but that call, the generation is stopped there and continued from the start of a call."""
    def __init__(self, service, parser, prompt, max_new, sampling, path, force):
        self.s, self.p, self.prompt, self.max_new, self.sampling, self.path, self.force = service, parser, prompt, max_new, sampling, path, force
        self.n_prompt, self.ids, self.given = len(prompt), [], 0          # given: tokens of the reply this side wrote
        self.stats, self.before, self.steering, self.finish, self.error = None, None, False, None, None
        self.r = service.engine.generate(prompt, max_new, sampling, path)

    def events(self, wait: float):
        """Batches of (kind, ...) events; an empty batch when nothing came for `wait` seconds.  Ends with the request."""
        while self.stats is None and self.error is None:
            batch = []
            try:
                ev = self.r.events.get(timeout=wait)
                while True:
                    self._take(ev, batch)
                    ev = self.r.events.get_nowait()
            except queue.Empty:
                pass
            yield batch

    def _take(self, ev: tuple, batch: list):
        if ev[0] == "token":
            if self.steering:
                return
            if self.force is not None:
                if ev[1] == self.s.tok.control["[TOOL_CALLS]"] and not self.force:
                    self.force = None                                     # it calls a tool by itself
                elif self.p.leaves_for_text(ev[1]):
                    self.steering = True
                    return self.r.cancel()
            self.ids.append(ev[1])
            was = self.p.stopped
            batch.extend(self.p.feed(ev[1]))
            if self.p.stopped and not was:
                self.r.cancel()
        elif ev[0] == "progress":
            if self.before is None:
                batch.append(ev)
        elif ev[0] == "error":
            self.error = ev[1]
        elif self.steering and self.max_new - len(self.ids) > 0:
            self._continue_as_call(ev[1], batch)
        else:
            self._end(ev[1], batch)

    def _continue_as_call(self, stats: dict, batch: list):
        prefix, name = self.s.encoder.call_prefix(self.force), self.force
        left, self.before, self.steering, self.force = self.max_new - len(self.ids), stats, False, None
        self.ids += prefix
        self.given = len(prefix)
        batch.extend(self.p.open_call(name))
        try:
            self.r = self.s.engine.generate(self.prompt + self.ids, left, self.sampling, self.path)
        except EngineError as e:
            self.error = str(e)

    def _end(self, stats: dict, batch: list):
        batch.extend(self.p.finish())
        if self.before:                                                   # two generations, reported as one
            first = self.before
            stats = {**stats, "prompt_ms": first["prompt_ms"], "reused": first["reused"], "decode_ms": first["decode_ms"] + stats["prompt_ms"] + stats["decode_ms"],
                     **{k: first[k] + stats[k] for k in ("made", "accepted", "drafted")}}
        self.stats, why = stats, stats["why"]
        self.finish = "length" if why == "length" or self.steering else "tool_calls" if self.p.calls else "stop"
        if why == "stop" and self.ids and self.ids[-1] == self.s.tok.eos:
            key = ReplyMemory.key(self.p.reasoning, self.p.content, [(c["id"], c["name"], c["args"]) for c in self.p.calls])
            self.s.memory.put(key, self.ids)

    def close(self):
        try:
            self.r.cancel()
        except EngineError:
            pass
        if self.path:
            try:
                os.unlink(self.path)
            except OSError:
                pass

    def taken(self, wait: float = 10) -> tuple:
        """(prompt tokens this request used, how many of them were cached).  A client that left early did not use its whole prompt:
        the engine says how far it came, at the latest after the prompt part it is reading."""
        if self.stats or self.before:
            return self.n_prompt, (self.stats or self.before)["reused"]
        until, last = time.time() + wait, None
        while last is None and self.error is None:
            try:
                ev = self.r.events.get(timeout=max(0, until - time.time()))
            except queue.Empty:
                break
            last = ev if ev[0] in ("done", "error") else None
        if self.r.made:
            return self.n_prompt, last[1]["reused"] if last and last[0] == "done" else 0
        if not self.r.read:
            return 0, 0
        cached = self.n_prompt - self.r.prompt                            # (the engine counts only what it has to read)
        return cached + self.r.read, cached

    def usage(self) -> dict:
        n = len(self.ids) - self.given
        return {"prompt_tokens": self.n_prompt, "completion_tokens": n, "total_tokens": self.n_prompt + n,
                "prompt_tokens_details": {"cached_tokens": self.stats["reused"]},
                "completion_tokens_details": {"reasoning_tokens": self.p.reasoning_tokens}}

    def context(self) -> dict:
        """The prompt's tokens by what they are, and the most this chat may use."""
        return {"limit": self.s.context, **chat.context_parts(self.prompt, self.s.tok.control)}

    def timings(self) -> dict:
        t, new = self.stats, self.n_prompt - self.stats["reused"]
        return {"cache_n": t["reused"], "prompt_n": new, "prompt_ms": t["prompt_ms"],
                "prompt_per_second": round(new * 1000 / t["prompt_ms"], 2) if t["prompt_ms"] else 0.0,
                "predicted_n": t["made"], "predicted_ms": t["decode_ms"],
                "predicted_per_second": round(t["made"] * 1000 / t["decode_ms"], 2) if t["decode_ms"] else 0.0,
                "draft_n": t["drafted"], "draft_n_accepted": t["accepted"]}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "tridem/" + __version__
    sys_version = ""
    timeout = 300                         # an idle or stalled connection
    service = None                        # set by serve()
    api_key = ""

    def log_message(self, *args):
        pass

    # ---- plumbing
    def _json(self, status: int, body: dict, headers: dict = None):
        self._send(status, "application/json", json.dumps(body, ensure_ascii=False).encode(), headers)

    def _send(self, status: int, kind: str, data: bytes, headers: dict = None):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def _fail(self, status: int, message: str, code: str = None, headers: dict = None):
        kind = "invalid_request_error" if status < 500 else "server_error"
        self._json(status, {"error": {"message": message, "type": kind, "code": code or kind}}, headers)

    def _allowed(self) -> bool:
        if not self.api_key:
            origin, host = self.headers.get("Origin"), self.headers.get("Host") or ""
            if local_name(host) and (self.command != "POST" or not origin or origin.split("://")[-1] == host):
                return True
            self.close_connection = True  # without a key, a web site open in the same browser must not use the model
            self._fail(403, "requests from other web sites need a server with an API key", "wrong_origin")
            return False
        auth = self.headers.get("Authorization") or ""
        given = auth[7:].strip() if auth[:7].lower() == "bearer " else self.headers.get("x-api-key") or ""
        if hmac.compare_digest(given.encode(), self.api_key.encode()):
            return True
        self.close_connection = True      # (the body was not read)
        self._fail(401, "a valid API key is required", "invalid_api_key", {"WWW-Authenticate": "Bearer"})
        return False

    def _gone(self) -> bool:
        """Whether the client closed its side of the connection."""
        try:
            return bool(select.select([self.connection], [], [], 0)[0]) and self.connection.recv(1, socket.MSG_PEEK) == b""
        except (OSError, ValueError):
            return True

    # ---- routes
    def do_GET(self):
        path = self.path.split("?", 1)[0].rstrip("/") or "/"
        s = self.service
        if path in ("/health", "/v1/health"):
            ok = s.engine.state == "ready"
            return self._json(200 if ok else 503, {"status": "ok" if ok else s.engine.state, "active": s.engine.active, "slots": s.engine.slots})
        if path[1:] in WEB or path == "/":  # the page itself is open; it asks for the key when there is one
            return self._send(200, *WEB[path[1:] or "index.html"], FONT_HEADERS if path.startswith("/fonts/") else WEB_HEADERS)
        if not self._allowed():
            return None
        code = 200 if s.engine.state == "ready" else 503  # clients and routers take 200 on /v1/models as "you can ask now"; the card itself is always there
        if path in ("/v1/models", "/models"):
            return self._json(code, {"object": "list", "data": [s.card()]})
        if path in ("/v1/models/" + s.o.model_name, "/models/" + s.o.model_name):
            return self._json(code, s.card())
        if path == "/status":
            return self._json(200, s.status())
        return self._fail(404, "not found: " + path, "not_found")

    do_HEAD = do_GET

    def do_POST(self):
        if not self._allowed():
            return
        path = self.path.split("?", 1)[0].rstrip("/")
        is_chat = path in ("/v1/chat/completions", "/chat/completions")
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            length = -1
        if length < 0 or length > MAX_BODY:
            self.close_connection = True
            return self._fail(411 if length < 0 else 413, "a Content-Length up to %d bytes is required" % MAX_BODY)
        body = self.rfile.read(length)
        if not is_chat and path not in ("/v1/completions", "/completions"):
            return self._fail(404, "not found: " + path, "not_found")
        run = None
        try:
            req = json.loads(body)
            if not isinstance(req, dict):
                raise BadRequest("the body must be a JSON object")
            try:
                run = self.service.chat(req) if is_chat else self.service.complete(req)
            except (AttributeError, KeyError, TypeError) as e:
                raise BadRequest("a field of the request has the wrong type (%s)" % e)
            self._answer(req, run, is_chat)
        except BadRequest as e:
            self._fail(400, str(e), e.code)
        except (json.JSONDecodeError, UnicodeDecodeError, RecursionError) as e:
            self._fail(400, "the body is not valid JSON: %s" % e)
        except Busy as e:
            self._fail(429, str(e), "busy", {"Retry-After": "5"})
        except EngineError as e:
            self._fail(503, str(e), "engine_unavailable", {"Retry-After": "10"})
        except (BrokenPipeError, ConnectionError, TimeoutError):
            self.close_connection = True  # the client left; close() below stops the generation
        finally:
            if run is not None:
                run.close()
                self.service.note(run)
                self._log(run, is_chat)

    def _log(self, run: Run, is_chat: bool):
        if run.stats:
            t = run.timings()
            text = "prompt %d (%d cached) %.2f s, %d tokens at %.1f tok/s, %s" % (
                run.n_prompt, t["cache_n"], t["prompt_ms"] / 1000, t["predicted_n"], t["predicted_per_second"], run.finish)
        else:
            text = "prompt %d, %d tokens, %s" % (run.n_prompt, len(run.ids), run.error or "the client left")
        print("tridem: %s %d: %s" % ("chat" if is_chat else "completion", run.r.rid, text), file=sys.stderr, flush=True)

    # ---- answers
    def _engine_fail(self, error: str):
        if "context pool is full" in error:
            return self._fail(503, error, "context_pool_full", {"Retry-After": "10"})
        return self._fail(500, "engine: " + error, "engine_error")

    def _answer(self, req: dict, run: Run, is_chat: bool):
        base = {"id": ("chatcmpl-" if is_chat else "cmpl-") + secrets.token_hex(12), "created": int(time.time()), "model": self.service.o.model_name}
        if req.get("stream"):
            return self._stream(req, run, is_chat, base)
        for _ in run.events(1.0):
            if self._gone():
                raise ConnectionError
        if run.error:
            return self._engine_fail(run.error)
        p = run.p
        if is_chat:
            msg = {"role": "assistant", "content": p.content or (None if p.calls else "")}
            if p.reasoning:
                msg["reasoning_content"] = p.reasoning
            if p.calls:
                msg["tool_calls"] = [{"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["args"] or "{}"}} for c in p.calls]
            choice = {"index": 0, "message": msg, "finish_reason": run.finish}
        else:
            choice = {"index": 0, "text": p.content, "logprobs": None, "finish_reason": run.finish}
        extra = {"context": run.context()} if is_chat and req.get("return_context") else {}
        return self._json(200, {**base, "object": "chat.completion" if is_chat else "text_completion", "choices": [choice],
                                "usage": run.usage(), "timings": run.timings(), **extra})

    def _stream(self, req: dict, run: Run, is_chat: bool, base: dict):
        kind = "chat.completion.chunk" if is_chat else "text_completion"
        want_usage = isinstance(req.get("stream_options"), dict) and req["stream_options"].get("include_usage")
        want_count = want_usage and req["stream_options"].get("continuous_usage_stats")      # the token count in every chunk
        want_progress = bool(req.get("return_progress"))
        started = False

        def write(data: bytes):
            self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))

        def send(**fields):
            if want_count and "usage" not in fields:
                n = len(run.ids) - run.given
                fields["usage"] = {"prompt_tokens": run.n_prompt, "completion_tokens": n, "total_tokens": run.n_prompt + n,
                                   "completion_tokens_details": {"reasoning_tokens": run.p.reasoning_tokens}}
            return b"data: " + json.dumps({**base, "object": kind, **fields}, ensure_ascii=False).encode() + b"\n\n"

        def delta(d: dict, finish=None, **more):
            return send(choices=[{"index": 0, "delta": d, "finish_reason": finish}] if is_chat else
                        [{"index": 0, "text": d.get("content", ""), "logprobs": None, "finish_reason": finish}], **more)

        for batch in run.events(2.0):
            if run.error and not started:
                return self._engine_fail(run.error)       # refused before anything was sent: a plain HTTP error
            out = []
            if not started:
                started = True
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Accel-Buffering", "no")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                if is_chat:
                    out.append(delta({"role": "assistant", "content": ""}, **({"context": run.context()} if req.get("return_context") else {})))
            if not batch:
                if self._gone():
                    raise ConnectionError
                out.append(b": waiting\n\n")               # keeps proxies from timing out during a long prompt
            # neighbouring pieces of one kind go out together (drafted tokens arrive in pairs)
            merged = []
            for ev in batch:
                if merged and ev[0] in ("reasoning", "content", "args") and merged[-1][0] == ev[0] and merged[-1][1:-1] == ev[1:-1]:
                    merged[-1] = (*ev[:-1], merged[-1][-1] + ev[-1])
                else:
                    merged.append(ev)
            for ev in merged:
                if ev[0] == "content":
                    out.append(delta({"content": ev[1]}))
                elif ev[0] == "reasoning":
                    out.append(delta({"reasoning_content": ev[1]}))
                elif ev[0] == "call":
                    out.append(delta({"tool_calls": [{"index": ev[1], "id": ev[2], "type": "function", "function": {"name": ev[3], "arguments": ""}}]}))
                elif ev[0] == "args":
                    out.append(delta({"tool_calls": [{"index": ev[1], "function": {"arguments": ev[2]}}]}))
                elif want_progress:
                    cached = run.n_prompt - ev[2]
                    out.append(send(choices=[{"index": 0, "delta": {}, "finish_reason": None}] if is_chat else [],
                                    prompt_progress={"total": run.n_prompt, "cache": cached, "processed": cached + ev[1], "time_ms": int(ev[3])}))
            if out:
                write(b"".join(out))
        tail = []
        if run.error:
            tail.append(b"data: " + json.dumps({"error": {"message": "engine: " + run.error, "type": "server_error", "code": "engine_error"}}).encode() + b"\n\n")
        else:
            last = json.loads(delta({}, run.finish)[6:])
            tail.append(b"data: " + json.dumps({**last, "timings": run.timings()}, ensure_ascii=False).encode() + b"\n\n")
            if want_usage:
                tail.append(send(choices=[], usage=run.usage(), timings=run.timings()))
        tail.append(b"data: [DONE]\n\n")
        write(b"".join(tail))
        self.wfile.write(b"0\r\n\r\n")


class Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 128

    def handle_error(self, request, client_address):
        error = sys.exc_info()[1]
        if not isinstance(error, (ConnectionError, TimeoutError)):
            super().handle_error(request, client_address)


def serve(service: Service, host: str, port: int, api_key: str) -> Server:
    handler = type("TridemHandler", (Handler,), {"service": service, "api_key": api_key})
    server = Server((host, port), handler)
    threading.Thread(target=server.serve_forever, name="http", daemon=True).start()
    return server
