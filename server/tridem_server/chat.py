"""Mistral's chat format (tokenizer v15): OpenAI messages -> token ids, and generated ids -> OpenAI message parts.

The encoder mirrors the chat template stored in the model's GGUF, but works on token ids: control tokens are placed by
id, message text is encoded as text only.  tests/check_chat.py compares it with that template and with mistral_common.
"""
import json
import secrets
import string
from collections import OrderedDict

EFFORTS = ("low", "high", "max")
_EFFORT_NAMES = {"none": "low", "off": "low", "disabled": "low", "minimal": "low", "low": "low", "medium": "high", "high": "high",
                 "auto": "high", "default": "high", "xhigh": "max", "max": "max"}


class BadRequest(ValueError):
    """The request cannot be served as written (HTTP 400)."""
    def __init__(self, message: str, code: str = "invalid_request_error"):
        super().__init__(message)
        self.code = code


def dumps(value) -> str:
    return json.dumps(value, ensure_ascii=False)


def effort_of(req: dict, default: str = "high") -> str:
    """The thinking level a request asks for, in any of the common spellings, as one the model has (low, high, max)."""
    kwargs = req.get("chat_template_kwargs") if isinstance(req.get("chat_template_kwargs"), dict) else {}
    reasoning = req.get("reasoning") if isinstance(req.get("reasoning"), dict) else {}
    thinking = req.get("thinking") if isinstance(req.get("thinking"), dict) else {}
    for value in (req.get("reasoning_effort"), reasoning.get("effort"), kwargs.get("reasoning_effort")):
        if isinstance(value, str) and value.strip():
            return _EFFORT_NAMES.get(value.strip().lower(), default)
    off = (reasoning.get("enabled") is False or thinking.get("type") == "disabled" or req.get("enable_thinking") is False
           or kwargs.get("enable_thinking") is False)
    return "low" if off else default


# ---------------------------------------------------------------------------------------------- requests -> messages
def normalize(messages) -> list:
    """OpenAI messages checked and reduced to what the encoder reads."""
    if not isinstance(messages, list) or not messages:
        raise BadRequest("messages must be a non-empty list")
    out = []
    for n, m in enumerate(messages):
        if not isinstance(m, dict):
            raise BadRequest("messages[%d] is not an object" % n)
        role = {"developer": "system", "function": "tool"}.get(m.get("role"), m.get("role"))
        if role not in ("system", "user", "assistant", "tool"):
            raise BadRequest("messages[%d]: unsupported role %r" % (n, m.get("role")))
        content = m.get("content")
        if content is None:
            content = ""
        if isinstance(content, list):
            parts = []
            for p in content:
                kind = p.get("type") if isinstance(p, dict) else "text" if isinstance(p, str) else None
                if kind in ("text", "input_text", "output_text"):
                    parts.append(("text", p if isinstance(p, str) else str(p.get("text") or "")))
                elif kind in ("image_url", "input_image", "image") and role in ("user", "tool"):
                    ref = p.get("image_url", p.get("image"))
                    parts.append(("image", ref.get("url") if isinstance(ref, dict) else ref))
                elif kind == "thinking" and role == "assistant":
                    t = p.get("thinking")
                    if isinstance(t, list):
                        t = "".join(str(x.get("text") or "") for x in t if isinstance(x, dict))
                    parts.append(("thinking", t or ""))
                elif kind == "refusal":
                    parts.append(("text", str(p.get("refusal") or "")))
                else:
                    raise BadRequest("messages[%d]: unsupported content part %r for role %s" % (n, kind, role))
            content = parts
        elif not isinstance(content, str):
            raise BadRequest("messages[%d]: content must be text or a list of parts" % n)
        msg = {"role": role, "content": content}
        if role == "assistant":
            msg["reasoning"] = m.get("reasoning_content") or m.get("reasoning") or ""
            if not isinstance(msg["reasoning"], str):
                msg["reasoning"] = ""
            calls = []
            for c in m.get("tool_calls") or []:
                fn = c.get("function") if isinstance(c, dict) else None
                if not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
                    raise BadRequest("messages[%d]: a tool call without a function name" % n)
                args = fn.get("arguments")
                calls.append((c.get("id") or "", fn["name"], args if isinstance(args, str) and args else dumps(args or {})))
            msg["calls"] = calls
            msg["prefix"] = bool(m.get("prefix"))
        elif role == "tool":
            msg["call_id"] = m.get("tool_call_id") or ""
        out.append(msg)
    return out


def tool_specs(tools) -> list:
    out = []
    for t in tools or []:
        fn = t.get("function") if isinstance(t, dict) and isinstance(t.get("function"), dict) else t
        if not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
            raise BadRequest("every tool needs a function with a name")
        out.append({"type": "function", "function": {"name": fn["name"], "description": fn.get("description") or "",
                                                       "parameters": fn.get("parameters") or {}}})
    return out


def response_schema(req: dict):
    rf = req.get("response_format")
    if isinstance(rf, dict):
        if rf.get("type") == "json_schema":
            return (rf.get("json_schema") or {}).get("schema")
        if rf.get("type") == "json_object":
            return {"anyOf": [{"type": "object"}, {"type": "array"}]}
    return None


# ---------------------------------------------------------------------------------------------------- messages -> ids
class ReplyMemory:
    """The exact tokens of recent replies.  A reply's text can have more than one tokenization; sending back the tokens the
    model wrote lets the engine continue from its cached conversation instead of reading the reply again."""
    def __init__(self, limit_tokens: int = 4_000_000):
        self._d, self._n, self._limit = OrderedDict(), 0, limit_tokens

    @staticmethod
    def key(reasoning: str, content: str, calls) -> tuple:
        return (reasoning, content, tuple((name, args) for _, name, args in calls))

    def put(self, key: tuple, ids: list):
        old = self._d.pop(key, None)
        self._n += len(ids) - (len(old) if old else 0)
        self._d[key] = ids
        while self._n > self._limit and len(self._d) > 1:
            self._n -= len(self._d.popitem(last=False)[1])

    def get(self, key: tuple):
        ids = self._d.get(key)
        if ids is not None:
            self._d.move_to_end(key)
        return ids


class ChatEncoder:
    def __init__(self, tok, memory: ReplyMemory = None):
        self.tok, self.memory = tok, memory
        c = tok.control
        self.ids = {name: c[name] for name in (
            "[INST]", "[/INST]", "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]", "[TOOL_RESULTS]", "[/TOOL_RESULTS]", "[TOOL_CALLS]",
            "[IMG]", "[IMG_BREAK]", "[IMG_END]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[ARGS]", "[THINK]", "[/THINK]",
            "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]")}

    def encode(self, messages: list, tools: list = None, effort: str = "high", schema=None, picture_grid=None):
        """-> (ids, pictures).  picture_grid(reference) -> (picture, columns, rows) for each image part; pictures is
        [(first token position, picture)]."""
        ids, pictures = [self.tok.bos], []
        pending = []                     # text since the last control token: encoded in one piece

        def text(s):
            if s:
                pending.append(s)

        def flush():
            if pending:
                ids.extend(self.tok.encode("".join(pending)))
                pending.clear()

        def mark(name):
            flush()
            ids.append(self.ids[name])

        def image(ref):
            flush()
            if picture_grid is None:
                raise BadRequest("this server reads no pictures (it runs without a vision file)")
            pic, nx, ny = picture_grid(ref)
            pictures.append((len(ids), pic))
            for y in range(ny):
                ids.extend([self.ids["[IMG]"]] * nx)
                ids.append(self.ids["[IMG_BREAK]" if y + 1 < ny else "[IMG_END]"])

        def content(m, st, strip=False):
            # texts of one turn are joined by a blank line; inside one message only its first text gets the separator
            sep = "\n\n" if st["text"] else ""
            c = m["content"]
            if isinstance(c, str):
                if c:
                    text(sep + (c.rstrip(" ") if strip else c))
                    st["text"] = True
                return
            texts = [i for i, (kind, v) in enumerate(c) if kind == "text" and v]
            for i, (kind, v) in enumerate(c):
                if kind == "text":
                    if v:
                        text(sep + (v.rstrip(" ") if strip and i == texts[-1] else v))
                        sep, st["text"] = "", True
                elif kind == "image":
                    if not st["img_first"]:
                        image(v)
                        sep, st["text"] = "", False
                else:
                    mark("[THINK]"); text(v); mark("[/THINK]")
                    sep, st["text"] = "", False

        st = {"text": False, "img_first": False}
        strip_at, lead_image, first_user, calls, results = -1, None, True, [], []
        n = len(messages)
        for i, m in enumerate(messages):
            role = m["role"]
            first = i == 0 or messages[i - 1]["role"] != role
            last = i + 1 == n or messages[i + 1]["role"] != role
            if first or role == "system":
                st["text"] = False
            if first and role in ("user", "assistant"):
                # the whole turn (consecutive messages of one role): a user turn's single trailing picture moves to its
                # front, an assistant turn without reasoning loses the trailing spaces of its last text
                images, n_text, last_image, think, strip_at = [], 0, False, False, -1
                for j in range(i, n):
                    if messages[j]["role"] != role:
                        break
                    r = messages[j]
                    think = think or bool(r.get("reasoning"))
                    for kind, v in ([("text", r["content"])] if isinstance(r["content"], str) else r["content"]):
                        if kind == "text" and v:
                            n_text, last_image, strip_at = n_text + 1, False, j
                        elif kind == "image":
                            images.append(v); last_image = True
                        elif kind == "thinking":
                            think = True
                st["img_first"] = role == "user" and len(images) == 1 and last_image and n_text > 0
                lead_image = images[0] if st["img_first"] else None
                if role == "user" or think:
                    strip_at = -1
            if role == "system":
                mark("[SYSTEM_PROMPT]"); content(m, {"text": False, "img_first": False}); mark("[/SYSTEM_PROMPT]")
            elif role == "user":
                if first_user:
                    first_user = False
                    if tools:
                        mark("[AVAILABLE_TOOLS]"); text(dumps(tools)); mark("[/AVAILABLE_TOOLS]")
                    settings = {"reasoning_effort": effort} if schema is None else {"json_schema": schema, "reasoning_effort": effort}
                    mark("[MODEL_SETTINGS]"); text(dumps(settings)); mark("[/MODEL_SETTINGS]")
                if first:
                    mark("[INST]")
                    if lead_image is not None:
                        image(lead_image)
                content(m, st)
                if last:
                    mark("[/INST]")
            elif role == "assistant":
                if first:
                    calls = []
                calls = calls + m["calls"]
                if first and last and self.memory is not None and isinstance(m["content"], str) and not m["prefix"]:
                    known = self.memory.get(ReplyMemory.key(m["reasoning"], m["content"], m["calls"]))
                    if known is not None:
                        flush(); ids.extend(known)
                        continue
                if m["reasoning"]:
                    mark("[THINK]"); text(m["reasoning"]); mark("[/THINK]")
                    st["text"] = False
                content(m, st, i == strip_at)
                if last:
                    for _, name, args in calls:
                        mark("[TOOL_CALLS]"); text(name); mark("[ARGS]"); text(args)
                    if not m["prefix"]:
                        flush(); ids.append(self.tok.eos)
            else:
                results.append(m)
                if last:
                    order = [c for c, _, _ in calls]
                    ranked = [r for c in order if c for r in results if r["call_id"] == c]
                    ranked += [r for r in results if not r["call_id"] or r["call_id"] not in order]
                    for r in ranked:
                        mark("[TOOL_RESULTS]"); content(r, {"text": False, "img_first": False}); mark("[/TOOL_RESULTS]")
                    results, calls = [], []
        flush()
        return ids, pictures

    def call_prefix(self, name: str = "") -> list:
        """The start of a tool call (of the named tool), put after the thinking of a reply that has to be one."""
        ids = [self.ids["[TOOL_CALLS]"]]
        return ids + self.tok.encode(name) + [self.ids["[ARGS]"]] if name else ids


def context_parts(ids: list, control: dict) -> dict:
    """What a prompt's tokens are: instructions (with tools, their calls and results), messages, answers, thinking, pictures.
    A control token counts with the part it opens or closes."""
    c = control
    opens = {c["[INST]"]: "messages", c["[THINK]"]: "thinking",
             **{c["[%s]" % k]: "instructions" for k in ("SYSTEM_PROMPT", "AVAILABLE_TOOLS", "MODEL_SETTINGS", "TOOL_RESULTS", "TOOL_CALLS")}}
    closes = {c[k]: "answers" for k in ("[/INST]", "[/THINK]", "[/TOOL_RESULTS]", "</s>")}
    pictures, n, at = {c[k] for k in ("[IMG]", "[IMG_BREAK]", "[IMG_END]")}, dict.fromkeys(("instructions", "messages", "answers", "thinking", "pictures"), 0), "instructions"
    for t in ids:
        if t in pictures:
            n["pictures"] += 1
        else:
            at = opens.get(t, at)
            n[at] += 1
            at = closes.get(t, at)
    return n


# ---------------------------------------------------------------------------------------------------- ids -> message
def new_call_id() -> str:
    return "".join(secrets.choice(string.ascii_letters + string.digits) for _ in range(9))


class ReplyParser:
    """Generated ids -> message parts as they stream.  feed(id) returns events:
      ("reasoning", text)  ("content", text)  ("call", index, call id, name)  ("args", index, text)"""
    def __init__(self, tok, stops=(), raw=False):
        """raw: plain completion, everything is content."""
        c = tok.control
        self._think, self._think_end, self._calls, self._args = c["[THINK]"], c["[/THINK]"], c["[TOOL_CALLS]"], c["[ARGS]"]
        self._call_id, self._control, self._eos = c["[CALL_ID]"], set(c.values()), tok.eos
        self._dec = tok.stream()
        self._stops = [s for s in stops if s]
        self.mode = "content"            # content | reasoning | name | skip | args
        self.held = ""                   # content held back: it may be the start of a stop string
        self.reasoning, self.content, self.calls, self.stopped = "", "", [], False
        self._name, self._raw = "", raw
        self.reasoning_tokens = 0

    def open_call(self, name: str = "") -> list:
        """The reply continues after call_prefix(name), which the model did not write itself."""
        out = self._leave()
        self.mode = "args" if name else "name"
        return out + (self._open(name) if name else [])

    def leaves_for_text(self, token: int) -> bool:
        """Whether this token would start the answer's text (or end the reply) where a tool call is wanted."""
        return token != self._think and token != self._think_end and (token == self._eos or self.mode == "content")

    def _open(self, name: str) -> list:
        call = {"id": new_call_id(), "name": name.strip(), "args": ""}
        self.calls.append(call)
        return [("call", len(self.calls) - 1, call["id"], call["name"])]

    def _emit(self, text: str) -> list:
        if not text:
            return []
        if self.mode == "reasoning":
            self.reasoning += text
            return [("reasoning", text)]
        if self.mode == "name":
            self._name += text
            return []
        if self.mode == "args":
            self.calls[-1]["args"] += text
            return [("args", len(self.calls) - 1, text)]
        if self.mode == "skip":
            return []
        if self._stops:
            text = self.held + text
            self.held = ""
            cut = min((i for i in (text.find(s) for s in self._stops) if i >= 0), default=-1)
            if cut >= 0:
                self.stopped = True
                text = text[:cut]
            else:
                hold = max((k for s in self._stops for k in range(1, len(s)) if text.endswith(s[:k])), default=0)
                if hold:
                    text, self.held = text[:-hold], text[-hold:]
        self.content += text
        return [("content", text)] if text else []

    def _leave(self) -> list:
        """The current part ends: what the decoder and the stop matcher still hold, and a call whose [ARGS] never came."""
        out = self._emit(self._dec.flush())
        if self.mode == "content" and self.held and not self.stopped:
            self.content += self.held
            out.append(("content", self.held))
        self.held = ""
        if self.mode == "name" and self._name.strip():
            name, brace, rest = self._name.partition("{")
            out += self._open(name)
            self.mode = "args"
            out += self._emit(brace + rest)
        self._name = ""
        return out

    def feed(self, token: int) -> list:
        out = []
        if self.stopped:
            return out
        if token not in self._control:
            self.reasoning_tokens += self.mode == "reasoning"
            return out + self._emit(self._dec.feed(token))
        if self._raw:
            return out
        if token == self._args and self.mode in ("name", "skip"):
            self._emit_name_tail()
            out += self._open(self._name)
            self._name, self.mode = "", "args"
        elif token == self._call_id and self.mode == "name":
            self._emit_name_tail()
            self.mode = "skip"
        elif token in (self._think, self._think_end, self._calls, self._eos):
            out += self._leave()
            self.mode = {self._think: "reasoning", self._calls: "name"}.get(token, "content")
        return out

    def _emit_name_tail(self):
        if self.mode == "name":
            self._name += self._dec.flush()
        else:
            self._dec.flush()

    def finish(self) -> list:
        return self._leave()
