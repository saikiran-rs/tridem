"""Read a GGUF file's metadata (keys and values only; the tensors are the engine's business)."""
import struct
from functools import lru_cache

_SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
_STRING, _ARRAY = 8, 9


class _Reader:
    def __init__(self, f):
        self.f = f

    def take(self, n: int) -> bytes:
        b = self.f.read(n)
        if len(b) != n:
            raise ValueError("GGUF: the file ends inside its metadata")
        return b

    def num(self, fmt: str):
        return struct.unpack("<" + fmt, self.take(struct.calcsize("<" + fmt)))[0]

    def string(self) -> str:
        return self.take(self.num("Q")).decode("utf-8", "replace")

    def value(self, kind: int):
        if kind == _STRING:
            return self.string()
        if kind == _ARRAY:
            inner, n = self.num("I"), self.num("Q")
            if inner in _SCALAR:
                fmt = _SCALAR[inner]
                return list(struct.unpack("<%d%s" % (n, fmt), self.take(n * struct.calcsize("<" + fmt))))
            return [self.value(inner) for _ in range(n)]
        if kind not in _SCALAR:
            raise ValueError("GGUF: unknown value type %d" % kind)
        return self.num(_SCALAR[kind])


@lru_cache(maxsize=4)
def read_metadata(path: str) -> dict:
    with open(path, "rb", buffering=1 << 20) as f:
        r = _Reader(f)
        if r.take(4) != b"GGUF":
            raise ValueError("%s is not a GGUF file" % path)
        version = r.num("I")
        if version not in (2, 3):
            raise ValueError("GGUF version %d is not supported" % version)
        r.num("Q")                       # tensor count
        out = {}
        for _ in range(r.num("Q")):
            key = r.string()
            out[key] = r.value(r.num("I"))
        return out
