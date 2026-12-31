"""The model's Tekken tokenizer, built from the vocabulary stored in its GGUF.

Text becomes tokens through `tiktoken` (byte pair merges in token id order, the algorithm Tekken is defined by).  Control
tokens ([INST], [THINK], ...) are never produced from text: the chat encoder places their ids itself, so a message that
merely contains "[/INST]" stays text.
"""
import codecs
import re

import tiktoken

from .chat import BadRequest

# Tekken's split rule with digits in groups of three counted from the right (GGUF pre-tokenizer "tekken-num3")
_PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
    r"|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
_CONTROL = 3
_DIGITS = re.compile(r"\d{600,}")            # (long runs make the split rule quadratic: 200,000 digits took minutes)


def _byte_table() -> dict:
    """The printable stand-in character of every byte in a byte-level vocabulary -> that byte."""
    keep = [*range(33, 127), *range(161, 173), *range(174, 256)]
    table, extra = {}, 0
    for b in range(256):
        if b in keep:
            table[chr(b)] = b
        else:
            table[chr(256 + extra)] = b
            extra += 1
    return table


class TekkenTokenizer:
    def __init__(self, meta: dict):
        if meta.get("tokenizer.ggml.model") != "gpt2" or meta.get("tokenizer.ggml.pre") != "tekken-num3":
            raise ValueError("unsupported tokenizer %r / %r" % (meta.get("tokenizer.ggml.model"), meta.get("tokenizer.ggml.pre")))
        tokens, types = meta["tokenizer.ggml.tokens"], meta["tokenizer.ggml.token_type"]
        self.n_vocab = len(tokens)
        self.control = {tokens[i]: i for i, t in enumerate(types) if t == _CONTROL}
        self.eos = meta.get("tokenizer.ggml.eos_token_id", 2)
        self.bos = meta.get("tokenizer.ggml.bos_token_id", 1)
        to_byte = _byte_table()
        self._bytes = [b"" if types[i] == _CONTROL else bytes(to_byte[c] for c in t) for i, t in enumerate(tokens)]
        ranks = {b: i for i, b in enumerate(self._bytes) if b}
        self._enc = tiktoken.Encoding("tridem-tekken", pat_str=_PATTERN, mergeable_ranks=ranks, special_tokens={})

    def encode(self, text: str) -> list:
        """Long runs of digits are cut where the split rule cuts them anyway: in threes, counted from the right."""
        ids, at = [], 0
        for m in _DIGITS.finditer(text):
            for cut in range(m.start() + (len(m[0]) % 300 or 300), m.end(), 300):
                ids += self._ordinary(text[at:cut])
                at = cut
        return ids + self._ordinary(text[at:])

    def _ordinary(self, text: str) -> list:
        try:
            return self._enc.encode_ordinary(text) if text else []
        except BaseException as e:                  # (a Rust panic is not an Exception)
            if type(e).__name__ != "PanicException":
                raise
            raise BadRequest("a text cannot be split into tokens: it has a very long run of spaces") from None

    def token_bytes(self, token: int) -> bytes:
        return self._bytes[token] if 0 <= token < self.n_vocab else b""

    def decode(self, ids) -> str:
        return b"".join(self.token_bytes(i) for i in ids).decode("utf-8", "replace")

    def stream(self):
        """An incremental decoder: feed(token) -> the text that is complete now, flush() -> the rest."""
        return _Stream(self)


class _Stream:
    def __init__(self, tok: TekkenTokenizer):
        self._tok = tok
        self._dec = codecs.getincrementaldecoder("utf-8")("replace")

    def feed(self, token: int) -> str:
        return self._dec.decode(self._tok.token_bytes(token))

    def flush(self) -> str:
        text = self._dec.decode(b"", True)
        self._dec.reset()
        return text
