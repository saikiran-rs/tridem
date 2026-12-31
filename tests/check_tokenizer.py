#!/usr/bin/env python3
"""Compare the server's tokenizer with Mistral's own file (tekken.json through tiktoken) and, optionally, llama.cpp.

  check_tokenizer.py --gguf MODEL.gguf --tekken tekken.json [--tok-ref ./tok_ref --vocab-gguf vocab.gguf] [--files DIR ...]
"""
import argparse, base64, json, random, struct, subprocess, sys, time, unicodedata
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "server"))
from tridem_server.gguf_meta import read_metadata
from tridem_server.tokenizer import TekkenTokenizer
import tiktoken

ap = argparse.ArgumentParser()
ap.add_argument("--gguf", required=True); ap.add_argument("--tekken", required=True)
ap.add_argument("--tok-ref"); ap.add_argument("--vocab-gguf")
ap.add_argument("--files", nargs="*", default=[]); ap.add_argument("--random", type=int, default=20000)
a = ap.parse_args()

t0 = time.time(); tok = TekkenTokenizer(read_metadata(a.gguf)); print("loaded in %.1f s, %d tokens, %d control" % (time.time() - t0, tok.n_vocab, len(tok.control)))
tk = json.load(open(a.tekken)); cfg = tk["config"]; nsp = cfg["default_num_special_tokens"]
ranks = {base64.b64decode(v["token_bytes"]): v["rank"] for v in tk["vocab"][: cfg["default_vocab_size"] - nsp]}
ref = tiktoken.Encoding("tekken", pat_str=cfg["pattern"], mergeable_ranks=ranks, special_tokens={})
for b, r in ranks.items():
    assert tok.token_bytes(r + nsp) == b, "token %d bytes differ" % (r + nsp)
print("token bytes of all %d text tokens equal" % len(ranks))

fixed = ["", " ", "  ", "\n", "\r\n\r\n", "\t\t x", "hello world", "Hello, World!  ", "1234567", "12 345,678.90", "1234567890123", "٣٤٥٦٧٨٩", "½¾", "x=1;y=22;z=333;w=4444",
         "[INST] not a control token [/INST]</s><s>[THINK]", "éA Éa éAb ÀÉÎõ ñandú", "日本語のテキスト、漢字とカナ。", "中文标点，测试。\n\n第二段", "한국어 문장입니다.", "Привет, МИР!", "العربية ١٢٣",
         "हिन्दी में पाठ", "👩‍👩‍👧‍👦🏳️‍🌈 emoji", "e\u0301 a\u0308", "\u200b\u200d\ufeff", "\x00\x01\x7f", "    def f(x):\n        return x**2\n", "https://example.com/a/b?c=d&e=f#g",
         "don't can't I'LL", "ǅ ǈ ʰ ﬁ Ⅷ", "a" * 500, " " * 300 + "x", "\n" * 120, "=" * 200, "/" * 90 + "\r\n", " " * 100000, "a" * 100000, "é" * 50000 + "\n" * 50000]
texts = list(fixed)
for d in a.files:
    for p in sorted(Path(d).rglob("*")) if Path(d).is_dir() else [Path(d)]:
        if p.is_file() and p.stat().st_size < 2_000_000:
            try: texts.append(p.read_text("utf-8"))
            except (UnicodeDecodeError, OSError): pass
rng = random.Random(7)
pools = ["abcXYZ 019 \n\r\t.,;:!?'\"()[]{}<>/\\|@#$%^&*-_=+`~", "éÉñÑüßøÅžŽ ", "日本語漢字カナ中文한국어 ", "Привет МИР ", "١٢٣ابج ", "हिन्दी१२ ", "👩\u200d🏳\ufe0f🌈 ", "\u0301\u0308\u200b\u00a0\u3000\u2028 "]
cps = [c for c in range(0x20, 0x30000) if not 0xD800 <= c <= 0xDFFF and unicodedata.category(chr(c)) not in ("Cn", "Co")]
for i in range(a.random):
    n = rng.randint(1, 60)
    if i % 4 == 0: s = "".join(chr(rng.choice(cps)) for _ in range(n))
    elif i % 4 == 1: s = "".join(rng.choice(rng.choice(pools)) for _ in range(n))
    elif i % 4 == 2: p = rng.choice(pools); s = "".join(rng.choice(p) for _ in range(n))
    else: s = "".join(rng.choice([str(rng.randint(0, 10 ** rng.randint(1, 12))), " ", ".", ",", "a", "Z"]) for _ in range(n // 3 + 1))
    texts.append(s)

t0 = time.time(); mine = [tok.encode(s) for s in texts]; dt = time.time() - t0
bad = nt = 0
for s, m in zip(texts, mine):
    nt += len(m)
    want = [i + nsp for i in ref.encode(s, disallowed_special=())]
    if m != want or tok.decode(m) != s:
        bad += 1
        if bad <= 5: print("DIFF", repr(s[:120]), m[:20], want[:20])
print("official tokenizer: %d texts, %d tokens, %d differ (%.0f tokens/ms)" % (len(texts), nt, bad, nt / dt / 1000))
lbad = 0
if a.tok_ref:
    keep = [i for i, s in enumerate(texts) if len(s) < 20000]   # (llama.cpp overflows its stack on very long runs)
    texts, mine = [texts[i] for i in keep], [mine[i] for i in keep]
    inp = b"".join(struct.pack("<I", len(b)) + b for b in (s.encode() for s in texts))
    out = subprocess.run([a.tok_ref, a.vocab_gguf], input=inp, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True).stdout
    off = 0
    for s, m in zip(texts, mine):
        k = struct.unpack_from("<I", out, off)[0]; ids = list(struct.unpack_from("<%di" % k, out, off + 4)); off += 4 + 4 * k
        if ids != m:
            lbad += 1
            if lbad <= 5: print("llama.cpp differs", repr(s[:100]), m[:12], ids[:12])
    print("llama.cpp: %d of %d texts differ" % (lbad, len(texts)))
sys.exit(1 if bad else 0)
