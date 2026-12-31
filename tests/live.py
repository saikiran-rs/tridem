#!/usr/bin/env python3
"""Does a running Tridem work?   python tests/live.py [http://127.0.0.1:8080] [--out result.json]        key in TRIDEM_API_KEY; needs only Python; about two minutes with three cards

  addresses (model card, health, status, chat page, key)   short, streamed, tool and JSON answers
  10,000 and 50,000 tokens of text with three facts hidden in each, and a follow-up on the long one that must come from the cache
  four pictures at once, three in one request, a follow-up about them
  everything at the same time: both texts, one picture, three pictures with text, a short chat

Not a benchmark: it checks that answers are right.  The pictures and texts are made here, with new numbers for every --seed."""
import argparse
import base64
import json
import os
import random
import struct
import sys
import time
import urllib.error
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("url", nargs="?", default="http://127.0.0.1:8080"); ap.add_argument("--out"); ap.add_argument("--seed", type=int, default=1)
o = ap.parse_args()
URL, KEY, LOG = o.url.rstrip("/").removesuffix("/v1"), os.environ.get("TRIDEM_API_KEY", ""), []
HEAD = {"Content-Type": "application/json", **({"Authorization": "Bearer " + KEY} if KEY else {})}
FONT = {"0": "01110 10001 10001 10001 10001 10001 01110", "1": "00100 01100 00100 00100 00100 00100 01110", "2": "01110 10001 00001 00010 00100 01000 11111", "3": "11111 00010 00100 00010 00001 10001 01110",
        "4": "00010 00110 01010 10010 11111 00010 00010", "5": "11111 10000 11110 00001 00001 10001 01110", "6": "00110 01000 10000 11110 10001 10001 01110", "7": "11111 00001 00010 00100 01000 01000 01000",
        "8": "01110 10001 10001 01110 10001 10001 01110", "9": "01110 10001 10001 01111 00001 00010 01100"}


def picture(number: str, w: int, h: int, shade: int) -> dict:
    """A PNG of w x h with the number in large digits on colored stripes, as a part of a message"""
    dot = min(w // 36, h // 9); x0, y0 = (w - 29 * dot) // 2, (h - 7 * dot) // 2; rows = []
    for y in range(h):
        back = bytes((200 + (y // 40 * 17 + shade) % 50, 205 + (y // 40 * 29) % 45, 210 + (y // 40 * 11 + shade) % 40)); line = (y - y0) // dot if y >= y0 else -1
        if 0 <= line < 7:
            bits = "0".join(FONT[c].split()[line] for c in number)
            row = back * x0 + b"".join((b"\x14\x18\x20" if b == "1" else back) * dot for b in bits); row += back * (w - x0 - len(bits) * dot)
        else:
            row = back * w
        rows.append(b"\0" + row)
    chunk = lambda name, data: struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(b"".join(rows), 1)) + chunk(b"IEND", b"")
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}}


def text(tokens: int, seed: int):
    """An inventory of about that many tokens with three codes hidden at 10, 50 and 90 percent -> (question, codes)"""
    r = random.Random(seed); n = int(tokens / 24.7); pick = lambda s: r.choice(s.split())
    lines = ["Entry %d: a %s %s in the %s, bought in %d for %d dollars, condition %s." % (i, pick("copper wooden small heavy blue old plain round spare narrow"), pick("kettle ladder lantern wheel basket mirror hammer saddle barrel cabinet"),
             pick("cellar attic garage pantry workshop office barn hallway"), r.randint(1950, 2020), r.randint(3, 900), pick("good fair poor")) for i in range(n)]
    codes = [str(r.randint(10000, 99999)) for _ in range(3)]
    for name, code, part in zip(("north gate", "boat house", "bell tower"), codes, (.1, .5, .9)):
        lines[int(n * part)] += " Note: the code of the %s is %s." % (name, code)
    return "This is an inventory list.\n" + "\n".join(lines) + "\n\nQuestion: what are the codes of the north gate, the boat house and the bell tower? Answer with the three codes only.", codes


def get(path: str, head=HEAD):
    return urllib.request.urlopen(urllib.request.Request(URL + path, headers=head), timeout=20)


def post(body: dict):
    return urllib.request.urlopen(urllib.request.Request(URL + "/v1/chat/completions", json.dumps({"model": "mistral-5-nano", "max_tokens": 2000, "reasoning_effort": "low", "seed": 1, "temperature": 0, **body}).encode(), HEAD), timeout=900)


def ask(content, **more):
    """-> (answer, its message, prompt tokens, tokens from the cache, seconds); an error is the answer"""
    t = time.time(); talk = content if isinstance(content, list) and "role" in content[0] else [{"role": "user", "content": content}]
    try:
        d = json.load(post({"messages": talk, **more}))
    except urllib.error.HTTPError as e:
        return "HTTP %d %s" % (e.code, e.read()[:200]), {}, 0, 0, time.time() - t
    except OSError as e:
        return "no answer: %s" % e, {}, 0, 0, time.time() - t
    m, u = d["choices"][0]["message"], d["usage"]
    return m.get("content") or "", m, u["prompt_tokens"], (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0), time.time() - t


def check(name: str, ok, note=""):
    LOG.append({"check": name, "ok": bool(ok), "note": str(note)[:300]})
    print("%-6s %s%s" % ("ok" if ok else "WRONG", name, "   " + str(note)[:160].replace("\n", " ") if note else ""), flush=True)


def told(r) -> str:
    return "%s prompt tokens, %.0f s, %r" % (format(r[2], ","), r[4], r[0][:60])


SIZES = [(1560, 1000), (1000, 1560), (1540, 1540), (1600, 900), (3000, 2000), (4000, 3000), (3600, 900), (700, 1800), (1024, 1024), (900, 700)]
r = random.Random(o.seed); CODES = [str(r.randint(10000, 99999)) for _ in SIZES]; PICTURES = [picture(c, w, h, 7 * i) for i, (c, (w, h)) in enumerate(zip(CODES, SIZES))]
ONE = {"type": "text", "text": "Which 5-digit number is written in the picture? Answer with the number only."}
MANY = {"type": "text", "text": "Each picture shows a 5-digit number. List the numbers in the order of the pictures, nothing else."}
has = lambda answer, *codes: all(c in answer.replace(" ", "") for c in codes)
start = time.time()

try:
    m = json.load(get("/v1/models"))["data"][0]
except OSError as e:
    sys.exit("no Tridem at %s that has loaded: %s" % (URL, e))
seen = "image" in m["architecture"]["input_modalities"]
check("model card", m["id"] and m["context_length"] >= 1024, "%s, context %s, inputs %s" % (m["id"], format(m["context_length"], ","), ", ".join(m["architecture"]["input_modalities"])))
h, s = json.load(get("/health")), json.load(get("/status"))
check("health and status", h["status"] == "ok" and s["state"] == "ready" and s["cards"], "%s, %d cards, %d chats at once" % (s["file"], len(s["cards"]), s["slots"]))
check("chat page", b"<html" in get("/", {}).read().lower())
if KEY:
    try:
        get("/v1/models", {}); check("refuses without the key", False)
    except urllib.error.HTTPError as e:
        check("refuses without the key", e.code == 401, "HTTP %d" % e.code)

a = ask("What is 19 * 23? Answer with the number only."); check("short chat", "437" in a[0], told(a))
parts = [json.loads(x[6:]) for x in post({"stream": True, "messages": [{"role": "user", "content": "Write a short poem about rain, eight lines."}]}) if x.startswith(b"data: {")]
n = sum(len(c["delta"].get("content") or "") for p in parts for c in p.get("choices", [])); check("streamed chat", len(parts) > 5 and n > 80, "%d pieces, %d characters" % (len(parts), n))
a = ask("What is the weather in Oslo right now?", tools=[{"type": "function", "function": {"name": "get_weather", "description": "Weather of a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}])
f = (a[1].get("tool_calls") or [{}])[0].get("function", {}); check("tool call", f.get("name") == "get_weather" and "Oslo" in f.get("arguments", ""), f or told(a))
a = ask("Give the capital and the population in millions of France.", response_format={"type": "json_schema", "json_schema": {"name": "c", "schema": {"type": "object", "properties": {"capital": {"type": "string"}, "population": {"type": "number"}}, "required": ["capital", "population"]}}})
try:
    check("JSON answer", json.loads(a[0])["capital"] == "Paris", a[0])
except (ValueError, KeyError, TypeError):
    check("JSON answer", False, told(a))

q, codes = text(10000, o.seed + 10); a = ask(q); check("10K text", has(a[0], *codes), told(a))
q, codes = text(50000, o.seed + 11); a = ask(q); check("50K text", has(a[0], *codes), told(a))
b = ask([{"role": "user", "content": q}, {"role": "assistant", "content": a[0]}, {"role": "user", "content": "Which code did the boat house have? Only the code."}])
check("follow-up on the 50K text", has(b[0], codes[1]) and b[3] > 0.9 * a[2], told(b) + ", %s from the cache" % format(b[3], ","))
if seen:
    with ThreadPoolExecutor(4) as x:
        t = time.time(); R = list(x.map(lambda p: ask([p, ONE]), PICTURES[:4]))
    check("4 pictures at once", all(has(r[0], c) for r, c in zip(R, CODES)), "%.0f s, %s" % (time.time() - t, [r[0][:12] for r in R]))
    a = ask([*PICTURES[4:7], MANY]); check("3 pictures in one request", has(a[0], *CODES[4:7]), told(a))
    b = ask([{"role": "user", "content": [*PICTURES[4:7], MANY]}, {"role": "assistant", "content": a[0]}, {"role": "user", "content": "What was the number in the second picture? Only the number."}]); check("follow-up about the pictures", has(b[0], CODES[5]), told(b))

(q1, c1), (q2, c2), (q3, c3) = text(50000, o.seed + 20), text(10000, o.seed + 21), text(10000, o.seed + 22)
TOGETHER = [("50K text", q1, c1), ("10K text", q2, c2), ("short chat", "Name the capital of Japan. One word.", ["Tokyo"])]
if seen:
    TOGETHER[1:1] = [("one picture", [PICTURES[7], ONE], [CODES[7]])]
    TOGETHER[3:3] = [("3 pictures and 10K text", [PICTURES[8], {"type": "text", "text": q3}, PICTURES[9], PICTURES[0], {"type": "text", "text": "Also list the 5-digit numbers in the three pictures."}], c3 + [CODES[8], CODES[9], CODES[0]])]
with ThreadPoolExecutor(len(TOGETHER)) as x:
    for (name, _, codes), a in zip(TOGETHER, x.map(lambda t: ask(t[1]), TOGETHER)):
        check("all at once: " + name, has(a[0], *codes), told(a))
h = json.load(get("/health")); check("healthy afterwards", h["status"] == "ok" and not h["active"], "%d requests running" % h["active"])

good = sum(x["ok"] for x in LOG)
print("%s: %d of %d right, %.0f s" % ("ALL OK" if good == len(LOG) else "NOT OK", good, len(LOG), time.time() - start))
if o.out:
    json.dump({"file": s["file"], "cards": len(s["cards"]), "date": time.strftime("%Y-%m-%d"), "checks": LOG}, open(o.out, "w"), indent=1)
sys.exit(good != len(LOG))
