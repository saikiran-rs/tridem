#!/usr/bin/env python3
"""A stand-in for tridem-engine: same line protocol, replies taken from the file $FAKE_DIR/reply.json, what it received
written to $FAKE_DIR/seen.jsonl.  reply: {"ids": [...], "delay": s, "repeat": bool, "err": text, "crash": bool, "pp": n}"""
import json, os, struct, sys, threading, time
D = os.environ["FAKE_DIR"]; lock = threading.Lock(); cancel = set()
def say(s):
    with lock: sys.stdout.write(s + "\n"); sys.stdout.flush()
def seen(**k):
    with lock, open(D + "/seen.jsonl", "a") as f: f.write(json.dumps(k) + "\n")
def run(line):
    f = line.split(" "); geni = f[0] == "GENI"; kv = dict(x.split("=", 1) for x in f[2:] if "=" in x); rest = [x for x in f[2:] if "=" not in x]
    ids = [int(x) for x in rest[-1].split(",")]; rid = int(kv["rid"]); mx = int(f[1]); pics = None
    if geni:
        b = open(rest[0], "rb").read(); assert b[:8] == b"TRIDPIC1"; n = struct.unpack("<I", b[8:12])[0]; off = 12 + 12 * n; pics = []
        for i in range(n):
            st, w, h = struct.unpack("<3I", b[12 + 12 * i:24 + 12 * i]); pics.append([st, w, h, list(b[off:off + 3])]); off += w * h * 3
        assert off == len(b)
    r = json.load(open(D + "/reply.json")); seen(rid=rid, ids=ids, max_new=mx, kv=kv, pics=pics)
    if "after" in r and ids[-1] in (9, 32): r = {**r, **r["after"]}      # the prompt ends with [TOOL_CALLS] or [ARGS]
    if r.get("crash"): os._exit(3)
    if r.get("err"): return say("ERR %d %s" % (rid, r["err"]))
    if r.get("pp"): say("PP %d %d %d 100 1000.0" % (rid, r["pp"], len(ids) - 5)); time.sleep(.05)
    time.sleep(r.get("first", 0))
    made, why, out = 0, "length", r["ids"]
    while made < mx:
        if made >= len(out) and not r.get("repeat"): break
        t = out[made % len(out)]; say("T %d %d" % (rid, t)); made += 1
        if t == 2: why = "stop"; break
        if rid in cancel: why = "cancel"; break
        if r.get("delay"): time.sleep(r["delay"])
    seen(rid=rid, end=why, made=made)
    say("DONE %d %d %d 50 %d %s 3 4 5 0 0" % (rid, made, len(ids), made * 10, why))
seen(start=sys.argv[1:], key="TRIDEM_API_KEY" in os.environ)
chats = sys.argv[sys.argv.index("--parallel") + 1] if "--parallel" in sys.argv else "4"
say("INFO engine=fake images=1 vision_patch=14 vision_merge=2 vision_max_size=1540 parallel=%s experts=14336 experts_vram=2760,2760,2740 experts_ram_mib=24000" % chats)
time.sleep(float(os.environ.get("FAKE_LOAD", 0)))  # the time a real engine needs to load
if os.environ.get("FAKE_KILL"): os.kill(os.getpid(), 9)  # what a memory limit does
if os.environ.get("FAKE_EXIT"): sys.exit(int(os.environ["FAKE_EXIT"]))
say("READY %s stop multi=%s" % (os.environ.get("FAKE_CTX", "4096"), chats))
for line in sys.stdin:
    line = line.rstrip("\n")
    if line == "QUIT": seen(quit=True); break
    if line.startswith("STOP "): cancel.add(int(line[5:])); seen(stop=int(line[5:]))
    elif line.startswith("GEN"): threading.Thread(target=run, args=(line,), daemon=True).start()
    else: say("ERR unknown command")
