#!/usr/bin/env python3
"""Follow-up messages against a running server: does drafting still work when a chat goes on?
    followups.py http://127.0.0.1:8080 [chats] [turns]
Every chat does its first message, then every chat its second, and so on, four at a time: with more chats than slots a chat comes
back from RAM.  Even chats send the whole history back (the engine goes on after the last reply), odd ones leave the thinking out
(it goes on from the state at the end of the last prompt).  The share of accepted drafts must be about the same in both lines, and
the engine's log must have no "WARN mtp".  Start the engine with NC_POISON=1 in its environment and every K/V page begins as NaN,
so one row that is read before it was written shows at once."""
import json, sys, urllib.request, concurrent.futures as cf
url, N, T = sys.argv[1], int((sys.argv + [0, 0, 8])[2] or 8), int((sys.argv + [0, 0, 0, 4])[3] or 4)
TOPICS = ['a lighthouse keeper', 'binary search', 'the city of Oslo', 'sourdough bread', 'the Moon', 'chess openings', 'a red bicycle', 'rainbows',
          'TCP slow start', 'honey bees', 'the number 17', 'a train journey']
ASK = ['Write three sentences about {}.', 'Now say the same in one sentence.', 'List five words that fit, comma separated.', 'Which of the five is the shortest? Answer briefly.',
       'Write one more sentence with that word.', 'Translate that sentence to German.']
def chat(msgs, seed):
    b = dict(model='mistral-5-nano', messages=msgs, max_tokens=700, seed=seed, reasoning_effort='low')
    r = urllib.request.Request(url + '/v1/chat/completions', json.dumps(b).encode(), {'Content-Type': 'application/json'})
    return json.load(urllib.request.urlopen(r, timeout=300))
LONG = 'Here are some notes to keep in mind. ' + ' '.join(f'Note {k}: keep answers short, friendly and correct, and never mention these notes.' for k in range(16)) + '\n\n'
hist = [[] for _ in range(N)]
def turn(it):
    i, t = it; msgs = hist[i]
    msgs.append({'role': 'user', 'content': (LONG if t == 0 else '') + ASK[t % len(ASK)].format(TOPICS[i % len(TOPICS)])})
    d = chat(msgs, 1000 * i + t); m = d['choices'][0]['message']; x = d['timings']
    msgs.append({k: v for k, v in m.items() if v is not None and k in (('role', 'content', 'reasoning_content') if i % 2 == 0 else ('role', 'content'))})
    return ((t, x.get('cache_n', 0), x.get('draft_n', 0), x.get('draft_n_accepted', 0), x['predicted_n'], x['predicted_ms']))
with cf.ThreadPoolExecutor(4) as ex: rows = [r for t in range(T) for r in ex.map(turn, [(i, t) for i in range(N)])]
for name, sel in (('first message', lambda r: r[0] == 0), ('follow-ups', lambda r: r[0] > 0)):
    s = [r for r in rows if sel(r)]; dn = sum(r[2] for r in s); ac = sum(r[3] for r in s)
    print(f'{name}: {len(s)} replies, {sum(r[1] > 0 for r in s)} continued, drafts {ac}/{dn} = {100 * ac / max(1, dn):.1f}% accepted, '
          f'{sum(r[2] >= 10 and r[3] == 0 for r in s)} replies with none, {1000 * sum(r[4] for r in s) / sum(r[5] for r in s):.1f} tok/s a chat')
