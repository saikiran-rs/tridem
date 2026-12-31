'use strict';
// Tridem's chat page.  Chats live in this browser (text in localStorage, pictures in IndexedDB) and nowhere else.
const $ = id => document.getElementById(id), root = document.documentElement;
const make = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
const icon = name => { const NS = 'http://www.w3.org/2000/svg', e = document.createElementNS(NS, 'svg'), u = document.createElementNS(NS, 'use'); e.setAttribute('aria-hidden', 'true'); u.setAttribute('href', '#i-' + name); e.append(u); return e; };
const button = (cls, text, onclick) => { const b = make('button', cls, text); b.type = 'button'; b.onclick = onclick; return b; };
const count = n => Math.round(n).toLocaleString('en-US');
const put = (e, text) => { if (e.textContent !== text) e.textContent = text; };

// ---- storage: one entry per chat, {id, title, time, messages: [...]}
//   user: {role, content, pictures?: [{id, w, h}]}
//   assistant: {role, content, reasoning_content?, thought? (ms), tokens?, speed?, read?, parts? (the chat's tokens by kind), stopped?, error?}
const store = {
  get(k, or) { try { return JSON.parse(localStorage.getItem('tridem.' + k)) ?? or; } catch { return or; } },
  set(k, v) { try { localStorage.setItem('tridem.' + k, JSON.stringify(v)); return true; } catch { note('This browser has no room for more chats. Delete some old ones to keep new answers.'); return false; } },
  drop(k) { try { localStorage.removeItem('tridem.' + k); } catch { /* private mode */ } },
};
const pictures = {                                                  // id -> data URL
  seen: new Map(),
  db: new Promise(ok => { try { const r = indexedDB.open('tridem', 1); r.onupgradeneeded = () => r.result.createObjectStore('pictures'); r.onsuccess = () => ok(r.result); r.onerror = () => ok(null); } catch { ok(null); } }),
  async run(mode, act) { const d = await this.db; return d && new Promise(ok => { try { const r = act(d.transaction('pictures', mode).objectStore('pictures')); r.onsuccess = () => ok(r.result); r.onerror = () => ok(null); } catch { ok(null); } }); },
  async put(id, url) { this.seen.set(id, url); if (await this.run('readwrite', s => s.put(url, id)) == null) note('This browser does not keep the picture: it is gone after a reload.'); },
  async get(id) { if (!this.seen.has(id)) { const url = await this.run('readonly', s => s.get(id)); if (url) this.seen.set(id, url); } return this.seen.get(id); },
  drop(ids) { for (const id of ids) { this.seen.delete(id); this.run('readwrite', s => s.delete(id)); } },
};
const chats = new Map();
try { for (const k of Object.keys(localStorage)) if (k.startsWith('tridem.chat.')) { const c = store.get(k.slice(7)); if (c && Array.isArray(c.messages)) chats.set(c.id, c); } } catch { /* private mode */ }
const save = c => { if (chats.has(c.id)) store.set('chat.' + c.id, c); };
const newId = () => Date.now().toString(36) + Math.random().toString(36).slice(2, 8);
const runs = new Map();                                             // chat id -> the answer being written
let open = null, card = null, server = null;                        // the chat on screen, the model's card, the last /status
const note = text => { $('note').textContent = text || ''; };
let atEnd = true;                                                   // the chat follows the answer until the reader scrolls up
const follow = () => { if (atEnd) $('scroll').scrollTop = $('scroll').scrollHeight; };

// ---- markdown: blocks first, so that a growing answer only redraws its last block
function blocks(text) {
  const out = []; let cur = [], fence = '', list = false;
  const end = () => { while (cur.length && !cur[cur.length - 1].trim()) cur.pop(); if (cur.length) out.push(cur.join('\n')); cur = []; list = false; };
  for (const line of text.split('\n')) {
    const f = line.match(/^ {0,3}(`{3,}|~{3,})/);
    if (fence) { cur.push(line); if (f && f[1][0] === fence[0] && f[1].length >= fence.length && !line.trim().replace(/^[`~]+/, '')) { fence = ''; end(); } continue; }
    const item = /^\s*([-*+]|\d{1,9}[.)])\s/.test(line);
    if (f && !list) { end(); fence = f[1]; cur.push(line); continue; }
    if (!line.trim()) { if (list) cur.push(line); else end(); continue; }
    if (list && !item && !/^\s/.test(line) && cur.length && !cur[cur.length - 1].trim()) end();
    if (/^#{1,6}\s/.test(line) || /^ {0,3}([-*_])( *\1){2,} *$/.test(line)) { end(); cur.push(line); end(); continue; }
    if (item && !list) { end(); list = true; }
    cur.push(line);
  }
  end(); return out;
}
const INLINE = /(`+)([\s\S]+?)\1(?!`)|\*\*([\s\S]+?)\*\*|__([^_]+?)__|\*(?!\s)([^*\n]+?)\*|(?<![\w])_(?!\s)([^_\n]+?)_(?!\w)|~~([^~]+?)~~|!?\[([^\]\n]*)\]\(((?:[^()\s]|\([^()\s]*\))+)(?:\s+"[^"]*")?\)|(https?:\/\/[^\s<>"'`]*[^\s<>"'`.,;:!?)\]])|\\([\\`*_{}[\]()#+\-.!|~>])/g;
function inline(el, text) {
  let at = 0;
  for (const m of text.matchAll(INLINE)) {
    if (m.index > at) el.append(text.slice(at, m.index));
    at = m.index + m[0].length;
    if (m[1]) el.append(make('code', '', m[2].trim() || m[2]));
    else if (m[3] || m[4]) el.append(inline(make('strong'), m[3] || m[4]));
    else if (m[5] || m[6]) el.append(inline(make('em'), m[5] || m[6]));
    else if (m[7]) el.append(inline(make('s'), m[7]));
    else if (m[9] || m[10]) {
      const to = m[9] || m[10];
      if (!/^https?:\/\//i.test(to)) { el.append(m[8] || to); continue; }
      const a = make('a', '', m[10] || m[8] || to); a.href = to; a.target = '_blank'; a.rel = 'noopener noreferrer'; el.append(a);
    } else el.append(m[11]);
  }
  if (at < text.length) el.append(text.slice(at));
  return el;
}
function codeBox(lang, code) {
  const box = make('div', 'codebox'), top = make('div'), pre = make('pre'), b = make('button', '', 'Copy');
  b.type = 'button'; b.onclick = () => copy(code, b);
  top.append(make('span', '', lang || 'text'), b); pre.append(make('code', '', code)); box.append(top, pre); return box;
}
function listOf(lines) {
  const first = lines[0].match(/^(\s*)([-*+]|\d{1,9}[.)])\s+/), depth = first[1].length, ordered = /\d/.test(first[2]);
  const el = make(ordered ? 'ol' : 'ul'); if (ordered) el.start = parseInt(first[2], 10);
  const items = [];
  for (const line of lines) {
    const m = line.match(/^(\s*)(?:[-*+]|\d{1,9}[.)])\s+(.*)$/);
    if (m && m[1].length <= depth + 1) items.push([m[2]]); else items[items.length - 1].push(line);
  }
  for (const [head, ...rest] of items) {
    const li = make('li'), task = head.match(/^\[([ xX])\]\s+(.*)$/);
    inline(li, task ? (task[1] === ' ' ? '☐ ' : '☑ ') + task[2] : head);
    const body = rest.filter(l => l.trim()).map(l => l.length - l.trimStart().length), cut = body.length ? Math.min(...body) : 0;
    if (body.length) for (const b of blocks(rest.map(l => l.slice(cut)).join('\n'))) li.append(block(b));
    el.append(li);
  }
  return el;
}
const cells = row => row.trim().replace(/^\||\|$/g, '').split(/(?<!\\)\|/).map(c => c.trim().replace(/\\\|/g, '|'));
function block(src) {
  const lines = src.split('\n'), one = lines[0]; let m;
  if ((m = one.match(/^ {0,3}(`{3,}|~{3,})\s*([^\s`]*)/))) {
    const closed = lines.length > 1 && lines[lines.length - 1].trim().startsWith(m[1]);
    return codeBox(m[2], lines.slice(1, closed ? -1 : undefined).join('\n'));
  }
  if ((m = one.match(/^(#{1,6})\s+(.*?)\s*#*$/))) return inline(make('h' + Math.min(4, m[1].length)), m[2]);
  if (/^ {0,3}([-*_])( *\1){2,} *$/.test(one)) return make('hr');
  if (/^\s*([-*+]|\d{1,9}[.)])\s/.test(one)) return listOf(lines);
  if (one.startsWith('>')) { const q = make('blockquote'); for (const b of blocks(lines.map(l => l.replace(/^>\s?/, '')).join('\n'))) q.append(block(b)); return q; }
  if (lines.length > 1 && one.includes('|') && /^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$/.test(lines[1]) && lines[1].includes('-')) {
    const wide = make('div', 'wide'), t = make('table'), head = make('tr');
    for (const c of cells(one)) head.append(inline(make('th'), c));
    t.append(head); for (const l of lines.slice(2)) { const r = make('tr'); for (const c of cells(l)) r.append(inline(make('td'), c)); t.append(r); }
    wide.append(t); return wide;
  }
  const p = make('p');
  lines.forEach((l, i) => { if (i) p.append(/ {2}$|\\$/.test(lines[i - 1]) ? make('br') : '\n'); inline(p, l.replace(/ +$|\\$/, '')); });
  return p;
}
function markdown(el, text) {
  const list = blocks(text);
  list.forEach((src, i) => {
    const old = el.children[i];
    if (old && old.src === src) return;
    const d = make('div'); d.src = src; d.append(block(src));
    if (old) old.replaceWith(d); else el.append(d);
  });
  while (el.children.length > list.length) el.lastChild.remove();
}
async function copy(text, button) {
  try { await navigator.clipboard.writeText(text); }
  catch {                                                           // plain http on a network address has no clipboard access
    const t = make('textarea'); t.value = text; document.body.append(t); t.select(); document.execCommand('copy'); t.remove();
  }
  const was = button.textContent; button.textContent = 'Copied'; setTimeout(() => { button.textContent = was; }, 1200);
}

// ---- the chat list and the messages
const IDEAS = { 'Write some code': 'Write a Python script that sorts the files of a folder into subfolders by type. Explain how to run it.',
  'Explain something': 'Explain how a mixture-of-experts language model works, in plain words.', 'Plan a trip': 'Plan a three-day trip to Banff for two people in autumn. What should we see each day, and what should we bring?' };
for (const k in IDEAS) $('ideas').append(button('', k, () => { $('text').value = IDEAS[k]; grow(); $('text').focus(); }));

function drawList() {
  const list = [...chats.values()].sort((a, b) => b.time - a.time), out = [], today = new Date().toDateString(); let group = '';
  for (const c of list) {
    const g = new Date(c.time).toDateString() === today ? 'Today' : 'Earlier'; if (g !== group) out.push(make('h2', '', group = g));
    const row = make('div', 'chat' + (open === c ? ' on' : '')), b = button('', null, () => show(c)), x = button('icon drop', null, () => remove(c));
    b.append(make('span', '', c.title)); b.title = c.title; if (open === c) b.setAttribute('aria-current', 'page'); else if (runs.has(c.id)) b.append(make('small', '', 'writing'));
    x.setAttribute('aria-label', 'Delete ' + c.title); x.append(icon('close')); row.append(b, x); out.push(row);
  }
  $('chats').replaceChildren(...out);
}
const time = ms => { const s = Math.max(1, Math.round(ms / 1000)), m = Math.floor(s / 60), n = (k, unit) => `${k} ${unit}${k === 1 ? '' : 's'}`; return m ? n(m, 'minute') + (s % 60 ? ' ' + n(s % 60, 'second') : '') : n(s, 'second'); };
const caret = make('span', 'caret');
function placeCaret(body) {                                         // after the last character written
  let e = body;
  for (let n; (n = e.lastChild) && n.nodeType === 1 && (/^(DIV|UL|OL|LI|BLOCKQUOTE|P|PRE|TABLE|TR|TH|TD|H\d)$/.test(n.tagName) || e.tagName === 'PRE');) e = n;
  e.append(caret);
}
function drawMessage(c, m, i) {
  const li = make('li', m.role);
  if (m.role === 'user') {
    if (m.pictures?.length) {
      const row = make('div', 'pictures');
      for (const { id, w, h } of m.pictures) { const im = make('img'); im.alt = 'Your picture'; im.style.aspectRatio = `${w} / ${h}`; im.style.width = Math.min(w, 260 * w / h) + 'px';      // its place is kept before it loads
        row.append(im); pictures.get(id).then(url => { if (url) im.src = url; else im.replaceWith(make('small', '', 'This picture is no longer in this browser.')); }); }
      li.append(row);
    }
    li.append(m.content); return li;
  }
  li.body = make('div', 'md'); li.think = make('details'); li.thought = make('div'); li.sum = make('summary'); li.think.append(li.sum, li.thought); li.under = make('div', 'under'); li.bad = make('p', 'bad');
  li.append(li.think, li.body, li.bad, li.under); drawAnswer(li, c, m, i); return li;
}
function drawAnswer(li, c, m, i) {
  const run = runs.get(c.id), live = run?.message === m;
  li.think.hidden = !m.reasoning_content; put(li.sum, live && !m.content ? 'Thinking…' : m.thought ? 'Thought for ' + time(m.thought) : 'Thoughts');
  put(li.thought, m.reasoning_content || '');
  if (live) caret.remove();
  markdown(li.body, m.content || '');
  if (live && run.phase !== 'Waiting' && run.phase !== 'Reading') placeCaret(li.body);
  li.bad.hidden = !m.error; li.bad.textContent = m.error || '';
  li.under.hidden = live; if (live) return;
  const b = button('', 'Copy', () => copy(m.content, b)); li.under.replaceChildren(...(m.content ? [b] : []));
  if (i === c.messages.length - 1) li.under.append(button('', 'Try again', () => { if (runs.has(c.id)) return; c.messages.pop(); answer(c); }));
}
function show(c) {
  open = c; document.body.classList.remove('open'); note('');
  $('hello').hidden = !!c; $('log').replaceChildren(...(c ? c.messages.map((m, i) => drawMessage(c, m, i)) : []));
  $('title').textContent = c ? c.title : 'New chat'; document.title = c ? c.title + ' · Tridem' : 'Tridem';
  atEnd = !!c; if (c) follow(); else $('scroll').scrollTop = 0; drawList(); drawState();
  if (matchMedia('(min-width: 761px)').matches) $('text').focus();
}
function remove(c) {
  if (!confirm(`Delete "${c.title}"?`)) return;
  runs.get(c.id)?.stop.abort(); chats.delete(c.id); store.drop('chat.' + c.id); pictures.drop(c.messages.flatMap(m => m.pictures || []).map(x => x.id));
  if (open === c) show(null); else drawList();
}

// ---- what is going on: the line above the message box, the send button, the ring, the Details panel
const KINDS = [['instructions', 'Instructions and tools'], ['messages', 'Your messages'], ['answers', 'Answers'], ['thinking', 'Thinking'], ['pictures', 'Pictures']];
const rate = n => n >= 10 ? count(n) : n.toFixed(1);
let said = '', opened = null;
function drawState() {
  const r = open && runs.get(open.id), last = open?.messages.findLast(m => m.role === 'assistant'), line = $('state'), strong = r && make('strong', '', r.phase);
  if (r) line.replaceChildren(strong, r.phase === 'Reading' ? `${count(r.part * 100)} % of ${count(r.total)} tokens` : r.tokens ? (r.speed ? rate(r.speed) + ' tokens/s · ' : '') + count(r.tokens) + ' so far' : '');
  else put(line, last?.tokens ? `${last.stopped ? 'Stopped' : 'Done'} · ${count(last.tokens)} tokens${last.speed ? ` at ${rate(last.speed)} tokens/s` : ''}` : '');
  line.classList.toggle('live', !!r);
  const say = r ? r.phase === 'Reading' ? 'Reading the prompt' : r.phase : opened === open && said ? 'Done' : '';       // for screen readers: only when it changes
  if (say !== said) put($('say'), said = say); opened = open;
  const b = $('send'), stop = !!r; b.disabled = !r && !$('text').value.trim() && !shots.length;
  if (b.classList.contains('stop') !== stop) { b.classList.toggle('stop', stop); b.replaceChildren(icon(stop ? 'stop' : 'send')); b.setAttribute('aria-label', stop ? 'Stop writing' : 'Send'); }
  drawContext(); drawPanel();
}
function used() {                                                   // the open chat's context: [tokens, limit, parts]
  const m = open?.messages.findLast(m => m.parts), limit = m?.parts.limit || card?.context_length || 0;
  return [m ? KINDS.reduce((n, [k]) => n + m.parts[k], 0) : 0, limit, m?.parts];
}
function drawContext() {
  const [n, limit, parts] = used(), p = limit ? Math.min(100, n * 100 / limit) : 0, percent = p && p < 1 ? 'under 1%' : Math.round(p) + '%';
  for (const c of document.querySelectorAll('.used')) { c.setAttribute('stroke-dasharray', `${Math.max(p, .5).toFixed(1)} 100`); c.style.display = p ? '' : 'none'; }
  $('ring').setAttribute('aria-label', `Context: ${percent.replace('%', ' percent')} used. Show details`);
  put($('percent'), p && p < 1 ? '<1%' : percent); put($('amount'), limit ? `${count(n)} of ${count(limit)}` : '–');
  if ($('parts').hidden) return;
  const row = (cls, ...a) => { const e = make('p', cls); e.append(...a); return e; }, out = [row('', make('strong', '', 'Context'), make('span', 'mono', percent + ' used')), make('p', 'mono', `${count(n)} of ${count(limit)} tokens`)];
  const some = parts ? KINDS.filter(([k]) => parts[k]) : [], color = k => k === 'pictures' ? 'pictures-part' : k;
  if (some.length) { const bar = make('div', 'stack'); for (const [k] of some) { const i = make('i', color(k)); i.style.width = parts[k] * 100 / n + '%'; bar.append(i); } out.push(bar); }
  for (const [k, name] of some) out.push(row('', make('i', color(k)), make('span', '', name), make('span', 'mono', count(parts[k]))));
  if (!some.length) out.push(make('p', '', open?.messages.length ? 'Counted with the next answer.' : 'Nothing yet.'));
  out.push(row('room', make('span', '', 'Room left'), make('span', 'mono', count(limit - n)))); $('parts').replaceChildren(...out);
}
const kindOf = file => file?.match(/(?:UD-)?(?:IQ|Q|BF|F)\d\w*/i)?.[0] || file;                                             // "…-UD-Q8_K_XL-00001-of-00002.gguf" -> "UD-Q8_K_XL"
const cardName = name => name.replace(/^NVIDIA /, '').replace(/^GeForce /, '');
const reading = m => !m?.read ? ['–', 'tokens/s'] : m.fresh < 1000 ? [(m.fresh / m.read).toFixed(1), 'seconds'] : [rate(m.read), 'tokens/s'];     // a few tokens say nothing about the speed: show the time
function together(s) {                                              // all chats of this server, whoever asked
  const read = s.running.reduce((n, r) => n + (r.phase === 'reading' ? r.read_per_second : 0), 0);
  return s.writing_per_second ? rate(s.writing_per_second) + ' tokens/s' : read ? `reading ${rate(read)} tokens/s` : s.running.length ? 'starting' : 'idle';
}
function drawPanel() {
  if (root.dataset.panel !== 'open') return;
  const r = open && runs.get(open.id), m = open?.messages.findLast(x => x.speed), s = server;
  put($('writing'), r?.speed ? rate(r.speed) : m ? rate(m.speed) : '–'); const [read, unit] = reading(r?.read ? r : m); put($('reading'), read); put($('reading-unit'), unit);
  const held = s?.experts, here = (s?.cards || []).filter(c => !held || c.experts != null), box = $('devices');
  // a row for each card and the CPU: its name, then lines with a bar: how busy it is, and how full its memory is (by all programs together)
  const busy = (what, percent, c, watts) => percent != null && [what, percent / 100, [c != null && c + ' °C', watts && count(watts) + ' W', Math.round(percent) + ' %'].filter(Boolean).join(' · ')];
  const full = (what, used, total) => total > 0 && [what, used / total, `${(used / 2 ** 30).toFixed(1)} of ${count(total / 2 ** 30)} GiB`];
  const devices = here.map((c, i) => [i + 1, cardName(c.name) + (here.length > 1 ? ` · card ${i + 1}` : ''), busy('GPU', c.load, c.temperature, c.power), full('VRAM', c.memory_used, c.memory_total)]);
  if (s) devices.push(['CPU', s.cpu_name || 'CPU', busy('CPU', s.cpu, s.cpu_temperature), full('RAM', s.memory?.total - s.memory?.available, s.memory?.total)]);
  const shown = devices.filter(d => d[2] || d[3]), key = JSON.stringify(shown.map(([badge, name, one, two]) => [badge, name, !one, !two]));
  if (box.key !== key) {
    box.live = [];
    box.replaceChildren(...shown.map(([badge, name, ...lines]) => {
      const row = make('div'), what = make('div'); what.append(make('strong', '', name)); row.append(make('b', badge === 'CPU' ? 'cpu' : '', badge), what);
      for (const l of lines) if (l) { const text = make('p'), left = make('span'), right = make('span', 'mono'), bar = make('span', 'bar'), fill = make('i'); text.append(left, right); bar.append(fill); what.append(text, bar); box.live.push([left, right, fill]); }
      return row;
    }));
    box.key = key; box.hidden = !shown.length;
  }
  shown.flatMap(d => d.slice(2).filter(Boolean)).forEach(([left, part, right], i) => { const l = box.live[i]; put(l[0], left); put(l[1], right); l[2].style.width = Math.min(100, part * 100).toFixed(1) + '%'; });
  const rows = list => list.filter(([, v]) => v).map(([k, v]) => { const d = make('div'); d.append(make('dt', '', k), make('dd', 'mono', v)); return d; }), all = s?.lifetime;
  $('facts').replaceChildren(...rows([['Whole server', s && together(s)], ['Chats running', s?.slots && `${s.running.length} of ${s.slots}`], ['Model', s ? kindOf(s.file) : card?.id],
    ['Experts on cards', held && Math.round(here.reduce((n, c) => n + c.experts, 0) * 100 / held.total) + ' %'], ['Experts in RAM', held?.ram > 0 && count(held.ram / 2 ** 30) + ' GiB']]));
  $('lifetime').hidden = !all; if (!all) return;
  put($('since'), 'since ' + new Date(all.since * 1000).toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric' }));
  $('tokens').replaceChildren(...rows([['Input', count(all.prompt - all.cached)], ['Cached input', count(all.cached)], ['Output', count(all.written)]]));
}

// ---- asking
const headers = () => { const k = store.get('key', ''); return { 'Content-Type': 'application/json', ...(k ? { Authorization: 'Bearer ' + k } : {}) }; };
let asking = null;
const askKey = () => asking ||= new Promise(done => { const d = $('keybox'); $('key').value = ''; d.onclose = () => { const k = $('key').value.trim(); if (k) store.set('key', k); asking = null; done(!!k); }; d.showModal(); });
async function call(path, init = {}) {
  for (;;) {
    const r = await fetch(path, { ...init, headers: headers() });
    if (r.status !== 401 || !await askKey()) return r;
  }
}
async function wire(m) {                                            // one stored message as the server reads it
  const urls = (await Promise.all((m.pictures || []).map(x => pictures.get(x.id)))).filter(Boolean);
  return { role: m.role, content: urls.length ? [...urls.map(url => ({ type: 'image_url', image_url: { url } })), ...(m.content ? [{ type: 'text', text: m.content }] : [])] : m.content,
    ...(m.reasoning_content ? { reasoning_content: m.reasoning_content } : {}) };
}
async function answer(c) {
  const m = { role: 'assistant', content: '' }, run = { message: m, stop: new AbortController(), phase: 'Waiting', part: 0, total: 0, tokens: 0, thinks: 0, speed: 0, read: 0 }, before = c.messages.filter(x => x.role === 'user' || x.content || x.reasoning_content);
  c.messages.push(m); c.time = Date.now(); runs.set(c.id, run); if (open === c) show(c); else drawList();
  poll();
  let drawn = 0, timer = 0, thinking = 0, base = null;
  const draw = () => {                                              // at most about 12 times a second
    timer = 0; drawn = performance.now(); if (open !== c) return;
    const i = c.messages.indexOf(m), li = $('log').children[i];
    if (li) drawAnswer(li, c, m, i); drawState(); follow();
  };
  const soon = () => { timer ||= setTimeout(draw, Math.max(0, 80 - performance.now() + drawn)); };
  const waiting = setInterval(soon, 500), tally = u => {            // the chat's tokens: the prompt's parts and this answer
    const own = u.completion_tokens, th = run.thinks = u.completion_tokens_details?.reasoning_tokens ?? (run.phase === 'Thinking' ? own : run.thinks);
    if (base) m.parts = { ...base, thinking: base.thinking + th, answers: base.answers + own - th };
  };
  try {
    const messages = await Promise.all(before.map(wire));
    const r = await call('v1/chat/completions', { method: 'POST', signal: run.stop.signal, body: JSON.stringify({ messages, stream: true, return_progress: true, return_context: true, reasoning_effort: $('effort').value, stream_options: { include_usage: true, continuous_usage_stats: true } }) });
    if (!r.ok) { let why = ''; try { why = (await r.json()).error.message; } catch { /* not ours */ } throw new Error(why || 'The server answered with HTTP ' + r.status); }
    const reader = r.body.pipeThrough(new TextDecoderStream()).getReader(); let rest = '', saved = Date.now(), done = false;
    while (!done) {
      const { value, done: end } = await reader.read(); if (end) break;
      const lines = (rest + value).split('\n'); rest = lines.pop();
      for (const line of lines) {
        if (!line.startsWith('data: ')) continue;
        if (line === 'data: [DONE]') { done = true; break; }
        const e = JSON.parse(line.slice(6)), d = e.choices?.[0], p = e.prompt_progress;
        if (e.error) throw new Error(e.error.message);
        if (e.context) { base = e.context; m.parts = { ...base }; }
        if (p) { run.phase = 'Reading'; run.total = p.total; run.part = p.processed / p.total; if (p.time_ms > 0) { run.read = (p.processed - p.cache) * 1000 / p.time_ms; run.fresh = p.total - p.cache; } }
        if (d?.delta?.reasoning_content) { thinking ||= performance.now(); m.reasoning_content = (m.reasoning_content || '') + d.delta.reasoning_content; run.phase = 'Thinking'; }
        if (d?.delta?.content) { if (thinking && !m.thought) m.thought = Math.round(performance.now() - thinking); m.content += d.delta.content; run.phase = 'Writing'; }
        if (e.usage && run.phase !== 'Waiting' && run.phase !== 'Reading') {
          const now = performance.now(), n = e.usage.completion_tokens; run.tokens = n; tally(e.usage);
          (run.marks ||= []).push([now, n]); while (run.marks.length > 2 && now - run.marks[0][0] > 2000) run.marks.shift();      // the last two seconds
          const [t0, n0] = run.marks[0]; if (now - t0 > 400) run.speed = (n - n0) * 1000 / (now - t0);
        }
        if (e.timings) { m.tokens = e.timings.predicted_n; m.speed = e.timings.predicted_per_second; m.read = e.timings.prompt_per_second; m.fresh = e.timings.prompt_n; }
        if (d?.finish_reason === 'length') m.error = 'The answer reached its length limit.';
      }
      soon(); if (Date.now() - saved > 3000) { saved = Date.now(); save(c); }
    }
    if (!done) throw new Error('The connection ended before the answer was complete.');
  } catch (e) {
    if (e.name !== 'AbortError') m.error = e instanceof TypeError ? 'No connection to Tridem.' : e.message;
    if (run.tokens) Object.assign(m, { stopped: true, tokens: run.tokens, speed: run.speed, read: run.read, fresh: run.fresh });
  }
  clearInterval(waiting); clearTimeout(timer); runs.delete(c.id);
  if (thinking && !m.thought) m.thought = Math.round(performance.now() - thinking);
  if (!m.content && !m.reasoning_content && !m.error) c.messages.pop();      // stopped before the first word
  save(c); drawList();
  if (open === c) { const at = $('scroll').scrollTop; $('log').replaceChildren(...c.messages.map((x, i) => drawMessage(c, x, i))); drawState(); if (atEnd) follow(); else $('scroll').scrollTop = at; }
}

// ---- pictures for the next message
const SIDE = 1540;                                                  // the model reads no more than this per side
let shots = [];                                                     // [{id, url, w, h}]
async function shrink(file) {
  const b = await createImageBitmap(file), k = Math.min(1, SIDE / Math.max(b.width, b.height));
  if (k === 1 && file.size < 1 << 20 && /^image\/(png|jpeg|webp)$/.test(file.type)) return new Promise((ok, no) => { const r = new FileReader(); r.onload = () => ok({ url: r.result, w: b.width, h: b.height }); r.onerror = no; r.readAsDataURL(file); });
  const c = make('canvas'), g = c.getContext('2d'); c.width = Math.max(1, Math.round(b.width * k)); c.height = Math.max(1, Math.round(b.height * k));
  g.fillStyle = '#fff'; g.fillRect(0, 0, c.width, c.height); g.imageSmoothingQuality = 'high'; g.drawImage(b, 0, 0, c.width, c.height); return { url: c.toDataURL('image/jpeg', .9), w: c.width, h: c.height };
}
const canSee = () => !!card?.architecture?.input_modalities?.includes('image');
async function attach(files) {
  note(''); if (!canSee()) return note('This Tridem reads no pictures.');
  for (const f of files) {
    if (shots.length >= 16) { note('One message takes up to 16 pictures.'); break; }
    try { shots.push({ id: newId(), ...await shrink(f) }); } catch { note(`"${f.name}" is not a picture this browser can read.`); }
  }
  drawShots(); $('text').focus();
}
function drawShots() {
  $('shots').replaceChildren(...shots.map(s => {
    const d = make('div'), im = make('img'), x = button('', null, () => { shots = shots.filter(o => o !== s); drawShots(); }); im.src = s.url; im.alt = 'Picture for the next message';
    x.setAttribute('aria-label', 'Remove this picture'); x.append(icon('close')); d.append(im, x); return d;
  })); drawState();
}
const files = data => [...(data?.files || [])].filter(f => f.type.startsWith('image/'));

function send() {
  const text = $('text').value.trim(), run = open && runs.get(open.id);
  if (run) return run.stop.abort();
  if (!text && !shots.length) return;
  let c = open;
  if (!c) { c = { id: newId(), title: (text || 'Picture').split('\n')[0].slice(0, 60), time: Date.now(), messages: [] }; chats.set(c.id, c); open = c; }
  c.messages.push({ role: 'user', content: text, ...(shots.length ? { pictures: shots.map(({ id, w, h }) => ({ id, w, h })) } : {}) }); note('');
  for (const s of shots) pictures.put(s.id, s.url);
  shots = []; drawShots(); $('text').value = ''; grow(); save(c); answer(c);
}
const grow = () => { const t = $('text'); t.style.height = 'auto'; const all = t.scrollHeight; t.style.height = all + 'px'; t.style.overflowY = all > t.offsetHeight + 1 ? 'auto' : 'hidden'; drawState(); };   // a scroll bar only when the box has stopped growing

let was = 0;
$('scroll').onscroll = () => {                                     // only going up stops the following: a scroll event can come after the chat has grown
  const s = $('scroll'), low = s.scrollHeight - s.scrollTop - s.clientHeight < 80; if (low || s.scrollTop < was) atEnd = low; was = s.scrollTop;
};
new ResizeObserver(follow).observe($('log'));
$('ask').onsubmit = e => { e.preventDefault(); send(); };
$('text').oninput = grow;
$('text').onkeydown = e => { if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); if (!(open && runs.has(open.id))) send(); } };
$('text').onpaste = e => { const f = files(e.clipboardData); if (f.length) { e.preventDefault(); attach(f); } };
$('add').onclick = () => $('pick').click();
$('pick').onchange = () => { const f = [...$('pick').files]; $('pick').value = ''; if (f.length) attach(f); };
addEventListener('dragover', e => { if ([...e.dataTransfer.types].includes('Files')) { e.preventDefault(); $('box').classList.add('over'); } });
addEventListener('dragleave', e => { if (!e.relatedTarget) $('box').classList.remove('over'); });
addEventListener('drop', e => { $('box').classList.remove('over'); if (!e.dataTransfer.files.length) return; e.preventDefault(); const f = files(e.dataTransfer); if (f.length) attach(f); else note('Only pictures can be added.'); });
$('new').onclick = () => show(null);
document.querySelector('.brand').onclick = e => { e.preventDefault(); show(null); };
$('effort').onchange = () => store.set('effort', $('effort').value);

// ---- the theme, the Details panel, what opens and closes
const system = matchMedia('(prefers-color-scheme: dark)'), isDark = () => root.dataset.theme ? root.dataset.theme === 'dark' : system.matches;
const nameTheme = () => $('theme').setAttribute('aria-label', isDark() ? 'Switch to the light theme' : 'Switch to the dark theme');
$('theme').onclick = () => {                                        // back to what the system uses = follow the system again
  const dark = !isDark(); if (dark === system.matches) { delete root.dataset.theme; store.drop('theme'); } else { root.dataset.theme = dark ? 'dark' : 'light'; store.set('theme', root.dataset.theme); } nameTheme();
};
system.onchange = nameTheme; nameTheme();
function panel(on) {
  if (on) { root.dataset.panel = 'open'; store.set('panel', 'open'); } else { delete root.dataset.panel; store.drop('panel'); }
  $('details').setAttribute('aria-pressed', on); drawContext(); drawPanel(); if (on) poll();
}
const isOpen = () => root.dataset.panel === 'open', overChat = () => matchMedia('(max-width: 1120px)').matches;
$('details').onclick = () => panel(!isOpen());
$('shut').onclick = () => { panel(false); $('details').focus(); };
$('details').setAttribute('aria-pressed', isOpen());
const showParts = on => { $('parts').hidden = !on; $('ring').setAttribute('aria-expanded', on); drawContext(); };
$('ring').onclick = () => showParts($('parts').hidden);
addEventListener('pointerdown', e => { if (!$('parts').hidden && !$('context').contains(e.target)) showParts(false); });
$('menu').onclick = () => document.body.classList.add('open');
$('veil').onclick = () => { if (document.body.classList.contains('open')) document.body.classList.remove('open'); else panel(false); };
addEventListener('keydown', e => {
  if (e.key !== 'Escape' || $('keybox').open) return;
  if (!$('parts').hidden) { showParts(false); $('ring').focus(); } else if (document.body.classList.contains('open')) document.body.classList.remove('open'); else if (isOpen() && overChat()) panel(false);
});
addEventListener('beforeunload', () => { for (const id of runs.keys()) if (chats.has(id)) save(chats.get(id)); });

// ---- the server: which model, whether it is ready, and (while the panel is open) what the cards do
const title = id => /^[a-z0-9.-]+$/.test(id) ? id.split('-').map(w => w[0]?.toUpperCase() + w.slice(1)).join(' ') : id;
async function look() {
  if (document.hidden && card) return setTimeout(look, 5000);         // a page in the background asks nothing, so a computer that sleeps when idle can
  let again = 5000;
  try {
    const m = (await (await call('v1/models')).json()).data?.[0]; if (!m) throw 0;
    const first = !card, state = m.status?.value ?? 'loaded'; card = m; again = state === 'loaded' ? 60000 : 3000;
    put($('model'), title(m.id) + (state === 'loaded' ? ', ready' : state === 'loading' ? ' is loading…' : ' is not running')); $('model').classList.toggle('ready', state === 'loaded'); $('add').hidden = !canSee();
    if (first) { $('effort').value = store.get('effort', m.capabilities?.default_reasoning_effort || 'high'); if (!$('effort').value) $('effort').value = 'high'; }
    if (first || state !== 'loaded') poll(); drawState();
  } catch { put($('model'), 'No connection'); $('model').classList.remove('ready'); }
  setTimeout(look, again);
}
let polling = 0, asked = false;
async function poll() {                                             // numbers for the panel; once at the start for the line under the model
  clearTimeout(polling); if (asked || server === false) return; asked = true;
  try {
    const r = await call('status'); if (r.status === 404) server = false; else if (r.ok) server = await r.json();
    if (server) { const n = server.cards?.length; put($('file'), (n ? `${n} card${n > 1 ? 's' : ''} · ` : '') + kindOf(server.file)); drawPanel(); }
  } catch { /* look() says so */ }
  asked = false;
  if (server !== false && isOpen()) polling = setTimeout(() => document.hidden ? polling = setTimeout(poll, 4000) : poll(), runs.size || server?.running?.length ? 1000 : 4000);
}
document.addEventListener('visibilitychange', () => { if (!document.hidden && isOpen()) poll(); });
addEventListener('storage', e => {                                  // another tab changed a chat
  if (!e.key?.startsWith('tridem.chat.')) return;
  const id = e.key.slice(12), was = chats.get(id), c = store.get('chat.' + id); if (runs.has(id)) return;
  if (c) chats.set(id, c); else chats.delete(id);
  if (was && open === was) show(c || null); else drawList();
});
show(null); look();
