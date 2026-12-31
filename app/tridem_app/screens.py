"""The screens: setup, getting ready, monitor."""
import threading
import time
from collections import deque

from rich.segment import Segment
from rich.table import Table
from rich.text import Text
from textual import on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen, Screen
from textual.strip import Strip
from textual.theme import Theme
from textual.widgets import Button, Footer, Input, Label, ProgressBar, RadioButton, RadioSet, RichLog, Select, SelectionList, Static

from . import machine as pc
from . import plan as plans
from . import runner
from .machine import GIB

MAPLE, GOOD, WARN, BAD, DIM = "#f0743e", "#4cc38a", "#e5b454", "#f2555a", "#8b9098"
THEME = Theme(name="tridem", primary=MAPLE, secondary="#6ea8fe", accent=MAPLE, foreground="#e8eaed", background="#101214", surface="#16191c",
              panel="#1d2125", success=GOOD, warning=WARN, error=BAD, dark=True)
CSS = """
Screen { background: $background; }
.title { color: $primary; text-style: bold; }
.box { border: round $panel-lighten-2; padding: 0 1; height: auto; margin: 0 1; }
.box:focus-within { border: round $primary; }
SelectionList, RadioSet { border: none; background: transparent; height: auto; padding: 0; width: 1fr; }
SelectionList:focus, RadioSet:focus { border: none; }
.row { height: auto; min-height: 1; }
.row Label { width: 23; padding: 0 1; color: $foreground 70%; }
.row Select, .row Input { width: 34; background: $panel; } .row Select > SelectCurrent { background: $panel; }
.row Input:focus, .row Select:focus > SelectCurrent { background: $primary 30%; }
.row .hint { width: 1fr; padding: 0 2; color: $foreground 45%; }
#form { height: 1fr; }
#foot { height: auto; min-height: 4; max-height: 7; padding: 0 2; background: $surface; align-vertical: middle; }
#need { width: 1fr; height: auto; padding: 0 1; }
#foot Button { margin: 0 1; }
#top { height: auto; padding: 0 2; }
#tiles { height: 6; margin: 0 1; } .tile { width: 1fr; border: round $panel-lighten-2; padding: 0 1; height: 6; }
.tile, Monitor .box { border-title-color: $primary; border-title-style: bold; }
#log { border: round $panel-lighten-2; margin: 0 1; height: 1fr; min-height: 6; }
ModalScreen { align: center middle; background: $background 60%; }
#ask { width: 64; height: auto; border: round $primary; background: $surface; padding: 1 2; }
#ask Horizontal { height: 3; align: right middle; margin-top: 1; } #ask Button { margin-left: 2; }
ProgressBar { margin: 0 2; width: 1fr; } ProgressBar Bar { width: 1fr; }
"""


def size(n: float) -> str:
    return "%.0f GB" % (n / 1e9) if n >= 1e10 else "%.1f GB" % (n / 1e9) if n >= 1e9 else "%.0f MB" % (n / 1e6)


def bar(part: float, width: int, color: str = MAPLE) -> Text:
    n = round(max(0.0, min(1.0, part)) * width)
    return Text("━" * n, color) + Text("━" * (width - n), "#30353a")


def spark(values, width: int) -> Text:
    v = list(values)[-width:]
    top = max(v, default=0) or 1
    return Text("".join(" ▁▂▃▄▅▆▇█"[min(8, max(1 if x else 0, round(8 * x / top)))] for x in v), MAPLE)


def clock(seconds: float) -> str:
    s = int(seconds)
    return "%d s" % s if s < 60 else "%d min %02d s" % (s // 60, s % 60) if s < 3600 else "%d h %02d min" % (s // 3600, s // 60 % 60)


class Ask(ModalScreen):
    """A yes/no question."""
    BINDINGS = [Binding("escape", "answer(False)", "No"), Binding("y", "answer(True)", "Yes"), Binding("n", "answer(False)", "No", show=False),
                Binding("left", "app.focus_previous", show=False), Binding("right", "app.focus_next", show=False)]

    def __init__(self, question: str, yes: str):
        super().__init__()
        self.question, self.yes = question, yes

    def compose(self) -> ComposeResult:
        with Vertical(id="ask"):
            yield Static(self.question)
            with Horizontal():
                yield Button(self.yes, id="yes", variant="error")
                yield Button("No", id="no")

    def on_mount(self):
        self.query_one("#no").focus()

    @on(Button.Pressed)
    def pressed(self, e: Button.Pressed):
        e.stop()
        self.dismiss(e.button.id == "yes")

    def action_answer(self, yes: bool):
        self.dismiss(yes)


class Choice(RadioButton):
    """A radio button whose mark shows the choice without color too."""
    BUTTON_INNER = property(lambda self: "●" if self.value else "○")


class Cards(SelectionList):
    """The list of cards; a card that is not chosen has an empty box, not only another color."""
    def render_line(self, y: int) -> Strip:
        line, i = super().render_line(y), self.scroll_offset.y + y
        if i >= self.option_count or self.get_option_at_index(i).value in self.selected:
            return line
        return Strip([Segment(" ", x.style) if n == 1 else x for n, x in enumerate(line)])


class Page(Screen):
    def from_thread(self, change, *args, **kw):
        """Change this screen from a thread, unless the user has left it: its widgets are gone then."""
        self.app.call_from_thread(lambda: change(*args, **kw) if self in self.app.screen_stack else None)


class Setup(Page):
    BINDINGS = [Binding("ctrl+s", "start", "Start", priority=True), Binding("f5", "look", "Look again"), Binding("ctrl+r", "suggest", "Suggested settings"),
                Binding("escape", "back", "Back to the running Tridem"), Binding("ctrl+q", "app.quit", "Quit", priority=True)]

    def __init__(self, back=None):
        super().__init__()
        self.back, self.image = back, 0                             # back: makes the screen this one was opened from; image: the disk space it still needs
        self.machine, self.plan, self.filling = pc.Machine(), plans.load() or plans.Plan(model=plans.MODELS[0].key), True
        self.fresh, self.suggested = plans.load() is None, None

    def compose(self) -> ComposeResult:
        yield Static(Text("TRIDEM", "bold " + MAPLE), id="top")
        with VerticalScroll(id="form"):
            yield Static("Looking at this computer…", id="pc", classes="box")
            with Vertical(classes="box", id="cardbox"):
                yield Label("Cards", classes="title")
                yield Cards(id="cards")
            with Vertical(classes="box"):
                yield Label("Model file", classes="title", id="modeltitle")
                with RadioSet(id="model"):
                    for m in plans.MODELS:
                        yield Choice(m.title, id=m.key)
            with Vertical(classes="box", id="settings"):
                yield Label("Settings", classes="title")
                yield from self.row("Chats at once", Select([(str(n), n) for n in (1, 2, 4, 8, 16)], value=2, id="chats", allow_blank=False, compact=True), "chats")
                yield from self.row("Context", Select([("262,144 tokens", 262144), ("131,072 tokens", 131072), ("65,536 tokens", 65536), ("32,768 tokens", 32768)], value=262144, id="context", allow_blank=False, compact=True), "context")
                yield from self.row("Chats use", Select([("one context each", False), ("one context together", True)], value=False, id="share", allow_blank=False, compact=True), "share")
                yield from self.row("Pictures", Select([("yes", True), ("no", False)], value=True, id="pictures", allow_blank=False, compact=True), "pictures")
                yield from self.row("Thinking", Select([("low", "low"), ("high", "high"), ("max", "max")], value="high", id="effort", allow_blank=False, compact=True), "effort")
                yield from self.row("RAM for paused chats", Select([("none", 0), ("4 GB", 4), ("8 GB", 8), ("16 GB", 16)], value=0, id="park", allow_blank=False, compact=True), "park")
                yield from self.row("Reachable from", Select([("this computer only", "own"), ("my network, with a key", "key"), ("my network, without a key", "open")], value="own", id="network", allow_blank=False, compact=True), "network")
                yield from self.row("Port", Input("8080", id="port", type="integer", max_length=5, compact=True), "port")
                yield from self.row("Model folder", Input("", id="folder", compact=True), "folder")
        with Horizontal(id="foot"):
            yield Static("", id="need")
            yield Button("Start", id="start", variant="primary")
        yield Footer()

    HINTS = {"chats": "more requests wait in line", "context": "how long one chat can get", "share": "together saves RAM",
             "pictures": "lets requests carry pictures", "effort": "when a request does not say", "park": "they continue without being read again",
             "network": "", "port": "of the chat page and the API", "folder": "missing files are downloaded here"}

    def row(self, label: str, widget, hint: str):
        with Horizontal(classes="row"):
            yield Label(label)
            yield widget
            yield Label(self.HINTS[hint], classes="hint", id="hint-" + hint)

    def on_mount(self):
        self.action_look()

    @work(thread=True, exclusive=True)
    def action_look(self):
        m = pc.look()
        self.image = runner.FINISHED_SPACE if m.docker.state == "ok" and runner.image_state() != "ready" else 0     # (Start looks whether it has to be built)
        self.from_thread(self.seen, m)

    def check_action(self, action: str, parameters):
        return action != "back" or self.back is not None

    def action_back(self):
        self.app.switch_screen(self.back())

    def seen(self, m: pc.Machine):
        self.machine = m
        usable = [c.index for c in m.cards if not c.problem]
        if self.fresh or self.suggested == self.plan.__dict__:       # first look, or nothing changed since: Docker may have more memory now
            plans.suggest(m, self.plan)
            self.fresh = False
            self.suggested = {**self.plan.__dict__, "cards": list(self.plan.cards)}
        self.plan.cards = [i for i in self.plan.cards if i in [c.index for c in m.cards]] or usable[:4]
        d = m.docker
        docker = Text("Docker ready", GOOD) if d.state == "ok" and d.cards else Text(d.detail, BAD)
        t = Text.assemble((m.cpu or "CPU unknown", "bold"), (" · %d cores" % m.cores, DIM), ("" if m.avx2 else " · no AVX2: Tridem cannot run here", BAD),
                          " · ", ("%.0f GB RAM" % (m.memory / GIB), "bold"), (" (%.0f free)" % (m.free / GIB), DIM), " · ", docker)
        if pc.WINDOWS and d.state == "ok" and d.memory / GIB < m.docker_share - 2:
            t.append("\nDocker may use only %.0f of %.0f GB. To give it %d: write these two lines into the file %%USERPROFILE%%\\.wslconfig,\n  [wsl2]\n  memory=%dGB\nthen run  wsl --shutdown  and start Docker Desktop again."
                     % (d.memory / GIB, m.memory / GIB, m.docker_share, m.docker_share), WARN)
        self.query_one("#pc", Static).update(t)
        self.fill()

    def fill(self):
        """Plan -> widgets."""
        self.filling, p = True, self.plan
        s = self.query_one("#cards", SelectionList)
        s.clear_options()
        for c in self.machine.cards:
            note = c.problem or ("%.1f GB in use%s" % (c.used / GIB, " while Tridem runs" if self.machine.own else " by another program") if c.used > 1.5 * GIB else "")
            s.add_option((Text.assemble(("%d  %s" % (c.index, c.name), "bold"), ("  %.0f GB  %s  " % (c.total / GIB, c.link), DIM), (note, WARN)), c.index, c.index in p.cards))
        if not self.machine.cards:
            self.query_one("#cardbox Label", Label).update("Cards: no NVIDIA card found (is the driver installed?)")
        self.query_one("#" + p.model, RadioButton).value = True
        for name, v in (("chats", p.chats), ("context", p.context), ("effort", p.effort), ("park", p.park_gib), ("network", "own" if not p.network else "key" if p.locked else "open"), ("share", p.share_context), ("pictures", p.pictures)):
            w = self.query_one("#" + name, Select)
            try:
                w.value = v
            except Exception:                                     # a value typed into the file by hand: keep the widget's
                pass
        self.query_one("#port", Input).value, self.query_one("#folder", Input).value = str(p.port), p.folder
        self.call_after_refresh(self.filled)

    def filled(self):
        self.filling = False
        self.refresh_need()

    @on(SelectionList.SelectedChanged)
    @on(RadioSet.Changed)
    @on(Select.Changed)
    @on(Input.Changed)
    def changed(self):
        """Widgets -> plan."""
        if self.filling:
            return
        p = self.plan
        p.cards = sorted(self.query_one("#cards", SelectionList).selected)
        chosen = self.query_one("#model", RadioSet).pressed_button
        p.model = chosen.id if chosen else p.model
        p.chats, p.context, p.effort, p.park_gib, reach, p.share_context, p.pictures = (
            self.query_one("#" + n, Select).value for n in ("chats", "context", "effort", "park", "network", "share", "pictures"))
        p.network, p.no_key = reach != "own", reach == "open"
        port, folder = self.query_one("#port", Input).value, self.query_one("#folder", Input).value.strip()
        p.port, p.folder = int(port) if port.isdigit() else 0, folder
        self.refresh_need()

    def problems(self) -> list:
        p, m, out = self.plan, self.machine, []
        if m.docker.state != "ok" or not m.docker.cards:
            out.append(m.docker.detail)
        if not m.avx2:
            out.append("this CPU has no AVX2")
        if not 1 <= len(p.cards) <= 4:
            out.append("choose one to four cards")
        if p.crowded(m):
            out.append("cards below 12 GB: these have room for {:,} tokens for all chats together, choose less context, fewer chats or one shared context".format(p.room(m)))
        if p.pictures and p.chats < 2:
            out.append("pictures need 2 chats or more")
        if not 1024 <= p.port <= 65535:
            out.append("the port must be between 1024 and 65535")
        if not p.folder:
            out.append("choose a model folder")
        else:
            out += runner.no_space(pc.Path(p.folder).expanduser(), p.missing(m), self.image)
        return out

    def refresh_need(self):
        p, m = self.plan, self.machine
        n = min(max(len(p.cards), 1), 3)
        self.query_one("#modeltitle", Label).update(Text.assemble("Model file", ("   speeds as measured on %s" % ("one RTX 3060" if n == 1 else "%d RTX 3060s" % n), "not bold " + DIM)))
        for f in plans.MODELS:                                     # each file's line, for the settings as they are
            q = plans.Plan(**{**p.__dict__, "model": f.key})
            v = q.verdict(m)
            self.query_one("#" + f.key, RadioButton).label = Text.assemble(
                (f.title, "bold"), ("  %s  " % size(f.size), DIM), ("needs ~%s GB RAM" % q.shown(m), ""), "  ", (v, {"fits": GOOD, "tight": WARN}.get(v, BAD)),
                ("%s  %s" % ("  ~%d tokens/s" % f.speed[n] if n in f.speed else "", f.note), DIM))
        self.query_one("#hint-network", Label).update(Text("everyone in it can use Tridem", WARN) if p.network and p.no_key else "the app makes the key and shows it" if p.network else "")
        missing, bad, v = p.missing(m) if p.folder else [], self.problems(), p.verdict(m)
        t = Text.assemble(("About %s GB of RAM" % p.shown(m), "bold"), (" of %d GB it can have now: " % (m.usable / GIB), DIM), (v, {"fits": GOOD, "tight": WARN}.get(v, BAD)))
        t.append("\n" + ("Downloads %s first" % size(sum(x.size for x in missing)) if missing else "Model files are here"), DIM)
        t.append("\n" + bad[0] if bad else "", BAD)
        self.query_one("#need", Static).update(t)
        self.query_one("#start", Button).disabled = bool(bad)

    def action_suggest(self):
        plans.suggest(self.machine, self.plan)
        self.fill()

    @on(Button.Pressed, "#start")
    def action_start(self):
        if self.query_one("#start", Button).disabled:
            return
        if self.plan.verdict(self.machine) == "too big":
            self.app.push_screen(Ask("This needs about %s GB of RAM and Tridem can have %d. It will probably be stopped while it loads. Start anyway?" %
                                     (self.plan.shown(self.machine), self.machine.usable / GIB), "Start anyway"), lambda yes: self.go() if yes else None)
        else:
            self.go()

    def go(self):
        if self.plan.locked and not self.plan.key:
            self.plan.key = plans.new_key()
        plans.save(self.plan)
        self.app.switch_screen(Prepare(self.plan, self.machine))


class Prepare(Page):
    """Image, files, start: one after another, with the output of what runs now."""
    BINDINGS = [Binding("escape", "back", "Back"), Binding("ctrl+q", "app.quit", "Quit", priority=True)]

    def __init__(self, plan, machine):
        super().__init__()
        self.plan, self.machine, self.stopping = plan, machine, threading.Event()

    def compose(self) -> ComposeResult:
        yield Static(Text.assemble(("TRIDEM", "bold " + MAPLE), ("  getting ready", DIM)), id="top")
        yield Static("", id="step", classes="box")
        yield ProgressBar(total=1, show_eta=True, id="bar")
        yield RichLog(id="log", wrap=True, max_lines=2000)
        yield Footer()

    def on_mount(self):
        self.query_one("#bar").display = False
        self.work()

    def say(self, text: str):
        self.from_thread(lambda: self.query_one("#log", RichLog).write(Text(text)))

    def step(self, text: str, total: int = 0):
        def show():
            self.query_one("#step", Static).update(Text(text, "bold"))
            b = self.query_one("#bar", ProgressBar)
            b.display = bool(total)
            if total:
                b.update(total=total, progress=0)
        self.from_thread(show)
        self.say(text)

    @work(thread=True, exclusive=True)
    def work(self):
        try:
            image = runner.image_state()
            missing = self.plan.missing(self.machine)
            folder = pc.Path(self.plan.folder).expanduser()
            finished = image != "ready" and runner.finished_image()
            for problem in runner.no_space(folder, missing, 0 if image == "ready" else runner.FINISHED_SPACE if finished else runner.IMAGE_SPACE):       # (before anything long starts)
                raise runner.Failed(problem)
            if finished:
                self.step("Downloading the Tridem image (0.9 GB)")
                runner.download(finished, self.say, self.stopping)
            elif image != "ready":
                self.step("Building the Tridem image, because there is no finished one for this version (10 to 15 minutes, a 5 GB download, 18 GB on the disk)")
                runner.build(self.say, self.stopping)
            for i, part in enumerate(missing):
                name = part.path.rsplit("/", 1)[-1]
                self.step("Downloading %s (%d of %d, %s)" % (name, i + 1, len(missing), size(part.size)), part.size)
                last = [0.0]

                def progress(n):
                    if time.monotonic() - last[0] > 0.3 or n == part.size:
                        last[0] = time.monotonic()
                        self.from_thread(lambda: self.query_one("#bar", ProgressBar).update(progress=n))
                runner.fetch(part, folder, progress, self.stopping, lambda: self.step("Checking the download: %s (%d of %d)" % (name, i + 1, len(missing)), part.size))
            self.step("Starting")
            runner.start(self.plan, self.machine)
            self.app.call_from_thread(self.app.switch_screen, Monitor(runner.Server(self.plan.url, self.plan.key if self.plan.locked else ""), True, self.plan))
        except (runner.Failed, OSError) as e:
            if not self.stopping.is_set():
                self.step("It did not work: %s" % e)
                self.from_thread(lambda: self.query_one("#top", Static).update(Text.assemble(("TRIDEM", "bold " + MAPLE), ("  did not start", BAD))))

    def action_back(self):
        self.stopping.set()
        self.app.switch_screen(Setup())


class Monitor(Page):
    BINDINGS = [Binding("l", "log", "Log"), Binding("k", "key", "Show or hide key"), Binding("s", "stop", "Stop Tridem"),
                Binding("e", "setup", "Settings"), Binding("q", "app.quit", "Quit (Tridem keeps running)"), Binding("ctrl+q", "app.quit", show=False, priority=True)]

    def __init__(self, server, ours: bool, plan=None):
        super().__init__()
        self.server, self.ours, self.plan = server, ours, plan        # ours: the container on this computer
        self.speeds, self.show_key, self.note, self.gone = deque([0.0] * 60, 60), False, "", 0

    def compose(self) -> ComposeResult:
        yield Static("", id="top")
        with Horizontal(id="tiles"):
            for n in ("writing", "reading", "chats", "ram"):
                yield Static("", id=n, classes="tile")
        with VerticalScroll(id="body"):
            yield Static("", id="gpus", classes="box")
            yield Static("", id="running", classes="box")
            yield Static("", id="lifetime", classes="box")
            yield Static("", id="recent", classes="box")
        yield RichLog(id="log", wrap=True, max_lines=500)
        yield Footer()

    def on_mount(self):
        self.log_box = self.query_one("#log")
        self.log_box.display = False
        for n, t in (("writing", "Writing"), ("reading", "Reading"), ("chats", "Chats"), ("ram", "RAM"), ("gpus", "Cards"), ("running", "Now"), ("lifetime", "Lifetime tokens"), ("recent", "Recent requests")):
            self.query_one("#" + n).border_title = t
        self.poll()

    def check_action(self, action: str, parameters):
        if action in ("stop", "log", "setup") and not self.ours or action == "key" and not self.server.key:
            return False                                            # (nothing to stop or show)
        return True

    @work(thread=True, exclusive=True, group="poll")
    def poll(self):
        """Once a second: the server's numbers, and the container's log while it loads or when it is shown."""
        while self.is_attached or not self.is_mounted:
            s, lines, box = self.server.status(), [], ""
            if self.ours and (s["state"] != "ready" or self.log_box.display):
                box = runner.container()
                lines = runner.log(120) if box else []
            try:
                self.from_thread(self.show, s, lines, box)
            except Exception:
                if self.is_attached and self.app.is_running:
                    raise                                           # (never go quiet with old numbers on the screen)
                return                                              # the app is closing
            time.sleep(1)

    def show(self, s: dict, lines: list, box: str):
        state, ready = s["state"], s["state"] == "ready"
        color = GOOD if ready else WARN if state in ("starting", "unreachable") and self.ours and box in ("running", "created", "") else BAD
        words = {"starting": ("loading the model, about four minutes (%s)" if pc.WINDOWS else "loading the model, one to two minutes from an SSD (%s)") % clock(s.get("seconds", 0)), "failed": s.get("why") or "the engine gave up, see the log",
                 "down": "the engine stopped and starts again", "refused": s.get("why", "")}.get(state, state)
        if state == "unreachable":
            self.gone += 1
            words = "starting" if self.ours and box == "running" else "Tridem is not running%s" % (" (it ended, see the log)" if box == "exited" else "") if self.ours else "no answer: " + s.get("why", "")
            color = WARN if self.ours and box == "running" else BAD
        top = Text.assemble(("TRIDEM", "bold " + MAPLE), "  ", ("● ", color), (words, color), ("  " + s["file"].replace(".gguf", "").replace("-00001-of-00002", "") if s.get("file") else "", DIM))
        top.append("\nChat page       ", DIM).append(self.server.url, "bold")
        top.append("\nOpenAI address  ", DIM).append(self.server.url + "/v1", "bold")
        top.append("   model  ", DIM).append(s.get("model", "mistral-5-nano"), "bold")
        if self.server.key:
            top.append("   key  ", DIM).append(self.server.key if self.show_key else "hidden, press k", "bold" if self.show_key else DIM)
        if self.ours and self.plan and self.plan.network:
            there = "http://%s:%d" % (runner.network_address() or "ADDRESS-OF-THIS-COMPUTER", self.plan.port)
            top.append("\nOther computers ", DIM).append(there, "bold").append("  and  ", DIM).append(there + "/v1", "bold").append("   with the key" if self.plan.locked else "   no key needed", DIM)
        if self.note:
            top.append("\n" + self.note, GOOD)
        self.query_one("#top", Static).update(top)
        log = self.query_one("#log", RichLog)
        if not ready and self.ours and not log.display and not self.gone > 3600:
            log.display = True
            self.auto_log = True
        elif ready and getattr(self, "auto_log", False):
            log.display = self.auto_log = False
        if log.display and lines:
            log.clear()
            for line in lines:
                log.write(Text(line[:2000], BAD if "ERR" in line or "error" in line.lower() else DIM))
        self.numbers(s if "cards" in s else {})

    def numbers(self, s: dict):
        tile = lambda n, big, small, extra=Text(""): self.query_one("#" + n, Static).update(Text.assemble((big, "bold"), ("\n" + small, DIM), "\n", extra))
        w, recent, running = s.get("writing_per_second", 0.0), s.get("recent", []), s.get("running", [])
        self.speeds.append(w)
        width = max(8, self.query_one("#writing").content_size.width)
        last = next((r for r in recent if r.get("written_per_second")), {})
        tile("writing", "%.0f tokens/s" % w if w else "idle" if s else "–", "last answer %.1f" % last["written_per_second"] if last else "no answer yet", spark(self.speeds, width))
        reading = [r for r in running if r["phase"] == "reading"]
        read_last = next((r for r in recent if r.get("read_per_second") and r["prompt"] - r.get("cached", 0) >= 1000), {})
        tile("reading", "%s tokens/s" % format(round(sum(r["read_per_second"] for r in reading)), ",") if reading else "idle" if s else "–",
             "last long prompt %s" % format(round(read_last["read_per_second"]), ",") if read_last else "no long prompt yet")
        waiting = max(0, len(running) - s.get("slots", 0))
        tile("chats", "%d of %d" % (len(running) - waiting, s.get("slots", 0)) if s else "–", "%s tokens %s\n%d waiting" % (format(s.get("context", 0), ","), "together" if s.get("share_context") else "each", waiting) if s else "")
        m = s.get("memory") or {}
        if m.get("total"):
            used, total = (m["used"] or 0) / GIB, m["total"] / GIB
            tile("ram", "%.1f GB" % used if m["used"] else "%.0f GB in use" % (total - m["available"] / GIB), "of %.0f GB%s" % (total, "" if s.get("cpu") is None else " · CPU %.0f %%" % s["cpu"]), bar(1 - m["available"] / m["total"], width))
        else:
            tile("ram", "–", "")
        g = Table.grid(padding=(0, 2))
        for c in s.get("cards", []):
            busy, gib = c["load"] or 0, c["memory_total"] / GIB
            g.add_row(Text("%d  %s" % (c["index"], c["name"].replace("NVIDIA GeForce ", "")), "bold"), bar(c["memory_used"] / c["memory_total"], 14, "#6ea8fe"), Text("%.1f / %.0f GB" % (c["memory_used"] / GIB, gib), DIM),
                      bar(busy / 100, 14), Text("%d %%" % busy, DIM), Text("%s °C" % c["temperature"], WARN if (c["temperature"] or 0) >= 80 else DIM), Text("%.0f W" % c["power"] if c["power"] else "", DIM))
        self.query_one("#gpus", Static).update(g if s.get("cards") else Text("no card information yet", DIM))
        g = Table.grid(padding=(0, 2))
        for r in running[:8]:
            part = r["read"] / r["prompt"] if r["phase"] == "reading" and r["prompt"] else 0
            g.add_row(Text("chat %d" % r["id"], "bold"), Text(r["phase"], MAPLE), bar(part, 20) if r["phase"] == "reading" else Text(""),
                      Text("%s of %s tokens" % (format(r["read"], ","), format(r["prompt"], ",")) if r["phase"] == "reading" else "%s tokens" % format(r["written"], ",") if r["written"] else "", DIM), Text(clock(r["seconds"]), DIM))
        self.query_one("#running", Static).update(g if running else Text("nothing running", DIM))
        t, line = s.get("lifetime"), Text("none yet", DIM)
        if t:
            line = Text()
            for name, n in (("input", t["prompt"] - t["cached"]), ("cached input", t["cached"]), ("output", t["written"])):
                line.append(name + " ", DIM).append(format(n, ",") + "    ", "bold")
            line.append(time.strftime("since %d %b %Y", time.localtime(t["since"])), DIM)
        self.query_one("#lifetime", Static).update(line)
        g = Table.grid(padding=(0, 3))
        if recent:
            g.add_row(*(Text(x, DIM) for x in ("time", "prompt", "reused", "read/s", "answer", "written/s", "took", "end")))
        for r in recent[:10]:
            f = lambda k, p="%s": p % format(round(r[k]), ",") if r.get(k) is not None else "–"
            g.add_row(time.strftime("%H:%M:%S", time.localtime(r["time"])), f("prompt"), f("cached"), f("read_per_second"), f("written"), Text("%.1f" % r["written_per_second"] if r.get("written_per_second") else "–", "bold"),
                      clock(r.get("seconds", 0)), Text({"stop": "done", "tool_calls": "tool call", "length": "limit", "left": "client left"}.get(r["end"], r["end"]), BAD if r["end"] == "error" else DIM))
        self.query_one("#recent", Static).update(g if recent else Text("none yet", DIM))

    def action_log(self):
        log = self.query_one("#log")
        log.display, self.auto_log = not log.display, False

    def action_key(self):
        self.show_key = not self.show_key

    def action_stop(self):
        self.app.push_screen(Ask("Stop Tridem? Answers in progress end.", "Stop"), lambda yes: self.end() if yes else None)

    def action_setup(self):
        self.app.push_screen(Ask("Change the settings? Tridem keeps running until you press Start there; then answers in progress end.", "Settings"), lambda yes: self.app.switch_screen(Setup(lambda: Monitor(self.server, self.ours, self.plan))) if yes else None)

    @work(thread=True, group="stop")
    def end(self):
        self.note = "Stopping…"
        try:
            runner.stop()
        except runner.Failed as e:
            self.note = "Could not stop: %s" % e
            return
        self.app.call_from_thread(self.app.switch_screen, Setup())


class Tridem(App):
    CSS, TITLE, ENABLE_COMMAND_PALETTE = CSS, "Tridem", False

    def __init__(self, connect=None):
        super().__init__()
        self.connect = connect

    def on_mount(self):
        self.register_theme(THEME)
        self.theme = "tridem"
        if self.connect:
            return self.push_screen(Monitor(self.connect, False))
        here = runner.container_address() if runner.container() == "running" else ""
        if here:
            p = plans.load() or plans.Plan(model=plans.MODELS[0].key)
            return self.push_screen(Monitor(runner.Server(here, p.key if p.locked else ""), True, p))
        self.push_screen(Setup())
