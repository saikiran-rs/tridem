"""Token counts that outlive a restart, in one small file: numbers only."""
import json
import os
import sys
import threading
import time
from pathlib import Path

KEYS = ("requests", "prompt", "cached", "written")         # prompt includes the cached ones


class Lifetime:
    """Without a file, or with one that cannot be written, it counts from this start."""
    def __init__(self, path: str = None):
        self.path, self.data, self._lock = Path(path) if path else None, {"since": int(time.time()), **dict.fromkeys(KEYS, 0)}, threading.Lock()
        if self.path:
            try:
                kept = json.loads(self.path.read_text())
                self.data = {k: self._whole(kept[k]) for k in self.data}
            except FileNotFoundError:
                pass
            except (OSError, ValueError, KeyError, TypeError) as e:
                self._say("cannot read %s (%s): counting from zero" % (self.path, e))
            self._save()

    @staticmethod
    def _whole(v) -> int:
        if type(v) is not int or v < 0:
            raise ValueError("%r is not a count" % (v,))
        return v

    @staticmethod
    def _say(text: str):
        print("tridem: lifetime tokens: " + text, file=sys.stderr, flush=True)

    def add(self, **counts):
        with self._lock:
            for k, n in counts.items():
                self.data[k] += n
            self._save()

    def read(self) -> dict:
        with self._lock:
            return dict(self.data)

    def _save(self):
        """A new file in place of the old one, so that a crash leaves one of the two whole."""
        if not self.path:
            return
        new = self.path.with_name(self.path.name + ".new")
        try:
            with open(new, "w") as f:
                json.dump(self.data, f)
                f.flush()
                os.fsync(f.fileno())
            os.replace(new, self.path)
        except OSError as e:
            self._say("cannot write %s (%s): they end with this run" % (self.path, e.strerror))
            self.path = None
