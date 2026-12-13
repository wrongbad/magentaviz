"""Settings that carry over between app launches."""

from contextlib import suppress
from fcntl import LOCK_EX, flock
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def read_settings(path):
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


class Preferences:
    def __init__(self):
        root = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
        self.path = root / "magentaviz" / "settings.json"
        self.values = read_settings(self.path)

    def save(self, changes):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.with_suffix(".lock").open("a") as lock:
            flock(lock, LOCK_EX)
            values = {**read_settings(self.path), **changes}
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.path.parent, delete=False) as file:
                staging = Path(file.name)
                try:
                    json.dump(values, file)
                    file.flush()
                    staging.replace(self.path)
                finally:
                    with suppress(FileNotFoundError):
                        staging.unlink()
            self.values = values
