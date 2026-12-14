"""Local serial evidence; logging failures must never prevent a stop command."""
from collections import deque
from datetime import datetime, timezone
import json
from pathlib import Path
import threading


class DiagnosticLog:
    def __init__(self, directory=None):
        self.events = deque(maxlen=1000)
        self.lock = threading.Lock()
        self.last_error = ""
        self.write_error = ""
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        self.path = Path(directory) / f"serial-{stamp}.jsonl" if directory is not None else None

    def record(self, event, **details):
        entry = {"time": datetime.now(timezone.utc).isoformat(), "event": event, **details}
        with self.lock:
            self.events.append(entry)
            if event == "ERROR":
                self.last_error = str(details.get("message", "Unknown error"))
            if self.path is not None:
                try:
                    self.path.parent.mkdir(parents=True, exist_ok=True)
                    with self.path.open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
                except OSError as error:
                    self.write_error = str(error)

    def report(self):
        with self.lock:
            header = f"Log: {self.path or 'in memory only'}\nLast error: {self.last_error or 'none'}\n"
            if self.write_error:
                header += f"Could not save log: {self.write_error}\n"
            return header + "\n" + "\n".join(json.dumps(item, ensure_ascii=False) for item in self.events)
