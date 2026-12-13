"""The log of a session: every message between the agents, every tool call, every LLM call.

logs/<date_time>/events.jsonl     start messages, reports, questions, tool calls
logs/<date_time>/llm_calls.jsonl  every LLM call: agent, messages sent, answer, duration
"""
# [PDF 2.2] "Keep a log of all start messages and reports" -> events.jsonl
#   kind: user (kullanıcı mesajı), question/answer (ana ajan <-> kullanıcı), start (ana ajan -> görev ajanı),
#         tool (araç çağrısı), report (görev ajanı -> ana ajan), refused (program kuralı), final (son cevap)
# [PDF 2.6] "Record every LLM call (agent, message sent, answer received, duration)" -> llm_calls.jsonl
# [PDF 4] "Number of LLM calls and time spent by the main agent and by each task agent" -> summary()
import json
import threading
import time
from collections import defaultdict
from datetime import datetime

from .config import ROOT


class RunLog:
    def __init__(self, folder=None):
        self.dir = folder or ROOT / "logs" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        self.events: list[dict] = []
        self.llm_calls: list[dict] = []
        self._lock = threading.Lock()

    def _write(self, entries: list, filename: str, entry: dict):
        with self._lock:
            entries.append(entry)
            self.dir.mkdir(parents=True, exist_ok=True)
            with open(self.dir / filename, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")

    def event(self, kind: str, sender: str, receiver: str, text: str, **extra):
        self._write(self.events, "events.jsonl", {
            "time": datetime.now().isoformat(timespec="seconds"), "kind": kind,
            "from": sender, "to": receiver, "text": text, **extra})

    def llm_call(self, **entry):
        self._write(self.llm_calls, "llm_calls.jsonl",
                    {"time": datetime.now().isoformat(timespec="seconds"), **entry})

    def summary(self) -> list[dict]:
        """Number of LLM calls, LLM time, tool time and tokens of every agent."""
        rows = defaultdict(lambda: {"llm_calls": 0, "llm_seconds": 0.0, "tool_calls": 0, "tool_seconds": 0.0,
                                    "input_tokens": 0, "output_tokens": 0})
        for c in list(self.llm_calls):
            r = rows[c["agent"]]
            r["llm_calls"] += 1
            r["llm_seconds"] += c["seconds"]
            r["input_tokens"] += c["input_tokens"]
            r["output_tokens"] += c["output_tokens"]
        for e in list(self.events):
            if e["kind"] == "tool":
                rows[e["from"]]["tool_calls"] += 1
                rows[e["from"]]["tool_seconds"] += e["seconds"]
        return [{"agent": a, **{k: round(v, 2) for k, v in r.items()}} for a, r in rows.items()]


class Timer:
    """with Timer() as t: ...   t.seconds is the time since the start of the block."""

    def __enter__(self):
        self._start = time.perf_counter()
        return self

    def __exit__(self, *_):
        pass

    @property
    def seconds(self) -> float:
        return round(time.perf_counter() - self._start, 2)
