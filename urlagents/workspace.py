"""Shared workspace: the folder through which the agents exchange data.

Data tables are Parquet files; state.json holds what each step reported. Agents only ever
see file names and the small "facts" dictionaries stored here, never the data itself.
"""
import json
import threading
from pathlib import Path

import pandas as pd

from .config import ROOT

# The order of the workflow. The position in this list is the number of the agent.
STEPS = ["data_transformation", "data_filtering", "feature_extraction",
         "outlier_detection", "algorithm_execution", "evaluation"]


class Workspace:
    def __init__(self, folder: str | Path):
        self.dir = Path(folder) if Path(folder).is_absolute() else ROOT / folder
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "models").mkdir(exist_ok=True)
        self._lock = threading.RLock()
        self.state = self._read_state()

    # ---- files -----------------------------------------------------------
    def path(self, name: str) -> Path:
        return self.dir / name

    def save(self, df: pd.DataFrame, name: str) -> str:
        df.to_parquet(self.path(name), index=False)
        return name

    def load(self, name: str, columns: list[str] | None = None) -> pd.DataFrame:
        if not self.path(name).exists():
            raise FileNotFoundError(f"{name} is not in the workspace. Run the tool or task that creates it first.")
        return pd.read_parquet(self.path(name), columns=columns)

    def save_json(self, obj, name: str) -> str:
        self.path(name).write_text(json.dumps(obj, indent=2), encoding="utf-8")
        return name

    def load_json(self, name: str):
        p = self.path(name)
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    # ---- state -----------------------------------------------------------
    def _read_state(self) -> dict:
        return self.load_json("state.json") or self._empty_state()

    @staticmethod
    def _empty_state() -> dict:
        return {"status": {s: "pending" for s in STEPS}, "facts": {s: {} for s in STEPS},
                "seconds": {}, "plan_approved": False, "outlier_decision": None}

    def reset(self):
        """Start of a new full run: delete the files of the old run, so that no agent can use them by mistake."""
        with self._lock:
            for file in [*self.dir.glob("[1-6]_*"), *self.dir.glob("models/*.joblib")]:
                file.unlink()
            self.state = self._empty_state()
            self.write_state()

    def write_state(self):
        with self._lock:
            self.save_json(self.state, "state.json")

    def record(self, step: str, tool: str, facts: dict) -> dict:
        """Store the result of a tool. Everything computed later in the workflow is now out of date."""
        with self._lock:
            self.state["facts"][step][tool] = facts
            for later in STEPS[STEPS.index(step) + 1:]:
                if self.state["status"][later] == "done":
                    self.state["status"][later] = "stale"
            self.write_state()
        return facts

    def forget(self, step: str):
        """Drop the results of one step; later results are out of date."""
        if self.state["status"][step] != "pending":
            self.state["facts"][step], self.state["status"][step] = {}, "pending"
            if step == "outlier_detection":
                self.state["outlier_decision"] = None
            for later in STEPS[STEPS.index(step) + 1:]:
                if self.state["status"][later] == "done":
                    self.state["status"][later] = "stale"
            self.write_state()

    def set_status(self, step: str, status: str):
        with self._lock:
            self.state["status"][step] = status
            self.write_state()

    def facts(self, step: str) -> dict:
        return self.state["facts"][step]

    def train_file(self) -> str:
        """Training table for the algorithms: agent 4's output, or agent 3's when agent 4 is off."""
        return "4_train.parquet" if self.state["status"]["outlier_detection"] == "done" else "3_train.parquet"
