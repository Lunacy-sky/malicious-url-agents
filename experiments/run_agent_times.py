"""Time and LLM calls of every agent for different dataset sizes. Runs the real agents with the LLM.

    python experiments/run_agent_times.py 10 50 100

All questions of the main agent are answered with yes. Writes experiments/results/agent_times.csv.
"""
# [PDF 4] "Execution time of each task agent ... for different dataset sizes (10%, 50%, 100%)" ve
#   "Number of LLM calls and time spent by the main agent and by each task agent" -> agent_times.csv
# [TR] Gerçek ajanlar ve gerçek LLM ile çalışır (Ollama açık olmalı); tüm onay sorularına "Yes." cevabı verilir.
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from urlagents.config import load_config
from urlagents.session import Session
from urlagents.workspace import STEPS, Workspace


def run(percent: float) -> list[dict]:
    session = Session(load_config(), Workspace("experiments/workspace_agents"))
    session.ws.reset()
    start = time.perf_counter()
    session.submit(f"Run the analysis on {percent:g}% of the data and compare the three algorithms.")
    while session.running:
        if session.question:
            session.question = None
            session.answer("Yes.")
        time.sleep(0.1)
    total = time.perf_counter() - start
    status = session.ws.state["status"]
    used = session.ws.facts("data_transformation").get("load_csv", {}).get("sample_percent")
    print(f"{percent}%: {total:.0f} s, {status}, log: {session.log.dir.name}", flush=True)
    if used != percent or any(v != "done" for v in status.values()):
        raise SystemExit("The run is incomplete or used another share of the data; see the log.")
    rows = []
    for row in session.log.summary():
        # Wall time of a task agent = from start message to report, summed over its starts
        wall = sum(e["seconds"] for e in session.log.events if e["kind"] == "report" and e["from"] == row["agent"])
        rows.append({"percent": percent, "agent": row["agent"], "starts": sum(
            e["kind"] == "start" and e["to"] == row["agent"] for e in session.log.events),
            "total_seconds": round(wall if row["agent"] != "main_agent" else row["llm_seconds"], 1),
            **{k: row[k] for k in ("llm_calls", "llm_seconds", "tool_calls", "tool_seconds",
                                   "input_tokens", "output_tokens")}})
    order = ["main_agent"] + [f"{s}_agent" for s in STEPS]
    rows.sort(key=lambda r: order.index(r["agent"]))
    rows.append({"percent": percent, "agent": "whole run", "total_seconds": round(total, 1),
                 **{k: round(sum(r[k] for r in rows), 1) for k in ("starts", "llm_calls", "llm_seconds", "tool_calls",
                                                                   "tool_seconds", "input_tokens", "output_tokens")}})
    return rows


if __name__ == "__main__":
    sizes = [float(p) for p in sys.argv[1:]] or [10.0, 50.0, 100.0]
    table = pd.DataFrame([row for p in sizes for row in run(p)])
    out = ROOT / "experiments" / "results" / "agent_times.csv"
    table.to_csv(out, index=False)
    print(table.to_string(index=False))
