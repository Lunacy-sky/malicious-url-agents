"""Loads config.yaml. Nothing else in the project contains a hard-coded parameter."""
import os
from pathlib import Path

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
LABELS = ["benign", "defacement", "malware", "phishing"]      # position = class code
ALGORITHMS = ["naive_bayes", "decision_tree", "random_forest"]


def load_config(path: Path | str = ROOT / "config.yaml") -> dict:
    load_dotenv(ROOT / ".env")
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["llm"]["api_key"] = os.getenv("LLM_API_KEY", "ollama")
    return cfg
