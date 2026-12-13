"""Loads config.yaml. Nothing else in the project contains a hard-coded parameter."""
import os
from pathlib import Path

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent                  # [TR] proje klasörü
LABELS = ["benign", "defacement", "malware", "phishing"]      # position = class code  [TR] benign=0 ... phishing=3
# [TR] Üç algoritma (PDF 2.4): baseline, alternative, advanced. Yeni algoritma eklenirse buraya da yazılır.
ALGORITHMS = ["naive_bayes", "decision_tree", "random_forest"]


def load_config(path: Path | str = ROOT / "config.yaml") -> dict:
    load_dotenv(ROOT / ".env")
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    # [TR] Barındırılan (hosted) bir model kullanılırsa anahtar koda değil .env dosyasına yazılır.
    cfg["llm"]["api_key"] = os.getenv("LLM_API_KEY", "ollama")
    return cfg
