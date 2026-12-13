"""Prepares the local model: downloads qwen3:8b and creates 'qwen3-agents' with a larger context window.

Ollama's default context is too short for an agent that keeps all reports in its memory.
Run once, after installing Ollama from https://ollama.com:   python scripts/setup_ollama.py
"""
import json
import urllib.request

BASE, NAME, CONTEXT = "qwen3:8b", "qwen3-agents", 8192
URL = "http://localhost:11434/api/"


def call(path: str, body: dict):
    request = urllib.request.Request(URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request) as response:
        for line in response:
            message = json.loads(line)
            if "error" in message:
                raise SystemExit(message["error"])
            total, done = message.get("total"), message.get("completed")
            progress = f" {100 * done / total:.0f}%" if total and done else ""
            print(f"\r{message.get('status', '')}{progress}".ljust(70), end="", flush=True)
    print()


if __name__ == "__main__":
    call("pull", {"model": BASE})
    call("create", {"model": NAME, "from": BASE, "parameters": {"num_ctx": CONTEXT}})
    print(f"Model '{NAME}' is ready.")
