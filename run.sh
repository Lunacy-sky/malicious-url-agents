#!/usr/bin/env bash
# Malicious URL Detection - one-command start (macOS / Linux):  bash run.sh
# First start: creates .venv, installs the packages and prepares the model (Ollama + Qwen3 8B, about 5 GB).
cd "$(dirname "$0")" || exit 1
PORT="${PORT:-8501}"

echo "[1/4] Python"
if [ ! -x .venv/bin/python ]; then
    PY=""
    for candidate in python3.13 python3 python; do
        if command -v "$candidate" >/dev/null && "$candidate" -c "import sys; sys.exit(sys.version_info < (3, 11))"; then
            PY="$candidate"; break
        fi
    done
    [ -n "$PY" ] || { echo "Python 3.13 was not found. Install it from https://www.python.org/downloads/"; exit 1; }
    echo "      Creating the virtual environment .venv"
    "$PY" -m venv .venv || exit 1
fi

echo "[2/4] Packages"
if ! .venv/bin/python -c "import streamlit, smolagents, sklearn, pandas, plotly, pyarrow" 2>/dev/null; then
    echo "      Installing requirements.txt - the first start takes a few minutes"
    .venv/bin/python -m pip install --upgrade pip
    .venv/bin/python -m pip install -r requirements.txt || exit 1
fi

echo "[3/4] Language model - Ollama"
ollama_up() { curl -s -m 3 http://localhost:11434/api/tags >/dev/null 2>&1; }
if ! ollama_up && command -v ollama >/dev/null; then
    echo "      Starting Ollama"
    (ollama serve >/dev/null 2>&1 &)
    for _ in $(seq 20); do sleep 1; ollama_up && break; done
fi
if ollama_up; then
    if ! curl -s http://localhost:11434/api/tags | grep -q "qwen3-agents"; then
        echo "      Downloading Qwen3 8B - about 5 GB, only on the first start"
        .venv/bin/python scripts/setup_ollama.py || exit 1
    fi
else
    echo
    echo "  WARNING: Ollama is not running. Install it from https://ollama.com and run this script again."
    echo "  The application opens, but the agents cannot answer without the language model."
    echo
fi

if [ ! -f data/raw/malicious_phish.csv ]; then
    echo
    echo "  WARNING: data/raw/malicious_phish.csv is missing. Download it from"
    echo "  https://www.kaggle.com/datasets/sid321axn/malicious-urls-dataset into data/raw/"
    echo
fi

if curl -s -m 2 "http://localhost:$PORT/_stcore/health" >/dev/null 2>&1; then
    echo "  Port $PORT is already in use - an older copy of the application is probably still running."
    echo "  Stop it first (Ctrl+C in its terminal), then run this script again."
    exit 1
fi

echo "[4/4] Application: http://localhost:$PORT   (Ctrl+C to stop)"
if [ -z "$NO_BROWSER" ]; then
    (for _ in $(seq 90); do
        if curl -s -m 1 http://localhost:$PORT/_stcore/health >/dev/null 2>&1; then
            if command -v open >/dev/null; then open http://localhost:$PORT; else xdg-open http://localhost:$PORT >/dev/null 2>&1; fi
            break
        fi
        sleep 1
    done &)
fi
exec .venv/bin/python -m streamlit run app.py --server.headless true --server.port "$PORT"
