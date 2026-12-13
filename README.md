# Malicious URL Detection with a Multi-Agent Data Science Workflow

BLM3120 term project, Fall 2026. A main agent manages six task agents that prepare a dataset of
651,191 URLs, train Naive Bayes, a decision tree and a random forest, and compare them.

## Quick start

Requirements: [Python 3.13](https://www.python.org/downloads/) and [Ollama](https://ollama.com).

- **Windows:** double-click `run.bat`
- **macOS / Linux:** `bash run.sh`

The first start creates `.venv`, installs the packages and downloads the model Qwen3 8B (about 5 GB), so it
takes a while. Later starts open the application directly at http://localhost:8501.
The dataset belongs in `data/raw/malicious_phish.csv`; if it is missing, download it as described below.

## Manual setup (Windows, Python 3.13)

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python scripts\setup_ollama.py
```

The last command needs [Ollama](https://ollama.com) and downloads the model Qwen3 8B (about 5 GB).

Dataset: download `malicious_phish.csv` from
[Kaggle](https://www.kaggle.com/datasets/sid321axn/malicious-urls-dataset) (CC0) into `data/raw/`.

To use a hosted model instead, change the `llm` section of `config.yaml` and write the key into a file
named `.env`: `LLM_API_KEY=...`

## Run

| What | Command |
| --- | --- |
| Application | `.venv\Scripts\python -m streamlit run app.py` |
| The same conversation in the terminal | `.venv\Scripts\python run_cli.py` |
| The tools without agents or LLM | `.venv\Scripts\python scripts\run_pipeline.py --percent 10` |
| Performance experiments | `.venv\Scripts\python experiments\run_experiments.py` |
| Time and LLM calls per agent | `.venv\Scripts\python experiments\run_agent_times.py 10 50 100` |
| Charts for the report | `.venv\Scripts\python experiments\make_plots.py` |

Example request: *Classify the URLs in data/raw/malicious_phish.csv with Naive Bayes, decision tree and
random forest. Use 10% of the data and compare the three algorithms.* Afterwards: *Set max_depth to 10 and
run only the last two agents again.*

## Where is what

| File | Content |
| --- | --- |
| `config.yaml` | every parameter, the language model, switches for the agents |
| `urlagents/session.py` | the main agent, the task agents, the rules of the workflow |
| `urlagents/prompts.py` | the instructions of all agents |
| `urlagents/tools.py` | the tools as the LLM sees them |
| `urlagents/steps/` | the data operations, one file per task agent |
| `urlagents/llm.py` | connection to the LLM; logs every call |
| `urlagents/number_check.py` | checks that numbers in reports come from the tools and that no required field is missing |
| `urlagents/parameter_check.py` | checks that parameter values come from the user or from `config.yaml` |
| `urlagents/workspace.py` | the shared folder and the state of the workflow |
| `gui/` | the three screens |
| `workspace/`, `logs/` | created at run time: data files and results; all messages and LLM calls |

## How it works

1. The user writes a request. The main agent answers with a plan and waits for approval.
2. It starts one task agent at a time. Every agent asks the LLM for its next action, calls its tools, and reports.
3. The program checks each report: were the required tools run, and is every number in a tool result?
   A failed task is repeated once. A parameter that the user neither wrote nor approved is refused.
4. Outliers are removed only if the user agrees.
5. Agents exchange file names; the LLM sees only counts and summary statistics, never the dataset.

The LLM decides what to do next. The program refuses what breaks the rules (no approval, wrong order, outliers
not decided) and tells the main agent why.

## Typical changes

| Change | Where |
| --- | --- |
| A parameter | `config.yaml`, or ask the main agent |
| Switch the outlier agent off | `config.yaml`: `outlier_detection: false`, then *New session* in the GUI |
| A new field in a report | add it to the dictionary in `ws.record(...)` in `urlagents/steps/<step>.py` and its name to `must_report` in `urlagents/prompts.py`; then restart the app |
| A new feature | `build_features` in `urlagents/steps/features.py` |
| Another algorithm | `make_classifier` in `urlagents/steps/execution.py`, `ALGORITHMS` in `urlagents/config.py`, its parameters in `config.yaml`, its name and colour in `urlagents/charts.py` |

## Data notes

- `http://` is present on 100% of the defacement URLs but only 8% of the benign ones. This shows how the file was
  put together, not what the pages are. Agent 1 removes the prefix; `use_scheme_features: true` brings it back.
- About 4,000 records have no valid host. Most of them start with a stray `'`; many are labelled benign but
  look like phishing. Agent 2 removes them.
