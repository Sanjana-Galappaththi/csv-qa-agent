# CSV Question-Answering Agent

Ask questions about **any CSV file** in plain English.
An LLM (Claude) writes pandas code, the code is **run safely in a sandbox**, the result is **checked**, and you get a short answer.

```
$ python -m csv_qa_agent data/sample_sales.csv "Which region has the highest total revenue?" --show-code

Loaded data/sample_sales.csv: 120 rows x 9 columns
<answer written from the computed result>
[verified | attempts: 1]
```

## How it works

```mermaid
flowchart LR
    Q[Question + CSV] --> P[Profile the CSV<br/>columns, types, samples]
    P --> L[LLM writes pandas code]
    L --> S{Static safety check<br/>AST whitelist}
    S -- rejected --> F[Feedback to LLM]
    S -- ok --> R[Run in isolated subprocess<br/>timeout + memory limit]
    R -- error --> F
    R -- result --> C{Result checks<br/>rules + LLM reviewer}
    C -- fails --> F
    F --> L
    C -- passes --> A[LLM explains the result]
    A --> O[Answer + code + raw result]
```

| Step | File | What it does |
|------|------|--------------|
| 1. Profile | `agent.py` | Builds a compact description of the CSV (columns, dtypes, nulls, samples) for the prompt |
| 2. Generate | `agent.py`, `llm.py` | Asks Claude for one pandas code block that sets `result` |
| 3. Validate | `sandbox.py` | Parses the code with `ast` and rejects imports, `open`, `eval`, dunder access, file I/O, etc. |
| 4. Execute | `sandbox.py`, `_runner.py` | Runs in a separate `python -I` process with timeout, CPU/memory limits, no API keys, whitelisted builtins |
| 5. Check | `verifier.py` | Rule checks (None / NaN / empty table) + an LLM reviewer that compares question, code and output |
| 6. Retry | `agent.py` | Errors and review feedback are sent back to the LLM (default: up to 3 attempts) |
| 7. Explain | `agent.py` | The answer is written using only the computed result |

## Project structure

```
csv-qa-agent/
├── csv_qa_agent/
│   ├── __init__.py
│   ├── __main__.py      # python -m csv_qa_agent
│   ├── cli.py           # command line + interactive mode
│   ├── agent.py         # the agent loop
│   ├── llm.py           # Anthropic API wrapper
│   ├── sandbox.py       # safety check + isolated execution
│   ├── _runner.py       # code that runs inside the child process
│   └── verifier.py      # result checks
├── tests/               # 29 tests, no API key needed (fake LLM)
├── data/sample_sales.csv
├── requirements.txt
├── .env.example
├── .gitignore
└── pytest.ini
```

## Setup

Requires Python 3.10+.

```bash
# 1. create a virtual environment
python -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate

# 2. install dependencies
pip install -r requirements.txt

# 3. add your Anthropic API key
cp .env.example .env        # Windows: copy .env.example .env
# open .env and paste your key after ANTHROPIC_API_KEY=
```

## Usage

```bash
# one question
python -m csv_qa_agent data/sample_sales.csv "What is the total revenue per category?"

# interactive mode (omit the question)
python -m csv_qa_agent data/sample_sales.csv

# options
python -m csv_qa_agent your_file.csv "your question" --show-code --show-result
python -m csv_qa_agent your_file.csv "your question" --no-verify        # skip the reviewer (faster, cheaper)
python -m csv_qa_agent your_file.csv "your question" --max-attempts 5 --timeout 30
```

Example questions for the sample file:

- How many orders are there in each region?
- Which product earned the most revenue in total?
- What is the average customer rating for Electronics?
- Show monthly revenue for 2026.
- Which 5 orders have the highest revenue?

Use it from Python:

```python
from csv_qa_agent import CSVAgent, AnthropicClient

agent = CSVAgent("data/sample_sales.csv", AnthropicClient())
answer = agent.ask("Which region has the highest revenue?")
print(answer.answer, answer.verified, answer.code, sep="\n")
```

## Choosing the AI backend (no paid key needed)

| Provider | Command flag | Needs | Notes |
|----------|--------------|-------|-------|
| `anthropic` | `--provider anthropic` | API key with credit from console.anthropic.com | Best quality |
| `ollama` | `--provider ollama` | Free local model: install [Ollama](https://ollama.com), then `ollama pull qwen2.5-coder:7b` | Real AI, runs on your PC, no key; needs roughly 8 GB RAM |
| `demo` | `--provider demo` | Nothing | Offline rule-based stand-in (**not an AI**) for demos/tests; handles simple questions only |

```bash
python -m csv_qa_agent data/sample_sales.csv "Which region has the highest revenue?" --provider demo
python -m csv_qa_agent data/sample_sales.csv "Which region has the highest revenue?" --provider ollama
```

Set a default once in `.env` with `CSV_QA_PROVIDER=demo` (or `ollama`, `anthropic`).

## Tests

```bash
python -m pytest -v
```

The tests use a scripted fake LLM, so they run offline and cost nothing. They cover: unsafe code rejection, sandbox execution, timeouts, error reporting, the retry loop, reviewer rejection, and graceful failure.

## Safety notes (read before using on a server)

- The sandbox is **defence in depth, not a perfect jail**. It blocks the common dangerous paths (imports, file/network access, `eval`, dunder tricks) and runs code in a resource-limited child process without your API key.
- CPU/memory limits work on Linux/macOS. On Windows only the timeout is enforced.
- For a public deployment, additionally run the child process inside a container (Docker, gVisor) with no network access.
- The CSV *profile* (column names, a few sample rows) is sent to the Anthropic API. Do not use confidential data unless that is acceptable.
- Never commit `.env` (it is already in `.gitignore`).

## Limitations / ideas for extension

- Single CSV only (no joins across files); one question at a time (no conversation memory).
- The LLM reviewer can be wrong; the `verified` flag means "passed the checks", not "guaranteed correct". Always look at `--show-code` for important results.
- Ideas: chart generation, multi-file support, a Streamlit web UI, caching, an evaluation set of questions with known answers.

## Push to GitHub

```bash
cd csv-qa-agent
git init
git add .
git commit -m "Initial commit: CSV question-answering agent"
git branch -M main
git remote add origin https://github.com/<your-username>/csv-qa-agent.git
git push -u origin main
```

Create the empty repository `csv-qa-agent` on github.com first (no README/.gitignore/license, since the project already has them).
