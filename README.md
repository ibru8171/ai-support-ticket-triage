# 🎧 AI Support Ticket Triage

> Classifies customer-support tickets, sets priority and SLA, routes them to the right team and drafts a policy-grounded reply for agents to review.

[![tests](https://github.com/ibru8171/ai-support-ticket-triage/actions/workflows/tests.yml/badge.svg)](https://github.com/ibru8171/ai-support-ticket-triage/actions/workflows/tests.yml) ![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![Streamlit](https://img.shields.io/badge/UI-Streamlit-red) ![Claude](https://img.shields.io/badge/LLM-Claude-orange) ![License: MIT](https://img.shields.io/badge/license-MIT-green)

![🎧 AI Support Ticket Triage screenshot](docs/screenshot.png)

## The problem it solves

Support teams lose hours reading and routing every ticket by hand, and urgent issues (fraud, hacked
accounts, double charges) wait in the same queue as simple questions. This tool triages each
ticket the moment it arrives and gives the agent a first draft of the reply.

## Features

- **Category** (billing, technical, account, shipping, refund, product inquiry) with confidence score.
- **Priority P1/P2/P3 + SLA** from urgency wording, security signals and sentiment, with the reasons shown.
- **Routing** to the right team.
- **Reply drafting** grounded in an editable policy knowledge base (`ticketai/reply.py`), so it never promises anything your policy doesn't allow.
- **Batch triage** of a CSV export from your helpdesk (fast, local, free), with charts.
- **Train on your own tickets**: upload labelled history (`text`, `category`) and retrain in one click.

## How it works

```
ticket ──► Claude structured classification (optional) ─┐
   │                                                     ├─► category, priority, sentiment, reasons
   └─► TF-IDF + Logistic Regression + priority rules ───┘
                         │
                         └─► team + SLA ──► Claude reply (policy-grounded) / template reply
```

The local model is evaluated on **unseen sentence patterns** (whole templates held out), not on
paraphrases of its training data, so its accuracy figure (~0.8) is honest. Retraining on your real
tickets will raise it.

## Quick start

```bash
git clone https://github.com/ibru8171/ai-support-ticket-triage.git
cd ai-support-ticket-triage
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501. **It works without any API key**: the machine-learning
and rule-based parts run fully offline.

### Turn on the Claude features (optional)

With Claude enabled, single tickets are classified by Claude (with a one-line summary) and replies are written for the specific ticket, using only your policy notes.

Sign in once with the Anthropic CLI (`ant auth login`), **or** set an API key from
https://console.anthropic.com:

```bash
# macOS/Linux
export ANTHROPIC_API_KEY=sk-ant-...
# Windows PowerShell
$env:ANTHROPIC_API_KEY = "sk-ant-..."
```

| Variable | Default | Purpose |
|---|---|---|
| `CLAUDE_MODEL` | `claude-opus-5-5` | Claude model to use |
| `CLAUDE_EFFORT` | `medium` | Reasoning effort: `low`, `medium`, `high`, `xhigh`, `max` |
| `AI_OFFLINE` | unset | Set to `1` to force offline mode |

If Claude declines a request, the API retries it automatically on a fallback model (server-side
fallback). If Claude is unreachable, the app falls back to its built-in logic, so it never breaks.

## Run the tests

```bash
pip install -r requirements-dev.txt
pytest
```

## Project structure

```
ticketai/
  data.py     synthetic tickets + category vocabulary
  triage.py   classifier, priority/sentiment rules, routing, Claude classification
  reply.py    policy knowledge base + reply drafting
  llm.py      Claude helper with offline fallback
app.py        Streamlit UI
tests/        pytest suite
```

## Limitations

- The bundled model is trained on synthetic tickets; retrain on your own labelled data for production use.
- Edit `KNOWLEDGE_BASE` in `ticketai/reply.py` to match your real policies.
- Replies are drafts: an agent should review each one before sending.

## License

MIT. See [LICENSE](LICENSE).
