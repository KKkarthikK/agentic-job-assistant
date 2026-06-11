# 🤖 Agentic Job Assistant

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-0.1+-green)
![Anthropic](https://img.shields.io/badge/Claude_API-Anthropic-orange)
![License](https://img.shields.io/badge/License-MIT-lightgrey)
![Tests](https://img.shields.io/badge/Tests-pytest-blue)

> **A production-grade autonomous AI agent** that takes a job description, researches the company, scores candidate fit, generates a tailored resume summary and cover letter all through a self-directed multi-step pipeline with confidence-gating and human-in-the-loop escalation.

Built with **LangGraph** + **Claude API** to showcase real agentic AI engineering: typed state machines, conditional routing, tool use, memory, observability, and responsible AI patterns.

---

## 🎬 Demo

```
$ python main.py --jd configs/sample_jd.txt --no-escalation

╔══════════════════════════════════════════════════════════╗
║          🤖  Agentic Job Assistant                       ║
║          Built with LangGraph + Claude API               ║
╚══════════════════════════════════════════════════════════╝

🤖 Starting Agentic AI pipeline...

10:32:01 | INFO     | [1/8] parse_jd
10:32:02 | INFO     | [2/8] research_company — Tesla
10:32:04 | INFO     | [3/8] score_fit
10:32:05 | INFO     | [4/8] confidence_check — fit=88% conf=82% → PROCEED
10:32:05 | INFO     | [6/8] generate_summary
10:32:07 | INFO     | [7/8] generate_cover_letter
10:32:09 | INFO     | [8/8] audit_log → outputs/audit_tesla_20250901_103209.json

════════════════════════════════════════════════════════════
📊  RESULTS
════════════════════════════════════════════════════════════
  Company   : Tesla
  Role      : Data Engineer, ML, Manufacturing Quality
  Fit Score : [████████████████░░░░] 88%
  Escalated : No ✅

📌  Matched Skills:
     ✓ Python  ✓ PySpark  ✓ Kafka  ✓ PyTorch  ✓ Airflow

📝  Tailored Resume Summary:
────────────────────────────────────────────────────────────
Data Engineer and ML Engineer with 7+ years building
production PySpark pipelines, Kafka streaming systems, and
PyTorch-based anomaly detection across 100M+ record datasets.
At Toyota Motor North America, built LSTM + ARIMA time series
models on high-resolution manufacturing sensor data — $50M+
budget impact through early equipment failure prediction.
Tesla's mission to protect customers through data-driven
manufacturing quality aligns directly with this work.

✅ Results saved to outputs/result.json
```

---

## 🏗️ Architecture

```
                    ┌─────────────────────────────────────┐
                    │        LangGraph State Machine       │
                    │                                      │
  Job Description   │  ┌──────────┐    ┌───────────────┐  │
  ───────────────▶  │  │ parse_jd │───▶│research_company│  │
  Candidate Profile │  └──────────┘    └───────────────┘  │
                    │                         │            │
                    │                  ┌──────▼───────┐    │
                    │                  │  score_fit   │    │
                    │                  └──────┬───────┘    │
                    │                         │            │
                    │              ┌──────────▼──────────┐ │
                    │              │  confidence_check   │ │
                    │              └──────────┬──────────┘ │
                    │                         │            │
                    │            ┌────────────┴──────────┐ │
                    │       (≥threshold)           (<threshold)
                    │            │                       │ │
                    │     ┌──────▼──────┐    ┌──────────▼┐│
                    │     │generate_    │    │  human_   ││
                    │     │summary      │◀───│escalation ││
                    │     └──────┬──────┘    └───────────┘│
                    │            │                         │
                    │     ┌──────▼──────────┐              │
                    │     │generate_cover_  │              │
                    │     │letter           │              │
                    │     └──────┬──────────┘              │
                    │            │                         │
                    │     ┌──────▼──────┐                  │
                    │     │  audit_log  │                  │
                    │     └──────┬──────┘                  │
                    └────────────┼────────────────────────┘
                                 ▼
                           Final Output
                      (summary + cover letter
                         + full audit JSON)
```

---

## ✨ Key Features

| Feature | Implementation |
|---------|---------------|
| **Multi-step reasoning** | 8-node LangGraph state machine with typed `AgentState` |
| **Tool use** | DuckDuckGo web search for real-time company research |
| **Confidence-gating** | Fit score + confidence threshold — auto-escalates to human |
| **Human-in-the-loop** | Terminal prompt (prod: Slack/email webhook) |
| **Full audit trail** | Every node logs timestamp + decision to JSON |
| **Responsible AI** | Transparent routing decisions, no silent failures |
| **Structured output** | JSON parsing with regex fallback for robust LLM output handling |
| **Testable** | Nodes are pure functions — full pytest coverage |

---

## 📁 Project Structure

```
agentic-job-assistant/
│
├── main.py                          # Entry point — CLI + runner
│
├── src/
│   ├── agents/
│   │   ├── graph.py                 # LangGraph state machine + routing
│   │   └── nodes.py                 # All 8 node functions
│   │
│   ├── tools/
│   │   └── search_tool.py           # DuckDuckGo web search wrapper
│   │
│   ├── memory/                      # (extensible: add vector memory here)
│   │
│   ├── evaluation/                  # (extensible: add RAGAS eval here)
│   │
│   └── utils/
│       ├── config.py                # YAML config loader
│       ├── logger.py                # Structured logging
│       └── display.py               # Terminal output formatting
│
├── configs/
│   ├── agent_config.yaml            # Model, thresholds, settings
│   └── sample_jd.txt                # Sample job description for testing
│
├── tests/
│   └── test_agent.py                # pytest unit tests for all nodes
│
├── outputs/                         # Auto-created — audit JSON files
├── docs/                            # Architecture and design docs
│
├── requirements.txt
├── .env.example
└── .gitignore
```

---

## 🚀 How to Run

### 1. Clone the repository

```bash
git clone https://github.com/kartheek-kamadana/agentic-job-assistant.git
cd agentic-job-assistant
```

### 2. Create a virtual environment

```bash
python -m venv venv

# Mac/Linux
source venv/bin/activate

# Windows
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Set up your API key

```bash
cp .env.example .env
```

Open `.env` and add your Anthropic API key:

```
ANTHROPIC_API_KEY=sk-ant-xxxxxxxxxxxxxxxx
```

Get a key at: https://console.anthropic.com

### 5. Run the agent

**Option A — Use the sample job description:**

```bash
python main.py --jd configs/sample_jd.txt
```

**Option B — Paste a JD interactively:**

```bash
python main.py
# Paste the JD, then press Enter twice
```

**Option C — Skip human escalation (useful for demos):**

```bash
python main.py --jd configs/sample_jd.txt --no-escalation
```

**Option D — Custom output file:**

```bash
python main.py --jd configs/sample_jd.txt --output outputs/my_result.json
```

---

## 🧪 Run Tests

```bash
pytest tests/ -v
```

Expected output:
```
tests/test_agent.py::test_confidence_check_proceeds  PASSED
tests/test_agent.py::test_confidence_check_escalates PASSED
tests/test_agent.py::test_parse_jd_extracts_fields   PASSED
tests/test_agent.py::test_score_fit_returns_float    PASSED

4 passed in 0.8s
```

---

## 🔧 Configuration

Edit `configs/agent_config.yaml` to tune agent behavior:

```yaml
agent:
  model: claude-opus-4-5        # Anthropic model
  confidence_threshold: 0.65    # Below this → human escalation
  fit_threshold: 0.40           # Below this → human escalation
  temperature: 0.0              # Deterministic outputs
```

---

## 📤 Output

Every run produces:

**Terminal output:**
- Fit score with visual progress bar
- Matched and missing skills
- Tailored 3-sentence resume summary
- Full cover letter

**JSON audit file** (`outputs/audit_<company>_<timestamp>.json`):
```json
{
  "metadata": {
    "company": "Tesla",
    "role": "Data Engineer",
    "fit_score": 0.88,
    "confidence": 0.82,
    "escalated": false
  },
  "outputs": {
    "tailored_summary": "...",
    "cover_letter": "...",
    "matched_skills": ["Python", "PySpark", "Kafka"],
    "missing_skills": []
  },
  "audit_trail": [
    {"node": "parse_jd", "timestamp": "...", "data": {...}},
    {"node": "research_company", "timestamp": "...", "data": {...}},
    ...
  ]
}
```

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| Agent framework | LangGraph |
| LLM | Claude API (Anthropic) |
| Web search | DuckDuckGo (no API key needed) |
| Config | PyYAML |
| Logging | Python logging |
| Testing | pytest |
| Language | Python 3.10+ |

---

## 🔭 Extending This Project

This project is designed to be extended:

- **Add FAISS memory** — store past runs in `src/memory/` for cross-session recall
- **Add RAGAS evaluation** — score output quality in `src/evaluation/`
- **Add Slack escalation** — replace terminal prompt in `human_escalation_node` with webhook
- **Add Langfuse tracing** — wrap `_llm()` in `nodes.py` with Langfuse client
- **Add a Streamlit UI** — wrap `main.py` in a simple web interface

---

## 👤 Author

**Kartheek Kamadana**
Senior ML Engineer | Agentic AI | Data Engineering
[LinkedIn]([(https://www.linkedin.com/in/kartheek-kamadana-2a29a249/)]) · [GitHub]([(https://github.com/KKkarthikK)])

---

## 📄 License

MIT License — use freely, attribution appreciated.
