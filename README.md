# InformaTruth: AI-Driven News Authenticity Analyzer
[![CI/CD](https://github.com/Md-Emon-Hasan/InformaTruth/actions/workflows/main.yml/badge.svg)](https://github.com/Md-Emon-Hasan/InformaTruth/actions) [![Tests](https://img.shields.io/badge/tests-207%20passing-brightgreen)](#professional-testing--quality) [![Coverage](https://img.shields.io/badge/coverage-100%25-brightgreen)](#professional-testing--quality) [![Python](https://img.shields.io/badge/python-3.11-blue)](https://python.org) [![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=flat&logo=PyTorch&logoColor=white)](https://pytorch.org/) [![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Transformers-blue)](https://huggingface.co/) [![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?style=flat&logo=langchain&logoColor=white)](https://python.langchain.com/) [![scikit-learn](https://img.shields.io/badge/scikit--learn-%23F7931E.svg?style=flat&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/) [![Pandas](https://img.shields.io/badge/pandas-%23150458.svg?style=flat&logo=pandas&logoColor=white)](https://pandas.pydata.org/) [![FastAPI](https://img.shields.io/badge/FastAPI-005571?style=flat&logo=fastapi)](https://fastapi.tiangolo.com) [![Docker](https://img.shields.io/badge/docker-%230db7ed.svg?style=flat&logo=docker&logoColor=white)](https://www.docker.com/) ![React](https://img.shields.io/badge/react-%2320232a.svg?style=flat&logo=react&logoColor=%2361DAFB) ![Tailwind CSS](https://img.shields.io/badge/tailwindcss-%2338B2AC.svg?style=flat&logo=tailwind-css&logoColor=white)

InformaTruth is an end-to-end AI-powered multi-agent fact-checking system that automatically verifies news articles, PDFs, and web content. It leverages RoBERTa fine-tuning, LangGraph orchestration, and a DuckDuckGo fallback retrieval agent to deliver context-aware verification. The system features a modular multi-agent architecture - `Planner`, `InputHandler`, `Router`, `Executor`, and `FallbackSearch` - each a distinct LangGraph node.

On top of the core pipeline, InformaTruth adds four production-hardening layers: **prompt-injection & output guardrails**, **heuristic hallucination-risk detection** (reusing FLAN-T5, no extra model), **parallelised fallback search** for lower latency on retries, and a **human-in-the-loop review queue** for flagged results. On the LIAR test split the classifier reaches **0.6959 ROC AUC**, ahead of a TF-IDF + logistic-regression baseline trained on the same data (0.6496) - a modest signal on a hard task, with MCC 0.29 (see [Model Performance](#model-performance) below). Designed for real-world deployment, InformaTruth includes a React + Vite + Tailwind CSS responsive UI, FastAPI endpoints, Dockerized containers, and a CI/CD pipeline.

---

## Fine Tuned LLM

[![Model](https://img.shields.io/badge/%F0%9F%A4%97%20Model-liar--roberta-yellow)](https://huggingface.co/emonHasan01/liar-roberta)

---

[![Project demo video](https://github.com/user-attachments/assets/423ca9a1-caf1-405e-b671-be842d9a1240)](https://github.com/user-attachments/assets/423ca9a1-caf1-405e-b671-be842d9a1240)

[![InformaTruth](https://github.com/user-attachments/assets/1e6717bc-53a3-4848-80a8-252c4eae8f5b)](https://github.com/user-attachments/assets/1e6717bc-53a3-4848-80a8-252c4eae8f5b)
[![InformaTruth](https://github.com/user-attachments/assets/187a8cc1-75dc-46c5-809a-8d88214797e4)](https://github.com/user-attachments/assets/187a8cc1-75dc-46c5-809a-8d88214797e4)

---

## Live Demo

**Try it now**: [InformaTruth — Fake News Detection AI App](https://informatruth.onrender.com)

---

## Tech Stack
| **Category**                | **Technology/Resource**                                                                                |
| --------------------------- | ------------------------------------------------------------------------------------------------------ |
| **Core Framework**          | PyTorch, Transformers, HuggingFace                                                                     |
| **Frontend Framework**      | **React.js**, Tailwind CSS                                                             |
| **Backend Framework**       | **FastAPI** (Async, Pydantic)                                                                          |
| **Classification Model**    | Fine-tuned RoBERTa-base on LIAR Dataset                                                                |
| **Explanation Model**       | FLAN-T5-base (Zero-shot Prompting)                                                                     |
| **Training Data**           | LIAR Dataset (Political Fact-Checking)                                                                 |
| **Evaluation Metrics**      | Accuracy, Precision, Recall, F1-score                                                                  |
| **Training Framework**      | HuggingFace Trainer                                                                                    |
| **LangGraph Orchestration** | LangGraph (Multi-Agent Directed Acyclic Execution Graph)                                               |
| **Agents Used**             | `Planner`, `InputHandler`, `Router`, `Executor` (classification + explanation + hallucination check), `FallbackSearch` |
| **Input Modalities**        | Raw Text, Website URLs (via Newspaper3k), PDF Documents (via PyMuPDF)                                  |
| **Tool Augmentation**       | DuckDuckGo Search API (Fallback), Wikipedia (Planned), ToolRouter Logic                                |
| **Web Scraping**            | Newspaper3k (HTML → Clean Article)                                                                     |
| **PDF Parsing**             | PyMuPDF (Backend) / PDF.js (Frontend)                                                                  |
| **Explainability**          | Natural language justification generated using FLAN-T5                                                 |
| **State Management**        | Shared State Object (LangGraph-compatible)                                                             |
| **Hosting Platform**        | Render (Docker)                                                                                        |
| **Version Control**         | Git, GitHub                                                                                            |
| **Logging & Debugging**     | Centralized Logs in `logs/` directory                                                                  |
| **Database**                | **SQLite** + **SQLModel** (Auto-persistence of analysis results)                                       |
| **Input Support**           | Text, URLs, PDF documents                                                                              |
| **Caching**                  | `cachetools` TTLCache, three independent layers (URL/classification/search), thread-safe in-memory     |
| **Rate Limiting**           | `slowapi`, proxy-aware keying (`X-Forwarded-For`)                                                       |
| **Resilience**               | Per-component graceful degradation (FLAN-T5, DuckDuckGo) with explicit timeouts                        |
| **Guardrails**               | Custom regex/heuristic prompt-injection sanitiser + output PII/repetition/leak checks (stdlib only, no new model) |
| **Hallucination Detection**  | Heuristic signals - verdict-consistency, capitalised-token grounding, opt-in FLAN-T5 self-consistency resampling (no new model) |
| **Concurrency**              | `concurrent.futures.ThreadPoolExecutor` fan-out for DuckDuckGo fallback-search retries (RoBERTa/FLAN-T5 inference stays single-threaded) |
| **Human-in-the-Loop**        | SQLModel-backed review queue (`needs_review`/`review_status`/`human_verdict` columns), unauthenticated  |

---

## Key Features

* **Monolithic & Agentic Architecture**
  Strictly organized codebase following agentic principles with modular separation of concerns.

* **Modern React Frontend**
  A responsive, pixel-perfect UI built with **React**, **Vite**, and **Tailwind CSS**, featuring dark mode and glassmorphism design.

* **FastAPI Backend**
  High-performance asynchronous API handling automatic documentation and efficient model serving.

* **Multi-Format Input Support**
  Accepts raw **text**, **web URLs**, and **PDF documents** (with client-side text extraction).

* **Full NLP Pipeline**
  Integrates **fake news classification** (RoBERTa) and **natural language explanation** (FLAN-T5).

* **Modular Agent-Based Architecture**
  Built using **LangGraph** with modular agents: `Planner`, `Router`, `Executor`, and `Fallback`.

* **Explanation Generation**
  Uses **FLAN-T5** to generate human-readable rationales for model predictions.

* **Prompt-Injection & Output Guardrails**
  Scraped URL/PDF text is sanitised for instruction-like content (fake system delimiters, "ignore previous instructions", role markers) before it reaches any FLAN-T5 prompt.

* **Hallucination Risk Detection**
  A capitalised-token grounding heuristic against the source text, and an opt-in FLAN-T5 self-consistency resample - combine into a `hallucination_risk: low | medium | high` field on every response.

* **Parallel Fallback Search**
  DuckDuckGo fallback-search retries fan out concurrently via a persistent `ThreadPoolExecutor` with a bounded per-branch timeout, instead of running sequentially.

* **Human-in-the-Loop Review Queue**
  A human verdict is recorded alongside - never overwriting - the model's own prediction, and `/api/stats` reports the model-vs-human agreement rate.

* **Comprehensive Testing**
  173 backend tests with 100% statement and branch coverage (`pytest --cov=app --cov-branch`), plus a `vitest` suite on the frontend.

* **Structured Logging**
  All logs are automatically saved to the `logs/` directory for better debugging and monitoring.

* **Multi-Layer Caching**
  Independent, thread-safe in-memory TTL caches for URL text, classification results, and search results - skips redundant Newspaper3k downloads, RoBERTa inference, and DuckDuckGo calls.

* **Rate Limiting**
  Per-endpoint, per-input-type request limits (`slowapi`) keyed by the real client IP behind the deployment proxy.

* **Input Validation & Safety Limits**
  Text length/content checks, PDF size/page caps enforced before parsing, and URL scheme + internal-address (SSRF) protection.

* **Graceful Degradation**
  A failed explanation or search never fails a successful classification - the response still returns with a `degraded` flag instead.

* **Analysis History & Statistics**
  `GET /api/history` and `GET /api/stats` expose the previously write-only analysis log for pagination, filtering, and aggregate reporting.

---

## Model Performance

Evaluated on the held-out LIAR test split: 1283 statements, 460 Real / 823 Fake. Every figure is reproducible from [`backend/eval/`](backend/eval/), which also documents how each one was obtained.

LIAR's six truthfulness labels are collapsed into two, so `Fake` is a derived class - and note that `half-true` lands on the fake side:

| LIAR label | Binary target |
|---|---|
| `true`, `mostly-true` | Real (`0`) |
| `half-true`, `barely-true`, `false`, `pants-fire` | **Fake (`1`)** |

### Results

| | Accuracy | Macro F1 | F1 (Fake) | Precision (Fake) | Recall (Fake) | ROC AUC |
|---|---|---|---|---|---|---|
| Majority class | 0.6415 | 0.3908 | — | — | — | — |
| TF-IDF + LogReg | 0.6220 | 0.6025 | 0.6905 | 0.7272 | 0.6574 | 0.6496 |
| **RoBERTa (this model)** | **0.6446** | **0.6351** | **0.6940** | **0.7751** | **0.6282** | **0.6959** |

Accuracy says almost nothing on this split - always answering `Fake` already scores 0.6415. The gain over TF-IDF shows up in macro-F1 and ROC AUC, and the imbalance-aware metrics put it in perspective:

| MCC | Cohen's kappa | Balanced accuracy | Youden's J | PR AUC |
|---|---|---|---|---|
| **0.2900** | **0.2811** | 0.6511 | 0.3021 | ~0.781 |

MCC and kappa read 0 for a coin flip and 1 for a perfect classifier, so ~0.29 is a real but modest signal. The PR AUC looks strong until you note the no-skill baseline is 0.6415 - the lift is **+0.14**, not 0.78.

Training used class-weighted cross-entropy and selected the checkpoint on macro-F1 rather than accuracy.

### Where it fails

Accuracy across the six original classes, before the binary collapse:

| LIAR class | Mapped to | n | Accuracy | Mean P(Fake) |
|---|---|---|---|---|
| `pants-fire` | Fake | 92 | 0.750 | 0.639 |
| `false` | Fake | 250 | 0.652 | 0.586 |
| `barely-true` | Fake | 214 | 0.668 | 0.594 |
| `half-true` | Fake | 267 | 0.532 | 0.534 |
| `mostly-true` | Real | 249 | 0.663 | 0.456 |
| `true` | Real | 211 | 0.687 | 0.449 |

The ends of the scale separate; the middle does not. `half-true` and `mostly-true` sit right on the decision boundary at 0.534 and 0.456 - they differ by an editorial judgement that 18 words of text rarely carry. Of 456 errors, 150 are real statements flagged fake and 306 are fake statements let through. Macro-F1 also drops to 0.5659 on the 580 Republican-attributed statements, against 0.6317 for the unaffiliated group.

The most confident mistakes show what the model is keying on:

| LIAR class | True | Predicted | Confidence | Statement |
|---|---|---|---|---|
| `true` | Real | Fake | 0.90 | "Obama has more czars than the Romanovs." |
| `true` | Real | Fake | 0.88 | The words subhuman mongrel, which Ted Nugent called President Barack Obama, were used by the Na… |
| `mostly-true` | Real | Fake | 0.88 | Obama-Nelson economic record: Job creation … at slowest post-recession rate since Great Depre… |

All three are true statements written in a rhetorically charged register - the model is reading style, not evidence. The confidence score is overconfident as well: expected calibration error is **0.042** over 10 bins with the reliability curve below the diagonal, so treat it as a ranking signal rather than a probability.

### Choosing a threshold

> **These thresholds describe the original training run, not the adapter shipped here.** The shipped weights rank statements the same way (ROC AUC 0.6984 against 0.6959) but sit on a different probability scale: their equivalent of the 0.50 row below is **0.68**. Since [`classifier.py`](backend/app/models/classifier.py) labels with `argmax`, the deployed system flags 82.5% of statements fake rather than 52.0%.

`P(Fake)` is exposed, so the cutoff is a product decision rather than a fixed property of the model:

| Threshold | Precision (Fake) | Recall (Fake) | F1 | Share flagged | FPR |
|---|---|---|---|---|---|
| 0.25 | 0.649 | 0.991 | 0.785 | 98.0% | 0.960 |
| 0.30 | 0.669 | 0.939 | 0.782 | 90.0% | 0.830 |
| 0.35 | 0.706 | 0.857 | 0.774 | 77.9% | 0.639 |
| 0.40 | 0.733 | 0.785 | 0.758 | 68.7% | 0.512 |
| 0.50 | 0.775 | 0.628 | 0.694 | 52.0% | 0.327 |
| 0.60 | 0.796 | 0.485 | 0.603 | 39.0% | 0.220 |
| 0.70 | 0.835 | 0.301 | 0.443 | 23.1% | 0.106 |
| 0.80 | 0.884 | 0.139 | 0.239 | 10.1% | 0.033 |

F1 peaks at 0.30-0.40 rather than at the default 0.50, but the false-positive column is the one a deployment turns on: catching 90% of fake statements means wrongly flagging **83% of real ones**. No operating point here is both high-recall and usable, which is why low-confidence results go to the human review queue instead of being acted on.

### Training setup

| | |
|---|---|
| Base model | `roberta-base`, 125M parameters, all trained |
| Objective | Class-weighted cross-entropy (weights 1.41, 0.78) |
| Max length | 128 tokens |
| Learning rate | 2e-5, AdamW, linear schedule, no warmup |
| Batch size | 16, 1926 total steps |
| Epochs | 3, best checkpoint by validation macro-F1 |
| Weight decay | 0.01 |
| Seed | 42, single run - no seed variance measured |
| Hardware | Tesla T4 |

A 10% warmup ratio was requested but **not applied** - transformers 5.19.0 silently skipped `warmup_ratio` and `evaluation_strategy`. Statement length is a median 22 tokens (p95 40), so the 128-token window truncates almost nothing.

---

## Production Monitoring

`GET /api/stats` reports what the pipeline measures while serving:

| Block | Reports |
|---|---|
| `latency_ms` | p50 / p95 / p99 / max, with sample size |
| `reliability` | fallback, degraded, guardrail-violation and escalation rates |
| `hallucination_risk` | low / medium / high / unknown distribution |
| `drift` | Population Stability Index on prediction confidence, last 7 days against the 7 before |
| `cache_savings` | hit rate per layer and share of work avoided |
| `review_queue` | pending, reviewed, raw agreement, Cohen's kappa, time-to-review percentiles |

Missing measurements report `null` rather than `0`, and every rate carries its own denominator. Drift and agreement run off stored predictions, so they keep working when the model is unavailable.

To populate the panels locally instead of waiting for traffic:

```bash
python scripts/seed_demo_data.py --yes     # synthetic rows, each prefixed [DEMO]
python scripts/seed_demo_data.py --clear   # remove them again
```

---

## Project File Structure

```bash
InformaTruth/
│
├── .github/
│   └── workflows/
│       └── main.yml                  # CI/CD Configuration
│
├── backend/                          # FastAPI Backend
│   ├── app/                          # Application Package
│   │   ├── agents/                   # Modular Pipeline Agents
│   │   │   ├── executor.py
│   │   │   ├── fallback_search.py
│   │   │   ├── input_handler.py
│   │   │   ├── planner.py
│   │   │   └── router.py
│   │   ├── graph/                    # LangGraph Orchestration
│   │   │   ├── builder.py
│   │   │   └── state.py
│   │   ├── models/                   # AI Model Wrappers
│   │   │   ├── classifier.py
│   │   │   ├── db.py                 # Database Models
│   │   │   └── loader.py
│   │   ├── utils/                    # Shared Utilities
│   │   │   ├── cache.py              # Multi-layer TTL caching
│   │   │   ├── guardrails.py         # Prompt-injection sanitisation + output safety checks (Phase 1)
│   │   │   ├── hallucination.py      # Hallucination-risk signals, reuses FLAN-T5 (Phase 2)
│   │   │   ├── logger.py
│   │   │   ├── metrics.py           # Latency percentiles, PSI drift, Cohen's kappa
│   │   │   ├── results.py
│   │   │   └── validation.py         # Text/URL/PDF input validation
│   │   ├── db.py                     # Database connection, setup, and column migration
│   │   └── main.py                   # FastAPI entry point
│   ├── eval/                         # Evaluation - committed results, no model needed
│   │   ├── assets/                   # Generated charts used in this README
│   │   ├── README.md                 # Provenance of every published number
│   │   ├── results.json              # Measured aggregates from the fine-tuning run
│   │   ├── derive_metrics.py         # MCC, kappa, ROC/PR reconstruction, self-checks
│   │   ├── make_charts.py            # Regenerates the charts
│   │   ├── regenerate_predictions.py # The one script that needs model weights
│   │   └── regenerate_predictions_colab.ipynb  # Same run on a free Colab/Kaggle GPU
│   ├── liar_dataset/                 # Raw LIAR TSV splits
│   │   └── valid.tsv
│   ├── logs/                         # Application Logs
│   │   └── fake_news_pipeline.log
│   ├── news/                         # Sample Data
│   │   └── news.pdf
│   ├── scripts/
│   │   ├── benchmark_fallback_search.py  # Sequential vs. concurrent search benchmark (Phase 3)
│   │   └── seed_demo_data.py         # Synthetic rows for a local /api/stats demo
│   ├── tests/                        # Backend Tests (207 tests, 100% statement/branch coverage)
│   │   ├── conftest.py
│   │   ├── test_agents.py
│   │   ├── test_api.py
│   │   ├── test_api_extra.py
│   │   ├── test_app.py
│   │   ├── test_background_tasks.py  # BackgroundTasks persistence
│   │   ├── test_cache.py             # Multi-layer caching
│   │   ├── test_db.py                # Database integration + schema migration
│   │   ├── test_degradation.py       # Graceful degradation
│   │   ├── test_edge_cases.py
│   │   ├── test_executor.py
│   │   ├── test_graph.py
│   │   ├── test_guardrails.py        # Prompt-injection + output guardrails (Phase 1)
│   │   ├── test_hallucination.py     # Hallucination-risk signals (Phase 2)
│   │   ├── test_history_stats.py     # /api/history & /api/stats
│   │   ├── test_lifespan.py
│   │   ├── test_model_info.py        # /api/model-info metadata
│   │   ├── test_models.py
│   │   ├── test_parallel_search.py   # Concurrent fallback search (Phase 3)
│   │   ├── test_rate_limit.py        # Rate limiting
│   │   ├── test_results.py
│   │   ├── test_review.py            # Human-in-the-loop review queue (Phase 4)
│   │   ├── test_utils.py
│   │   └── test_validation.py        # Input validation
│   ├── train/                        # Training module
│   │   ├── config.py
│   │   ├── data_loader.py
│   │   ├── predictor.py
│   │   ├── run.py
│   │   ├── trainer.py
│   │   └── utils.py
│   ├── config.py                     # Global configuration (see Configuration section below)
│   ├── Dockerfile                    # Backend Dockerfile
│   ├── pyproject.toml                # Project Configuration
│   ├── requirements.txt              # Python dependencies
│   └── setup.py                      # Package Setup
│
├── frontend/                         # React Frontend
│   ├── public/                       # Static Assets
│   ├── src/                          # Source Code
│   │   ├── assets/                   # Images/Vectors
│   │   │   └── react.svg
│   │   ├── components/               # React Components
│   │   │   ├── AnalysisForm.jsx
│   │   │   ├── Footer.jsx
│   │   │   ├── Hero.jsx
│   │   │   ├── Navbar.jsx
│   │   │   └── ResultsParams.jsx
│   │   ├── App.jsx                   # Main App Component
│   │   ├── App.test.jsx              # Frontend Unit Tests
│   │   ├── index.css                 # Tailwind
│   │   ├── main.jsx                 
│   │   └── setupTests.js             
│   ├── Dockerfile                    # Frontend Dockerfile
│   ├── eslint.config.js            
│   ├── index.html                    # HTML Entry Point
│   ├── package-lock.json           
│   ├── package.json                 
│   └── vite.config.js                # Vite Configuration
│
├── docker-compose.yml                # Docker Orchestration
├── demo.mp4                          # Demo Video
├── demo-1.png                        # Demo Image
├── demo-2.png                        # Demo Image
├── LICENSE                           # Project License
├── README.md                         # Documentation
├── render.yml                        # Render Deployment Config
└── run.py                            # Root launch script
```

---

## System Architecture
```mermaid
graph TD
    Z[User Input] --> V{Input Validation}
    V -->|Rejected: bad scheme, internal address, size/page/length limits| ZE[400 Error Response]
    V -->|Valid| RL{Rate Limiter}
    RL -->|Over budget| RE[429 Rate Limit Response]
    RL -->|Within budget| CC{Cache Check}

    CC -->|Hit| L
    CC -->|Miss| A[User Input]

    A --> B{Input Type}
    B -->|Text| C[Direct Text Processing]
    B -->|URL| D[Newspaper3k Parser]
    B -->|PDF| E[PDF.js Extraction]

    D --> GI[Guardrails: Prompt-Injection Sanitisation]
    E --> GI
    GI --> F[Text Cleaner]
    C --> F

    F --> G{Context Validator}
    G -->|Sufficient Context| H[RoBERTa Classifier]
    G -->|Insufficient Context| I[Fallback Search Agent]

    I --> IP{{Parallel DDGS Attempts<br/>ThreadPoolExecutor fan-out}}
    IP -->|All fail/time out| ID[Degraded: no external context]
    ID --> H
    IP -->|Any attempt succeeds| J[Context Aggregator]
    J --> H

    H -->|Classification fails| HE[Honest Error Response]
    H --> K[FLAN-T5 Explanation Generator]
    K -->|Generation fails/times out| KD[Degraded: fallback explanation message]
    K --> GO[Output Guardrails: PII/Repetition/Leak Checks]
    GO --> HC[Hallucination Risk Assessment]
    KD --> HC

    HC --> RV{Needs Review?<br/>low confidence, high risk,<br/>or guardrail violation}
    RV -->|Yes| RQ[(Review Queue<br/>GET/POST /api/review)]
    RV -->|No| L[Output Formatter]
    RQ --> L

    L --> BT[BackgroundTasks: DB Write + Logging]
    L --> M[React Frontend]

    style M fill:#e3f2fd,stroke:#90caf9
    style G fill:#fff9c4,stroke:#fbc02d
    style I fill:#fbe9e7,stroke:#ff8a65
    style IP fill:#fbe9e7,stroke:#ff8a65
    style H fill:#f1f8e9,stroke:#aed581
    style V fill:#ede7f6,stroke:#9575cd
    style RL fill:#ede7f6,stroke:#9575cd
    style CC fill:#e0f2f1,stroke:#4db6ac
    style ID fill:#fce4ec,stroke:#f06292
    style KD fill:#fce4ec,stroke:#f06292
    style ZE fill:#ffebee,stroke:#e57373
    style RE fill:#ffebee,stroke:#e57373
    style HE fill:#ffebee,stroke:#e57373
    style GI fill:#e8f5e9,stroke:#66bb6a
    style GO fill:#e8f5e9,stroke:#66bb6a
    style HC fill:#fff3e0,stroke:#ffb74d
    style RV fill:#fff3e0,stroke:#ffb74d
    style RQ fill:#f3e5f5,stroke:#ab47bc
```

---

## Getting Started

### 1. Running the Application (Local Development)
To launch both the **FastAPI Backend** and **React Frontend** locally in parallel:
```bash
python run.py
```
- **Backend**: `http://localhost:8000`
- **Frontend**: `http://localhost:5173`

### 2. Running with Docker (Production/Containerized)
To build and run the entire stack using Docker Compose:
```bash
docker-compose up --build
```

### 3. Running Training
To trigger the model training process (ensure you are in `backend/`):
```bash
cd backend
python train/run.py
```

### 4. Running Tests
**Backend (Pytest):**
```bash
cd backend
python -m pytest tests/ --cov=app --cov-branch --cov-report=term-missing
```

---

## API Endpoints

| Method | Path              | Description                                                        | Rate Limit                | Cache Behaviour                                                        |
| ------ | ----------------- | -------------------------------------------------------------------| -------------------------- | ------------------------------------------------------------------------ |
| POST   | `/analyze`        | Classifies text, a URL, or a PDF; returns a verdict, explanation, `guardrails`, `hallucination_risk`/`hallucination_details`, and `needs_review` | 10/min (text), 5/min (URL), 5/min (PDF) - independent per-type budgets | URL text, classification, and search results each read/write their own cache layer |
| GET    | `/api/history`    | Paginated log of past analyses, with filters                       | 60/minute                  | Not cached (always reads current DB state)                              |
| GET    | `/api/review`     | Paginated queue of analyses flagged `needs_review` (pending only), reuses `/api/history`'s pagination/filtering helpers | 60/minute | Not cached (always reads current DB state) |
| POST   | `/api/review/{id}` | Records a human verdict on a flagged analysis, alongside (never overwriting) the model's own label/confidence | 20/minute | Not cached (write path) |
| GET    | `/api/stats`      | Aggregate statistics over the analysis log, including review-queue counts and model-vs-human agreement rate | 60/minute | Not cached, but includes live `cache_stats()` in the response           |
| GET    | `/api/model-info` | Static model/config metadata                                       | Unlimited                  | Not cached (trivially cheap to compute)                                 |

All limits are configurable via environment variables and disabled entirely when `RATE_LIMIT_ENABLED=false`. The full list lives in [`backend/config.py`](backend/config.py).

---

## Professional Testing & Quality

### 1. Linting
**Backend (Ruff):**
```bash
cd backend
ruff check app/ tests/
```
**Frontend (ESLint):**
```bash
cd frontend
npm run lint
```

### 2. Code Formatting
**Backend (Black):**
```bash
cd backend
black app/ tests/
```

### 3. Backend Test Suite

207 tests, 100% statement and 100% branch coverage (`pytest --cov=app --cov-branch --cov-report=term-missing`). No `# pragma: no cover` markers were needed.

CI additionally runs `eval/derive_metrics.py`, whose self-checks fail the build if the published evaluation numbers stop reconciling with the committed aggregates.

---

## Limitations

- **The classifier is stylistic, not evidence-based.** 
- **Hallucination-risk thresholds are unvalidated heuristics.**
- **The grounding heuristic is a capitalised-token proxy, not NER.**
- **No operating point is both high-recall and usable.** Catching 90% of fake statements costs an 83% false-positive rate on real ones. The model is a ranking signal for human review, not an autonomous filter.
- **The deployed cutoff is wrong.** `argmax` is a 0.50 threshold, but the shipped adapter's equivalent of the published operating point is 0.68 - so the live system flags 82.5% of statements fake rather than 52.0%.
- **Single training run, no error bars.** Seed variance was never measured, so nothing from the original run carries a confidence interval.
- **Accuracy is noticeably worse on Republican-attributed statements.** Macro-F1 is 0.5659 over 580 of them, against 0.6317 for the unaffiliated group - the headline number hides that gap.

---

## **Developed By**

**Md Emon Hasan**  
**Email:** emon.mlengineer@gmail.com  
**Portfolio:** [Md-Emon-Hasan](https://emonlabs-ai.hitechparks.com/)  
**WhatsApp:** [+8801834363533](https://wa.me/8801834363533)  
**GitHub:** [Md-Emon-Hasan](https://github.com/Md-Emon-Hasan)  
**LinkedIn:** [Md Emon Hasan](https://www.linkedin.com/in/md-emon-hasan-695483237/)  
**Facebook:** [Md Emon Hasan](https://www.facebook.com/mdemon.hasan2001/)

---

## License
MIT License. Free to use with credit.
