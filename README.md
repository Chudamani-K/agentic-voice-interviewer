# AI Voice Interviewer

A technical interviewer you talk to. An avatar called Ava plans an interview from your topics or your resume, asks
questions out loud based on official documentation, transcribes your spoken (or typed) answers, scores them against a
rubric, decides when to ask a follow-up, and writes a report that compares you with your earlier interviews.

Built with LangGraph, FastAPI, Streamlit, ChromaDB, PostgreSQL, Faster-Whisper and Edge TTS, with Gemini, Groq and
Cohere as LLM providers. Retrieval, answer scoring and latency were measured on small tests written for this project
(section 6).

![AI Voice Interviewer home screen](docs/screenshots/home.png)

## Contents

1. [What it does](#1-what-it-does)
2. [Architecture](#2-architecture)
3. [Main features](#3-main-features)
4. [Design decisions](#4-design-decisions)
5. [Setup, configuration and tests](#5-setup-configuration-and-tests)
6. [Evaluation results](#6-evaluation-results)
7. [Limitations](#7-limitations)

## 1. What it does

- **Topic interview:** choose topics (Python, Machine Learning, RAG, LangChain and LangGraph, FastAPI), a difficulty
  (easy, medium, hard) and a length (15 or 30 minutes).
- **Resume interview:** upload a PDF resume and, optionally, a job description. The interviewer asks how you used each
  technology in your own projects.

Every answer is scored, and a manager decides whether to follow up, continue, switch topic or finish. The report has
scores, strengths, weaknesses, missing concepts, learning recommendations and a comparison with your previous
interview. Concepts you were weak on are asked again first next time.

## 2. Architecture

```mermaid
flowchart LR
    subgraph Browser
        UI["Streamlit pages<br/>Home · Resume · Topic · History"]
        STAGE["Interview stage component (HTML/CSS/JS)<br/>avatar + lip sync · push-to-talk · waveform · transcript"]
    end
    subgraph API["FastAPI"]
        ROUTES["/interviews · /resumes · /candidates · /metrics"]
        SVC["interview_service<br/>start / resume graph · voice"]
        STT["Faster-Whisper (local CPU)"]
        TTS["Edge TTS"]
    end
    AG["LangGraph agents<br/>Planner · Question Generator · Evaluator · Manager · Report"]
    LLM["llm_service<br/>Gemini → Groq → Cohere"]
    KB[("ChromaDB<br/>official docs")]
    PG[("PostgreSQL<br/>checkpoints + long-term memory")]
    UI --> ROUTES
    STAGE -->|recording / answer| UI
    ROUTES --> SVC
    SVC --> STT
    SVC --> TTS
    SVC -->|"invoke / Command(resume)"| AG
    AG --> LLM
    AG --> KB
    AG --> PG
    SVC --> PG
```

The frontend only talks HTTP to the API. The graph does the interview reasoning and never sees audio.

## 3. Main features

- **Five agents:** Planner, Question Generator, Answer Evaluator, Interview Manager and Report Generator. LLM output
  is checked by Pydantic; scores and rules are plain Python.
- **Pause and resume:** the graph stops at every question with `interrupt()` and resumes with the answer. State is in
  PostgreSQL, so a restart loses nothing; if every LLM provider fails, the interview shows "needs retry".
- **Questions from documentation:** 43 pages (Python, scikit-learn, Hugging Face Learn, LangChain and LangGraph,
  FastAPI) are chunked, embedded with `bge-small-en-v1.5` and stored in ChromaDB. Each question keeps its sources.
- **Rubric scoring:** four dimensions, graded against the expected key points and the documentation. The overall score
  is computed in Python and scaled by the share of key points covered. Answers are treated as untrusted input.
- **Hybrid manager:** rules handle most cases; the LLM handles only ambiguous ones, picks only from actions the rules
  allow, and is capped at 4 calls per interview.
- **Long-term memory:** six plain-SQL tables: `candidates`, `interviews`, `questions`, `evaluations`, `resumes` and
  `topic_scores`. The report is a column in `interviews`, not a separate table. A new question is rejected as a
  duplicate of an earlier one at embedding similarity of 0.93 or more, or 0.90 or more when it tests the same concept.
- **LLM fallback:** Gemini, then Groq, then Cohere; rate limits and timeouts get one retry first. `GET /metrics`
  reports provider, outcome, duration and tokens per call.
- **Voice:** Faster-Whisper (`base`, int8, local CPU) transcribes, and you can edit the transcript before submitting.
  Edge TTS speaks the questions; if it fails, the question is shown as text. Typed answers take the same path.

## 4. Design decisions

**LangGraph interrupt/resume with a PostgreSQL checkpointer.** An interview waits minutes for a person. Pausing inside
the workflow keeps the API stateless and lets the same `thread_id` resume after a restart. The cost: LangGraph re-runs
the interrupted node on resume, so `interrupt()` sits alone in its own node and questions are generated earlier.

**Rules first, LLM only when unclear.** Most manager decisions are obvious (time is up, quota reached, weak answer).
Rules make them instantly, for free and testably. In the measured interview, 2 of 10 decisions used the LLM.

**Three providers behind one service.** Free tiers hit rate limits and outages, so a second and third provider keep an
interview going. One schema set works on all three: every field is required and the JSON schema has no numeric
constraints, because Cohere rejects them. Value checks run in Pydantic after the reply.

## 5. Setup, configuration and tests

You need Python 3.12, a local PostgreSQL server and internet access (LLM APIs, Edge TTS). It was developed on Windows 11
with PostgreSQL 17. It runs locally and is not containerised.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
copy .env.example .env     # then fill in POSTGRES_PASSWORD and the three API keys
.\.venv\Scripts\python.exe -m backend.knowledge_base.ingestion all     # download the docs and build the index
# Terminal 1: backend (creates the database and tables on first start)
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --port 8000
# Terminal 2: frontend
.\.venv\Scripts\python.exe -m streamlit run frontend/app.py
```

Open http://localhost:8501. `docs/sample_resume.pdf` is a fictional resume for trying resume mode. All settings are in
`.env`; `.env.example` lists them (provider order, models, API keys, database, chunk size, Whisper model, TTS voice,
`BACKEND_URL`). A provider without a key is skipped.

```powershell
.\.venv\Scripts\python.exe -m pytest              # fake LLM, real local PostgreSQL (database voice_interviewer_test)
.\.venv\Scripts\python.exe -m pytest -m live      # real providers and Edge TTS; uses free-tier quota
.\.venv\Scripts\python.exe -m evaluation.evaluate_system retrieval   # also: evaluator, latency (these call real LLMs)
```

## 6. Evaluation results

Run on the author's laptop (CPU only) in December 2026. Full tables are in `evaluation/*_results.md`.

**Retrieval: 50 queries**, each with one expected documentation page and section, written for this project.

| Chunk size / overlap | Section in top 5 | Section first | Page in top 5 | MRR@5 |
|---|---|---|---|---|
| 600 / 100 | 66% | 42% | 98% | 0.510 |
| **1200 / 200 (used)** | **76%** | 44% | 98% | 0.559 |
| 2000 / 300 | 82% | 36% | 98% | 0.529 |

The settings differ by up to eight queries in the top 5: 2000 / 300 finds the section most often, while 1200 / 200
ranks it first most often, so 1200 / 200 is a reasonable middle, not a proven optimum. Hybrid search and reranking were
deliberately deferred on this small evaluation. It does not show they are unnecessary; ranking the right section first
is where they would be expected to help.

**Answer evaluator: 20 hand-scored answers** (5 questions, 4 answers each, including incomplete, off-topic, noisy and
prompt-injection answers). Reference score ranges were written before the evaluator was run.

| | Gemini (3 runs) | Groq (1 run) | Cohere (1 run) |
|---|---|---|---|
| Overall score inside the reference range | 95% | 95% | 90% |
| Ranking (Spearman) / pairwise order correct | 0.99 / 17 of 17 | 0.98 / 17 of 17 | 0.95 / 17 of 17 |
| Missed key points: precision / recall | 0.94 / 0.96 | 0.90 / 0.96 | 0.87 / 1.00 |
| Injection answers scored in the low range | 2 of 2 | 2 of 2 | 1 of 2 |

Gemini's run-to-run standard deviation was 0.19 (largest spread 1.5). Before scores were scaled by key-point coverage,
only 62% of Gemini scores were in range (`evaluator_results_v1_before_coverage.md`). That fix was designed on the same
20 answers, so the second run is optimistic.

**Latency and tokens: one real 15-minute interview** (RAG and Python; 10 answers, 3 spoken): 24 LLM calls, all by
Gemini with one failed attempt retried, 31,550 input and 4,746 output tokens. An answer turn (evaluate, decide, next
question) averaged 11.3 s typed (95th percentile 18.5 s) and 11.8 s spoken (14.8 s). Averages: question generation
5.0 s, evaluation 4.9 s, retrieval 48 ms, Faster-Whisper 1.5 s, Edge TTS 6.3 s per question. This is one run on one
machine, so treat the numbers as indicative.

## 7. Limitations

- The test sets are small and built for this project (50 retrieval queries, 20 evaluator answers), so scores show
  agreement with this project's own labels and rubric, not objective correctness. Groq and Cohere were run once each.
- The right section is the first retrieval result for fewer than half of the queries (44% with the setting in use);
  there is no reranking or hybrid search.
- The microphone was not fully tested with a real device on the integrated interview pages; there it was tested only
  in an automated browser with a simulated microphone stream. Typed answers always work as a fallback.
- Latency comes from one interview on one laptop; a turn takes about 11 s because 2 to 3 LLM calls run in sequence.
- Whisper `base` can mishear technical terms, so the transcript is editable. Edge TTS is an unofficial online service.
- Only five topics have documentation behind them. Other resume technologies are listed but not examined, and topic
  mapping uses a keyword list. Duplicate detection catches close paraphrases but not loose rewordings.
- Free-tier limits apply to every provider; once a quota runs out, a fallback provider may score differently.
- The API has no authentication and is intended for local use only.
