# AI Voice Interviewer

An agentic technical interviewer built with LangGraph: five specialised agents plan the interview,
generate adaptive questions, evaluate answers, decide what to ask next and write a final report.

> Work in progress. Phase 1 (text-only interview loop) is complete. Voice, avatar, RAG, long-term
> memory, resume mode and Docker arrive in later phases. See [PROJECT_STATUS.md](PROJECT_STATUS.md)
> and [docs/ARCHITECTURE_PROPOSAL.md](docs/ARCHITECTURE_PROPOSAL.md).

## Setup (Windows, Python 3.12)

1. Create a virtual environment and install dependencies:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

2. Copy `.env.example` to `.env` and fill in `POSTGRES_PASSWORD`, `GEMINI_API_KEY`, `GROQ_API_KEY`
   and `COHERE_API_KEY`. PostgreSQL must be running locally; the `voice_interviewer` database is
   created automatically on first start.

## Run

Backend (from the project root):

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --port 8000
```

Frontend (second terminal):

```powershell
.\.venv\Scripts\python.exe -m streamlit run frontend/app.py
```

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest
```

Unit tests use a fake LLM and a separate `voice_interviewer_test` database. Live tests call the real
providers (uses free-tier quota):

```powershell
.\.venv\Scripts\python.exe -m pytest -m live
```
