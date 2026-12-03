# AI Voice Interviewer: Architecture Proposal (for approval)

Status: **historical planning document** (approved 2 December 2026). The project is complete; see README.md and PROJECT_STATUS.md for what was built. Later changes: Docker was removed at the owner's request, and the UI was redesigned (one-screen light interview stage).

This document follows the "Instructions for Starting" in the spec:

1. Spec review and incompatibilities found
2. Proposed architecture
3. LangGraph interrupt/resume flow
4. LLM providers and fallback
5. The five agents
6. Folder structure
7. Development phases
8. Risks and mitigations
9. Decisions I need from you

---

## 1. Spec review: what I checked and what I found

### 1.1 Your machine (checked, not assumed)

| Item | Found | Impact |
|---|---|---|
| Python | 3.12.1 | Good. All chosen libraries support 3.12. |
| PostgreSQL | Service `postgresql-x64-17` running natively. `psql` is not on PATH. | We can use real Postgres from Phase 1. I need a DB user and password (you put them in `.env`). |
| Docker | **Not installed** | Phase 9 needs Docker Desktop (with WSL2). Everything before Phase 9 runs natively. |
| ffmpeg | Not on PATH | Not needed. Faster-Whisper decodes audio with PyAV, which bundles its own FFmpeg libraries. |
| CPU / RAM / GPU | Intel i7-8650U (4 cores, laptop), 16 GB RAM, no NVIDIA GPU | Faster-Whisper on CPU int8 works but is not fast. `base` should be the default; `small` will be noticeably slower on this CPU. I will measure real numbers in Phase 7 rather than guess. |
| Git | Installed; folder is not a repo yet | I will `git init` in Phase 1. |

### 1.2 LLM providers: current models and free-tier limits

I read the official model and rate-limit pages today. Exact numbers change often, so every model ID will be an environment variable, not hardcoded.

**Gemini (primary)**
- Current stable Flash models: `gemini-3.8-flash`, `gemini-3.6-flash`, `gemini-3.5-flash-lite`, `gemini-3.1-flash-lite`. (`gemini-2.5-flash` is deprecated and auto-routes to `gemini-3.5-flash-lite`.)
- Google's rate-limit page **no longer publishes free-tier numbers per model**; it says to check your project in AI Studio. Third-party reports from October 2026 say `gemini-3.8-flash` free tier is about **5 RPM and 20 requests per day**, while Flash-Lite models get about **15 RPM and 500 per day**. I could not confirm these on an official page.
- **This matters:** one 30-minute interview needs roughly 35 to 45 LLM calls (see 4.4). At 20 requests/day, `gemini-3.8-flash` would run out partway through the first interview, and every later call would fall through to Groq.
- **Recommendation:** default `GEMINI_MODEL=gemini-3.5-flash-lite`, keep `gemini-3.8-flash` as a one-line `.env` switch. Please check the real numbers for your key in AI Studio (Decision 1).
- **Verified (2 Dec 2026, official model pages):** `gemini-3.5-flash-lite` is listed as **Stable** (released 21 July 2026), with **Structured outputs: supported** and Function calling: supported, and the deprecations page shows **no shutdown date announced**. (`gemini-2.5-flash` shut down on 1 December 2026 and now routes to `gemini-3.5-flash-lite`.) `gemini-3.8-flash` and `gemini-3.6-flash` are also Stable with structured output support, so either is a valid one-line switch. Per Google's structured-output page, `minLength/maxLength` and similar keywords are silently ignored, which our "validate in Pydantic after the response" approach already handles.

**Groq (fallback 1)**
- Production models: `openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `llama-3.3-70b-versatile`, `llama-3.1-8b-instant`.
- Strict JSON-schema structured output is supported only on `openai/gpt-oss-120b`, `openai/gpt-oss-20b` (and two preview models). Llama models only get the weaker "JSON object" mode.
- Rate table for `openai/gpt-oss-120b`: 30 RPM, 1,000 RPD, **8,000 tokens/min**, 200,000 tokens/day. The 8K TPM is the tightest limit: an evaluator prompt with retrieved docs is about 3K tokens, so only two or three such calls per minute.
- Groq does **not** allow tool calling and structured output in the same request.
- **Recommendation:** `GROQ_MODEL=openai/gpt-oss-120b`.

**Cohere (fallback 2)**
- Current model: `command-a-03-2025` (also `command-a-plus-05-2026`, but newer variants have stricter limits).
- Trial key: **20 chat requests/min and 1,000 API calls per month** (roughly 25 full interviews if Cohere served everything). Trial keys are not for production use, which is fine for a portfolio project.
- Structured output uses `response_format={"type": "json_object", "schema": ...}`. The schema **must not** use `minimum/maximum`, `minLength/maxLength`, `minItems/maxItems`, `allOf/oneOf`.
- **Recommendation:** `COHERE_MODEL=command-a-03-2025`.

**Consequence for schemas (a real incompatibility, now handled in the design):**
Groq strict mode requires every field to be `required` and `additionalProperties: false`; Cohere rejects numeric range constraints. So in `schemas.py`:
- every field is required (use `Optional` + explicit `null` only where truly needed),
- no `Field(ge=0, le=10)` in the schema sent to the LLM; instead a Pydantic `field_validator` clamps/validates scores to 0-10 **after** the response arrives,
- no `Union`/`oneOf` types; keep nesting shallow.
This way one Pydantic model works on all three providers, and Pydantic still enforces correctness on whatever comes back.

### 1.3 Technical incompatibilities and gotchas

| # | Issue | Proposed handling | Changes the agreed stack? |
|---|---|---|---|
| A | **Async Postgres checkpointer on Windows.** `AsyncPostgresSaver` uses psycopg async, which does not work with Windows' default `ProactorEventLoop` (what uvicorn uses on Windows). | Use the **sync** `PostgresSaver` (`langgraph-checkpoint-postgres`) with a `psycopg_pool.ConnectionPool`. FastAPI endpoints that touch the graph are plain `def` (FastAPI runs them in its threadpool). Simpler code, no event-loop tricks. | No |
| B | **Interrupt re-execution.** When LangGraph resumes, the node that called `interrupt()` runs again *from its first line*. If question generation and `interrupt()` sat in the same node, every resume would generate a new question (the exact "duplicate question" bug the spec warns about). | Question generation and `interrupt()` live in **separate nodes**. The `await_answer` node contains only the interrupt. See section 3. | No |
| C | **Streamlit cannot know when audio finished playing.** `st.audio` gives Python no "ended" event, so Python cannot drive the avatar. | Audio playback + avatar animation live together in one custom HTML/JS component (`st.components.v1.html`). JS listens to the `<audio>` element's `play`, `ended`, `pause`, `error` events and switches the avatar between idle/speaking. Python only passes the audio (base64) and question text in. | No (this is what the spec asked for) |
| D | **Browser autoplay policy.** Browsers block audio autoplay inside an iframe without a user gesture. | Component tries autoplay; if the browser blocks it, it shows a "Play question" button and the question text is always visible. Avatar only animates on a real `play` event, so it never "talks" silently. | No |
| E | **Streamlit reruns.** Every widget interaction reruns the script, which could re-submit answers or re-request questions. | Store `thread_id`, `question_id`, and "already submitted" flags in `st.session_state`; API calls only happen inside button/`on_change` callbacks. The API also rejects an answer whose `question_id` does not match the currently pending question (idempotency on the server, not just the UI). | No |
| F | **Microphone input.** | Use Streamlit's built-in `st.audio_input` (returns WAV bytes). Typed answer box always shown alongside. | No |
| G | **Faster-Whisper on Windows CPU.** Works (CTranslate2 ships Windows wheels; int8 on CPU is supported). Only concern is speed on a 4-core laptop CPU. | Load model once at API startup; `WHISPER_MODEL=base` default, `small` optional; measure in Phase 7. | No |
| H | **Edge TTS** uses Microsoft's unofficial online endpoint; it can break or be throttled without notice. | Catch errors, return the question with `audio=null`; UI shows text and the avatar stays idle. Interview never blocks on TTS. | No |
| I | **Interview duration while paused.** The graph is paused while the candidate thinks, so "time elapsed" cannot be counted inside nodes. | Store `started_at` in state; the Manager computes elapsed wall-clock time when it runs after each answer. | No |
| J | **Docker not installed.** | Develop natively against your local Postgres. Install Docker Desktop before Phase 9. Compose will run its own Postgres container with a volume. | No |
| K | **Duplicate-question detection storage.** Spec says no extra vector DB. | Store each question's embedding as a `REAL[]` column in Postgres; compare in Python with cosine similarity against that candidate's previous questions (tens to hundreds of rows, so no pgvector needed). Same embedding model as RAG. | No |

**No stack replacements are needed.** Everything in your section 11 table stays.

### 1.4 Small spec adjustments I recommend (please approve)

1. **Basic versions of all five agents in Phase 1**, not just Planner/Generator/Manager. The loop cannot route without an evaluation, and the spec forbids placeholders. So Phase 1 has a *simple but real* Evaluator (rubric, no RAG yet) and a simple Report agent. Later phases deepen them.
2. **Use the Postgres checkpointer from Phase 1** instead of Phase 5. Postgres is already running on your machine, and building interrupt/resume on `InMemorySaver` first and swapping later means testing restart behaviour twice. Phase 5 then focuses on long-term memory tables.
3. **A small voice/avatar spike right after Phase 1** (about one sitting): Streamlit page that plays one Edge TTS clip through the avatar component and records one answer with `st.audio_input` → Faster-Whisper. This follows your section 16 ("test the loop early") and surfaces autoplay/mic issues before we build on them. The spike code becomes the real Phase 7/8 component, not throwaway code.
4. **One extra file**: `backend/knowledge_base/sources.yaml`, the curated list of documentation URLs per domain (with licence note). Keeps "what we ingest" out of code and makes adding a domain a YAML edit.
5. **`tests/conftest.py`** for shared fixtures (fake LLM, test DB).
6. Project root is this folder (`D:\AgenticVoiceInterviewer`), not a nested `AI-Voice-Interviewer/`.

---

## 2. Proposed architecture

```text
┌──────────────────────── Streamlit (frontend) ────────────────────────┐
│ Pages: Resume Interview | Topic Interview | Interview History         │
│ components/avatar.py  → HTML/JS: <audio> + 2D avatar (idle/speaking)  │
│ st.audio_input (mic)  +  text area (typed answer fallback)            │
│ st.session_state: thread_id, candidate_id, current question_id        │
└───────────────────────────────┬──────────────────────────────────────┘
                                │ HTTP (JSON, multipart for audio/PDF)
┌───────────────────────────────▼──────────────────────────────────────┐
│ FastAPI (backend/api)                                                 │
│  resume_routes  interview_routes  report_routes                       │
│        │                │                                             │
│        ▼                ▼                                             │
│  services/interview_service.py  ← coordinates everything below        │
│    • start graph / resume graph with Command(resume=answer)           │
│    • speech_to_text.py (Faster-Whisper, loaded once)                  │
│    • text_to_speech.py (edge-tts)                                     │
│    • resume_parser.py (pypdf)                                         │
└───────┬──────────────────────────────┬───────────────────────────────┘
        │                              │
┌───────▼──────── LangGraph ───────┐   │
│ Planner → QuestionGen → present  │   │
│ → await_answer (interrupt)       │   │
│ → Evaluator → Manager ─┬─► ...   │   │
│                        └─► Report│   │
│ agents use: llm_service, tools,  │   │
│ knowledge_base.retriever         │   │
└───┬───────────────┬──────────────┘   │
    │               │                  │
┌───▼─────────┐ ┌───▼───────────┐ ┌────▼──────────────────────┐
│ llm_service │ │ ChromaDB      │ │ PostgreSQL                │
│ Gemini →    │ │ doc chunks +  │ │ • LangGraph checkpoints   │
│ Groq →      │ │ metadata      │ │   (short-term, per thread)│
│ Cohere      │ │ (bge-small    │ │ • candidates, interviews, │
│             │ │  embeddings)  │ │   questions(+embedding),  │
└─────────────┘ └───────────────┘ │   evaluations, summaries  │
                                  │   (long-term)             │
                                  └───────────────────────────┘
```

Separation rules:
- **Frontend** knows only HTTP endpoints and `thread_id`. No LLM or graph code.
- **API layer** handles files, audio, transcription, TTS and graph start/resume. No interview reasoning.
- **Graph** does interview reasoning only. It never sees audio, only transcript text.
- **Avatar** is pure frontend and does not know the graph exists.

Key libraries (to be pinned in `requirements.txt` in Phase 1): `langgraph`, `langgraph-checkpoint-postgres`, `psycopg[binary,pool]`, `langchain-google-genai`, `langchain-groq`, `langchain-cohere`, `pydantic`, `pydantic-settings`, `fastapi`, `uvicorn`, `python-multipart`, `streamlit`, `requests`, `faster-whisper`, `edge-tts`, `chromadb`, `sentence-transformers`, `pypdf`, `beautifulsoup4`, `pyyaml`, `sqlalchemy`, `pytest`.

Embedding model: `BAAI/bge-small-en-v1.5` (384-dim, small, good retrieval quality on CPU). Will be validated by the retrieval evaluation in Phase 2, not assumed.

---

## 3. LangGraph interrupt/resume flow

### 3.1 Graph

```text
START
  │  (conditional entry on state["mode"])
  ├── mode == "resume" ──► prepare_resume_context ─┐
  └── mode == "topic"  ──► prepare_topic_context ──┤
                                                   ▼
                                    load_candidate_history   (Postgres: weak concepts, past questions)
                                                   ▼
                                           planner_agent
                                                   ▼
                              ┌──────────► question_agent    (RAG + dedupe; writes pending_question)
                              │                    ▼
                              │            present_question  (saves question to Postgres, marks it "asked")
                              │                    ▼
                              │            await_answer      ← interrupt(pending_question)   ⏸ graph pauses
                              │                    ▼           (resumes with answer text)
                              │            evaluator_agent
                              │                    ▼
                              │            manager_agent     (rules first, LLM only if ambiguous)
                              │                    ▼
                              │         route_after_manager (edges.py)
                              ├── "follow_up"  ────┤
                              ├── "next_question" ─┤
                              ├── "next_topic" ────┘
                              └── "finish" ──► report_agent ──► save_interview_summary ──► END
```

Mode selection is a **conditional entry edge**, not an agent node (as the spec requires).

### 3.2 One turn, step by step

1. `POST /interviews` → API creates `thread_id = uuid4()`, calls `graph.invoke(initial_input, config={"configurable": {"thread_id": ...}})`.
2. Graph runs Planner → Question Generator → present_question → await_answer, where `interrupt({...question...})` pauses it. The checkpointer has already saved state to Postgres.
3. `invoke` returns; the result contains `__interrupt__` with the question payload. API generates TTS audio and returns `{thread_id, question_id, text, audio_base64}`.
4. Candidate answers by voice or text:
   - `POST /interviews/{thread_id}/answer/audio` → Faster-Whisper → transcript
   - `POST /interviews/{thread_id}/answer/text` → text as-is
   Both then call the same function in `interview_service`.
5. Before resuming, the service checks `graph.get_state(config)`: there must be a pending interrupt, and its `question_id` must match the submitted one. Otherwise → `409 Conflict` (protects against double-click / Streamlit rerun).
6. `graph.invoke(Command(resume={"question_id": ..., "answer": transcript, "input_type": "audio"}), config)`.
7. `await_answer` re-runs (only the interrupt line, which now returns the answer), writes it into state, then Evaluator → Manager → route → either back to Question Generator (which ends at the next `interrupt`) or to Report → END.

### 3.3 Why this prevents duplicate questions and survives restarts

- `question_agent` finished in an **earlier super-step** and is checkpointed; on resume LangGraph continues from `await_answer`, so it never regenerates the current question.
- `await_answer` has no side effects before `interrupt()`, so re-running it is harmless.
- `present_question` writes to Postgres with `question_id` as the primary key (upsert), so even a crash-and-retry cannot insert it twice.
- **App restart:** state lives in Postgres. `GET /interviews/{thread_id}` reads `graph.get_state()` and returns the pending question again. Streamlit stores `thread_id` in session state and also lists unfinished interviews on the History page so a closed tab can resume.

---

## 4. LLM providers and fallback

### 4.1 One service, one function

`services/llm_service.py` exposes essentially one call used by all five agents:

```text
generate_structured(prompt_messages, output_model: type[BaseModel], agent_name) -> (BaseModel, LLMCallInfo)
```

(plus `generate_text(...)` for the few free-text cases.) Providers are built **once** at import/startup from `.env`:

```env
PRIMARY_LLM=gemini
FALLBACK_LLM_1=groq
FALLBACK_LLM_2=cohere
GEMINI_MODEL=gemini-3.5-flash-lite
GROQ_MODEL=openai/gpt-oss-120b
COHERE_MODEL=command-a-03-2025
LLM_TIMEOUT_SECONDS=30
LLM_MAX_RETRIES_PER_PROVIDER=1
```

Each provider is a LangChain chat model (`ChatGoogleGenerativeAI`, `ChatGroq`, `ChatCohere`) so the invocation interface is identical. I deliberately **do not** use LangChain's built-in `.with_fallbacks()`, because we need to decide which errors may fall through and log every switch. Our own loop is about 40 readable lines.

### 4.2 Fallback algorithm

```text
for provider in [PRIMARY, FALLBACK_1, FALLBACK_2]:
    for attempt in range(1 + MAX_RETRIES):
        try:
            raw = provider.invoke(messages, timeout=...)       # JSON-schema / JSON mode
            result = output_model.model_validate_json(raw)     # Pydantic validation
            log(provider, duration, tokens) ; return result
        except PermanentError:     # 401/403 bad key, 400 bad request, model not found
            log ; break            # do NOT retry this provider, try next one
        except RecoverableError:   # 429, quota, 5xx, timeout, connection error
            log ; short backoff (and honour Retry-After if small) ; then retry once or move on
        except ValidationError:    # model returned JSON that fails Pydantic
            retry once with the validation error appended, then move on
raise AllProvidersFailedError   → API returns 503 with a clear message; interview state is safe in the checkpoint and can be resumed later
```

Error classification is a small explicit function mapping HTTP status codes / exception types from each SDK into `recoverable` vs `permanent`. A provider with a missing key is simply skipped at startup (logged once), not retried.

### 4.3 Logging

Every call logs: agent, provider, model, attempt, duration ms, input/output tokens (when the provider returns usage metadata), fallback reason. Never the API key, never the full resume text (only lengths/IDs). These logs feed the measured latency/token numbers in the README.

### 4.4 Call budget (why free tiers matter)

| Step | Calls |
|---|---|
| Planner | 1 |
| Per question: generator | 1 (+1 if duplicate detected and regenerated) |
| Per answer: evaluator | 1 |
| Per answer: manager | 0 for most turns (rules), 1 when ambiguous |
| Report | 1 |
| **30-min interview (≈13 questions)** | **≈ 30 to 45 calls** |

I'll design prompts to stay compact (retrieved context capped at ~3 chunks) to respect Groq's 8K tokens/min.

---

## 5. The five agents

Each agent = a function in `agents/` that reads state, calls deterministic tools, optionally retrieves docs, makes **one** structured LLM call (validated by Pydantic), applies Python checks to the result, and returns a state update. Prompts live in `prompts/`.

Where LLM tool calling is used: sparingly. Most "tools" are deterministic Python functions called directly (spec section 13). I will not force LLM tool calling where a direct call is clearer and cheaper; Groq also cannot combine tool calling with structured output. This is a deliberate trade-off I will document.

### Agent 1: Interview Planner
- **Input:** candidate profile (resume skills/projects/experience + optional JD) or selected topics + difficulty; duration; candidate history (weak concepts, past topic scores) from Postgres; concept catalogue (`concepts.yaml`).
- **Does:** LLM produces `InterviewPlan`: topics with importance (critical/high/medium/low), target concepts per topic, starting difficulty, rationale. Then **Python** allocates the question budget (15 min → 6-8, 30 min → 10-15) proportionally to importance weights, adds weight to previously weak concepts and to JD-required-but-weak-on-resume skills, and caps per-topic quotas.
- **Why it's agentic:** decides where interview attention goes using resume/JD gap analysis and history; the numeric allocation is deterministic and testable.

### Agent 2: Question Generator
- **Input:** current topic/concept from plan, difficulty, previous questions + evaluations in this interview, previous questions from earlier interviews, manager's instruction (follow-up on missing concept X / harder / new topic).
- **Does:** retrieves 2-3 doc chunks for the concept (Chroma, topic-filtered) → LLM returns `GeneratedQuestion` (text, type, concept, difficulty, expected key points, source refs) → **duplicate check** via embedding cosine similarity against this interview's and past interviews' questions → if above threshold (e.g. 0.85, tuned in Phase 5), regenerate once with "avoid these" or move to the next uncovered concept.
- Expected key points + sources are stored with the question and later reused by the Evaluator (grounding).

### Agent 3: Answer Evaluator
- **Input:** question, expected key points, retrieved doc context, rubric, candidate answer (transcript).
- **Does:** LLM returns `Evaluation`: per-dimension scores (correctness, relevance, depth, clarity, 0-10) each with a short justification, `covered_concepts`, `missing_concepts`, `inaccuracies`, feedback. Rubric has explicit anchors (e.g. correctness 8-10 = all key points correct, no errors; 4-7 = partially...). Python then validates: scores clamped 0-10, missing concepts ⊆ expected key points, overall score computed in Python with fixed weights (not by the LLM).
- **Safety:** answer is wrapped in clearly delimited `<candidate_answer>` tags, the system prompt says it is untrusted data, and transcription noise/grammar must not reduce scores. Prompt-injection examples are in the evaluator test dataset.
- **Measured** in Phase 3 against ~20 hand-scored answers: MAE, ranking, repeated-run variance, missing-concept recall.

### Agent 4: Interview Manager (hybrid)
- **Deterministic rules first** (pure Python, fully unit-tested):
  - time budget exceeded or total question limit reached → `finish`
  - topic quota reached → `next_topic` (or `finish` if no topics left)
  - score below follow-up threshold on a critical/high concept and follow-ups for this concept < 2 → `follow_up` on the missing concept
  - all target concepts of topic covered with good scores → `next_topic`
  - strong score → `next_question` with difficulty +1; weak → difficulty −1
- **LLM only when ambiguous** (e.g. mid-range score on a medium concept with time left, or conflicting signals): returns `ManagerDecision` (action, reason, difficulty change, focus concept). Python validates the action is allowed by current limits.
- Each decision records `decided_by: "rule" | "llm"` for observability and README stats.
- The decision drives `edges.route_after_manager`, the conditional edge.

### Agent 5: Report Generator
- **Input:** all questions + evaluations of this interview, plan, previous interview summaries from Postgres.
- **Python computes** overall and topic-wise scores (weighted by importance), and the delta vs the previous interview for each shared topic/concept.
- **LLM writes** strengths, weaknesses, missing concepts, communication feedback, recommended learning topics (`InterviewReport`), given the computed numbers so it can't invent scores.
- Saves the summary, topic scores and weak concepts to Postgres for future personalisation.

---

## 6. Final folder structure

```text
D:\AgenticVoiceInterviewer\
├── frontend/
│   ├── app.py
│   ├── api_client.py                 # tiny wrapper around requests to the FastAPI backend
│   ├── pages/
│   │   ├── 1_Resume_Interview.py
│   │   ├── 2_Topic_Interview.py
│   │   └── 3_Interview_History.py
│   └── components/
│       ├── avatar.py                 # HTML/JS: avatar + synced <audio> playback
│       └── interview_ui.py           # shared question/answer/report widgets
├── backend/
│   ├── main.py  config.py  schemas.py
│   ├── api/        interview_routes.py  resume_routes.py  report_routes.py
│   ├── agents/     planner_agent.py  question_agent.py  evaluator_agent.py  manager_agent.py  report_agent.py
│   ├── prompts/    planner_prompts.py  question_prompts.py  evaluator_prompts.py  manager_prompts.py  report_prompts.py
│   ├── tools/      resume_tools.py  question_tools.py  evaluation_tools.py  memory_tools.py  knowledge_tools.py
│   ├── graph/      state.py  nodes.py  edges.py  workflow.py  checkpointer.py
│   ├── services/   llm_service.py  speech_to_text.py  text_to_speech.py  resume_parser.py  interview_service.py
│   ├── database/   connection.py  models.py  repository.py
│   └── knowledge_base/
│       ├── ingestion.py  loaders.py  chunking.py  embeddings.py  retriever.py
│       ├── concepts.yaml
│       └── sources.yaml              # NEW: curated doc URLs per domain
├── data/  uploads/  knowledge_base/ (raw downloaded docs)  chroma/ (vector store)
├── evaluation/  evaluator_dataset.json  retrieval_dataset.json  evaluate_system.py
├── tests/  conftest.py (NEW)  test_agents.py  test_graph.py  test_memory.py  test_tools.py
│           test_knowledge_base.py  test_evaluator.py  test_api.py  test_llm_service.py (NEW)
├── docs/ARCHITECTURE_PROPOSAL.md
├── .env.example  .gitignore  requirements.txt  Dockerfile  docker-compose.yml
├── PROJECT_STATUS.md  README.md
```

Changes vs your structure, with reasons:
- `audio_player.py` merged into `avatar.py`: audio and animation **must** be in the same JS component to sync (issue C). Two files would just pass data back and forth.
- `frontend/api_client.py`: keeps HTTP calls out of the three pages (avoids duplicating request code).
- `sources.yaml`, `conftest.py`, `test_llm_service.py`: explained in 1.4; fallback is important enough for its own test file.
- `data/chroma/`: persistent Chroma directory.

Files are created only in the phase that fills them; no empty placeholders.

---

## 7. Development phases

Before each phase I list the files to create/modify, then implement, run tests, fix, and update `PROJECT_STATUS.md`.

| Phase | Deliverable | Notes vs spec |
|---|---|---|
| **1. Foundation + text-only loop** | git init, venv, `requirements.txt`, config, schemas, `llm_service` with full fallback, graph with Postgres checkpointer, interrupt/resume, basic versions of all 5 agents, FastAPI start/answer/state endpoints, minimal Streamlit text page. **Done when:** a full text interview runs end-to-end, survives an API restart mid-interview, and tests (mocked LLM) pass + one real-provider smoke test. | Checkpointer + basic Evaluator/Report pulled in (1.4) |
| **1b. Voice/avatar spike** | Avatar component playing an Edge TTS clip with sync, `st.audio_input` → Faster-Whisper transcript. Measure transcription time for base/small on your CPU. | New, short; de-risks Phases 7-8 |
| **2. RAG** | `sources.yaml` (~8-15 pages per domain), loaders, cleaning, heading-aware chunking, `concepts.yaml`, bge-small embeddings, Chroma with metadata, retriever with topic filter, 15-20 retrieval queries, hit-rate@k script, chunk-size comparison (at least 2 settings). | — |
| **3. Evaluator** | Rubric, grounding in expected points + docs, ~20 hand-scored answers incl. prompt injection, MAE / ranking / 3-run consistency / missing-concept recall. | — |
| **4. Manager + adaptive routing** | Full rule set, LLM path for ambiguous cases, difficulty adjustment, topic transitions, time/question limits; unit tests per rule. | — |
| **5. Long-term memory** | Postgres tables, history retrieval before planning, question embeddings + semantic dedupe, interview summaries, score comparison. | Checkpointer already done in 1 |
| **6. Resume + topic modes** | pypdf parsing, profile extraction, JD gap analysis, topic/difficulty/duration selection, 15/30-min configs. | — |
| **7. Voice** | Production STT/TTS services, audio endpoint, error handling, text fallback everywhere. | Builds on 1b |
| **8. Avatar + UI** | Final avatar (SVG + CSS/JS animation), full Streamlit pages, history + report views. | Builds on 1b |
| **9. Docker + final quality** | Install Docker Desktop, Dockerfile (one image for API + UI, two services), compose with Postgres volume, integration tests, measured latency/tokens, README with diagrams and "Design Decisions and Trade-offs", 2-minute demo script. | Needs Docker Desktop |

---

## 8. Main risks and mitigations

| Risk | Likelihood | Mitigation |
|---|---|---|
| Gemini free-tier daily quota too small for a full interview | High (for 3.8 Flash) | Flash-Lite default; model via env; fallback chain; quota errors classified as recoverable so the interview continues on Groq/Cohere. |
| Groq 8K tokens/min | Medium | Compact prompts, ≤3 chunks, short history summaries instead of full transcripts; honour `Retry-After`. |
| Cohere 1,000 calls/month | Medium | It's the last fallback; usage logged so you can see consumption. |
| Different providers return slightly different JSON | Medium | One provider-neutral Pydantic schema (no unsupported constraints), Python-side validation, one corrective retry, then next provider. |
| Evaluator scores inconsistent between providers | Medium | Explicit anchored rubric, Python-computed overall score, consistency measured per provider in Phase 3 and reported honestly. |
| Faster-Whisper slow on laptop CPU | Medium | `base` default, VAD filter on, model loaded once; measured in 1b; typed answers always available. |
| Edge TTS endpoint breaks | Medium | Text always shown; interview continues without audio. |
| Browser blocks autoplay / mic permission | Medium | Play button fallback; typed answer fallback; clear error text. |
| Streamlit rerun causes duplicate submissions | Medium | Session-state flags + server-side `question_id` check (409). |
| Doc websites change / licensing | Low | Curated URL list, raw copies saved locally with source URL; only official docs whose licences allow reuse (PSF, BSD, MIT, Apache-2.0); attribution in metadata and README. |
| `sentence-transformers` pulls PyTorch (~large download) | Certain | CPU-only torch wheel; documented in README; shared single model instance for RAG + dedupe. |
| Scope creep / code size | Medium | Phase gates with your review; nothing beyond the spec without asking. |

---

## 9. Approved decisions (2 December 2026)

1. **Gemini model:** `gemini-3.5-flash-lite` as default, verified Stable with structured output support (see 1.2). `gemini-3.8-flash` / `gemini-3.6-flash` remain valid `.env` switches. In Phase 1, a live smoke test also confirms the model ID works with your actual key.
2. **Spec adjustments in 1.4:** approved, with two limits:
   - Phase 1 stays focused on a **working text-only interview loop**. All five agents exist, but only in a basic form: no RAG, no long-term memory, no semantic dedupe, no advanced manager rules yet.
   - The voice/avatar spike is a **small proof of concept** (one TTS clip through the avatar, one mic recording transcribed), not a full implementation.
3. **Checkpointer:** synchronous `PostgresSaver`.
4. **Postgres:** default `postgres` user; you set the password in `.env`. I create the `voice_interviewer` database.
5. **Docker Desktop:** deferred to Phase 9.
6. **API keys:** you add `GEMINI_API_KEY`, `GROQ_API_KEY`, `COHERE_API_KEY` to `.env` yourself. Keys never go in chat or in git.

Original scope and technologies are unchanged.

---

## 10. Phase 1 plan: foundation and text-only interview loop

### 10.1 Scope

**In Phase 1**
- Project setup: `git init`, virtual env, pinned `requirements.txt` (only Phase 1 packages; RAG/voice packages are added in their phases), `.env.example`, `.gitignore`.
- Config via `pydantic-settings`.
- All Pydantic schemas needed by the loop.
- `llm_service` with the **full** Gemini → Groq → Cohere fallback, error classification, timeouts, one retry, Pydantic validation, logging of provider/duration/tokens. (This is foundation, so it is complete in Phase 1, not basic.)
- LangGraph graph with the final node layout from section 3, sync `PostgresSaver`, `interrupt()` / `Command(resume=...)`.
- **Topic mode only** (resume mode is Phase 6). The conditional entry edge exists, and `mode="resume"` returns a clear "not available yet" error rather than a fake path.
- Basic agents:
  - Planner: LLM picks importance and target concepts for the selected topics; Python allocates the question budget (15 min → 6-8, 30 min → 10-15).
  - Question Generator: LLM question per planned concept and difficulty, with expected key points; sees previous questions in this interview (simple text list, no embeddings yet).
  - Evaluator: anchored rubric with 4 dimensions and missing concepts; answer treated as untrusted; overall score computed in Python. No RAG grounding yet.
  - Manager: deterministic rules only (time, total and topic limits, low score → one follow-up, good score → next). The LLM path comes in Phase 4.
  - Report: Python-computed overall and topic scores; LLM writes strengths, weaknesses and recommendations. No history comparison yet.
- FastAPI: create/start interview, get current question/state, submit text answer, get report.
- Minimal Streamlit topic page: pick topics, difficulty, duration; text Q&A; report at the end.
- Tests with a fake LLM plus one opt-in live test per provider.

**Not in Phase 1** (comes later as planned): RAG and `concepts.yaml` (2), evaluator dataset and metrics (3), LLM manager path and difficulty tuning (4), long-term Postgres tables, history and semantic dedupe (5), resume mode (6), voice (1b/7), avatar (1b/8), Docker (9).

### 10.2 Files Phase 1 creates

| File | Purpose |
|---|---|
| `.gitignore` | venv, `.env`, `data/`, caches |
| `.env.example` | All settings with safe defaults, empty keys |
| `requirements.txt` | Pinned Phase 1 dependencies |
| `PROJECT_STATUS.md` | Phase checklist, what is tested, known issues |
| `README.md` | Short setup and run instructions for now; fully written in Phase 9 |
| `backend/__init__.py` (+ one per backend subpackage) | Package markers so imports work (empty by Python convention) |
| `backend/config.py` | Settings loaded from `.env` |
| `backend/schemas.py` | `InterviewRequest`, `PlannedTopic`, `InterviewPlan`, `GeneratedQuestion`, `Evaluation`, `ManagerDecision`, `InterviewReport`, API request/response models |
| `backend/main.py` | FastAPI app; builds the pool, checkpointer and graph once at startup |
| `backend/services/llm_service.py` | Provider setup, fallback loop, error classification, logging |
| `backend/services/interview_service.py` | Start/resume graph, duplicate-submit (409) check, read state for the API |
| `backend/database/connection.py` | Creates the `voice_interviewer` DB if missing; psycopg connection pool |
| `backend/graph/state.py` | `InterviewState` TypedDict |
| `backend/graph/checkpointer.py` | `PostgresSaver` setup (`.setup()` creates its tables) |
| `backend/graph/nodes.py` | `prepare_topic_context`, `present_question`, `await_answer` (interrupt only) and wrappers calling the agents |
| `backend/graph/edges.py` | Entry routing by mode; routing from manager decision |
| `backend/graph/workflow.py` | Builds and compiles the `StateGraph` |
| `backend/agents/planner_agent.py` | Basic planner + Python question allocation |
| `backend/agents/question_agent.py` | Basic question generation |
| `backend/agents/evaluator_agent.py` | Basic rubric evaluation |
| `backend/agents/manager_agent.py` | Deterministic routing rules |
| `backend/agents/report_agent.py` | Score aggregation + LLM narrative |
| `backend/prompts/planner_prompts.py`, `question_prompts.py`, `evaluator_prompts.py`, `report_prompts.py` | Prompt templates |
| `backend/tools/evaluation_tools.py` | Weighted overall score and topic-score calculation (deterministic) |
| `backend/api/interview_routes.py` | Interview endpoints |
| `frontend/app.py` | Streamlit entry/home |
| `frontend/api_client.py` | Calls to the FastAPI backend |
| `frontend/pages/2_Topic_Interview.py` | Text-only topic interview page |
| `tests/conftest.py` | Fake LLM fixture, test DB/checkpointer fixture |
| `tests/test_llm_service.py` | Fallback order, permanent vs recoverable errors, validation retry, all-fail; opt-in live tests |
| `tests/test_agents.py` | Each basic agent with the fake LLM; question allocation; manager rules |
| `tests/test_graph.py` | Interrupt → resume → next question; no duplicate question on resume; state survives rebuilding the graph (restart) |
| `tests/test_api.py` | Start, answer, 409 on stale question_id, report |

`manager_prompts.py` is **not** created in Phase 1 because the manager makes no LLM call until Phase 4 (no empty files). `resume_routes.py`, `report_routes.py`, `database/models.py`, `database/repository.py` and the other tool files arrive with the phases that use them. The report endpoint lives in `interview_routes.py` until `report_routes.py` gets its history endpoints in Phase 5.

### 10.3 Phase 1 is done when

1. `pytest` passes (mocked LLM, real local Postgres for checkpointer tests).
2. Live smoke test: each provider with your keys returns a valid `GeneratedQuestion`. Any that fail are reported honestly.
3. Fallback is shown working: with an invalid Gemini model forced, the call falls through to Groq, and the log shows it.
4. A complete 15-minute topic interview runs end-to-end in Streamlit with typed answers and produces a report.
5. Stopping and restarting the API mid-interview, then reloading the page, shows the same pending question, and answering continues correctly.
6. `PROJECT_STATUS.md` records what was tested and any known issues.

### 10.4 Phase 1b: voice/avatar proof of concept (after Phase 1)

A small proof of concept. Its file list will be confirmed before starting. Expected: `backend/services/text_to_speech.py`, `backend/services/speech_to_text.py` (the real services, kept small), `frontend/components/avatar.py` (simple SVG avatar with idle and speaking states synced to `<audio>` events), plus one temporary Streamlit page to try them. It answers three questions: does autoplay plus sync work in your browser, does `st.audio_input` work, and how long does Faster-Whisper `base`/`small` take on your CPU.
