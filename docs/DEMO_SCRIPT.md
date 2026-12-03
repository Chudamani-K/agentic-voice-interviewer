# Two-minute demo script

Goal: show a real interview with voice, adaptive behaviour and the report in about two minutes.

## Before recording (5 minutes of preparation)

1. Start PostgreSQL, then the backend and the frontend:
   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn backend.main:app --port 8000
   .\.venv\Scripts\python.exe -m streamlit run frontend/app.py
   ```
2. Wait until the backend log says `Application startup complete` (models are loaded at startup).
3. Use a candidate ID that already has **one finished RAG interview** (for example `demo-candidate`), so the report
   can show progress. If you have none, run one short interview with weak answers first.
4. Browser at 100% zoom, full screen; allow the microphone once on the Topic Interview page.
5. Prepare two answers to say: one **partial** (to trigger a follow-up) and one **good**.

## Script

| Time | Show | Say |
|---|---|---|
| 0:00-0:15 | Home page | "This is an agentic voice interviewer. Five LangGraph agents plan the interview, ask questions grounded in official docs, evaluate answers, decide what to do next, and write a report." |
| 0:15-0:30 | Topic Interview: choose **RAG**, medium, 15 min, candidate `demo-candidate` → **Start interview** → **Start interview** in the overlay | "The planner reads my previous results first. I was weak on some RAG concepts last time, so it starts there." |
| 0:30-0:45 | Ava speaks the question (mouth moves with the audio), the question card shows the topic and tags | "The question was generated from the official documentation; Ava speaks it with Edge TTS." |
| 0:45-1:05 | Press the mic, give the **partial** answer, press again → *Processing* → *Whisper heard…* → **Submit answer** | "Whisper runs locally. I can check or fix the transcript before submitting. The evaluator scores it against expected key points with an explicit rubric." |
| 1:05-1:25 | Next screen: **Follow-up** tag and the reason under the question ("Follow-up (Rule/AI judgement): …"), plus "Last answer: x/10" feedback | "It noticed what I missed. Obvious cases are decided by rules; ambiguous ones by the LLM. Here it probes the exact gap." |
| 1:25-1:40 | Answer the follow-up **well** (voice or "Type") → next question is harder | "A strong answer raises the difficulty." |
| 1:40-2:00 | Open **History** → progress chart and concepts → **Open report** on a finished interview: scores, topic chart, comparison "RAG 3.0 → 5.2", question-by-question breakdown | "The report compares this interview with the previous one and lists what to study next. The weak concepts are stored in PostgreSQL and re-tested next time." |

Tip: a full interview takes longer than two minutes (each turn ≈ 11 s of model time). For the report part, open a
finished interview from History instead of finishing the live one on camera.

## If something goes wrong during the demo

- No sound: click **↻ Replay question** (browsers sometimes block autoplay).
- Microphone blocked: press **⌨ Type** and type the answer; the flow is identical.
- "AI providers unavailable": wait a few seconds and press **Retry**; the interview state is saved.
