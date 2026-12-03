# IntentMatch AI

Conversational job discovery and explainable recommendation engine built with FastAPI, SQLModel (SQLite), Google Gemini (`google-genai`), BM25 + semantic hybrid retrieval, and Streamlit.

## Architecture

1. **Candidate Understanding (`app/schemas/candidate.py`, `app/services/extraction.py`, `app/services/validation.py`)**
   - Extracts `facts`, `skills`, `constraints` (`hard`, `soft`, `alternative`), `gaps`, and `latest_raw_utterance` with evidence-quote grounding.
   - Incremental profile merging (`app/services/profile.py`) and append-only `preference_events`.
2. **Job Intelligence (`app/services/job_intelligence.py`, `app/models/tables.py`)**
   - One-to-one `JobIntelligence` linked to 10 curated demo jobs (`curated_demo`), tracking explicit provenance (`curated`, `inferred`, `unknown`) and unknown fields.
3. **Hybrid Retrieval (`app/services/retrieval.py`)**
   - Weighted BM25 keyword search + `google-genai` semantic embeddings (`JobEmbedding`) fused via Reciprocal Rank Fusion (RRF).
4. **Eligibility, Ranking & Explanation (`app/services/eligibility.py`, `app/services/ranking.py`, `app/services/explanation.py`)**
   - Independent hard-constraint filtering (`eligible`, `ineligible`, `insufficient_information`). Similarity scores never override hard constraints.
   - Multi-signal personalized ranking over eligible jobs only, with deterministic grounded explanations.
5. **Guided Conversational UX (`app/services/conversation.py`, `ui/app.py`)**
   - Deterministic readiness gate asks one targeted clarification question at a time for vague prompts (e.g., `"I want an AI Engineer job."`) and proceeds to recommendations once core dimensions are known.

## Local Setup (Windows)

```bat
.venv\Scripts\python.exe -m pip install -r requirements.txt
copy .env.example .env
```

Set `GEMINI_API_KEY` in `.env` for live Gemini extraction and embeddings.

Run FastAPI backend:
```bat
.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Run Streamlit UI (in a second terminal):
```bat
.venv\Scripts\python.exe -m streamlit run ui/app.py
```

Run tests:
```bat
.venv\Scripts\python.exe -m pytest -v
```

## Deployment

- **FastAPI Backend (Render / Railway):** Use `render.yaml` or `Procfile`. Configure `GEMINI_API_KEY` as a secret environment variable and verify `GET /health`.
- **Streamlit Frontend (Streamlit Community Cloud):** Point to `ui/app.py` and set `API_BASE_URL` in Streamlit Secrets to your deployed FastAPI URL.

## Dataset & Known Limitations

- The current dataset contains **10 curated demo jobs** (`dataset_label="curated_demo"`), clearly labeled in the API and UI as demo data rather than live verified job listings.
- Live Gemini extraction and `gemini-embedding-001` calls require a valid `GEMINI_API_KEY`; without one, extraction endpoints return `503` and retrieval gracefully uses BM25 keyword search.
