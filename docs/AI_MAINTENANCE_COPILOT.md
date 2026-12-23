# AI Maintenance Copilot (RAG)

## Architecture
The AI Maintenance Copilot (`src/copilot/assistant.py`) runs comfortably on an 8 GB RAM CPU-only laptop:
1. **Document Retrieval (Local TF-IDF RAG):** Indexes `README.md`, `docs/*.md`, and `reports/*.md` using `scikit-learn` `TfidfVectorizer` + cosine similarity.
2. **Structured Telemetry Retrieval:** Queries SQLite (`predictx.db`) for the target engine's latest failure prediction, RUL, anomaly score, SHAP explanation, and maintenance tickets.
3. **Optional External LLM:** Configured via `OPENAI_API_KEY` / `COPILOT_API_KEY`, `COPILOT_API_BASE`, and `COPILOT_MODEL` environment variables. Never exposed to the frontend.
4. **Offline Deterministic Fallback:** When no API key is set or the LLM provider is unavailable, returns a structured, grounded engineering summary with citations.

## Safety Guardrails
- **Decision Support Only:** The Copilot never approves maintenance tickets, never authorizes machine shutdowns, and never invents sensor readings.
- **API:** `POST /copilot/chat`
- **Dashboard:** Page `7. AI Maintenance Copilot`.
