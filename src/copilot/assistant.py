"""AI Maintenance Copilot service: local TF-IDF RAG + SQLite context + optional LLM.

SAFETY: This assistant provides decision support only. It never approves tickets,
authorizes machine shutdown, or executes safety-critical actions.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sqlalchemy.orm import Session

from src.db.models import (
    AnomalyEventRecord,
    CopilotMessage,
    EngineRecord,
    MaintenanceTicket,
    PredictionRecord,
    RULPredictionRecord,
    SHAPExplanationRecord,
)


class MaintenanceCopilotService:
    """Grounded conversational assistant over project docs and live SQLite telemetry."""

    def __init__(self, project_root: str | Path | None = None) -> None:
        self.project_root = Path(project_root) if project_root else Path(__file__).resolve().parents[2]
        self._chunks: list[dict[str, str]] = []
        self._vectorizer: TfidfVectorizer | None = None
        self._matrix = None

    def _build_index(self) -> None:
        if self._vectorizer is not None:
            return
        chunks: list[dict[str, str]] = []
        doc_paths = [self.project_root / "README.md"]
        for folder in ("docs", "reports"):
            p = self.project_root / folder
            if p.exists():
                doc_paths.extend(sorted(p.glob("*.md")))

        for path in doc_paths:
            if not path.exists():
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            rel = path.relative_to(self.project_root).as_posix()
            # Split by markdown headings into concise chunks
            sections = re.split(r"\n(?=#{1,3}\s)", text)
            for idx, sec in enumerate(sections):
                clean = sec.strip()
                if len(clean) >= 40:
                    chunks.append({"source": f"{rel}#section-{idx+1}", "text": clean[:1200]})

        if not chunks:
            chunks.append({
                "source": "builtin-safety",
                "text": "PredictX monitors NASA C-MAPSS FD001 turbofan engines with failure risk (RUL<=30), RUL regression (RUL_MAX=125), SHAP explainability, and Isolation Forest anomaly detection.",
            })

        self._chunks = chunks
        self._vectorizer = TfidfVectorizer(stop_words="english", max_features=3000)
        self._matrix = self._vectorizer.fit_transform([c["text"] for c in chunks])

    def retrieve_docs(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        self._build_index()
        assert self._vectorizer is not None and self._matrix is not None
        q_vec = self._vectorizer.transform([query])
        sims = cosine_similarity(q_vec, self._matrix).ravel()
        order = np.argsort(sims)[::-1][:top_k]
        results = []
        for idx in order:
            score = float(sims[int(idx)])
            if score > 0.02:
                results.append({
                    "source": self._chunks[int(idx)]["source"],
                    "score": round(score, 4),
                    "excerpt": self._chunks[int(idx)]["text"][:450],
                })
        return results

    def retrieve_engine_context(self, db: Session, engine_id: int | None) -> dict[str, Any]:
        ctx: dict[str, Any] = {}
        if engine_id is not None:
            eid = int(engine_id)
            eng = db.query(EngineRecord).filter(EngineRecord.unit_id == eid).first()
            pred = (
                db.query(PredictionRecord)
                .filter(PredictionRecord.unit_id == eid)
                .order_by(PredictionRecord.created_at.desc())
                .first()
            )
            rul = (
                db.query(RULPredictionRecord)
                .filter(RULPredictionRecord.engine_id == eid)
                .order_by(RULPredictionRecord.created_at.desc())
                .first()
            )
            anom = (
                db.query(AnomalyEventRecord)
                .filter(AnomalyEventRecord.engine_id == eid)
                .order_by(AnomalyEventRecord.created_at.desc())
                .first()
            )
            shap_rec = (
                db.query(SHAPExplanationRecord)
                .filter(SHAPExplanationRecord.engine_id == eid)
                .order_by(SHAPExplanationRecord.created_at.desc())
                .first()
            )
            tickets = (
                db.query(MaintenanceTicket)
                .filter(MaintenanceTicket.engine_id == eid)
                .order_by(MaintenanceTicket.created_at.desc())
                .limit(5)
                .all()
            )
            ctx["engine_id"] = eid
            ctx["engine_summary"] = {
                "last_cycle": eng.last_cycle if eng else (pred.cycle if pred else None),
                "failure_probability": pred.failure_probability if pred else None,
                "risk_level": pred.risk_level if pred else None,
                "predicted_rul_cycles": rul.predicted_rul_cycles if rul else None,
                "urgency_level": rul.urgency_level if rul else None,
                "anomaly_score": anom.anomaly_score if anom else None,
                "is_anomaly": anom.is_anomaly if anom else None,
            }
            if shap_rec:
                ctx["latest_shap"] = {
                    "summary": shap_rec.explanation_summary,
                    "top_features": json.loads(shap_rec.top_contributing_json or "[]")[:5],
                }
            ctx["tickets"] = [
                {"id": t.id, "status": t.status, "priority": t.priority, "title": t.title}
                for t in tickets
            ]
        else:
            top_engines = (
                db.query(EngineRecord)
                .order_by(EngineRecord.last_failure_probability.desc())
                .limit(5)
                .all()
            )
            ctx["fleet_highest_risk"] = [
                {
                    "engine_id": e.unit_id,
                    "cycle": e.last_cycle,
                    "failure_probability": e.last_failure_probability,
                    "risk_level": e.last_risk_level,
                    "predicted_rul": e.last_predicted_rul,
                }
                for e in top_engines
            ]
        return ctx

    def _call_optional_llm(self, prompt: str) -> tuple[str | None, str]:
        api_key = os.getenv("OPENAI_API_KEY") or os.getenv("COPILOT_API_KEY")
        if not api_key:
            return None, "local_rag_fallback"

        base_url = os.getenv("COPILOT_API_BASE", "https://api.openai.com/v1").rstrip("/")
        model = os.getenv("COPILOT_MODEL", "gpt-4o-mini")
        try:
            resp = requests.post(
                f"{base_url}/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={
                    "model": model,
                    "messages": [
                        {
                            "role": "system",
                            "content": (
                                "You are PredictX AI Maintenance Copilot. Answer strictly using the provided "
                                "database telemetry and documentation excerpts. Never invent sensor values. "
                                "Distinguish observed model facts from recommendations. Never approve tickets "
                                "or authorize machine shutdowns."
                            ),
                        },
                        {"role": "user", "content": prompt},
                    ],
                    "temperature": 0.2,
                    "max_tokens": 450,
                },
                timeout=15,
            )
            resp.raise_for_status()
            data = resp.json()
            text = data["choices"][0]["message"]["content"].strip()
            return text, f"llm:{model}"
        except Exception:
            return None, "local_rag_fallback"

    def _deterministic_fallback(
        self,
        question: str,
        engine_id: int | None,
        ctx: dict[str, Any],
        docs: list[dict[str, Any]],
    ) -> str:
        lines: list[str] = []
        lines.append("### Observed Facts (From PredictX Database & Models)")

        if engine_id is not None:
            es = ctx.get("engine_summary", {})
            if es.get("failure_probability") is not None or es.get("predicted_rul_cycles") is not None:
                lines.append(
                    f"- **Engine {engine_id}** (Cycle `{es.get('last_cycle')}`): "
                    f"Failure probability = `{es.get('failure_probability')}` ({es.get('risk_level')} risk), "
                    f"Predicted RUL = `{es.get('predicted_rul_cycles')}` cycles ({es.get('urgency_level')} urgency), "
                    f"Anomaly score = `{es.get('anomaly_score')}` (Anomaly flag: `{es.get('is_anomaly')}`)."
                )
            else:
                lines.append(f"- No live predictions or telemetry are stored yet for **Engine {engine_id}**.")

            if ctx.get("latest_shap"):
                top_f = ", ".join(
                    f"`{f['feature']}` ({f['shap_value']:+.3f})"
                    for f in ctx["latest_shap"].get("top_features", [])[:3]
                )
                lines.append(f"- **Latest SHAP statistical contributions:** {top_f or 'N/A'}.")

            tickets = ctx.get("tickets", [])
            if tickets:
                t_str = "; ".join(f"#{t['id']} [{t['status']}/{t['priority']}] {t['title']}" for t in tickets[:3])
                lines.append(f"- **Recent Maintenance Tickets:** {t_str}.")
        else:
            fleet = ctx.get("fleet_highest_risk", [])
            if fleet:
                lines.append("- **Highest-Risk Monitored Engines:**")
                for e in fleet:
                    lines.append(
                        f"  - Engine `{e['engine_id']}` (Cycle {e['cycle']}): prob=`{e['failure_probability']}`, "
                        f"risk=`{e['risk_level']}`, RUL=`{e['predicted_rul']}`"
                    )
            else:
                lines.append("- No engine telemetry has been recorded in the database yet. Run a prediction or Digital Twin simulation first.")

        lines.append("\n### Recommended Next Steps (Decision Support Only)")
        lines.append("- Verify sensor trends (e.g., `s4` T50, `s11` Ps30, `s12` phi) on the Explainable AI and Anomaly Detection pages.")
        lines.append("- If risk is HIGH or RUL <= 30 cycles, create or review a maintenance ticket in **Pending Approvals** (requires human authorization).")
        lines.append("- *Safety Notice:* This Copilot provides decision support only and cannot approve tickets or authorize equipment shutdown.")

        if docs:
            lines.append("\n### Referenced Project Documents")
            for d in docs:
                lines.append(f"- `{d['source']}` (relevance `{d['score']}`)")
        return "\n".join(lines)

    def chat(
        self,
        db: Session,
        message: str,
        engine_id: int | None = None,
        session_id: str = "default",
    ) -> dict[str, Any]:
        # Extract engine_id from natural language if not explicitly passed
        if engine_id is None:
            m = re.search(r"engine\s*#?\s*(\d+)", message, re.IGNORECASE)
            if m:
                engine_id = int(m.group(1))

        docs = self.retrieve_docs(message, top_k=3)
        ctx = self.retrieve_engine_context(db, engine_id=engine_id)

        prompt = (
            f"User Question: {message}\n\n"
            f"Database Context:\n{json.dumps(ctx, indent=2)}\n\n"
            f"Documentation Excerpts:\n{json.dumps(docs, indent=2)}"
        )
        llm_reply, provider = self._call_optional_llm(prompt)
        reply = llm_reply if llm_reply is not None else self._deterministic_fallback(message, engine_id, ctx, docs)

        db.add(CopilotMessage(session_id=session_id, engine_id=engine_id, role="user", message=message, provider="user"))
        db.add(
            CopilotMessage(
                session_id=session_id,
                engine_id=engine_id,
                role="assistant",
                message=reply,
                citations_json=json.dumps([d["source"] for d in docs]),
                provider=provider,
            )
        )
        db.commit()

        return {
            "session_id": session_id,
            "engine_id": engine_id,
            "answer": reply,
            "provider": provider,
            "citations": docs,
            "safety_notice": "Decision support only. Human approval is required for all maintenance actions.",
        }
