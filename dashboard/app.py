"""PredictX — 12-Page Industrial Predictive Maintenance SaaS Dashboard."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
LOG_PATH = Path(os.getenv("MONITORING_LOG_PATH", "monitoring_logs/predictions.jsonl"))
REPORT_DIR = Path("reports")

st.set_page_config(
    page_title="PredictX — Predictive Maintenance Platform",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle industrial SaaS styling
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    .stMetric { background-color: rgba(128, 128, 128, 0.06); padding: 0.75rem; border-radius: 0.5rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


def _api_get(path: str, params: dict | None = None, timeout: int = 5) -> dict | list | None:
    try:
        r = requests.get(f"{API_URL}{path}", params=params, timeout=timeout)
        if r.status_code == 200:
            return r.json()
        return {"_error": r.text, "_status": r.status_code}
    except Exception as exc:
        return {"_error": str(exc), "_status": 0}


def _api_post(path: str, payload: dict, timeout: int = 10) -> dict | None:
    try:
        r = requests.post(f"{API_URL}{path}", json=payload, timeout=timeout)
        if r.status_code in (200, 201):
            return r.json()
        return {"_error": r.text, "_status": r.status_code}
    except Exception as exc:
        return {"_error": str(exc), "_status": 0}


def _api_patch(path: str, payload: dict, timeout: int = 5) -> dict | None:
    try:
        r = requests.patch(f"{API_URL}{path}", json=payload, timeout=timeout)
        if r.status_code == 200:
            return r.json()
        return {"_error": r.text, "_status": r.status_code}
    except Exception as exc:
        return {"_error": str(exc), "_status": 0}


def _load_jsonl_logs() -> pd.DataFrame:
    if not LOG_PATH.exists():
        return pd.DataFrame()
    rows = []
    with LOG_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return pd.DataFrame(rows)


PAGES = [
    "1. Executive Overview",
    "2. Machine Health Monitoring",
    "3. Failure Prediction",
    "4. Remaining Useful Life",
    "5. Explainable AI",
    "6. Anomaly Detection",
    "7. AI Maintenance Copilot",
    "8. Maintenance Tickets",
    "9. Pending Approvals",
    "10. Digital Twin Simulator",
    "11. Cost Optimization",
    "12. Model & MLOps Monitoring",
]

with st.sidebar:
    st.title("⚙️ PredictX")
    st.caption("NASA C-MAPSS FD001 · Industrial AI Platform")
    page = st.radio("Navigation", PAGES, label_visibility="collapsed")
    st.divider()
    health = _api_get("/health")
    if isinstance(health, dict) and "_error" not in health:
        if health.get("model_loaded"):
            st.success(f"API Online · {health.get('model_name')} ({health.get('model_version')})")
        else:
            st.warning("API Online · Model Not Loaded")
        st.caption(
            f"RUL: {'✅' if health.get('rul_model_loaded') else '⚠️'} | "
            f"Anomaly: {'✅' if health.get('anomaly_model_loaded') else '⚠️'} | "
            f"DB: {'✅' if health.get('database_connected') else '❌'}"
        )
    else:
        st.error(f"API Unreachable ({API_URL})")

logs_df = _load_jsonl_logs()
telemetry = _api_get("/telemetry/summary")
telemetry_ok = isinstance(telemetry, dict) and "_error" not in telemetry

# ---------------------------------------------------------------------------
# 1. Executive Overview
# ---------------------------------------------------------------------------
if page == "1. Executive Overview":
    st.header("Executive Overview")
    st.caption("Fleet-wide health, active maintenance alerts, pending human approvals, and operational summary.")

    engines = telemetry.get("engines", []) if telemetry_ok else []
    tickets = _api_get("/tickets")
    tickets_list = tickets if isinstance(tickets, list) else []
    pending = _api_get("/approvals/pending")
    pending_list = pending if isinstance(pending, list) else []

    high_risk_count = sum(1 for e in engines if e.get("last_risk_level") == "HIGH")
    avg_rul_vals = [e["last_predicted_rul"] for e in engines if e.get("last_predicted_rul") is not None]
    avg_rul = f"{sum(avg_rul_vals) / len(avg_rul_vals):.1f} cyc" if avg_rul_vals else "N/A"

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Monitored Engines", len(engines) if engines else (int(logs_df["unit_id"].nunique()) if not logs_df.empty else 0))
    c2.metric("High-Risk Engines", high_risk_count)
    c3.metric("Avg Predicted RUL", avg_rul)
    c4.metric("Pending Human Approvals", len(pending_list))

    if engines:
        st.subheader("Fleet Risk & RUL Summary")
        st.dataframe(pd.DataFrame(engines), use_container_width=True, hide_index=True)
    elif not logs_df.empty:
        latest = logs_df.sort_values("cycle").groupby("unit_id", as_index=False).tail(1)
        st.dataframe(
            latest[["unit_id", "cycle", "failure_probability", "risk_level", "predicted_label", "timestamp"]],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No live predictions recorded yet. Use the **Digital Twin Simulator** or `simulator/replay.py` to stream engines.")

    if tickets_list:
        st.subheader("Recent Maintenance Tickets")
        st.dataframe(pd.DataFrame(tickets_list)[["id", "engine_id", "title", "priority", "status", "created_at"]].head(10), use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------------
# 2. Machine Health Monitoring
# ---------------------------------------------------------------------------
elif page == "2. Machine Health Monitoring":
    st.header("Machine Health Monitoring")
    st.caption("Live NASA C-MAPSS sensor telemetry (no fabricated vibration/humidity channels).")

    if logs_df.empty:
        st.info("No sensor telemetry logged yet. Run `python simulator/replay.py` or `/predict` first.")
    else:
        units = sorted(logs_df["unit_id"].unique().tolist())
        sel_unit = st.selectbox("Select Engine Unit", units)
        sub = logs_df[logs_df["unit_id"] == sel_unit].sort_values("cycle")
        if "sensors" in sub.columns and sub["sensors"].notna().any():
            sensor_df = pd.json_normalize(sub["sensors"])
            sensor_df["cycle"] = sub["cycle"].to_numpy()
            avail = [c for c in sensor_df.columns if c != "cycle"]
            chosen = st.multiselect("Sensors to Plot", avail, default=[c for c in ["s4", "s7", "s11", "s12"] if c in avail])
            if chosen:
                fig = go.Figure()
                for c in chosen:
                    fig.add_trace(go.Scatter(x=sensor_df["cycle"], y=sensor_df[c], mode="lines+markers", name=c))
                fig.update_layout(title=f"Engine {sel_unit} — Sensor Telemetry", xaxis_title="Cycle", yaxis_title="Reading")
                st.plotly_chart(fig, use_container_width=True)
        st.dataframe(sub[["timestamp", "unit_id", "cycle", "failure_probability", "risk_level", "latency_ms"]].tail(25), use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------------
# 3. Failure Prediction
# ---------------------------------------------------------------------------
elif page == "3. Failure Prediction":
    st.header("Failure Prediction (Binary Classification: RUL <= 30 Cycles)")
    st.caption("Cost-sensitive failure probability trajectories and active alerts.")

    if logs_df.empty:
        st.info("No failure predictions logged yet.")
    else:
        fig = px.line(
            logs_df.sort_values(["unit_id", "cycle"]),
            x="cycle",
            y="failure_probability",
            color=logs_df.sort_values(["unit_id", "cycle"])["unit_id"].astype(str),
            labels={"color": "Engine Unit", "failure_probability": "Failure Probability", "cycle": "Cycle"},
            title="Engine Failure Risk Trajectory",
        )
        fig.add_hline(y=0.60, line_dash="dash", line_color="red", annotation_text="HIGH (0.60)")
        fig.add_hline(y=0.30, line_dash="dot", line_color="orange", annotation_text="MEDIUM (0.30)")
        st.plotly_chart(fig, use_container_width=True)

        alerts = logs_df[logs_df["predicted_label"] == 1].sort_values("timestamp", ascending=False).head(30)
        st.subheader("Recent High-Risk / Alert Events")
        if alerts.empty:
            st.success("No failure alerts triggered yet.")
        else:
            st.dataframe(alerts[["timestamp", "unit_id", "cycle", "failure_probability", "risk_level", "model_version"]], use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------------
# 4. Remaining Useful Life
# ---------------------------------------------------------------------------
elif page == "4. Remaining Useful Life":
    st.header("Remaining Useful Life (RUL) Regression")
    st.caption("Separate regression task using piecewise-linear capped RUL (RUL_MAX = 125 cycles).")

    rul_res_path = REPORT_DIR / "rul_results.json"
    if rul_res_path.exists():
        rul_rep = json.loads(rul_res_path.read_text(encoding="utf-8"))
        st.subheader(f"Model Benchmark (Champion: `{rul_rep.get('champion_name')}`, RUL_MAX={rul_rep.get('rul_max')})")
        rows = []
        for mname, res in rul_rep.get("test_results", {}).items():
            last100 = res.get("last_cycle_100_engines", {})
            rows.append({
                "Model": mname,
                "Test All RMSE": res["all_cycles"]["rmse"],
                "Test All MAE": res["all_cycles"]["mae"],
                "Test All R²": res["all_cycles"]["r2"],
                "Last-100 RMSE": last100.get("rmse"),
                "Last-100 NASA Score": last100.get("nasa_score"),
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    rul_hist = telemetry.get("rul_history", []) if telemetry_ok else []
    if rul_hist:
        rdf = pd.DataFrame(rul_hist)
        st.subheader("Historical RUL Predictions (Stored in DB)")
        fig = px.line(
            rdf.sort_values(["engine_id", "cycle"]),
            x="cycle",
            y="predicted_rul_cycles",
            color=rdf.sort_values(["engine_id", "cycle"])["engine_id"].astype(str),
            title="Predicted RUL Degradation Trend",
            labels={"color": "Engine ID", "predicted_rul_cycles": "Predicted RUL (cycles)"},
        )
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(rdf.head(30), use_container_width=True, hide_index=True)
    else:
        st.info("No live RUL predictions stored yet. Step an engine in the **Digital Twin Simulator** or call `POST /rul/predict`.")

# ---------------------------------------------------------------------------
# 5. Explainable AI
# ---------------------------------------------------------------------------
elif page == "5. Explainable AI":
    st.header("Explainable AI (SHAP)")
    st.caption("Statistical feature contributions to model predictions. Note: SHAP does NOT prove physical causation.")

    eng_id = st.number_input("Engine Unit ID", min_value=1, max_value=100, value=31, step=1)
    if st.button("Compute Local SHAP Explanation", type="primary"):
        exp = _api_get(f"/explain/{int(eng_id)}")
        if isinstance(exp, dict) and "_error" not in exp:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Engine ID", exp["engine_id"])
            c2.metric("Cycle", exp["cycle"])
            c3.metric("Failure Prob", f"{exp['prediction']:.3f}")
            c4.metric("Risk Level", exp["risk_level"])
            st.info(exp["explanation_summary"])

            contrib_df = pd.DataFrame(exp["top_contributing_features"])
            if not contrib_df.empty:
                fig = px.bar(
                    contrib_df.sort_values("shap_value"),
                    x="shap_value",
                    y="feature",
                    orientation="h",
                    color="direction",
                    title=f"Local SHAP Feature Contributions — Engine {eng_id} ({exp['explainer_type']})",
                    color_discrete_map={"increases_risk": "#d62728", "decreases_risk": "#1f77b4"},
                )
                st.plotly_chart(fig, use_container_width=True)
                st.dataframe(contrib_df, use_container_width=True, hide_index=True)
        else:
            st.error(f"Could not explain Engine {eng_id}: {exp}")

    st.divider()
    st.subheader("Global Feature Importance")
    glob = _api_get("/explain/global/importance")
    if isinstance(glob, dict) and glob.get("features"):
        gdf = pd.DataFrame(glob["features"])
        val_col = [c for c in gdf.columns if c != "feature"][0]
        fig_g = px.bar(gdf.iloc[::-1], x=val_col, y="feature", orientation="h", title=f"Global Importance ({glob.get('model_name')})")
        st.plotly_chart(fig_g, use_container_width=True)

# ---------------------------------------------------------------------------
# 6. Anomaly Detection
# ---------------------------------------------------------------------------
elif page == "6. Anomaly Detection":
    st.header("Independent Anomaly Detection")
    st.caption("Unsupervised Isolation Forest / LOF trained strictly on healthy training cycles (separate from failure classifier and data drift).")

    anom_res_path = REPORT_DIR / "anomaly_results.json"
    if anom_res_path.exists():
        arep = json.loads(anom_res_path.read_text(encoding="utf-8"))
        st.subheader(f"Anomaly Detector Evaluation (Champion: `{arep.get('champion_name')}`)")
        st.json(arep.get("models", {}))

    anom_hist = telemetry.get("anomaly_history", []) if telemetry_ok else []
    if anom_hist:
        adf = pd.DataFrame(anom_hist)
        fig = px.line(
            adf.sort_values(["engine_id", "cycle"]),
            x="cycle",
            y="anomaly_score",
            color=adf.sort_values(["engine_id", "cycle"])["engine_id"].astype(str),
            title="Anomaly Score Timeline",
        )
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(adf.head(30), use_container_width=True, hide_index=True)
    else:
        st.info("No anomaly events stored yet. Run the **Digital Twin Simulator** or call `POST /anomaly/detect`.")

# ---------------------------------------------------------------------------
# 7. AI Maintenance Copilot
# ---------------------------------------------------------------------------
elif page == "7. AI Maintenance Copilot":
    st.header("AI Maintenance Copilot (RAG)")
    st.caption("Decision-support assistant grounded in SQLite telemetry and project documentation. Never approves tickets or shuts down equipment.")

    if "copilot_messages" not in st.session_state:
        st.session_state.copilot_messages = []

    col_e, _ = st.columns([1, 3])
    with col_e:
        target_eng = st.number_input("Optional Engine ID Context (0 = Fleet)", min_value=0, max_value=100, value=31, step=1)

    for msg in st.session_state.copilot_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_q = st.chat_input("Ask about engine risk, RUL, SHAP, anomalies, or inspection steps...")
    if user_q:
        st.session_state.copilot_messages.append({"role": "user", "content": user_q})
        with st.chat_message("user"):
            st.markdown(user_q)

        payload = {"message": user_q, "engine_id": int(target_eng) if target_eng > 0 else None, "session_id": "ui-session"}
        resp = _api_post("/copilot/chat", payload)
        if isinstance(resp, dict) and "_error" not in resp:
            ans = resp["answer"] + f"\n\n*Provider: `{resp['provider']}`*"
        else:
            ans = f"Copilot API error: {resp}"
        st.session_state.copilot_messages.append({"role": "assistant", "content": ans})
        with st.chat_message("assistant"):
            st.markdown(ans)

# ---------------------------------------------------------------------------
# 8. Maintenance Tickets
# ---------------------------------------------------------------------------
elif page == "8. Maintenance Tickets":
    st.header("Maintenance Ticket Management")

    with st.expander("Create New Maintenance Ticket", expanded=False):
        with st.form("create_ticket_form"):
            t_eng = st.number_input("Engine ID", min_value=1, max_value=100, value=31)
            t_title = st.text_input("Title", value="Inspect HPC/LPT thermal drift")
            t_desc = st.text_area("Description", value="High risk prediction or anomaly detected.")
            t_act = st.text_input("Recommended Action", value="Schedule borescope inspection and sensor check.")
            c1, c2, c3 = st.columns(3)
            t_prio = c1.selectbox("Priority", ["LOW", "MEDIUM", "HIGH", "CRITICAL"], index=2)
            t_tech = c2.text_input("Assigned Technician", value="Eng. Omar")
            t_req_app = c3.checkbox("Requires Human Approval", value=True)
            if st.form_submit_button("Create Ticket"):
                res = _api_post("/tickets", {
                    "engine_id": int(t_eng),
                    "title": t_title,
                    "description": t_desc,
                    "recommended_action": t_act,
                    "severity": t_prio,
                    "priority": t_prio,
                    "assigned_technician": t_tech or None,
                    "requires_approval": t_req_app,
                    "created_by": "dashboard_user",
                })
                if isinstance(res, dict) and "_error" not in res:
                    st.success(f"Created Ticket #{res['id']} ({res['status']})")
                else:
                    st.error(f"Failed: {res}")

    f1, f2 = st.columns(2)
    f_status = f1.selectbox("Filter Status", ["ALL", "OPEN", "IN_PROGRESS", "WAITING_FOR_APPROVAL", "APPROVED", "REJECTED", "COMPLETED", "CANCELLED"])
    f_prio = f2.selectbox("Filter Priority", ["ALL", "LOW", "MEDIUM", "HIGH", "CRITICAL"])

    params = {}
    if f_status != "ALL":
        params["status"] = f_status
    if f_prio != "ALL":
        params["priority"] = f_prio
    tickets = _api_get("/tickets", params=params)
    if isinstance(tickets, list) and tickets:
        tdf = pd.DataFrame(tickets)
        st.dataframe(tdf[["id", "engine_id", "title", "priority", "status", "assigned_technician", "created_at"]], use_container_width=True, hide_index=True)

        st.subheader("Update Ticket")
        u_id = st.selectbox("Select Ticket ID", [t["id"] for t in tickets])
        u_status = st.selectbox("New Status", ["OPEN", "IN_PROGRESS", "COMPLETED", "CANCELLED"])
        u_tech = st.text_input("Assign Technician", value="")
        if st.button("Update Ticket"):
            upd = _api_patch(f"/tickets/{u_id}", {"status": u_status, "assigned_technician": u_tech or None})
            if isinstance(upd, dict) and "_error" not in upd:
                st.success(f"Ticket #{u_id} updated to {upd['status']}")
            else:
                st.error(f"Update failed: {upd}")
    else:
        st.info("No tickets match the selected filters.")

# ---------------------------------------------------------------------------
# 9. Pending Approvals
# ---------------------------------------------------------------------------
elif page == "9. Pending Approvals":
    st.header("Human-in-the-Loop Pending Approvals")
    st.caption("Critical maintenance actions require explicit human review and authorization.")

    pending = _api_get("/approvals/pending")
    if isinstance(pending, list) and pending:
        for t in pending:
            with st.container(border=True):
                st.subheader(f"Ticket #{t['id']} — Engine {t['engine_id']} [{t['priority']}]")
                st.write(f"**Title:** {t['title']}")
                st.write(f"**Description:** {t['description']}")
                st.write(f"**Recommended Action:** {t['recommended_action']}")
                c1, c2 = st.columns(2)
                reviewer = c1.text_input("Reviewer Name", value="eng_supervisor", key=f"rev_{t['id']}")
                comments = c2.text_input("Comments", value="Reviewed predictions and SHAP.", key=f"com_{t['id']}")
                b1, b2 = st.columns(2)
                if b1.button("Approve", key=f"app_{t['id']}", type="primary"):
                    r = _api_post(f"/approvals/{t['id']}/approve", {"reviewer": reviewer, "comments": comments})
                    if isinstance(r, dict) and "_error" not in r:
                        st.success(f"Approved by {reviewer}")
                        st.rerun()
                    else:
                        st.error(r)
                if b2.button("Reject", key=f"rej_{t['id']}"):
                    r = _api_post(f"/approvals/{t['id']}/reject", {"reviewer": reviewer, "comments": comments})
                    if isinstance(r, dict) and "_error" not in r:
                        st.warning(f"Rejected by {reviewer}")
                        st.rerun()
                    else:
                        st.error(r)
    else:
        st.success("No tickets currently waiting for human approval.")

# ---------------------------------------------------------------------------
# 10. Digital Twin Simulator
# ---------------------------------------------------------------------------
elif page == "10. Digital Twin Simulator":
    st.header("Digital Twin / Interactive Machine Simulator")
    st.caption("Software simulation replaying NASA C-MAPSS FD001 engine trajectories with optional what-if perturbations (not physical factory hardware).")

    eng_resp = _api_get("/simulation/engines")
    avail_engines = eng_resp.get("engine_ids", [24, 31, 49, 81]) if isinstance(eng_resp, dict) else [24, 31, 49, 81]

    c1, c2, c3 = st.columns(3)
    sim_eng = c1.selectbox("Select Engine", avail_engines, index=avail_engines.index(31) if 31 in avail_engines else 0)
    scenario = c2.selectbox("Scenario", ["historical_replay", "accelerated_degradation"])
    step_sz = c3.slider("Step Size (cycles)", 1, 25, 5)

    with st.expander("What-If Sensor Perturbations (Documented C-MAPSS Channels)"):
        wc1, wc2, wc3 = st.columns(3)
        d_s4 = wc1.number_input("s4 (T50 LPT outlet) delta", value=0.0, step=2.0)
        d_s11 = wc2.number_input("s11 (Ps30 HPC static pressure) delta", value=0.0, step=0.1)
        d_s12 = wc3.number_input("s12 (phi fuel ratio) delta", value=0.0, step=0.1)
        overrides = {k: v for k, v in {"s4": d_s4, "s11": d_s11, "s12": d_s12}.items() if v != 0.0}

    b1, b2, b3, b4 = st.columns(4)
    if b1.button("Start / Restart", type="primary"):
        res = _api_post("/simulation/start", {"engine_id": int(sim_eng), "scenario_name": scenario, "overrides": overrides or None})
        if isinstance(res, dict) and "_error" not in res:
            st.session_state.sim_state = res
        else:
            st.error(res)
    if b2.button("Step Forward"):
        sid = st.session_state.get("sim_state", {}).get("session_id")
        if sid:
            res = _api_post("/simulation/step", {"session_id": sid, "step_size": int(step_sz), "overrides": overrides or None})
            if isinstance(res, dict) and "_error" not in res:
                st.session_state.sim_state = res
            else:
                st.error(res)
        else:
            st.warning("Click Start / Restart first.")
    if b3.button("Pause"):
        sid = st.session_state.get("sim_state", {}).get("session_id")
        if sid:
            _api_post("/simulation/pause", {"session_id": sid})
            st.info("Simulation paused.")
    if b4.button("Resume"):
        sid = st.session_state.get("sim_state", {}).get("session_id")
        if sid:
            _api_post("/simulation/resume", {"session_id": sid})
            st.info("Simulation resumed.")

    sim_state = st.session_state.get("sim_state")
    if sim_state:
        st.progress(min(sim_state["progress_pct"] / 100.0, 1.0), text=f"Cycle {sim_state['current_cycle']} / {sim_state['total_observed_cycles']} ({sim_state['progress_pct']}%)")
        m1, m2, m3, m4 = st.columns(4)
        fp = sim_state.get("failure_prediction") or {}
        rp = sim_state.get("rul_prediction") or {}
        ap = sim_state.get("anomaly_detection") or {}
        m1.metric("Failure Prob", f"{fp.get('failure_probability', 'N/A')}")
        m2.metric("Risk Level", f"{fp.get('risk_level', 'N/A')}")
        m3.metric("Predicted RUL", f"{rp.get('predicted_rul_cycles', 'N/A')} cyc")
        m4.metric("Anomaly Score", f"{ap.get('anomaly_score', 'N/A')}")

        tl = sim_state.get("timeline", [])
        if tl:
            tdf = pd.DataFrame(tl)
            fig = go.Figure()
            if tdf["failure_probability"].notna().any():
                fig.add_trace(go.Scatter(x=tdf["cycle"], y=tdf["failure_probability"], name="Failure Prob"))
            if tdf["anomaly_score"].notna().any():
                fig.add_trace(go.Scatter(x=tdf["cycle"], y=tdf["anomaly_score"], name="Anomaly Score"))
            fig.update_layout(title="Digital Twin Risk & Anomaly Timeline", xaxis_title="Cycle")
            st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------------------------
# 11. Cost Optimization
# ---------------------------------------------------------------------------
elif page == "11. Cost Optimization":
    st.header("Maintenance Cost Optimization")
    st.caption("Configurable financial simulation comparing reactive vs. predictive maintenance (simulation assumptions, not audited accounting data).")

    c1, c2, c3 = st.columns(3)
    prev_cost = c1.number_input("Preventive Maintenance Cost ($)", value=2500.0, step=250.0)
    reac_cost = c2.number_input("Reactive Repair Cost ($)", value=18000.0, step=1000.0)
    dt_hr = c3.number_input("Downtime Cost / Hour ($)", value=1200.0, step=100.0)

    c4, c5, c6 = st.columns(3)
    prev_hrs = c4.number_input("Preventive Downtime (hrs)", value=4.0, step=1.0)
    reac_hrs = c5.number_input("Reactive Downtime (hrs)", value=24.0, step=2.0)
    n_fail = c6.number_input("Expected Failure Events", value=25, step=1)

    res = _api_get("/cost/analysis", params={
        "preventive_cost": prev_cost,
        "reactive_repair_cost": reac_cost,
        "downtime_cost_per_hour": dt_hr,
        "preventive_downtime_hours": prev_hrs,
        "reactive_downtime_hours": reac_hrs,
        "expected_failure_events": int(n_fail),
    })
    if isinstance(res, dict) and "_error" not in res:
        k1, k2, k3 = st.columns(3)
        k1.metric("Reactive Total Cost", f"${res['reactive_total_cost']:,.0f}")
        k2.metric("Predictive Total Cost", f"${res['predictive_total_cost']:,.0f}")
        k3.metric("Estimated Savings", f"${res['estimated_savings']:,.0f} ({res['savings_percentage']}%)")

        comp_df = pd.DataFrame([
            {"Scenario": "Reactive (Run-to-Failure)", "Total Cost ($)": res["reactive_total_cost"]},
            {"Scenario": "Predictive Maintenance (PdM)", "Total Cost ($)": res["predictive_total_cost"]},
        ])
        st.plotly_chart(px.bar(comp_df, x="Scenario", y="Total Cost ($)", color="Scenario", title="Scenario Cost Comparison"), use_container_width=True)

        sens_df = pd.DataFrame(res["sensitivity_analysis"])
        st.subheader("Sensitivity Analysis (Cost Multiplier)")
        st.plotly_chart(px.line(sens_df, x="cost_multiplier", y=["reactive_total_cost", "predictive_total_cost", "estimated_savings"], title="Cost Sensitivity"), use_container_width=True)
        with st.expander("Assumptions & Formulas"):
            st.json(res["formulas"])

# ---------------------------------------------------------------------------
# 12. Model & MLOps Monitoring
# ---------------------------------------------------------------------------
elif page == "12. Model & MLOps Monitoring":
    st.header("Model & MLOps Monitoring")
    st.caption("Model metadata, held-out NASA FD001 evaluation metrics, and latency monitoring.")

    info = _api_get("/model-info")
    if isinstance(info, dict) and "_error" not in info:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Champion Classifier", f"{info.get('model_name')} ({info.get('model_version')})")
        c2.metric("Threshold", f"{info.get('threshold')}")
        c3.metric("Features", f"{info.get('n_features')}")
        tm = info.get("test_metrics") or {}
        c4.metric("Test ROC-AUC", f"{tm.get('roc_auc', 0):.4f}")
        st.json(info)

    if not logs_df.empty:
        st.subheader("Inference Latency Distribution")
        st.plotly_chart(px.histogram(logs_df, x="latency_ms", nbins=25, title="API Latency (ms)"), use_container_width=True)
