"use client";

import React, { useEffect, useMemo, useState } from "react";
import {
  Activity,
  AlertTriangle,
  Bot,
  CheckCircle2,
  Cpu,
  Flame,
  Gauge,
  Layers,
  Pause,
  Play,
  Radar,
  RotateCcw,
  Send,
  ShieldAlert,
  ShieldCheck,
  Sliders,
  Sparkles,
  Terminal,
  Wrench,
  X,
  XCircle,
} from "lucide-react";
import nasaData from "@/data/nasa_fd001.json";
import mlopsData from "@/data/mlops_metrics.json";
import {
  computeEngineInference,
  EngineUnit,
  EngineZone,
  MaintenanceTicket,
  Perturbations,
  queryCopilot,
} from "@/lib/predictx-engine";
import JetEngineTwin from "@/components/JetEngineTwin";
import {
  FeatureAblationChart,
  SensorOscilloscope,
  ShapWaterfall,
} from "@/components/TelemetryCharts";

type TabId = "twin" | "fleet" | "mlops" | "tickets";

const FLEET = nasaData.fleet as EngineUnit[];

const DEFAULT_PERTURBATIONS: Perturbations = {
  s4Delta: 0,
  s11Delta: 0,
  s14Delta: 0,
  s15Delta: 0,
};

export default function MissionControlDashboard() {
  const [activeTab, setActiveTab] = useState<TabId>("twin");
  const [selectedUnitId, setSelectedUnitId] = useState<number>(31);
  const [cycleIndex, setCycleIndex] = useState<number>(9999);
  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [selectedZone, setSelectedZone] = useState<EngineZone>("compressor");
  const [perturbations, setPerturbations] = useState<Perturbations>(DEFAULT_PERTURBATIONS);

  // Fleet filter
  const [riskFilter, setRiskFilter] = useState<"ALL" | "HIGH" | "MEDIUM" | "LOW">("ALL");

  // Cost optimizer sliders
  const [costFn, setCostFn] = useState<number>(10);
  const [costFp, setCostFp] = useState<number>(1);

  // HITL Tickets
  const [approverName, setApproverName] = useState<string>("Eng. Khaled (Lead Ops)");
  const [tickets, setTickets] = useState<MaintenanceTicket[]>(() => {
    const u31 = FLEET.find((u) => u.unitId === 31) ?? FLEET[0];
    const u81 = FLEET.find((u) => u.unitId === 81) ?? FLEET[1];
    return [
      {
        id: "TKT-FD001-031",
        unitId: u31.unitId,
        cycle: u31.totalCycles,
        failureProb: u31.failureProb,
        predictedRul: u31.trueRul,
        severity: "CRITICAL",
        status: "WAITING_FOR_APPROVAL",
        summary: `Unit #${u31.unitId} crossed champion threshold (0.09) with elevated HPC static pressure (s11) & LPT outlet temp (s4).`,
        recommendedAction: "Ground aircraft for HPC borescope inspection & fuel nozzle calibration.",
        createdAt: "2026-12-23T21:14:00Z",
        n8nPayload: {
          event: "predictx.alert.critical",
          unit_id: u31.unitId,
          cycle: u31.totalCycles,
          failure_probability: u31.failureProb,
          true_rul: u31.trueRul,
          requires_human_approval: true,
        },
      },
      {
        id: "TKT-FD001-081",
        unitId: u81.unitId,
        cycle: u81.totalCycles,
        failureProb: u81.failureProb,
        predictedRul: u81.trueRul,
        severity: "HIGH",
        status: "APPROVED",
        summary: `Unit #${u81.unitId} anomaly score exceeded 0.7056 Isolation Forest boundary.`,
        recommendedAction: "Schedule preventive turbine blade clearance check at next turn.",
        createdAt: "2026-12-23T20:42:00Z",
        reviewedBy: "Eng. Khaled (Lead Ops)",
        reviewedAt: "2026-12-23T20:45:12Z",
        n8nPayload: {
          event: "predictx.ticket.approved",
          unit_id: u81.unitId,
          approved_by: "Eng. Khaled (Lead Ops)",
        },
      },
    ];
  });

  // Copilot
  const [copilotOpen, setCopilotOpen] = useState<boolean>(false);
  const [copilotInput, setCopilotInput] = useState<string>("");
  const [messages, setMessages] = useState<{ role: "user" | "assistant"; text: string }[]>([
    {
      role: "assistant",
      text: "PredictX Copilot online. Connected to NASA C-MAPSS FD001 telemetry, Champion Logistic Regression (ROC-AUC 0.9985), XGBoost RUL, and Isolation Forest. Ask me anything!",
    },
  ]);

  const activeUnit = useMemo(
    () => FLEET.find((u) => u.unitId === selectedUnitId) ?? FLEET[0],
    [selectedUnitId]
  );

  const clampedIdx = Math.min(cycleIndex, activeUnit.trajectory.length - 1);
  const currentRow = activeUnit.trajectory[clampedIdx] ?? activeUnit.latest;

  const inference = useMemo(
    () =>
      computeEngineInference(
        currentRow,
        activeUnit.totalCycles,
        activeUnit.trueRul,
        perturbations
      ),
    [currentRow, activeUnit.totalCycles, activeUnit.trueRul, perturbations]
  );

  // Playback loop for Digital Twin replay
  useEffect(() => {
    if (!isPlaying) return;
    const timer = setInterval(() => {
      setCycleIndex((prev) => {
        if (prev >= activeUnit.trajectory.length - 1) {
          setIsPlaying(false);
          return prev;
        }
        return prev + 1;
      });
    }, 180);
    return () => clearInterval(timer);
  }, [isPlaying, activeUnit.trajectory.length]);

  const selectEngine = (id: number) => {
    setSelectedUnitId(id);
    const u = FLEET.find((x) => x.unitId === id);
    setCycleIndex(u ? u.trajectory.length - 1 : 0);
    setIsPlaying(false);
    setPerturbations(DEFAULT_PERTURBATIONS);
  };

  const handleTogglePlay = () => {
    if (!isPlaying && clampedIdx >= activeUnit.trajectory.length - 1) {
      setCycleIndex(0);
    }
    setIsPlaying((p) => !p);
  };

  const injectThermalFault = () => {
    setPerturbations({
      s4Delta: 18.5,
      s11Delta: 0.62,
      s14Delta: 24.0,
      s15Delta: 0.065,
    });
    setSelectedZone("turbine");
  };

  const createTicketForActive = () => {
    const id = `TKT-FD001-${String(activeUnit.unitId).padStart(3, "0")}-${Date.now().toString().slice(-4)}`;
    const newTkt: MaintenanceTicket = {
      id,
      unitId: activeUnit.unitId,
      cycle: currentRow.c,
      failureProb: inference.failureProbability,
      predictedRul: inference.predictedRul,
      severity: inference.riskLevel === "HIGH" ? "CRITICAL" : "HIGH",
      status: "WAITING_FOR_APPROVAL",
      summary: `Manual/Auto dispatch for Unit #${activeUnit.unitId} at Cycle ${currentRow.c} (Failure Prob ${(inference.failureProbability * 100).toFixed(1)}%, RUL ${inference.predictedRul} cyc).`,
      recommendedAction:
        inference.riskLevel === "HIGH"
          ? "Immediate engine grounding & HPC/LPT borescope inspection."
          : "Schedule preventive maintenance window within 15 cycles.",
      createdAt: new Date().toISOString(),
      n8nPayload: {
        event: "predictx.ticket.created",
        ticket_id: id,
        unit_id: activeUnit.unitId,
        cycle: currentRow.c,
        failure_probability: inference.failureProbability,
        predicted_rul: inference.predictedRul,
        anomaly_score: inference.anomalyScore,
        top_shap_driver: inference.shapDrivers[0]?.sensor ?? "s11",
        requires_human_approval: true,
      },
    };
    setTickets((prev) => [newTkt, ...prev]);
    setActiveTab("tickets");
  };

  const reviewTicket = (id: string, decision: "APPROVED" | "REJECTED") => {
    const reviewer = approverName.trim() || "Lead Maintenance Engineer";
    setTickets((prev) =>
      prev.map((t) =>
        t.id === id
          ? {
              ...t,
              status: decision,
              reviewedBy: reviewer,
              reviewedAt: new Date().toISOString(),
              n8nPayload: {
                ...t.n8nPayload,
                event: decision === "APPROVED" ? "predictx.ticket.approved" : "predictx.ticket.rejected",
                reviewed_by: reviewer,
                decision,
              },
            }
          : t
      )
    );
  };

  const sendCopilotMessage = (textToSend?: string) => {
    const q = (textToSend ?? copilotInput).trim();
    if (!q) return;
    const reply = queryCopilot(q, activeUnit, currentRow, inference);
    setMessages((prev) => [...prev, { role: "user", text: q }, { role: "assistant", text: reply }]);
    if (!textToSend) setCopilotInput("");
  };

  const fleetCounts = useMemo(() => {
    let high = 0,
      med = 0,
      low = 0;
    FLEET.forEach((u) => {
      if (u.risk === "HIGH") high++;
      else if (u.risk === "MEDIUM") med++;
      else low++;
    });
    return { high, med, low };
  }, []);

  const filteredFleet = useMemo(
    () => (riskFilter === "ALL" ? FLEET : FLEET.filter((u) => u.risk === riskFilter)),
    [riskFilter]
  );

  // Model leaderboard from real modeling_results.json
  const leaderboard = useMemo(() => {
    const cv = mlopsData.modeling.cv_summary;
    const entries = [
      { name: "Logistic Regression (Champion)", key: "logistic_regression", badge: "CHAMPION", data: cv.logistic_regression.cost_opt },
      { name: "Ensemble (0.15 LR + 0.35 RF + 0.50 XGB)", key: "ensemble", badge: "CHALLENGER", data: cv.ensemble_lr_rf_xgb.cost_opt },
      { name: "XGBoost (depth=4, lr=0.05, n=220)", key: "xgboost", badge: "TREE", data: cv.xgboost.cost_opt },
      { name: "Random Forest (depth=16, leaf=4)", key: "rf", badge: "TREE", data: cv.random_forest.cost_opt },
      { name: "PyTorch LSTM (window=30)", key: "lstm", badge: "DEEP", data: cv.lstm_pytorch.cost_opt },
    ];
    return entries.map((e) => ({
      ...e,
      dynamicCost: e.data.fn * costFn + e.data.fp * costFp,
    }));
  }, [costFn, costFp]);

  return (
    <div className="min-h-screen flex flex-col">
      {/* TOP AEROSPACE COMMAND BAR */}
      <header className="sticky top-0 z-40 border-b border-cyan-500/20 bg-[#030712]/85 backdrop-blur-xl">
        <div className="max-w-[1440px] mx-auto px-4 sm:px-6 py-3 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <div className="h-10 w-10 rounded-xl bg-gradient-to-br from-cyan-500/25 to-blue-600/25 border border-cyan-400/40 flex items-center justify-center shadow-[0_0_20px_rgba(6,182,212,0.25)]">
              <Cpu className="h-5 w-5 text-cyan-300" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-base sm:text-lg font-bold tracking-tight text-white">
                  PredictX <span className="text-cyan-400 font-mono text-sm">MISSION CONTROL</span>
                </h1>
                <span className="hidden md:inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-mono bg-emerald-500/15 text-emerald-300 border border-emerald-500/30">
                  <span className="h-1.5 w-1.5 rounded-full bg-emerald-400 animate-pulse" />
                  API ONLINE · {inference.latencyMs}ms
                </span>
              </div>
              <p className="text-[11px] font-mono text-slate-400">
                NASA C-MAPSS FD001 · Data v{mlopsData.champion.data_version} · 100 Unseen Turbofans
              </p>
            </div>
          </div>

          {/* Navigation Tabs */}
          <nav className="flex items-center gap-1.5 bg-slate-900/80 p-1 rounded-xl border border-slate-800">
            {[
              { id: "twin" as TabId, label: "Digital Twin", icon: Gauge },
              { id: "fleet" as TabId, label: "Fleet Radar (100)", icon: Radar },
              { id: "mlops" as TabId, label: "MLOps & Cost Lab", icon: Layers },
              {
                id: "tickets" as TabId,
                label: `HITL Tickets (${tickets.filter((t) => t.status === "WAITING_FOR_APPROVAL").length})`,
                icon: Wrench,
              },
            ].map((tab) => {
              const Icon = tab.icon;
              const active = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  onClick={() => setActiveTab(tab.id)}
                  className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium transition-all cursor-pointer ${
                    active
                      ? "bg-cyan-500/20 text-cyan-300 border border-cyan-400/40 shadow-[0_0_12px_rgba(6,182,212,0.2)]"
                      : "text-slate-400 hover:text-slate-200 hover:bg-slate-800/60"
                  }`}
                >
                  <Icon className="h-3.5 w-3.5" />
                  <span className="hidden sm:inline">{tab.label}</span>
                </button>
              );
            })}
          </nav>

          {/* Engine Selector & Copilot Trigger */}
          <div className="flex items-center gap-2">
            <select
              value={selectedUnitId}
              onChange={(e) => selectEngine(Number(e.target.value))}
              aria-label="Select Engine Unit"
              className="bg-slate-900 border border-slate-700 text-slate-200 text-xs font-mono rounded-lg px-2.5 py-2 focus:outline-none focus:border-cyan-400"
            >
              {FLEET.map((u) => (
                <option key={u.unitId} value={u.unitId}>
                  Unit #{String(u.unitId).padStart(3, "0")} · {u.risk} (RUL {u.trueRul})
                </option>
              ))}
            </select>

            <button
              onClick={() => setCopilotOpen((o) => !o)}
              className="flex items-center gap-1.5 px-3 py-2 rounded-lg bg-gradient-to-r from-cyan-500 to-blue-600 hover:from-cyan-400 hover:to-blue-500 text-slate-950 font-semibold text-xs shadow-[0_0_18px_rgba(6,182,212,0.35)] transition-all cursor-pointer"
            >
              <Bot className="h-4 w-4" />
              <span className="hidden md:inline">AI Copilot</span>
            </button>
          </div>
        </div>
      </header>

      {/* MAIN CONTENT */}
      <main className="flex-1 max-w-[1440px] w-full mx-auto px-4 sm:px-6 py-5 space-y-5">
        {/* TAB 1: DIGITAL TWIN & LIVE REPLAY */}
        {activeTab === "twin" && (
          <>
            {/* Top KPI Strip */}
            <div className="grid grid-cols-2 lg:grid-cols-4 gap-3.5">
              <div className={`${inference.riskLevel === "HIGH" ? "glass-panel-danger" : "glass-panel"} rounded-2xl p-4`}>
                <div className="flex items-center justify-between text-xs font-mono text-slate-400">
                  <span>FAILURE PROBABILITY</span>
                  <AlertTriangle
                    className={`h-4 w-4 ${
                      inference.riskLevel === "HIGH"
                        ? "text-rose-400"
                        : inference.riskLevel === "MEDIUM"
                        ? "text-amber-400"
                        : "text-emerald-400"
                    }`}
                  />
                </div>
                <div className="mt-2 flex items-baseline gap-2">
                  <span className="text-2xl sm:text-3xl font-bold font-mono text-white">
                    {(inference.failureProbability * 100).toFixed(1)}%
                  </span>
                  <span className="text-[11px] font-mono text-slate-400">
                    thr ≥ 9.0%
                  </span>
                </div>
                <div className="mt-2 h-1.5 w-full rounded-full bg-slate-900 overflow-hidden">
                  <div
                    className={`h-full transition-all duration-300 ${
                      inference.riskLevel === "HIGH"
                        ? "bg-rose-500"
                        : inference.riskLevel === "MEDIUM"
                        ? "bg-amber-400"
                        : "bg-emerald-400"
                    }`}
                    style={{ width: `${Math.min(100, inference.failureProbability * 100)}%` }}
                  />
                </div>
              </div>

              <div className="glass-panel rounded-2xl p-4">
                <div className="flex items-center justify-between text-xs font-mono text-slate-400">
                  <span>PREDICTED RUL</span>
                  <Activity className="h-4 w-4 text-cyan-400" />
                </div>
                <div className="mt-2 flex items-baseline gap-2">
                  <span className="text-2xl sm:text-3xl font-bold font-mono text-cyan-300">
                    {inference.predictedRul}
                  </span>
                  <span className="text-xs font-mono text-slate-400">cycles left</span>
                </div>
                <p className="mt-2 text-[11px] font-mono text-slate-400">
                  XGBoost Regressor · MAE 7.88 cyc
                </p>
              </div>

              <div className="glass-panel rounded-2xl p-4">
                <div className="flex items-center justify-between text-xs font-mono text-slate-400">
                  <span>ANOMALY SCORE</span>
                  <ShieldAlert className={`h-4 w-4 ${inference.isAnomaly ? "text-rose-400" : "text-emerald-400"}`} />
                </div>
                <div className="mt-2 flex items-baseline gap-2">
                  <span className={`text-2xl sm:text-3xl font-bold font-mono ${inference.isAnomaly ? "text-rose-300" : "text-emerald-300"}`}>
                    {inference.anomalyScore.toFixed(3)}
                  </span>
                  <span className="text-[11px] font-mono text-slate-400">
                    {inference.isAnomaly ? "ANOMALY" : "NORMAL"}
                  </span>
                </div>
                <p className="mt-2 text-[11px] font-mono text-slate-400">
                  Isolation Forest · thr 0.706
                </p>
              </div>

              <div className="glass-panel rounded-2xl p-4">
                <div className="flex items-center justify-between text-xs font-mono text-slate-400">
                  <span>ENGINE HEALTH INDEX</span>
                  <Sparkles className="h-4 w-4 text-emerald-400" />
                </div>
                <div className="mt-2 flex items-baseline gap-2">
                  <span className="text-2xl sm:text-3xl font-bold font-mono text-white">
                    {inference.healthIndex}%
                  </span>
                  <button
                    onClick={createTicketForActive}
                    className="ml-auto px-2.5 py-1 rounded-lg bg-rose-500/20 hover:bg-rose-500/30 border border-rose-500/40 text-rose-200 text-[11px] font-mono cursor-pointer transition-colors"
                  >
                    + Ticket
                  </button>
                </div>
                <p className="mt-2 text-[11px] font-mono text-slate-400">
                  Cycle {currentRow.c} of {activeUnit.totalCycles}
                </p>
              </div>
            </div>

            {/* Interactive Jet Engine Cutaway Digital Twin */}
            <JetEngineTwin
              unitId={activeUnit.unitId}
              row={currentRow}
              inference={inference}
              selectedZone={selectedZone}
              onSelectZone={setSelectedZone}
              isPlaying={isPlaying}
            />

            {/* Cycle Replay Timeline Scrubber */}
            <div className="glass-panel rounded-2xl p-4 flex flex-col sm:flex-row items-center gap-4">
              <div className="flex items-center gap-2">
                <button
                  onClick={handleTogglePlay}
                  className="flex items-center gap-1.5 px-3.5 py-2 rounded-xl bg-cyan-500 hover:bg-cyan-400 text-slate-950 font-semibold text-xs cursor-pointer transition-colors"
                >
                  {isPlaying ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
                  {isPlaying ? "Pause Replay" : "Replay Flight"}
                </button>
                <button
                  onClick={() => {
                    setIsPlaying(false);
                    setCycleIndex(0);
                  }}
                  className="p-2 rounded-xl bg-slate-900 hover:bg-slate-800 border border-slate-700 text-slate-300 cursor-pointer"
                  title="Jump to Cycle 1"
                >
                  <RotateCcw className="h-3.5 w-3.5" />
                </button>
              </div>

              <div className="flex-1 w-full flex items-center gap-3">
                <span className="font-mono text-xs text-slate-400 whitespace-nowrap">
                  C1
                </span>
                <input
                  type="range"
                  min={0}
                  max={Math.max(0, activeUnit.trajectory.length - 1)}
                  value={clampedIdx}
                  onChange={(e) => {
                    setIsPlaying(false);
                    setCycleIndex(Number(e.target.value));
                  }}
                  className="w-full accent-cyan-400 cursor-pointer"
                />
                <span className="font-mono text-xs text-cyan-300 whitespace-nowrap">
                  C{currentRow.c} / {activeUnit.totalCycles}
                </span>
              </div>

              <div className="flex items-center gap-2">
                {[24, 31, 49, 81].map((presetId) => (
                  <button
                    key={presetId}
                    onClick={() => selectEngine(presetId)}
                    className={`px-2.5 py-1 rounded-lg font-mono text-[11px] border cursor-pointer transition-colors ${
                      selectedUnitId === presetId
                        ? "bg-cyan-500/20 border-cyan-400 text-cyan-300"
                        : "bg-slate-900 border-slate-800 text-slate-400 hover:text-slate-200"
                    }`}
                  >
                    #{presetId}
                  </button>
                ))}
              </div>
            </div>

            {/* Bottom 3-Column Analytics: Oscilloscopes + SHAP + What-If Perturbations */}
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
              {/* 4-Channel Sensor Oscilloscopes */}
              <div className="lg:col-span-5 glass-panel rounded-2xl p-4">
                <div className="flex items-center justify-between mb-3">
                  <h2 className="font-mono text-xs uppercase tracking-wider text-cyan-300 font-bold">
                    Live Sensor Oscilloscopes
                  </h2>
                  <span className="text-[11px] font-mono text-slate-400">Dashed = Healthy Baseline</span>
                </div>
                <SensorOscilloscope trajectory={activeUnit.trajectory} currentCycle={currentRow.c} />
              </div>

              {/* Online SHAP Waterfall */}
              <div className="lg:col-span-4 glass-panel rounded-2xl p-4">
                <div className="flex items-center justify-between mb-3">
                  <h2 className="font-mono text-xs uppercase tracking-wider text-cyan-300 font-bold">
                    Online SHAP Contributions
                  </h2>
                  <span className="text-[11px] font-mono text-slate-400">LinearExplainer</span>
                </div>
                <ShapWaterfall drivers={inference.shapDrivers} />
              </div>

              {/* What-If Perturbation Studio */}
              <div className="lg:col-span-3 glass-panel rounded-2xl p-4 flex flex-col justify-between">
                <div>
                  <div className="flex items-center justify-between mb-3">
                    <h2 className="font-mono text-xs uppercase tracking-wider text-amber-300 font-bold flex items-center gap-1.5">
                      <Sliders className="h-3.5 w-3.5" /> What-If Simulator
                    </h2>
                    <button
                      onClick={() => setPerturbations(DEFAULT_PERTURBATIONS)}
                      className="text-[11px] font-mono text-slate-400 hover:text-cyan-300 cursor-pointer"
                    >
                      Reset
                    </button>
                  </div>

                  <div className="space-y-3 font-mono text-[11px]">
                    <div>
                      <div className="flex justify-between text-slate-300 mb-1">
                        <span>s4 LPT Temp Δ</span>
                        <span className="text-amber-300">{perturbations.s4Delta >= 0 ? "+" : ""}{perturbations.s4Delta.toFixed(1)} °R</span>
                      </div>
                      <input
                        type="range"
                        min={-15}
                        max={30}
                        step={0.5}
                        value={perturbations.s4Delta}
                        onChange={(e) => setPerturbations((p) => ({ ...p, s4Delta: Number(e.target.value) }))}
                        className="w-full accent-amber-400 cursor-pointer"
                      />
                    </div>

                    <div>
                      <div className="flex justify-between text-slate-300 mb-1">
                        <span>s11 HPC Press Δ</span>
                        <span className="text-rose-300">{perturbations.s11Delta >= 0 ? "+" : ""}{perturbations.s11Delta.toFixed(2)} psia</span>
                      </div>
                      <input
                        type="range"
                        min={-0.6}
                        max={1.0}
                        step={0.05}
                        value={perturbations.s11Delta}
                        onChange={(e) => setPerturbations((p) => ({ ...p, s11Delta: Number(e.target.value) }))}
                        className="w-full accent-rose-500 cursor-pointer"
                      />
                    </div>

                    <div>
                      <div className="flex justify-between text-slate-300 mb-1">
                        <span>s14 Core Speed Δ</span>
                        <span className="text-cyan-300">{perturbations.s14Delta >= 0 ? "+" : ""}{perturbations.s14Delta.toFixed(1)} rpm</span>
                      </div>
                      <input
                        type="range"
                        min={-30}
                        max={45}
                        step={1}
                        value={perturbations.s14Delta}
                        onChange={(e) => setPerturbations((p) => ({ ...p, s14Delta: Number(e.target.value) }))}
                        className="w-full accent-cyan-400 cursor-pointer"
                      />
                    </div>

                    <div>
                      <div className="flex justify-between text-slate-300 mb-1">
                        <span>s15 Bypass Ratio Δ</span>
                        <span className="text-purple-300">{perturbations.s15Delta >= 0 ? "+" : ""}{perturbations.s15Delta.toFixed(3)}</span>
                      </div>
                      <input
                        type="range"
                        min={-0.06}
                        max={0.1}
                        step={0.005}
                        value={perturbations.s15Delta}
                        onChange={(e) => setPerturbations((p) => ({ ...p, s15Delta: Number(e.target.value) }))}
                        className="w-full accent-purple-400 cursor-pointer"
                      />
                    </div>
                  </div>
                </div>

                <button
                  onClick={injectThermalFault}
                  className="mt-4 w-full py-2 rounded-xl bg-rose-500/20 hover:bg-rose-500/30 border border-rose-500/40 text-rose-200 font-mono text-xs font-semibold flex items-center justify-center gap-1.5 cursor-pointer transition-colors"
                >
                  <Flame className="h-3.5 w-3.5" /> Inject HPC/LPT Thermal Fault
                </button>
              </div>
            </div>
          </>
        )}

        {/* TAB 2: FLEET COMMAND RADAR (100 ENGINES) */}
        {activeTab === "fleet" && (
          <div className="space-y-4">
            <div className="glass-panel rounded-2xl p-4 flex flex-wrap items-center justify-between gap-4">
              <div>
                <h2 className="font-mono text-sm font-bold text-white uppercase tracking-wider">
                  NASA FD001 Fleet Command Radar (100 Unseen Turbofans)
                </h2>
                <p className="text-xs text-slate-400 mt-0.5">
                  Click any engine tile to load its full telemetry trajectory into the Digital Twin.
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-2 font-mono text-xs">
                {[
                  { id: "ALL" as const, label: `ALL (${FLEET.length})` },
                  { id: "HIGH" as const, label: `HIGH RISK (${fleetCounts.high})` },
                  { id: "MEDIUM" as const, label: `MEDIUM (${fleetCounts.med})` },
                  { id: "LOW" as const, label: `LOW (${fleetCounts.low})` },
                ].map((f) => (
                  <button
                    key={f.id}
                    onClick={() => setRiskFilter(f.id)}
                    className={`px-3 py-1.5 rounded-lg border cursor-pointer transition-colors ${
                      riskFilter === f.id
                        ? "bg-cyan-500/20 border-cyan-400 text-cyan-300"
                        : "bg-slate-900 border-slate-800 text-slate-400 hover:text-slate-200"
                    }`}
                  >
                    {f.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="grid grid-cols-2 sm:grid-cols-4 md:grid-cols-5 lg:grid-cols-10 gap-2.5">
              {filteredFleet.map((u) => {
                const isSelected = u.unitId === selectedUnitId;
                const colorCls =
                  u.risk === "HIGH"
                    ? "bg-rose-500/15 border-rose-500/45 hover:border-rose-400 text-rose-200"
                    : u.risk === "MEDIUM"
                    ? "bg-amber-500/15 border-amber-500/40 hover:border-amber-400 text-amber-200"
                    : "bg-emerald-500/10 border-emerald-500/30 hover:border-emerald-400 text-emerald-200";
                return (
                  <button
                    key={u.unitId}
                    onClick={() => {
                      selectEngine(u.unitId);
                      setActiveTab("twin");
                    }}
                    className={`rounded-xl p-2.5 border text-left transition-all cursor-pointer ${colorCls} ${
                      isSelected ? "ring-2 ring-cyan-400 scale-[1.03]" : ""
                    }`}
                  >
                    <div className="flex items-center justify-between font-mono text-[11px] font-bold">
                      <span>#{String(u.unitId).padStart(3, "0")}</span>
                      <span>{(u.failureProb * 100).toFixed(0)}%</span>
                    </div>
                    <div className="mt-1 font-mono text-[10px] opacity-80">
                      RUL: {u.trueRul} cyc
                    </div>
                    <div className="font-mono text-[9px] opacity-60">
                      {u.totalCycles} cycles
                    </div>
                  </button>
                );
              })}
            </div>
          </div>
        )}

        {/* TAB 3: MLOPS ARENA & COST OPTIMIZER */}
        {activeTab === "mlops" && (
          <div className="space-y-4">
            <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
              {/* Cost Matrix Tuner */}
              <div className="glass-panel rounded-2xl p-4 space-y-4">
                <h2 className="font-mono text-xs uppercase tracking-wider text-cyan-300 font-bold">
                  Asymmetric Cost Matrix Simulator
                </h2>
                <p className="text-xs text-slate-400">
                  Simulate operational impact of Missed Failures ($C_&#123;\text&#123;FN&#125;&#125;$) vs False Alarms ($C_&#123;\text&#123;FP&#125;&#125;$) across 5-fold GroupKFold CV.
                </p>
                <div className="space-y-3 font-mono text-xs">
                  <div>
                    <div className="flex justify-between mb-1">
                      <span className="text-rose-300">Missed Failure Cost (C_FN)</span>
                      <span className="font-bold text-white">${costFn}k</span>
                    </div>
                    <input
                      type="range"
                      min={1}
                      max={30}
                      value={costFn}
                      onChange={(e) => setCostFn(Number(e.target.value))}
                      className="w-full accent-rose-500 cursor-pointer"
                    />
                  </div>
                  <div>
                    <div className="flex justify-between mb-1">
                      <span className="text-amber-300">False Alarm Cost (C_FP)</span>
                      <span className="font-bold text-white">${costFp}k</span>
                    </div>
                    <input
                      type="range"
                      min={1}
                      max={10}
                      value={costFp}
                      onChange={(e) => setCostFp(Number(e.target.value))}
                      className="w-full accent-amber-400 cursor-pointer"
                    />
                  </div>
                </div>

                {/* Secondary Pipelines Summary */}
                <div className="pt-2 border-t border-slate-800 space-y-2 font-mono text-[11px]">
                  <div className="flex justify-between text-slate-300">
                    <span>RUL Regressor (XGBoost)</span>
                    <span className="text-cyan-300">MAE {mlopsData.rul.test_metrics.mae} · R² {mlopsData.rul.test_metrics.r2}</span>
                  </div>
                  <div className="flex justify-between text-slate-300">
                    <span>Anomaly (Isolation Forest)</span>
                    <span className="text-emerald-300">ROC-AUC {mlopsData.anomaly.metrics.test_near_failure_roc_auc}</span>
                  </div>
                </div>
              </div>

              {/* Model Leaderboard */}
              <div className="lg:col-span-2 glass-panel rounded-2xl p-4">
                <div className="flex items-center justify-between mb-3">
                  <h2 className="font-mono text-xs uppercase tracking-wider text-cyan-300 font-bold">
                    5-Model Arena (Cost-Optimized GroupKFold CV)
                  </h2>
                  <span className="font-mono text-[11px] text-emerald-300">
                    Last-100 Test Recall: 100.0% (0 FN)
                  </span>
                </div>
                <div className="overflow-x-auto">
                  <table className="w-full text-left font-mono text-xs">
                    <thead>
                      <tr className="border-b border-slate-800 text-slate-400">
                        <th className="py-2 pr-3">Model</th>
                        <th className="py-2 px-2">Thr</th>
                        <th className="py-2 px-2">Recall</th>
                        <th className="py-2 px-2">ROC-AUC</th>
                        <th className="py-2 px-2">F1</th>
                        <th className="py-2 pl-2 text-right">Sim Cost</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800/60">
                      {leaderboard.map((m) => (
                        <tr key={m.key} className={m.badge === "CHAMPION" ? "bg-cyan-500/10" : ""}>
                          <td className="py-2.5 pr-3 font-semibold text-slate-100">
                            {m.name}
                            {m.badge === "CHAMPION" && (
                              <span className="ml-2 px-1.5 py-0.5 text-[9px] rounded bg-cyan-500/20 text-cyan-300 border border-cyan-500/40">
                                CHAMPION
                              </span>
                            )}
                          </td>
                          <td className="py-2.5 px-2 text-slate-300">{m.data.threshold.toFixed(2)}</td>
                          <td className="py-2.5 px-2 text-emerald-300">{(m.data.recall * 100).toFixed(2)}%</td>
                          <td className="py-2.5 px-2 text-cyan-300">{m.data.roc_auc.toFixed(4)}</td>
                          <td className="py-2.5 px-2 text-slate-200">{(m.data.f1 * 100).toFixed(2)}%</td>
                          <td className="py-2.5 pl-2 text-right font-bold text-amber-300">
                            ${m.dynamicCost.toLocaleString()}k
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>

            {/* 286-Feature Ablation Progression */}
            <div className="glass-panel rounded-2xl p-4">
              <div className="flex items-center justify-between mb-3">
                <h2 className="font-mono text-xs uppercase tracking-wider text-cyan-300 font-bold">
                  Causal Feature Engineering Ablation (286 Features · t&apos; ≤ t)
                </h2>
                <span className="font-mono text-[11px] text-slate-400">
                  15 Active Sensors · 0 Leakage
                </span>
              </div>
              <FeatureAblationChart />
            </div>
          </div>
        )}

        {/* TAB 4: HITL TICKETS & N8N STREAM */}
        {activeTab === "tickets" && (
          <div className="space-y-4">
            <div className="glass-panel rounded-2xl p-4 flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="font-mono text-sm font-bold text-white uppercase tracking-wider flex items-center gap-2">
                  <ShieldCheck className="h-4 w-4 text-emerald-400" />
                  Human-in-the-Loop (HITL) Maintenance Approval Queue
                </h2>
                <p className="text-xs text-slate-400 mt-0.5">
                  AI self-approval is strictly blocked. Every critical ticket emits an n8n-ready JSON webhook event upon human sign-off.
                </p>
              </div>
              <div className="flex items-center gap-2">
                <input
                  type="text"
                  value={approverName}
                  onChange={(e) => setApproverName(e.target.value)}
                  placeholder="Approver Identity"
                  className="bg-slate-900 border border-slate-700 rounded-lg px-3 py-1.5 text-xs font-mono text-slate-200 focus:outline-none focus:border-cyan-400"
                />
                <button
                  onClick={createTicketForActive}
                  className="px-3 py-1.5 rounded-lg bg-cyan-500 hover:bg-cyan-400 text-slate-950 font-semibold text-xs cursor-pointer"
                >
                  + Dispatch Unit #{activeUnit.unitId}
                </button>
              </div>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
              {tickets.map((t) => (
                <div key={t.id} className="glass-panel rounded-2xl p-4 space-y-3">
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex items-center gap-2 font-mono text-xs">
                      <span className="font-bold text-cyan-300">{t.id}</span>
                      <span className="px-2 py-0.5 rounded bg-slate-900 border border-slate-700 text-slate-300">
                        Unit #{t.unitId} · C{t.cycle}
                      </span>
                    </div>
                    <span
                      className={`px-2 py-0.5 rounded font-mono text-[10px] font-bold border ${
                        t.status === "APPROVED"
                          ? "bg-emerald-500/15 border-emerald-500/40 text-emerald-300"
                          : t.status === "REJECTED"
                          ? "bg-rose-500/15 border-rose-500/40 text-rose-300"
                          : "bg-amber-500/15 border-amber-500/40 text-amber-300"
                      }`}
                    >
                      {t.status}
                    </span>
                  </div>

                  <p className="text-xs text-slate-200">{t.summary}</p>
                  <p className="text-xs text-cyan-200/90 font-mono bg-slate-950/70 p-2 rounded-lg border border-slate-800">
                    Action: {t.recommendedAction}
                  </p>

                  {t.status === "WAITING_FOR_APPROVAL" ? (
                    <div className="flex items-center gap-2 pt-1">
                      <button
                        onClick={() => reviewTicket(t.id, "APPROVED")}
                        className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-emerald-500/20 hover:bg-emerald-500/30 border border-emerald-500/40 text-emerald-200 text-xs font-mono cursor-pointer"
                      >
                        <CheckCircle2 className="h-3.5 w-3.5" /> Approve Dispatch
                      </button>
                      <button
                        onClick={() => reviewTicket(t.id, "REJECTED")}
                        className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-rose-500/20 hover:bg-rose-500/30 border border-rose-500/40 text-rose-200 text-xs font-mono cursor-pointer"
                      >
                        <XCircle className="h-3.5 w-3.5" /> Reject
                      </button>
                    </div>
                  ) : (
                    <div className="text-[11px] font-mono text-slate-400">
                      Signed off by <strong className="text-slate-200">{t.reviewedBy}</strong>
                    </div>
                  )}

                  <details className="text-[11px] font-mono">
                    <summary className="cursor-pointer text-slate-400 hover:text-cyan-300 flex items-center gap-1">
                      <Terminal className="h-3 w-3" /> n8n Webhook JSON Payload
                    </summary>
                    <pre className="mt-2 p-2.5 rounded-lg bg-[#020617] border border-slate-800 text-cyan-300 overflow-x-auto">
                      {JSON.stringify(t.n8nPayload, null, 2)}
                    </pre>
                  </details>
                </div>
              ))}
            </div>
          </div>
        )}
      </main>

      {/* AI MAINTENANCE COPILOT SLIDE-OVER */}
      {copilotOpen && (
        <aside className="fixed bottom-4 right-4 z-50 w-[92vw] max-w-md glass-panel rounded-2xl border border-cyan-400/40 shadow-[0_16px_48px_rgba(0,0,0,0.75)] flex flex-col max-h-[78vh]">
          <div className="px-4 py-3 border-b border-slate-800 flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Bot className="h-4 w-4 text-cyan-300" />
              <span className="font-mono text-xs font-bold text-white uppercase tracking-wider">
                PredictX AI Copilot
              </span>
            </div>
            <button
              onClick={() => setCopilotOpen(false)}
              className="text-slate-400 hover:text-white cursor-pointer"
            >
              <X className="h-4 w-4" />
            </button>
          </div>

          <div className="p-3 overflow-y-auto flex-1 space-y-2.5 text-xs">
            {messages.map((m, i) => (
              <div
                key={i}
                className={`p-3 rounded-xl whitespace-pre-line leading-relaxed ${
                  m.role === "user"
                    ? "bg-cyan-500/20 border border-cyan-500/30 text-cyan-100 ml-8"
                    : "bg-slate-900/90 border border-slate-800 text-slate-200 mr-4"
                }`}
              >
                {m.text}
              </div>
            ))}
          </div>

          <div className="px-3 pb-2 flex flex-wrap gap-1.5">
            {[
              "Why is this engine at risk?",
              "Compare Champion vs XGBoost",
              "How does cost optimization work?",
              "Explain 286 features",
            ].map((prompt) => (
              <button
                key={prompt}
                onClick={() => sendCopilotMessage(prompt)}
                className="px-2 py-1 rounded-md bg-slate-900 hover:bg-slate-800 border border-slate-700 text-[10px] font-mono text-cyan-300 cursor-pointer"
              >
                {prompt}
              </button>
            ))}
          </div>

          <form
            onSubmit={(e) => {
              e.preventDefault();
              sendCopilotMessage();
            }}
            className="p-3 border-t border-slate-800 flex items-center gap-2"
          >
            <input
              type="text"
              value={copilotInput}
              onChange={(e) => setCopilotInput(e.target.value)}
              placeholder={`Ask about Unit #${activeUnit.unitId}, SHAP, RUL...`}
              className="flex-1 bg-slate-950 border border-slate-700 rounded-xl px-3 py-2 text-xs text-white focus:outline-none focus:border-cyan-400"
            />
            <button
              type="submit"
              className="p-2 rounded-xl bg-cyan-500 hover:bg-cyan-400 text-slate-950 cursor-pointer"
            >
              <Send className="h-4 w-4" />
            </button>
          </form>
        </aside>
      )}
    </div>
  );
}
