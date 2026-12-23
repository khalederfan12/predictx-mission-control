"use client";

import React from "react";
import { EngineZone, InferenceResult, SENSOR_CATALOG, SensorKey, TelemetryRow } from "@/lib/predictx-engine";

interface JetEngineTwinProps {
  unitId: number;
  row: TelemetryRow;
  inference: InferenceResult;
  selectedZone: EngineZone;
  onSelectZone: (zone: EngineZone) => void;
  isPlaying: boolean;
}

function stressToColor(stress: number): { stroke: string; fill: string; glow: string; label: string } {
  if (stress >= 0.7) {
    return {
      stroke: "#f43f5e",
      fill: "rgba(244, 63, 94, 0.28)",
      glow: "rgba(244, 63, 94, 0.65)",
      label: "CRITICAL THERMAL / STRESS",
    };
  }
  if (stress >= 0.42) {
    return {
      stroke: "#f59e0b",
      fill: "rgba(245, 158, 11, 0.24)",
      glow: "rgba(245, 158, 11, 0.55)",
      label: "ELEVATED DRIFT",
    };
  }
  return {
    stroke: "#06b6d4",
    fill: "rgba(6, 182, 212, 0.16)",
    glow: "rgba(6, 182, 212, 0.45)",
    label: "NOMINAL",
  };
}

const ZONE_META: Record<EngineZone, { title: string; sensors: SensorKey[]; desc: string }> = {
  intake: {
    title: "Fan & LP Intake",
    sensors: ["s2", "s8", "s13", "s6"],
    desc: "Primary air mass intake, fan RPM (Nf), and LPC outlet temperature (T24).",
  },
  compressor: {
    title: "LP / HP Compressor",
    sensors: ["s11", "s3", "s7"],
    desc: "High-pressure compression stages. Ps30 (s11) is the #1 early-degradation indicator.",
  },
  combustor: {
    title: "Annular Combustor",
    sensors: ["s12", "s14", "s15"],
    desc: "Fuel-air ignition core, corrected core speed (NRc), and bypass ratio (BPR).",
  },
  turbine: {
    title: "HP / LP Turbine",
    sensors: ["s4", "s9", "s17"],
    desc: "High-energy gas expansion. LPT outlet temp T50 (s4) spikes sharply near failure.",
  },
  nozzle: {
    title: "Exhaust & Bleed Nozzle",
    sensors: ["s20", "s21"],
    desc: "HPT/LPT coolant bleed airflow (W31/W32) & thrust vector exhaust cone.",
  },
};

export default function JetEngineTwin({
  unitId,
  row,
  inference,
  selectedZone,
  onSelectZone,
  isPlaying,
}: JetEngineTwinProps) {
  const intakeStyle = stressToColor(inference.zoneStress.intake);
  const compStyle = stressToColor(inference.zoneStress.compressor);
  const combStyle = stressToColor(inference.zoneStress.combustor);
  const turbStyle = stressToColor(inference.zoneStress.turbine);
  const nozzStyle = stressToColor(inference.zoneStress.nozzle);

  const fanDuration = Math.max(0.55, 2.2 - (row.s8 - 2387.8) * 1.5);
  const activeZoneMeta = ZONE_META[selectedZone];
  const activeStress = inference.zoneStress[selectedZone];
  const activeStyle = stressToColor(activeStress);

  return (
    <div className="glass-panel rounded-2xl p-4 sm:p-5 relative overflow-hidden">
      {/* Corner HUD Brackets */}
      <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
        <div className="flex items-center gap-2.5">
          <span className="inline-flex h-2.5 w-2.5 rounded-full bg-cyan-400 animate-ping" />
          <span className="font-mono text-xs uppercase tracking-[0.2em] text-cyan-300">
            Turbofan Digital Twin · Unit #{String(unitId).padStart(3, "0")}
          </span>
        </div>
        <div className="flex items-center gap-2 font-mono text-[11px]">
          <span className="px-2 py-0.5 rounded bg-slate-900/90 border border-slate-700/70 text-slate-300">
            CYCLE <strong className="text-cyan-300">{row.c}</strong>
          </span>
          <span
            className={`px-2 py-0.5 rounded border font-semibold ${
              inference.riskLevel === "HIGH"
                ? "bg-rose-500/15 border-rose-500/50 text-rose-300"
                : inference.riskLevel === "MEDIUM"
                ? "bg-amber-500/15 border-amber-500/50 text-amber-300"
                : "bg-emerald-500/15 border-emerald-500/50 text-emerald-300"
            }`}
          >
            {inference.riskLevel} RISK · {(inference.failureProbability * 100).toFixed(1)}%
          </span>
          <span className="hidden sm:inline-block px-2 py-0.5 rounded bg-slate-900/90 border border-slate-700/70 text-slate-400">
            {isPlaying ? "LIVE STREAM" : "INSPECT MODE"}
          </span>
        </div>
      </div>

      {/* Interactive SVG Turbofan Cutaway */}
      <div className="relative w-full rounded-xl bg-[#020617]/90 border border-cyan-500/15 p-2 sm:p-4 overflow-hidden">
        <svg
          viewBox="0 0 920 340"
          className="w-full h-auto select-none"
          role="img"
          aria-label="Interactive Turbofan Jet Engine Digital Twin Cutaway"
        >
          <defs>
            <radialGradient id="coreGlow" cx="50%" cy="50%" r="50%">
              <stop offset="0%" stopColor={combStyle.stroke} stopOpacity="0.55" />
              <stop offset="100%" stopColor={combStyle.stroke} stopOpacity="0" />
            </radialGradient>
            <linearGradient id="exhaustPlume" x1="0%" y1="50%" x2="100%" y2="50%">
              <stop offset="0%" stopColor={turbStyle.stroke} stopOpacity="0.65" />
              <stop offset="45%" stopColor={nozzStyle.stroke} stopOpacity="0.28" />
              <stop offset="100%" stopColor="#06b6d4" stopOpacity="0" />
            </linearGradient>
            <linearGradient id="nacelleMetal" x1="0%" y1="0%" x2="0%" y2="100%">
              <stop offset="0%" stopColor="#334155" stopOpacity="0.55" />
              <stop offset="50%" stopColor="#0f172a" stopOpacity="0.85" />
              <stop offset="100%" stopColor="#334155" stopOpacity="0.55" />
            </linearGradient>
            <filter id="neonGlow" x="-20%" y="-20%" width="140%" height="140%">
              <feGaussianBlur stdDeviation="4" result="blur" />
              <feMerge>
                <feMergeNode in="blur" />
                <feMergeNode in="SourceGraphic" />
              </feMerge>
            </filter>
          </defs>

          {/* Subtle blueprint axis & radar rings */}
          <line x1="20" y1="170" x2="900" y2="170" stroke="rgba(56,189,248,0.18)" strokeDasharray="6 6" />
          <circle cx="155" cy="170" r="118" fill="none" stroke="rgba(56,189,248,0.08)" strokeDasharray="3 5" />
          <circle cx="520" cy="170" r="140" fill="url(#coreGlow)" />

          {/* Exhaust Plume */}
          <path
            d="M 760 128 L 905 102 L 905 238 L 760 212 Z"
            fill="url(#exhaustPlume)"
            className="animate-pulse-glow"
          />

          {/* Outer Nacelle / Bypass Casing */}
          <path
            d="M 95 62 C 130 46, 280 44, 415 62 L 665 88 L 760 118 L 760 222 L 665 252 L 415 278 C 280 296, 130 294, 95 278 Z"
            fill="url(#nacelleMetal)"
            stroke="rgba(148,163,184,0.35)"
            strokeWidth="2"
          />

          {/* Animated Airflow Streamlines (Bypass & Core) */}
          <path
            d="M 25 110 C 90 110, 140 86, 250 86 L 610 105 L 870 135"
            fill="none"
            stroke="#38bdf8"
            strokeWidth="1.5"
            strokeOpacity="0.45"
            className="animate-flow"
          />
          <path
            d="M 25 230 C 90 230, 140 254, 250 254 L 610 235 L 870 205"
            fill="none"
            stroke="#38bdf8"
            strokeWidth="1.5"
            strokeOpacity="0.45"
            className="animate-flow"
          />
          <path
            d="M 35 170 L 890 170"
            fill="none"
            stroke={combStyle.stroke}
            strokeWidth="2"
            strokeOpacity="0.65"
            className="animate-flow-fast"
          />

          {/* ZONE 1: INTAKE & FRONT FAN */}
          <g
            onClick={() => onSelectZone("intake")}
            className="cursor-pointer transition-opacity hover:opacity-100"
          >
            <rect
              x="95"
              y="68"
              width="125"
              height="204"
              rx="14"
              fill={intakeStyle.fill}
              stroke={selectedZone === "intake" ? "#ffffff" : intakeStyle.stroke}
              strokeWidth={selectedZone === "intake" ? 2.5 : 1.5}
              filter={selectedZone === "intake" ? "url(#neonGlow)" : undefined}
            />
            {/* Spinning Fan Assembly */}
            <g transform="translate(157, 170)">
              <g
                style={{
                  animation: `spinSlow ${fanDuration}s linear infinite`,
                  transformOrigin: "0px 0px",
                }}
              >
                {Array.from({ length: 12 }).map((_, idx) => (
                  <path
                    key={idx}
                    d="M 0 -8 L 8 -86 L -6 -84 Z"
                    fill="rgba(226,232,240,0.85)"
                    stroke={intakeStyle.stroke}
                    strokeWidth="1"
                    transform={`rotate(${idx * 30})`}
                  />
                ))}
              </g>
              <circle cx="0" cy="0" r="22" fill="#0f172a" stroke={intakeStyle.stroke} strokeWidth="2.5" />
              <circle cx="0" cy="0" r="8" fill={intakeStyle.stroke} />
            </g>
          </g>

          {/* ZONE 2: LP/HP COMPRESSOR */}
          <g onClick={() => onSelectZone("compressor")} className="cursor-pointer">
            <path
              d="M 232 95 L 405 112 L 405 228 L 232 245 Z"
              fill={compStyle.fill}
              stroke={selectedZone === "compressor" ? "#ffffff" : compStyle.stroke}
              strokeWidth={selectedZone === "compressor" ? 2.5 : 1.5}
              filter={selectedZone === "compressor" ? "url(#neonGlow)" : undefined}
            />
            {/* Compressor Rotor Blades */}
            {[252, 276, 300, 324, 348, 372, 392].map((bx, i) => (
              <line
                key={bx}
                x1={bx}
                y1={102 + i * 2}
                x2={bx}
                y2={238 - i * 2}
                stroke={compStyle.stroke}
                strokeWidth="3"
                strokeOpacity="0.8"
                strokeDasharray="6 4"
              />
            ))}
          </g>

          {/* ZONE 3: ANNULAR COMBUSTOR */}
          <g onClick={() => onSelectZone("combustor")} className="cursor-pointer">
            <rect
              x="415"
              y="108"
              width="140"
              height="124"
              rx="20"
              fill={combStyle.fill}
              stroke={selectedZone === "combustor" ? "#ffffff" : combStyle.stroke}
              strokeWidth={selectedZone === "combustor" ? 2.5 : 1.5}
              filter={selectedZone === "combustor" ? "url(#neonGlow)" : undefined}
            />
            {/* Flame Torches */}
            <path
              d="M 432 135 Q 485 118 538 135 Q 485 150 432 135 Z"
              fill={combStyle.stroke}
              fillOpacity="0.55"
              className="animate-pulse-glow"
            />
            <path
              d="M 432 205 Q 485 190 538 205 Q 485 222 432 205 Z"
              fill={combStyle.stroke}
              fillOpacity="0.55"
              className="animate-pulse-glow"
            />
          </g>

          {/* ZONE 4: HP/LP TURBINE */}
          <g onClick={() => onSelectZone("turbine")} className="cursor-pointer">
            <path
              d="M 565 112 L 680 96 L 680 244 L 565 228 Z"
              fill={turbStyle.fill}
              stroke={selectedZone === "turbine" ? "#ffffff" : turbStyle.stroke}
              strokeWidth={selectedZone === "turbine" ? 2.5 : 1.5}
              filter={selectedZone === "turbine" ? "url(#neonGlow)" : undefined}
            />
            {[582, 606, 630, 654].map((tx, i) => (
              <line
                key={tx}
                x1={tx}
                y1={114 - i * 3}
                x2={tx}
                y2={226 + i * 3}
                stroke={turbStyle.stroke}
                strokeWidth="3.5"
                strokeOpacity="0.85"
                strokeDasharray="7 4"
              />
            ))}
          </g>

          {/* ZONE 5: EXHAUST NOZZLE */}
          <g onClick={() => onSelectZone("nozzle")} className="cursor-pointer">
            <path
              d="M 690 105 L 775 126 L 775 214 L 690 235 Z"
              fill={nozzStyle.fill}
              stroke={selectedZone === "nozzle" ? "#ffffff" : nozzStyle.stroke}
              strokeWidth={selectedZone === "nozzle" ? 2.5 : 1.5}
              filter={selectedZone === "nozzle" ? "url(#neonGlow)" : undefined}
            />
            {/* Center Exhaust Cone */}
            <path d="M 690 148 L 805 170 L 690 192 Z" fill="#1e293b" stroke={nozzStyle.stroke} strokeWidth="1.5" />
          </g>

          {/* Central Drive Shaft */}
          <rect x="178" y="162" width="512" height="16" rx="4" fill="#0f172a" stroke="#64748b" strokeWidth="1.5" />

          {/* HUD Callout Labels */}
          {[
            { zone: "intake" as EngineZone, x: 155, y: 36, label: "FAN / LPC", val: `s2: ${row.s2.toFixed(1)}°R`, style: intakeStyle },
            { zone: "compressor" as EngineZone, x: 318, y: 36, label: "HPC (s11)", val: `${row.s11.toFixed(2)} psia`, style: compStyle },
            { zone: "combustor" as EngineZone, x: 485, y: 36, label: "COMBUSTOR", val: `s14: ${row.s14.toFixed(0)} rpm`, style: combStyle },
            { zone: "turbine" as EngineZone, x: 622, y: 36, label: "LPT (s4)", val: `${row.s4.toFixed(1)}°R`, style: turbStyle },
            { zone: "nozzle" as EngineZone, x: 745, y: 36, label: "BLEED / NOZ", val: `s21: ${row.s21.toFixed(2)}`, style: nozzStyle },
          ].map((c) => (
            <g key={c.zone} onClick={() => onSelectZone(c.zone)} className="cursor-pointer">
              <rect
                x={c.x - 52}
                y={c.y - 18}
                width="104"
                height="34"
                rx="6"
                fill="rgba(2,6,23,0.92)"
                stroke={selectedZone === c.zone ? "#ffffff" : c.style.stroke}
                strokeWidth={selectedZone === c.zone ? 1.8 : 1}
              />
              <text x={c.x} y={c.y - 4} textAnchor="middle" fill="#94a3b8" fontSize="9" fontFamily="monospace">
                {c.label}
              </text>
              <text x={c.x} y={c.y + 9} textAnchor="middle" fill={c.style.stroke} fontSize="10" fontWeight="bold" fontFamily="monospace">
                {c.val}
              </text>
            </g>
          ))}
        </svg>
      </div>

      {/* Selected Zone Deep Telemetry Strip */}
      <div className="mt-3 rounded-xl bg-slate-950/80 border border-slate-800/80 p-3 flex flex-col md:flex-row md:items-center justify-between gap-3">
        <div>
          <div className="flex items-center gap-2">
            <span
              className="inline-block h-2 w-2 rounded-full"
              style={{ backgroundColor: activeStyle.stroke }}
            />
            <span className="font-mono text-xs font-bold uppercase tracking-wider text-slate-100">
              {activeZoneMeta.title}
            </span>
            <span
              className="font-mono text-[10px] px-1.5 py-0.5 rounded border"
              style={{
                color: activeStyle.stroke,
                borderColor: activeStyle.stroke,
                backgroundColor: activeStyle.fill,
              }}
            >
              {activeStyle.label} ({Math.round(activeStress * 100)}%)
            </span>
          </div>
          <p className="text-xs text-slate-400 mt-1">{activeZoneMeta.desc}</p>
        </div>

        <div className="flex flex-wrap gap-2">
          {activeZoneMeta.sensors.map((sKey) => {
            const spec = SENSOR_CATALOG[sKey];
            const val = row[sKey];
            const delta = val - spec.baseline;
            return (
              <div
                key={sKey}
                className="px-2.5 py-1.5 rounded-lg bg-slate-900/90 border border-slate-700/60 font-mono text-[11px]"
              >
                <div className="text-slate-400 flex items-center justify-between gap-2">
                  <span className="uppercase font-semibold text-cyan-300">{sKey}</span>
                  <span className={delta * spec.direction > spec.std ? "text-rose-400" : "text-emerald-400"}>
                    {delta >= 0 ? "+" : ""}
                    {delta.toFixed(2)}
                  </span>
                </div>
                <div className="text-slate-100 font-bold">
                  {val.toFixed(2)} <span className="text-slate-500 font-normal">{spec.unit}</span>
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}
