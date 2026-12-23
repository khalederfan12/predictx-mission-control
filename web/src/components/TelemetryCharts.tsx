"use client";

import React from "react";
import { ShapDriver, SENSOR_CATALOG, SensorKey, TelemetryRow } from "@/lib/predictx-engine";
import mlopsData from "@/data/mlops_metrics.json";

export function SensorOscilloscope({
  trajectory,
  currentCycle,
}: {
  trajectory: TelemetryRow[];
  currentCycle: number;
}) {
  const channels: { key: SensorKey; color: string; short: string }[] = [
    { key: "s11", color: "#f43f5e", short: "s11 · HPC Static Pressure" },
    { key: "s4", color: "#f59e0b", short: "s4 · LPT Outlet Temp" },
    { key: "s14", color: "#06b6d4", short: "s14 · Corrected Core Speed" },
    { key: "s15", color: "#a855f7", short: "s15 · Bypass Ratio" },
  ];

  const visible = trajectory.filter((r) => r.c <= currentCycle);
  const activeRows = visible.length > 1 ? visible : trajectory.slice(0, 2);

  return (
    <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
      {channels.map((ch) => {
        const vals = trajectory.map((r) => r[ch.key]);
        const min = Math.min(...vals);
        const max = Math.max(...vals);
        const range = Math.max(1e-4, max - min);

        const W = 280;
        const H = 74;
        const pad = 6;
        const maxC = trajectory[trajectory.length - 1]?.c || 1;
        const minC = trajectory[0]?.c || 1;
        const cRange = Math.max(1, maxC - minC);

        const points = activeRows
          .map((r) => {
            const x = pad + ((r.c - minC) / cRange) * (W - pad * 2);
            const y = H - pad - ((r[ch.key] - min) / range) * (H - pad * 2);
            return `${x.toFixed(1)},${y.toFixed(1)}`;
          })
          .join(" ");

        const latestVal = activeRows[activeRows.length - 1]?.[ch.key] ?? 0;
        const baseline = SENSOR_CATALOG[ch.key].baseline;
        const baseY = H - pad - Math.max(0, Math.min(1, (baseline - min) / range)) * (H - pad * 2);

        return (
          <div
            key={ch.key}
            className="rounded-xl bg-slate-950/85 border border-slate-800/80 p-3"
          >
            <div className="flex items-center justify-between text-[11px] font-mono mb-1.5">
              <span className="text-slate-300 font-semibold">{ch.short}</span>
              <span className="font-bold" style={{ color: ch.color }}>
                {latestVal.toFixed(2)} {SENSOR_CATALOG[ch.key].unit}
              </span>
            </div>
            <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-16 overflow-visible">
              <line
                x1={pad}
                y1={baseY}
                x2={W - pad}
                y2={baseY}
                stroke="rgba(148,163,184,0.22)"
                strokeDasharray="3 3"
              />
              <polyline
                fill="none"
                stroke={ch.color}
                strokeWidth="2"
                strokeLinecap="round"
                strokeLinejoin="round"
                points={points}
              />
              {activeRows.length > 0 && (() => {
                const last = activeRows[activeRows.length - 1];
                const lx = pad + ((last.c - minC) / cRange) * (W - pad * 2);
                const ly = H - pad - ((last[ch.key] - min) / range) * (H - pad * 2);
                return (
                  <circle cx={lx} cy={ly} r="3.5" fill={ch.color} stroke="#030712" strokeWidth="1.5" />
                );
              })()}
            </svg>
          </div>
        );
      })}
    </div>
  );
}

export function ShapWaterfall({ drivers }: { drivers: ShapDriver[] }) {
  const maxAbs = Math.max(0.25, ...drivers.map((d) => Math.abs(d.contribution)));

  return (
    <div className="space-y-2">
      {drivers.map((d) => {
        const pct = Math.min(100, (Math.abs(d.contribution) / maxAbs) * 100);
        const isUp = d.direction === "risk_up";
        return (
          <div key={d.sensor} className="space-y-1">
            <div className="flex items-center justify-between text-[11px] font-mono">
              <span className="text-slate-300 truncate max-w-[65%]">
                <strong className="text-cyan-300 uppercase">{d.sensor}</strong> · {d.label}
              </span>
              <span className={isUp ? "text-rose-400 font-semibold" : "text-emerald-400 font-semibold"}>
                {d.contribution >= 0 ? "+" : ""}
                {d.contribution.toFixed(3)}
              </span>
            </div>
            <div className="h-2 w-full rounded-full bg-slate-900 overflow-hidden flex items-center">
              <div
                className={`h-full rounded-full transition-all duration-300 ${
                  isUp ? "bg-gradient-to-r from-amber-500 to-rose-500" : "bg-gradient-to-r from-teal-500 to-emerald-400"
                }`}
                style={{ width: `${pct}%` }}
              />
            </div>
          </div>
        );
      })}
    </div>
  );
}

export function FeatureAblationChart() {
  const rows = mlopsData.ablation;
  return (
    <div className="space-y-2.5">
      {rows.map((item) => {
        const f1Pct = (item.cv_f1 * 100).toFixed(2);
        const isSelected = item.n_features === 286;
        return (
          <div
            key={item.config}
            className={`rounded-xl p-2.5 border transition-colors ${
              isSelected
                ? "bg-cyan-500/10 border-cyan-500/40"
                : "bg-slate-950/70 border-slate-800/80"
            }`}
          >
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs font-mono mb-1.5">
              <div className="flex items-center gap-2">
                <span className="font-bold text-slate-100">{item.config}</span>
                {isSelected && (
                  <span className="px-1.5 py-0.5 text-[10px] rounded bg-cyan-500/20 text-cyan-300 border border-cyan-500/40">
                    PRODUCTION (286)
                  </span>
                )}
              </div>
              <div className="flex items-center gap-3 text-[11px]">
                <span className="text-slate-400">{item.n_features} feats</span>
                <span className="text-emerald-300 font-semibold">F1 {f1Pct}%</span>
                <span className="text-amber-300">Cost {item.cv_total_cost}</span>
              </div>
            </div>
            <div className="h-2 w-full rounded-full bg-slate-900 overflow-hidden">
              <div
                className={`h-full rounded-full ${
                  isSelected
                    ? "bg-gradient-to-r from-cyan-400 to-emerald-400"
                    : "bg-slate-600"
                }`}
                style={{ width: `${item.cv_f1 * 100}%` }}
              />
            </div>
          </div>
        );
      })}
    </div>
  );
}
