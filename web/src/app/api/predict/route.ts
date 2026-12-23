import { NextResponse } from "next/server";
import nasaData from "@/data/nasa_fd001.json";
import { computeEngineInference, EngineUnit } from "@/lib/predictx-engine";

export async function POST(request: Request) {
  try {
    const body = await request.json();
    const unitId = Number(body.unit_id ?? 31);
    const fleet = nasaData.fleet as EngineUnit[];
    const unit = fleet.find((u) => u.unitId === unitId) ?? fleet[0];
    const cycle = body.cycle
      ? unit.trajectory.find((t) => t.c >= Number(body.cycle)) ?? unit.latest
      : unit.latest;

    const result = computeEngineInference(
      cycle,
      unit.totalCycles,
      unit.trueRul,
      body.perturbations
    );

    return NextResponse.json({
      unit_id: unit.unitId,
      cycle: cycle.c,
      window_length: unit.totalCycles,
      failure_probability: result.failureProbability,
      risk_level: result.riskLevel,
      alert_flag: result.alertFlag,
      predicted_label: result.predictedLabel,
      predicted_rul: result.predictedRul,
      anomaly_score: result.anomalyScore,
      is_anomaly: result.isAnomaly,
      threshold_used: 0.09,
      model_name: "logistic_regression",
      model_version: "v1",
      latency_ms: result.latencyMs,
      top_shap_drivers: result.shapDrivers.slice(0, 5),
    });
  } catch {
    return NextResponse.json({ error: "Invalid prediction payload" }, { status: 400 });
  }
}
