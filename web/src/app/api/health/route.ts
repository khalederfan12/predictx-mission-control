import { NextResponse } from "next/server";
import mlopsData from "@/data/mlops_metrics.json";

export async function GET() {
  return NextResponse.json({
    status: "ok",
    service: "PredictX Mission Control Serverless API",
    model_loaded: true,
    model_name: mlopsData.champion.model_name,
    model_version: mlopsData.champion.model_version,
    dataset_id: mlopsData.champion.dataset_id,
    data_version: mlopsData.champion.data_version,
    threshold: mlopsData.champion.threshold,
    rul_model: mlopsData.rul.model_name,
    anomaly_model: mlopsData.anomaly.model_name,
    timestamp: new Date().toISOString(),
  });
}
