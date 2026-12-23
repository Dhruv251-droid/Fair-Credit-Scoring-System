import { NextResponse } from "next/server";
import { getSessionUser } from "@/lib/auth";
import { ensureSchema, getSql } from "@/lib/db";
import { ModelKey, runCreditScoring } from "@/lib/ml-engine";

const ALLOWED_MODELS: ModelKey[] = ["LR", "HGB", "LGBM", "GB", "XGB"];

export async function POST(req: Request) {
  try {
    const user = await getSessionUser();
    if (!user) {
      return NextResponse.json({ error: "Please sign in to run and save predictions." }, { status: 401 });
    }

    const body = await req.json();
    const inputs = (body.inputs ?? {}) as Record<string, string | number>;
    const rawModel = String(body.selectedModel ?? "LR").toUpperCase() as ModelKey;
    const selectedModel: ModelKey = ALLOWED_MODELS.includes(rawModel) ? rawModel : "LR";
    const threshold = Math.min(0.95, Math.max(0.05, Number(body.threshold ?? 0.5)));
    const applicantLabel = String(body.applicantLabel ?? "Gig Worker Evaluation").trim().slice(0, 80);

    const prediction = runCreditScoring(inputs, selectedModel, threshold);

    await ensureSchema();
    const sql = getSql();

    const summary = {
      delivery_person_rating_mean: inputs.delivery_person_rating_mean ?? null,
      total_deliveries: inputs.total_deliveries ?? null,
      upi_success_rate: inputs.upi_success_rate ?? null,
      upi_failure_rate: inputs.upi_failure_rate ?? null,
      telecom_bill_ontime_ratio: inputs.telecom_bill_ontime_ratio ?? null,
      age: inputs.age ?? null,
      gender: inputs.gender ?? null,
    };

    const inserted = await sql`
      INSERT INTO credit_predictions (
        user_id, applicant_label, selected_model, threshold,
        default_probability, gig_credit_score, decision,
        all_model_probs, top_drivers, input_summary
      )
      VALUES (
        ${user.userId},
        ${applicantLabel},
        ${prediction.selectedModel},
        ${prediction.threshold},
        ${prediction.defaultProbability},
        ${prediction.gigCreditScore},
        ${prediction.decision},
        ${JSON.stringify(prediction.allModelProbabilities)}::jsonb,
        ${JSON.stringify(prediction.topDrivers)}::jsonb,
        ${JSON.stringify(summary)}::jsonb
      )
      RETURNING id, created_at;
    `;

    return NextResponse.json({
      prediction,
      recordId: inserted[0]?.id,
      createdAt: inserted[0]?.created_at,
    });
  } catch (err) {
    console.error("Prediction error:", err);
    return NextResponse.json({ error: "Failed to evaluate credit score." }, { status: 500 });
  }
}
