import express from "express";
import Prediction from "../models/Prediction.js";
import { requireAuth } from "../middleware/auth.js";
import { runCreditScoring } from "../lib/mlEngine.js";

const router = express.Router();
const ALLOWED_MODELS = ["LR", "HGB", "LGBM", "GB", "XGB"];

router.post("/predict", requireAuth, async (req, res) => {
  try {
    const inputs = req.body.inputs ?? {};
    const rawModel = String(req.body.selectedModel ?? "LR").toUpperCase();
    const selectedModel = ALLOWED_MODELS.includes(rawModel) ? rawModel : "LR";
    const threshold = Math.min(0.95, Math.max(0.05, Number(req.body.threshold ?? 0.5)));
    const applicantLabel = String(req.body.applicantLabel ?? "Gig Worker Evaluation")
      .trim()
      .slice(0, 80);

    const prediction = runCreditScoring(inputs, selectedModel, threshold);

    const summary = {
      delivery_person_rating_mean: inputs.delivery_person_rating_mean ?? null,
      total_deliveries: inputs.total_deliveries ?? null,
      upi_success_rate: inputs.upi_success_rate ?? null,
      upi_failure_rate: inputs.upi_failure_rate ?? null,
      telecom_bill_ontime_ratio: inputs.telecom_bill_ontime_ratio ?? null,
      age: inputs.age ?? null,
      gender: inputs.gender ?? null,
    };

    const saved = await Prediction.create({
      userId: req.user.userId,
      applicantLabel,
      selectedModel: prediction.selectedModel,
      threshold: prediction.threshold,
      defaultProbability: prediction.defaultProbability,
      gigCreditScore: prediction.gigCreditScore,
      decision: prediction.decision,
      allModelProbabilities: prediction.allModelProbabilities,
      topDrivers: prediction.topDrivers,
      inputSummary: summary,
    });

    res.json({
      prediction,
      recordId: saved.id,
      createdAt: saved.created_at,
    });
  } catch (err) {
    console.error("Prediction error:", err);
    res.status(500).json({ error: "Failed to evaluate credit score." });
  }
});

router.get("/history", requireAuth, async (req, res) => {
  try {
    const history = await Prediction.find({ userId: req.user.userId, limit: 25 });
    res.json({ history });
  } catch (err) {
    console.error("History GET error:", err);
    res.status(500).json({ error: "Unable to load prediction history." });
  }
});

router.delete("/history", requireAuth, async (req, res) => {
  try {
    const id = Number(req.query.id);
    if (!Number.isFinite(id)) {
      return res.status(400).json({ error: "Invalid record id." });
    }
    await Prediction.findOneAndDelete({ id, userId: req.user.userId });
    res.json({ ok: true });
  } catch (err) {
    console.error("History DELETE error:", err);
    res.status(500).json({ error: "Unable to delete record." });
  }
});

export default router;
