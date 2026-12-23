import { createWorker } from "tesseract.js";

const ESSENTIAL_KEYWORDS = [
  "electricity",
  "bill",
  "recharge",
  "airtel",
  "jio",
  "vi",
  "water",
  "gas",
  "grocery",
  "milk",
  "pharmacy",
  "medical",
  "fuel",
  "petrol",
  "rent",
  "metro",
  "utility",
  "broadband",
];

const UTILITY_KEYWORDS = ["electricity", "bill", "recharge", "airtel", "jio", "gas", "water", "broadband", "utility"];
const FAIL_KEYWORDS = ["fail", "failed", "declined", "error", "reversed", "cancelled", "unsuccessful"];

export function parseUpiTextToFeatures(rawText) {
  const lines = String(rawText || "")
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean);

  const amounts = [];
  let failedCount = 0;
  let essentialCount = 0;
  let utilityCount = 0;

  const amountRegex = /(?:₹|rs\.?|inr)\s*([\d,]+(?:\.\d{1,2})?)/gi;
  const fallbackNumberRegex = /\b(\d{2,6}(?:\.\d{1,2})?)\b/g;

  for (const line of lines) {
    const lower = line.toLowerCase();
    let lineAmounts = [];
    let match;
    while ((match = amountRegex.exec(line)) !== null) {
      const val = parseFloat(match[1].replace(/,/g, ""));
      if (Number.isFinite(val) && val > 0 && val < 500000) {
        lineAmounts.push(val);
      }
    }
    if (lineAmounts.length === 0 && (lower.includes("paid") || lower.includes("sent") || lower.includes("received") || lower.includes("upi") || lower.includes("debit"))) {
      while ((match = fallbackNumberRegex.exec(line)) !== null) {
        const val = parseFloat(match[1]);
        if (Number.isFinite(val) && val >= 10 && val < 200000 && val !== 2024 && val !== 2025 && val !== 2026) {
          lineAmounts.push(val);
          break;
        }
      }
    }

    if (lineAmounts.length > 0) {
      const amt = lineAmounts[0];
      amounts.push(amt);
      if (FAIL_KEYWORDS.some((k) => lower.includes(k))) failedCount++;
      if (ESSENTIAL_KEYWORDS.some((k) => lower.includes(k))) essentialCount++;
      if (UTILITY_KEYWORDS.some((k) => lower.includes(k))) utilityCount++;
    }
  }

  const txnCount = amounts.length;
  if (txnCount === 0) {
    return { ok: false, rawText, message: "No clear UPI amounts detected. Try a clearer screenshot/CSV or enter manually." };
  }

  const totalAmount = amounts.reduce((a, b) => a + b, 0);
  const avgAmount = totalAmount / txnCount;
  const variance = amounts.reduce((acc, v) => acc + Math.pow(v - avgAmount, 2), 0) / txnCount;
  const stdAmount = Math.sqrt(variance);

  const failureRate = Number((failedCount / txnCount).toFixed(4));
  const successRate = Number((1 - failureRate).toFixed(4));
  const essentialRatio = Number(Math.min(0.95, Math.max(0.15, essentialCount / txnCount || 0.45)).toFixed(3));
  const utilityRatio = Number(Math.min(0.8, Math.max(0.05, utilityCount / txnCount || 0.15)).toFixed(3));
  const discretionaryRatio = Number(Math.max(0.05, 1 - essentialRatio).toFixed(3));

  return {
    ok: true,
    rawText,
    detectedTransactions: txnCount,
    fields: {
      upi_total_transactions: txnCount,
      upi_total_amount_inr: Math.round(totalAmount),
      upi_avg_txn_amount_inr: Math.round(avgAmount * 100) / 100,
      upi_std_txn_amount_inr: Math.round(stdAmount * 100) / 100,
      upi_success_rate: successRate,
      upi_failure_rate: failureRate,
      upi_essential_spend_ratio: essentialRatio,
      upi_utility_bill_ratio: utilityRatio,
      upi_discretionary_spend_ratio: discretionaryRatio,
      monthly_bank_sms_count: Math.max(txnCount, Math.round(txnCount * 1.1)),
    },
  };
}

export async function extractUpiFromFile(file, onProgress) {
  const name = (file.name || "").toLowerCase();
  if (name.endsWith(".csv") || name.endsWith(".txt") || file.type.startsWith("text/")) {
    const text = await file.text();
    return parseUpiTextToFeatures(text);
  }

  const worker = await createWorker("eng", 1, {
    logger: (m) => {
      if (m.status === "recognizing text" && typeof onProgress === "function") {
        onProgress(Math.round((m.progress || 0) * 100));
      }
    },
  });
  try {
    const { data } = await worker.recognize(file);
    return parseUpiTextToFeatures(data.text || "");
  } finally {
    await worker.terminate();
  }
}
