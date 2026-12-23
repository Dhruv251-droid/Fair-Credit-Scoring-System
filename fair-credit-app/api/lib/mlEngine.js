import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const dataDir = path.join(__dirname, "..", "data");

const bundle = JSON.parse(fs.readFileSync(path.join(dataDir, "models_bundle.json"), "utf8"));
const featureSchema = JSON.parse(fs.readFileSync(path.join(dataDir, "feature_schema.json"), "utf8"));

function sigmoid(z) {
  if (z >= 0) {
    return 1 / (1 + Math.exp(-z));
  }
  const ez = Math.exp(z);
  return ez / (1 + ez);
}

function evalFlatTree(nodes, x) {
  let idx = 0;
  while (true) {
    const node = nodes[idx];
    if (node.leaf !== undefined) return node.leaf;
    idx = x[node.f] <= node.t ? node.l : node.r;
  }
}

function evalNestedTreeLte(node, x) {
  let cur = node;
  while (cur.leaf === undefined) {
    cur = x[cur.f] <= cur.t ? cur.l : cur.r;
  }
  return cur.leaf;
}

function evalNestedTreeLt(node, x) {
  let cur = node;
  while (cur.leaf === undefined) {
    cur = x[cur.f] < cur.t ? cur.l : cur.r;
  }
  return cur.leaf;
}

export function runCreditScoring(inputs = {}, selectedModel = "LR", threshold = 0.5) {
  const nNum = bundle.num_cols.length;
  const xNumRaw = new Array(nNum);
  const xNumScaled = new Array(nNum);

  for (let i = 0; i < nNum; i++) {
    const col = bundle.num_cols[i];
    const rawVal = Number(inputs[col] ?? 0);
    const val = Number.isFinite(rawVal) ? rawVal : 0;
    xNumRaw[i] = val;
    const scale = bundle.scaler_scale[i] || 1;
    xNumScaled[i] = (val - bundle.scaler_mean[i]) / scale;
  }

  const oheVec = [];
  const catSlices = [];
  for (const spec of bundle.cat_cols) {
    const valStr = String(inputs[spec.name] ?? spec.options[0]);
    const start = oheVec.length;
    for (const opt of spec.options) {
      oheVec.push(opt === valStr ? 1 : 0);
    }
    catSlices.push({ name: spec.name, start, len: spec.options.length, value: valStr });
  }

  const xRaw = xNumRaw.concat(oheVec);
  const xScaled = xNumScaled.concat(oheVec);

  // 1. LR
  const lr = bundle.models.LR;
  let zLr = lr.intercept;
  for (let j = 0; j < lr.coef.length; j++) {
    zLr += lr.coef[j] * xScaled[j];
  }
  const pLr = sigmoid(zLr);

  // 2. HGB
  const hgb = bundle.models.HGB;
  let zHgb = hgb.baseline;
  for (const tree of hgb.trees) {
    zHgb += evalFlatTree(tree, xRaw);
  }
  const pHgb = sigmoid(zHgb);

  // 3. LGBM
  const lgbm = bundle.models.LGBM;
  let zLgbm = 0;
  for (const tree of lgbm.trees) {
    zLgbm += evalNestedTreeLte(tree, xRaw);
  }
  const pLgbm = sigmoid(zLgbm);

  // 4. GB
  const gb = bundle.models.GB;
  let zGb = gb.init_log_odds;
  for (const tree of gb.trees) {
    zGb += gb.learning_rate * evalFlatTree(tree, xRaw);
  }
  const pGb = sigmoid(zGb);

  // 5. XGB
  const xgb = bundle.models.XGB;
  let zXgb = xgb.init_margin;
  for (const tree of xgb.trees) {
    zXgb += evalNestedTreeLt(tree, xRaw);
  }
  const pXgb = sigmoid(zXgb);

  const allModelProbabilities = {
    LR: Number(pLr.toFixed(6)),
    HGB: Number(pHgb.toFixed(6)),
    LGBM: Number(pLgbm.toFixed(6)),
    GB: Number(pGb.toFixed(6)),
    XGB: Number(pXgb.toFixed(6)),
  };

  const defaultProbability = allModelProbabilities[selectedModel] ?? allModelProbabilities.LR;
  const repaymentProbability = Number((1 - defaultProbability).toFixed(6));
  const gigCreditScore = Math.round(300 + 600 * repaymentProbability);

  let riskBand = "Low Risk";
  if (defaultProbability >= 0.7) riskBand = "High Risk";
  else if (defaultProbability >= 0.5) riskBand = "Elevated Risk";
  else if (defaultProbability >= 0.3) riskBand = "Moderate Risk";

  const decision =
    defaultProbability >= threshold
      ? "Flagged (High Default Risk)"
      : "Approved (Low Default Risk)";

  const labelMap = new Map();
  for (const f of featureSchema.features) {
    labelMap.set(f.name, f.label);
  }

  const drivers = [];
  for (let i = 0; i < nNum; i++) {
    const col = bundle.num_cols[i];
    const contrib = lr.coef[i] * xScaled[i];
    drivers.push({
      feature: col,
      label: labelMap.get(col) || col,
      contribution: Number(contrib.toFixed(4)),
      direction: contrib >= 0 ? "increases_risk" : "reduces_risk",
      value: Number(xNumRaw[i].toFixed(4)),
    });
  }
  for (const cs of catSlices) {
    let contrib = 0;
    for (let k = 0; k < cs.len; k++) {
      contrib += lr.coef[nNum + cs.start + k] * oheVec[cs.start + k];
    }
    drivers.push({
      feature: cs.name,
      label: labelMap.get(cs.name) || cs.name,
      contribution: Number(contrib.toFixed(4)),
      direction: contrib >= 0 ? "increases_risk" : "reduces_risk",
      value: cs.value,
    });
  }

  drivers.sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution));

  return {
    selectedModel,
    threshold,
    defaultProbability,
    repaymentProbability,
    gigCreditScore,
    riskBand,
    decision,
    allModelProbabilities,
    topDrivers: drivers.slice(0, 10),
  };
}
