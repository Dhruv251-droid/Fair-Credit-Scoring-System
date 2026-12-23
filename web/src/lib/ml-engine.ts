import modelsBundleRaw from "@/data/models_bundle.json";
import featureSchemaRaw from "@/data/feature_schema.json";

export type ModelKey = "LR" | "HGB" | "LGBM" | "GB" | "XGB";

interface FlatNode {
  leaf?: number;
  f?: number;
  t?: number;
  l?: number;
  r?: number;
}

interface NestedNode {
  leaf?: number;
  f?: number;
  t?: number;
  l?: NestedNode;
  r?: NestedNode;
}

interface CatSpec {
  name: string;
  options: string[];
  codes: number[];
}

interface ModelsBundle {
  num_cols: string[];
  cat_cols: CatSpec[];
  scaler_mean: number[];
  scaler_scale: number[];
  models: {
    LR: {
      name: string;
      mcda_rank: number;
      badge: string;
      type: "linear";
      intercept: number;
      coef: number[];
    };
    HGB: {
      name: string;
      mcda_rank: number;
      badge: string;
      type: "hgb";
      baseline: number;
      trees: FlatNode[][];
    };
    LGBM: {
      name: string;
      mcda_rank: number;
      badge: string;
      type: "lgbm";
      trees: NestedNode[];
    };
    GB: {
      name: string;
      mcda_rank: number;
      badge: string;
      type: "gb";
      init_log_odds: number;
      learning_rate: number;
      trees: FlatNode[][];
    };
    XGB: {
      name: string;
      mcda_rank: number;
      badge: string;
      type: "xgb";
      init_margin: number;
      trees: NestedNode[];
    };
  };
}

const bundle = modelsBundleRaw as unknown as ModelsBundle;
export const featureSchema = featureSchemaRaw;

function sigmoid(z: number): number {
  if (z >= 0) {
    const ez = Math.exp(-z);
    return 1 / (1 + ez);
  }
  const ez = Math.exp(z);
  return ez / (1 + ez);
}

function evalFlatTree(nodes: FlatNode[], x: number[]): number {
  let idx = 0;
  while (true) {
    const node = nodes[idx];
    if (node.leaf !== undefined) return node.leaf;
    idx = x[node.f!] <= node.t! ? node.l! : node.r!;
  }
}

function evalNestedTreeLte(node: NestedNode, x: number[]): number {
  let cur = node;
  while (cur.leaf === undefined) {
    cur = x[cur.f!] <= cur.t! ? cur.l! : cur.r!;
  }
  return cur.leaf;
}

function evalNestedTreeLt(node: NestedNode, x: number[]): number {
  let cur = node;
  while (cur.leaf === undefined) {
    cur = x[cur.f!] < cur.t! ? cur.l! : cur.r!;
  }
  return cur.leaf;
}

export interface FeatureDriver {
  feature: string;
  label: string;
  contribution: number;
  direction: "increases_risk" | "reduces_risk";
  value: string | number;
}

export interface PredictionOutput {
  selectedModel: ModelKey;
  threshold: number;
  defaultProbability: number;
  repaymentProbability: number;
  gigCreditScore: number;
  riskBand: "Low Risk" | "Moderate Risk" | "Elevated Risk" | "High Risk";
  decision: "Approved (Low Default Risk)" | "Flagged (High Default Risk)";
  allModelProbabilities: Record<ModelKey, number>;
  modelMeta: Record<ModelKey, { name: string; mcda_rank: number; badge: string }>;
  topDrivers: FeatureDriver[];
}

export function runCreditScoring(
  inputs: Record<string, string | number>,
  selectedModel: ModelKey = "LR",
  threshold: number = 0.5
): PredictionOutput {
  const nNum = bundle.num_cols.length;
  const xNumRaw: number[] = new Array(nNum);
  const xNumScaled: number[] = new Array(nNum);

  for (let i = 0; i < nNum; i++) {
    const col = bundle.num_cols[i];
    const rawVal = Number(inputs[col] ?? 0);
    const val = Number.isFinite(rawVal) ? rawVal : 0;
    xNumRaw[i] = val;
    const scale = bundle.scaler_scale[i] || 1;
    xNumScaled[i] = (val - bundle.scaler_mean[i]) / scale;
  }

  const oheVec: number[] = [];
  const catSlices: { name: string; start: number; len: number; value: string }[] = [];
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

  const allModelProbabilities: Record<ModelKey, number> = {
    LR: Number(pLr.toFixed(6)),
    HGB: Number(pHgb.toFixed(6)),
    LGBM: Number(pLgbm.toFixed(6)),
    GB: Number(pGb.toFixed(6)),
    XGB: Number(pXgb.toFixed(6)),
  };

  const defaultProbability = allModelProbabilities[selectedModel] ?? pLr;
  const repaymentProbability = Number((1 - defaultProbability).toFixed(6));
  // 300-900 credit score scale mapped smoothly from repayment probability
  const gigCreditScore = Math.round(300 + 600 * repaymentProbability);

  let riskBand: PredictionOutput["riskBand"] = "Low Risk";
  if (defaultProbability >= 0.7) riskBand = "High Risk";
  else if (defaultProbability >= 0.5) riskBand = "Elevated Risk";
  else if (defaultProbability >= 0.3) riskBand = "Moderate Risk";

  const decision: PredictionOutput["decision"] =
    defaultProbability >= threshold
      ? "Flagged (High Default Risk)"
      : "Approved (Low Default Risk)";

  // Exact standardized log-odds feature attributions from #1 MCDA LR model
  const labelMap = new Map<string, string>();
  for (const f of featureSchemaRaw.features) {
    labelMap.set(f.name, f.label);
  }

  const drivers: FeatureDriver[] = [];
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

  const modelMeta: PredictionOutput["modelMeta"] = {
    LR: { name: bundle.models.LR.name, mcda_rank: bundle.models.LR.mcda_rank, badge: bundle.models.LR.badge },
    HGB: { name: bundle.models.HGB.name, mcda_rank: bundle.models.HGB.mcda_rank, badge: bundle.models.HGB.badge },
    LGBM: { name: bundle.models.LGBM.name, mcda_rank: bundle.models.LGBM.mcda_rank, badge: bundle.models.LGBM.badge },
    GB: { name: bundle.models.GB.name, mcda_rank: bundle.models.GB.mcda_rank, badge: bundle.models.GB.badge },
    XGB: { name: bundle.models.XGB.name, mcda_rank: bundle.models.XGB.mcda_rank, badge: bundle.models.XGB.badge },
  };

  return {
    selectedModel,
    threshold,
    defaultProbability,
    repaymentProbability,
    gigCreditScore,
    riskBand,
    decision,
    allModelProbabilities,
    modelMeta,
    topDrivers: drivers.slice(0, 10),
  };
}
