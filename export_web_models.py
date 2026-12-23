"""Train/load primary 80% split models and export exact lightweight JSON artifacts for the Vercel Next.js app."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import CHECKPOINTS_DIR, DATA_PATH, PRIMARY_THRESHOLD, RANDOM_STATE
from src.data_prep import load_and_prepare_dataset, make_classifier

OUT_DIR = Path(__file__).resolve().parent / "web" / "src" / "data"


def _group_feature(name: str) -> str:
    if any(k in name for k in ("deliver", "rating", "platform", "tenure", "shift", "weather", "cancel", "order", "surge", "gig", "vehicle")):
        return "Delivery & Work"
    if any(k in name for k in ("upi", "bank", "spend", "saving", "loan", "bill_amt", "wallet", "cash", "credit", "emi", "income")):
        return "UPI & Financial"
    if any(k in name for k in ("telecom", "call", "sms", "recharge", "sim", "data_usage", "network", "app_", "phone", "device", "autodebit")):
        return "Telecom & Comms"
    return "Social & Demographics"


def _human_label(name: str) -> str:
    return name.replace("_", " ").title().replace("Upi ", "UPI ").replace("Sms ", "SMS ").replace("Avg ", "Avg. ")


def _export_sklearn_tree(tree_obj) -> list[dict]:
    t = tree_obj.tree_
    nodes = []
    for i in range(t.node_count):
        if t.children_left[i] == -1:
            nodes.append({"leaf": round(float(t.value[i, 0, 0]), 7)})
        else:
            nodes.append({
                "f": int(t.feature[i]),
                "t": round(float(t.threshold[i]), 7),
                "l": int(t.children_left[i]),
                "r": int(t.children_right[i]),
            })
    return nodes


def _export_hgb_tree(hgb_nodes) -> list[dict]:
    nodes = []
    for n in hgb_nodes:
        if bool(n["is_leaf"]):
            nodes.append({"leaf": round(float(n["value"]), 7)})
        else:
            nodes.append({
                "f": int(n["feature_idx"]),
                "t": round(float(n["num_threshold"]), 7),
                "l": int(n["left"]),
                "r": int(n["right"]),
            })
    return nodes


def _export_lgbm_node(node: dict) -> dict:
    if "leaf_value" in node:
        return {"leaf": round(float(node["leaf_value"]), 7)}
    return {
        "f": int(node["split_feature"]),
        "t": round(float(node["threshold"]), 7),
        "l": _export_lgbm_node(node["left_child"]),
        "r": _export_lgbm_node(node["right_child"]),
    }


def _export_xgb_tree(tree_dict: dict) -> dict:
    if "leaf" in tree_dict:
        return {"leaf": round(float(tree_dict["leaf"]), 7)}
    fidx = int(tree_dict["split"].lstrip("f"))
    yes_id = tree_dict["yes"]
    no_id = tree_dict["no"]
    ch = {c["nodeid"]: c for c in tree_dict["children"]}
    return {
        "f": fidx,
        "t": round(float(tree_dict["split_condition"]), 7),
        "l": _export_xgb_tree(ch[yes_id]),
        "r": _export_xgb_tree(ch[no_id]),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ds = load_and_prepare_dataset(DATA_PATH)
    df_raw = ds.df_clean.drop(columns=[c for c in ["user_id", "source_worker_template_id", "age_group", "phone_os", "gig_credit_score", "loan_approved", "default_flag"] if c in ds.df_clean.columns])

    saved = np.load(CHECKPOINTS_DIR / "primary_heldout_preds.npz", allow_pickle=True)
    idx_tr, idx_te = saved["idx_tr"], saved["idx_te"]
    X_tr, y_tr = ds.X[idx_tr], ds.y[idx_tr]
    X_te = ds.X[idx_te]

    # Fit shared preprocessors on training fold
    pre_scaled = ColumnTransformer([
        ("num", StandardScaler(), ds.num_idx),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ds.cat_idx),
    ], remainder="drop")
    X_tr_sc = pre_scaled.fit_transform(X_tr)
    X_te_sc = pre_scaled.transform(X_te)

    pre_raw = ColumnTransformer([
        ("num", "passthrough", ds.num_idx),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ds.cat_idx),
    ], remainder="drop")
    X_tr_raw = pre_raw.fit_transform(X_tr)
    X_te_raw = pre_raw.transform(X_te)

    scaler: StandardScaler = pre_scaled.named_transformers_["num"]
    ohe: OneHotEncoder = pre_scaled.named_transformers_["cat"]

    # Map categorical integer codes back to human string labels
    cat_specs = []
    for c_idx, col_name in enumerate(ds.cat_cols):
        raw_labels = ds.ordinal_encoder.categories_[c_idx].tolist()
        trained_codes = [int(v) for v in ohe.categories_[c_idx].tolist()]
        cat_specs.append({
            "name": col_name,
            "options": [str(raw_labels[code]) for code in trained_codes],
            "codes": trained_codes,
        })

    # Fit the 5 interactive models: LR (#1 MCDA), HGB (#2), LGBM (#3/MC #1), GB (#4/XAI #1), XGB (#7/Benchmark)
    models_out = {}

    # 1. LR
    lr = make_classifier("LR")
    lr.fit(X_tr_sc, y_tr)
    models_out["LR"] = {
        "name": "Logistic Regression (LR)",
        "mcda_rank": 1,
        "badge": "#1 Balanced MCDA • ROC-AUC 0.9206",
        "type": "linear",
        "intercept": float(lr.intercept_[0]),
        "coef": [round(float(v), 7) for v in lr.coef_[0]],
    }

    # 2. HGB
    hgb = make_classifier("HGB")
    hgb.fit(X_tr_raw, y_tr)
    models_out["HGB"] = {
        "name": "Histogram Gradient Boosting (HGB)",
        "mcda_rank": 2,
        "badge": "#2 Balanced MCDA • ROC-AUC 0.9126",
        "type": "hgb",
        "baseline": float(hgb._baseline_prediction[0, 0]),
        "trees": [_export_hgb_tree(p[0].nodes) for p in hgb._predictors],
    }

    # 3. LGBM
    lgbm = make_classifier("LGBM")
    lgbm.fit(X_tr_raw, y_tr)
    lgbm_dump = lgbm.booster_.dump_model()
    models_out["LGBM"] = {
        "name": "LightGBM (LGBM)",
        "mcda_rank": 3,
        "badge": "#1 Monte Carlo Sensitivity (36.7%) • ROC-AUC 0.9134",
        "type": "lgbm",
        "trees": [_export_lgbm_node(t["tree_structure"]) for t in lgbm_dump["tree_info"]],
    }

    # 4. GB
    gb = make_classifier("GB")
    gb.fit(X_tr_raw, y_tr)
    init_p = float(gb.init_.class_prior_[1])
    init_log_odds = float(np.log(init_p / (1.0 - init_p)))
    models_out["GB"] = {
        "name": "Gradient Boosting (GB)",
        "mcda_rank": 4,
        "badge": "#1 Compact SHAP (K90=17) & tau=0.30 • ROC-AUC 0.9066",
        "type": "gb",
        "init_log_odds": init_log_odds,
        "learning_rate": float(gb.learning_rate),
        "trees": [_export_sklearn_tree(est[0]) for est in gb.estimators_],
    }

    # 5. XGB
    xgb = make_classifier("XGB")
    xgb.fit(X_tr_raw, y_tr)
    xgb_cfg = json.loads(xgb.get_booster().save_config())
    base_score_raw = xgb_cfg["learner"]["learner_model_param"]["base_score"]
    if isinstance(base_score_raw, str) and base_score_raw.startswith("["):
        base_score = float(base_score_raw.strip("[]"))
    else:
        base_score = float(base_score_raw)
    init_margin = float(np.log(base_score / (1.0 - base_score)))
    xgb_trees = [json.loads(s) for s in xgb.get_booster().get_dump(dump_format="json")]
    models_out["XGB"] = {
        "name": "XGBoost (XGB)",
        "mcda_rank": 7,
        "badge": "Credit Industry Benchmark • ROC-AUC 0.9011",
        "type": "xgb",
        "init_margin": init_margin,
        "trees": [_export_xgb_tree(t) for t in xgb_trees],
    }

    # Build feature schema + 3 real test presets
    features_schema = []
    for col in ds.feature_names:
        grp = _group_feature(col)
        lbl = _human_label(col)
        if col in ds.num_cols:
            s = df_raw[col]
            is_int = bool(np.all(np.isclose(s.to_numpy(), np.round(s.to_numpy()))))
            features_schema.append({
                "name": col,
                "label": lbl,
                "group": grp,
                "kind": "numeric",
                "is_int": is_int,
                "min": float(s.min()),
                "max": float(s.max()),
                "median": float(s.median()),
                "step": 1 if is_int else round(max((float(s.max()) - float(s.min())) / 200.0, 0.001), 4),
            })
        else:
            spec = next(cs for cs in cat_specs if cs["name"] == col)
            mode_val = str(df_raw[col].mode().iloc[0])
            features_schema.append({
                "name": col,
                "label": lbl,
                "group": grp,
                "kind": "categorical",
                "options": spec["options"],
                "default": mode_val,
            })

    # Pick 3 representative real test applicants (Low, Borderline, High risk)
    probs_lr = lr.predict_proba(X_te_sc)[:, 1]
    low_i = int(np.argmin(np.abs(probs_lr - 0.05)))
    mid_i = int(np.argmin(np.abs(probs_lr - 0.50)))
    high_i = int(np.argmin(np.abs(probs_lr - 0.90)))

    def row_to_dict(te_pos: int) -> dict:
        orig_idx = int(idx_te[te_pos])
        row = df_raw.iloc[orig_idx]
        d = {}
        for f in features_schema:
            v = row[f["name"]]
            d[f["name"]] = str(v) if f["kind"] == "categorical" else (int(round(float(v))) if f["is_int"] else round(float(v), 4))
        return d

    schema_bundle = {
        "features": features_schema,
        "groups": ["Delivery & Work", "UPI & Financial", "Telecom & Comms", "Social & Demographics"],
        "threshold": PRIMARY_THRESHOLD,
        "presets": {
            "low_risk": {
                "label": "Low-Risk Consistent Worker",
                "description": "High delivery rating, stable UPI volume, low failure rate, timely telecom bills.",
                "values": row_to_dict(low_i),
            },
            "medium_risk": {
                "label": "Borderline / Moderate Risk",
                "description": "Mixed delivery tenure with moderate UPI failures and mid-range bill regularity.",
                "values": row_to_dict(mid_i),
            },
            "high_risk": {
                "label": "High-Risk Delinquency Profile",
                "description": "Elevated UPI failure rate, lower rating stability, and irregular telecom discipline.",
                "values": row_to_dict(high_i),
            },
        },
    }

    models_bundle = {
        "num_cols": ds.num_cols,
        "cat_cols": cat_specs,
        "scaler_mean": [round(float(v), 7) for v in scaler.mean_],
        "scaler_scale": [round(float(v), 7) for v in scaler.scale_],
        "models": models_out,
    }

    (OUT_DIR / "feature_schema.json").write_text(json.dumps(schema_bundle, separators=(",", ":")), encoding="utf-8")
    (OUT_DIR / "models_bundle.json").write_text(json.dumps(models_bundle, separators=(",", ":")), encoding="utf-8")
    print("Exported feature_schema.json:", round((OUT_DIR / "feature_schema.json").stat().st_size / 1024, 1), "KB")
    print("Exported models_bundle.json:", round((OUT_DIR / "models_bundle.json").stat().st_size / 1024, 1), "KB")


if __name__ == "__main__":
    main()
