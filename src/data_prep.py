"""Data loading, cleaning, encoding, pipeline construction, and model factory."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

from src.config import (
    AGE_COL,
    DATA_PATH,
    DROP_COLUMNS,
    GENDER_COL,
    MODEL_ORDER,
    RANDOM_STATE,
    SCALE_SENSITIVE_MODELS,
    TARGET_COL,
)


@dataclass
class PreparedDataset:
    """Clean dataset bundle with numeric feature matrix and preserved raw protected attributes."""

    df_clean: pd.DataFrame
    X: np.ndarray
    y: np.ndarray
    feature_names: list[str]
    num_cols: list[str]
    cat_cols: list[str]
    num_idx: list[int]
    cat_idx: list[int]
    gender_raw: np.ndarray
    age_raw: np.ndarray
    ordinal_encoder: OrdinalEncoder


def load_and_prepare_dataset(csv_path=DATA_PATH) -> PreparedDataset:
    """Load CSV, clean category inconsistencies, drop leaks/IDs, and encode categoricals to int codes."""
    df = pd.read_csv(csv_path)

    # Consolidate inconsistent casing in multiple_instagram_profiles ('yes' -> 'Yes')
    if "multiple_instagram_profiles" in df.columns:
        df["multiple_instagram_profiles"] = df["multiple_instagram_profiles"].replace({"yes": "Yes"})

    y = df[TARGET_COL].to_numpy(dtype=np.int64)
    gender_raw = df[GENDER_COL].to_numpy()
    age_raw = df[AGE_COL].to_numpy(dtype=np.int64)

    feature_df = df.drop(columns=[c for c in DROP_COLUMNS if c in df.columns]).copy()
    cat_cols = feature_df.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    num_cols = [c for c in feature_df.columns if c not in cat_cols]

    oe = OrdinalEncoder(dtype=np.int64)
    if cat_cols:
        feature_df[cat_cols] = oe.fit_transform(feature_df[cat_cols])

    feature_names = feature_df.columns.tolist()
    num_idx = [feature_names.index(c) for c in num_cols]
    cat_idx = [feature_names.index(c) for c in cat_cols]
    X = feature_df.to_numpy(dtype=np.float64)

    return PreparedDataset(
        df_clean=df,
        X=X,
        y=y,
        feature_names=feature_names,
        num_cols=num_cols,
        cat_cols=cat_cols,
        num_idx=num_idx,
        cat_idx=cat_idx,
        gender_raw=gender_raw,
        age_raw=age_raw,
        ordinal_encoder=oe,
    )


def subset_features(
    dataset: PreparedDataset, exclude_cols: list[str]
) -> tuple[np.ndarray, list[str], list[int], list[int]]:
    """Return feature array and column index lists after excluding specified predictor columns."""
    keep_idx = [i for i, c in enumerate(dataset.feature_names) if c not in exclude_cols]
    new_names = [dataset.feature_names[i] for i in keep_idx]
    new_num_idx = [i for i, c in enumerate(new_names) if c in dataset.num_cols]
    new_cat_idx = [i for i, c in enumerate(new_names) if c in dataset.cat_cols]
    return dataset.X[:, keep_idx], new_names, new_num_idx, new_cat_idx


def make_preprocessor(num_idx: list[int], cat_idx: list[int], scale_numeric: bool) -> ColumnTransformer:
    """Create leak-free preprocessing ColumnTransformer for numeric and categorical indices."""
    transformers = []
    if num_idx:
        transformers.append(("num", StandardScaler() if scale_numeric else "passthrough", num_idx))
    if cat_idx:
        transformers.append(
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_idx)
        )
    return ColumnTransformer(transformers=transformers, remainder="drop")


def make_classifier(model_name: str, parallel_jobs: int = -1, svm_cache_mb: int = 500):
    """Instantiate exact Table 1 classifier configuration."""
    if model_name == "LR":
        return LogisticRegression(
            C=1.0,
            solver="lbfgs",
            max_iter=2000,
            tol=0.0001,
            class_weight=None,
            random_state=RANDOM_STATE,
        )
    if model_name == "DT":
        return DecisionTreeClassifier(
            criterion="gini",
            max_depth=None,
            max_features=None,
            min_samples_split=2,
            min_samples_leaf=1,
            class_weight=None,
            random_state=RANDOM_STATE,
        )
    if model_name == "RF":
        return RandomForestClassifier(
            n_estimators=100,
            criterion="gini",
            max_depth=None,
            max_features="sqrt",
            min_samples_split=2,
            min_samples_leaf=1,
            bootstrap=True,
            class_weight=None,
            random_state=RANDOM_STATE,
            n_jobs=parallel_jobs,
        )
    if model_name == "ET":
        return ExtraTreesClassifier(
            n_estimators=100,
            criterion="gini",
            max_depth=None,
            max_features="sqrt",
            min_samples_split=2,
            min_samples_leaf=1,
            bootstrap=False,
            class_weight=None,
            random_state=RANDOM_STATE,
            n_jobs=parallel_jobs,
        )
    if model_name == "GB":
        return GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=3,
            subsample=1.0,
            max_features=None,
            random_state=RANDOM_STATE,
        )
    if model_name == "HGB":
        return HistGradientBoostingClassifier(
            learning_rate=0.1,
            max_iter=100,
            max_leaf_nodes=31,
            max_depth=None,
            min_samples_leaf=20,
            l2_regularization=0.0,
            random_state=RANDOM_STATE,
        )
    if model_name == "XGB":
        return XGBClassifier(
            random_state=RANDOM_STATE,
            n_jobs=parallel_jobs,
            eval_metric="logloss",
        )
    if model_name == "LGBM":
        return LGBMClassifier(
            n_estimators=100,
            learning_rate=0.1,
            num_leaves=31,
            max_depth=-1,
            min_child_samples=20,
            subsample=1.0,
            colsample_bytree=1.0,
            reg_alpha=0.0,
            reg_lambda=0.0,
            class_weight=None,
            random_state=RANDOM_STATE,
            n_jobs=parallel_jobs,
            verbose=-1,
        )
    if model_name == "SVM":
        return SVC(
            C=1.0,
            kernel="rbf",
            degree=3,
            gamma="scale",
            probability=True,
            tol=0.001,
            class_weight=None,
            cache_size=svm_cache_mb,
            random_state=RANDOM_STATE,
        )
    if model_name == "MLP":
        return MLPClassifier(
            hidden_layer_sizes=(100,),
            activation="relu",
            solver="adam",
            alpha=0.0001,
            learning_rate="constant",
            learning_rate_init=0.001,
            batch_size="auto",
            max_iter=500,
            early_stopping=False,
            random_state=RANDOM_STATE,
        )
    raise ValueError(f"Unknown model name: {model_name}. Expected one of {MODEL_ORDER}")


def build_pipeline(
    model_name: str,
    num_idx: list[int],
    cat_idx: list[int],
    parallel_jobs: int = -1,
) -> Pipeline:
    """Build complete preprocessing + estimator pipeline."""
    scale_numeric = model_name in SCALE_SENSITIVE_MODELS
    pre = make_preprocessor(num_idx=num_idx, cat_idx=cat_idx, scale_numeric=scale_numeric)
    clf = make_classifier(model_name=model_name, parallel_jobs=parallel_jobs)
    return Pipeline([("pre", pre), ("clf", clf)])
