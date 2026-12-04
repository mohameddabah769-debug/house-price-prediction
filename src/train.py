"""Retrain the four app artifacts from data/california_housing.csv.

Mirrors notebooks/01_house_price_prediction.ipynb for the final models:
stratified 80/20 split (random_state=42), caps from train 1%-99%, feature
engineering, StandardScaler, HistGradientBoosting regressor/classifier and
KMeans(k=5). Used by the Streamlit app as a fallback when the committed
joblib files cannot be loaded (different Python / scikit-learn version).
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
                             mean_squared_error, precision_score, r2_score, recall_score,
                             roc_auc_score, silhouette_score)
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.preprocessing import StandardScaler

from src.features import OUTLIER_COLS, add_features, cap_outliers

RANDOM_STATE = 42
K_FINAL = 5
UNIT = 100_000
REG_NAME = "Hist Gradient Boosting"


def train_artifacts(data_path: Path, model_dir: Path, save: bool = True):
    """Returns (regressor, classifier, kmeans, scaler, metrics). Writes the same files as the notebook."""
    df = pd.read_csv(data_path)
    X = df.drop(columns=["MedHouseVal"])
    y = df["MedHouseVal"]

    income_bins = pd.qcut(X["MedInc"], q=5, labels=False)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=income_bins)

    caps = {c: (float(X_train[c].quantile(0.01)), float(X_train[c].quantile(0.99)))
            for c in OUTLIER_COLS}
    X_train = cap_outliers(X_train, caps)
    X_test = cap_outliers(X_test, caps)
    X_train_fe = add_features(X_train)
    X_test_fe = add_features(X_test)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train_fe)
    X_test_s = scaler.transform(X_test_fe)
    feature_names = list(X_train_fe.columns)

    def new_reg():
        return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.08,
                                             random_state=RANDOM_STATE)

    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    res = cross_validate(new_reg(), X_train_s, y_train, cv=cv,
                         scoring="neg_root_mean_squared_error")
    rmse_cv = -res["test_score"]

    reg = new_reg().fit(X_train_s, y_train)
    pred = reg.predict(X_test_s)
    mae = float(mean_absolute_error(y_test, pred))
    rmse = float(mean_squared_error(y_test, pred) ** 0.5)
    r2 = float(r2_score(y_test, pred))

    threshold = float(y_train.median())
    ytr_c = (y_train > threshold).astype(int)
    yte_c = (y_test > threshold).astype(int)
    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08,
                                         random_state=RANDOM_STATE).fit(X_train_s, ytr_c)
    cpred = clf.predict(X_test_s)
    cproba = clf.predict_proba(X_test_s)[:, 1]

    km = KMeans(n_clusters=K_FINAL, random_state=RANDOM_STATE, n_init=10).fit(X_train_s)
    sil = float(silhouette_score(X_train_s, km.labels_, sample_size=5000,
                                 random_state=RANDOM_STATE))

    prof_df = X_train_fe.copy()
    prof_df["Cluster"] = km.labels_
    prof_df["MedHouseVal"] = y_train.values
    profile = prof_df.groupby("Cluster").agg(
        n_blocks=("MedHouseVal", "size"),
        mean_price=("MedHouseVal", "mean"),
        mean_income=("MedInc", "mean"),
        mean_age=("HouseAge", "mean"),
        mean_rooms=("AveRooms", "mean"),
        mean_occup=("AveOccup", "mean"),
        mean_city_dist=("MinCityDist_km", "mean"),
    ).sort_values("mean_price", ascending=False)
    profile["mean_price_usd"] = (profile["mean_price"] * UNIT).round(0)

    metrics = {
        "dataset": {"rows": int(df.shape[0]), "features": int(X.shape[1]),
                    "target_unit_usd": UNIT,
                    "capped_rows": int((df["MedHouseVal"] >= 5.0).sum())},
        "split": {"n_train": int(len(X_train)), "n_test": int(len(X_test))},
        "caps": {k: [float(v[0]), float(v[1])] for k, v in caps.items()},
        "features": feature_names,
        "regression": {
            "best_model": REG_NAME,
            "cv": [{"Model": REG_NAME, "CV RMSE (mean)": float(rmse_cv.mean()),
                    "CV RMSE (std)": float(rmse_cv.std()),
                    "CV RMSE (USD)": float(rmse_cv.mean() * UNIT)}],
            "test": [{"Model": REG_NAME, "MAE": mae, "RMSE": rmse, "R2": r2,
                      "MAE (USD)": mae * UNIT, "RMSE (USD)": rmse * UNIT}],
            "best_metrics": {"MAE": mae, "RMSE": rmse, "R2": r2, "MAE_usd": mae * UNIT},
        },
        "classification": {
            "threshold": threshold,
            "best_model": REG_NAME,
            "results": [{"Model": REG_NAME,
                         "Accuracy": float(accuracy_score(yte_c, cpred)),
                         "Precision": float(precision_score(yte_c, cpred)),
                         "Recall": float(recall_score(yte_c, cpred)),
                         "F1": float(f1_score(yte_c, cpred)),
                         "ROC-AUC": float(roc_auc_score(yte_c, cproba))}],
            "confusion": confusion_matrix(yte_c, cpred).tolist(),
        },
        "clustering": {
            "k": K_FINAL,
            "silhouette": sil,
            "profiles": profile.reset_index().to_dict(orient="records"),
        },
    }

    # Keep the shipped metrics.json (full six-model comparison, baseline, by_k) if present.
    metrics_path = model_dir / "metrics.json"
    shipped = None
    if metrics_path.exists():
        try:
            shipped = json.loads(metrics_path.read_text(encoding="utf-8"))
            for key in ("caps", "features", "dataset", "regression", "classification", "clustering"):
                shipped[key]
        except Exception:
            shipped = None
    if shipped is not None:
        # Make the retrained KMeans use the same cluster ids as the shipped profiles
        # (rank clusters by mean price, same order as the notebook's profile table).
        new_order = list(profile.index)  # retrained ids, price descending
        old_order = [int(p["Cluster"]) for p in sorted(
            shipped["clustering"]["profiles"], key=lambda p: -p["mean_price"])]
        if len(new_order) == len(old_order) == K_FINAL:
            centers = km.cluster_centers_.copy()
            for new_id, old_id in zip(new_order, old_order):
                centers[old_id] = km.cluster_centers_[new_id]
            km.cluster_centers_ = centers
        metrics = shipped

    if save:
        try:
            model_dir.mkdir(parents=True, exist_ok=True)
            joblib.dump(reg, model_dir / "best_regressor.joblib")
            joblib.dump(clf, model_dir / "classifier.joblib")
            joblib.dump(km, model_dir / "kmeans.joblib")
            joblib.dump(scaler, model_dir / "scaler.joblib")
            if shipped is None:
                metrics_path.write_text(
                    json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
        except OSError:
            pass  # read-only filesystem: keep the in-memory artifacts
    return reg, clf, km, scaler, metrics
