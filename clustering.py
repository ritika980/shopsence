"""RFM clustering and behavior-based customer persona assignment."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


RFM_FEATURES = ["Recency", "Frequency", "Monetary"]
MODEL_DIR = Path(__file__).resolve().parents[1] / "models"
MODEL_PATH = MODEL_DIR / "kmeans_model.pkl"
SCALER_PATH = MODEL_DIR / "scaler.pkl"
RANDOM_STATE = 42

_PERSONA_PROFILES = {
    "Champions": (0.90, 0.90, 0.90),
    "Loyal Customers": (0.72, 0.92, 0.68),
    "Potential Loyalists": (0.94, 0.52, 0.52),
    "At Risk": (0.17, 0.66, 0.66),
    "Hibernating": (0.12, 0.18, 0.18),
}


def _feature_matrix(rfm):
    missing = set(RFM_FEATURES).difference(rfm.columns)
    if missing:
        raise ValueError(f"RFM data is missing columns: {', '.join(sorted(missing))}.")
    values = rfm[RFM_FEATURES].astype(float).clip(lower=0)
    return np.log1p(values)


def _assign_personas(segmented):
    """Map each cluster to the nearest interpretable RFM behavior profile."""
    summary = segmented.groupby("Cluster")[RFM_FEATURES].median()
    if summary.empty:
        raise ValueError("Could not derive customer personas from empty clusters.")
    percentile = pd.DataFrame(index=summary.index)
    percentile["Recency"] = summary["Recency"].rank(pct=True, ascending=True)
    percentile["Frequency"] = summary["Frequency"].rank(pct=True, ascending=True)
    percentile["Monetary"] = summary["Monetary"].rank(pct=True, ascending=True)
    behavior = percentile[["Recency", "Frequency", "Monetary"]].to_numpy()
    names = list(_PERSONA_PROFILES)
    profiles = np.asarray([_PERSONA_PROFILES[name] for name in names])
    # RFM recency is reversed: a smaller day count indicates more recent activity.
    behavior[:, 0] = 1.0 - behavior[:, 0]
    distances = ((behavior[:, None, :] - profiles[None, :, :]) ** 2).mean(axis=2)
    cluster_persona = {cluster: names[index] for cluster, index in zip(summary.index, distances.argmin(axis=1))}
    result = segmented.copy()
    result["Persona"] = result["Cluster"].map(cluster_persona)
    result["Cluster"] = result["Cluster"].astype(int)
    return result, summary.reset_index().assign(Persona=lambda frame: frame["Cluster"].map(cluster_persona))


def cluster_customers(rfm, n_clusters=5, model=None, scaler=None, persist=False):
    """Fit or apply a reproducible K-Means model and infer personas from cluster RFM."""
    if len(rfm) < 2:
        raise ValueError("At least two customers are required for segmentation.")
    features = _feature_matrix(rfm)
    cluster_count = min(max(2, int(n_clusters)), len(rfm) - 1)

    if (model is None) != (scaler is None):
        raise ValueError("A K-Means model and its scaler must be supplied together.")
    if model is not None:
        if getattr(scaler, "n_features_in_", None) != len(RFM_FEATURES):
            raise ValueError("The saved scaler does not match the three RFM features.")
        if getattr(model, "n_clusters", None) != cluster_count:
            raise ValueError("The saved model has a different cluster count than requested.")
        scaled = scaler.transform(features)
        labels = model.predict(scaled)
    else:
        scaler = StandardScaler()
        scaled = scaler.fit_transform(features)
        model = KMeans(n_clusters=cluster_count, random_state=RANDOM_STATE, n_init=10)
        labels = model.fit_predict(scaled)

    segmented = rfm.copy()
    segmented["Cluster"] = labels.astype(int)
    segmented, profiles = _assign_personas(segmented)
    if persist:
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, MODEL_PATH)
        joblib.dump(scaler, SCALER_PATH)
    return segmented, model, scaler, profiles


def load_saved_models():
    """Load both persisted clustering artifacts, or return None when not initialized."""
    if not MODEL_PATH.exists() or not SCALER_PATH.exists():
        return None, None
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler
