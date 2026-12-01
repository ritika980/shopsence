"""K-Means evaluation utilities for log-transformed RFM features."""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.clustering import RFM_FEATURES, RANDOM_STATE


def evaluate_rfm(rfm, max_k=10):
    """Calculate inertia and silhouette values for candidate cluster counts."""
    if len(rfm) < 3:
        raise ValueError("At least three customers are required to evaluate clustering.")
    features = np.log1p(rfm[RFM_FEATURES].astype(float).clip(lower=0))
    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)
    upper_k = min(max(2, int(max_k)), len(rfm) - 1)
    rows = []
    for k in range(2, upper_k + 1):
        model = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        labels = model.fit_predict(scaled)
        if len(np.unique(labels)) < 2 or len(np.unique(labels)) >= len(rfm):
            continue
        score = silhouette_score(
            scaled,
            labels,
            sample_size=min(2000, len(rfm)),
            random_state=RANDOM_STATE,
        )
        rows.append({"K": k, "Inertia": float(model.inertia_), "Silhouette": float(score)})
    metrics = pd.DataFrame(rows)
    if metrics.empty:
        raise ValueError("There are not enough customers to evaluate candidate cluster counts.")
    silhouette_k = int(metrics.loc[metrics["Silhouette"].idxmax(), "K"])
    normalized_x = (metrics["K"].to_numpy() - metrics["K"].min()) / max(
        1, metrics["K"].max() - metrics["K"].min()
    )
    inertia = metrics["Inertia"].to_numpy()
    inertia_range = inertia.max() - inertia.min()
    normalized_y = (inertia.max() - inertia) / inertia_range if inertia_range else np.zeros(len(inertia))
    distances = np.abs(normalized_y - normalized_x) / np.sqrt(2)
    elbow_k = int(metrics.iloc[int(np.argmax(distances))]["K"])
    selected_k = silhouette_k
    return {
        "metrics": metrics,
        "silhouette_k": silhouette_k,
        "elbow_k": elbow_k,
        "selected_k": selected_k,
        "selected_silhouette": float(metrics.loc[metrics["K"].eq(selected_k), "Silhouette"].iloc[0]),
    }


def cluster_cohesion(segmented, model, scaler):
    """Summarize within-cluster spread in the model's standardized feature space."""
    features = np.log1p(segmented[RFM_FEATURES].astype(float).clip(lower=0))
    scaled = scaler.transform(features)
    labels = segmented["Cluster"].to_numpy()
    distances = np.linalg.norm(scaled - model.cluster_centers_[labels], axis=1)
    frame = segmented[["Cluster"]].copy()
    frame["DistanceToCentroid"] = distances
    cohesion = frame.groupby("Cluster").agg(
        Customers=("DistanceToCentroid", "size"),
        MeanDistance=("DistanceToCentroid", "mean"),
        MedianDistance=("DistanceToCentroid", "median"),
        MaxDistance=("DistanceToCentroid", "max"),
    )
    profiles = segmented.groupby(["Cluster", "Persona"])[RFM_FEATURES].median().reset_index()
    return cohesion.reset_index().merge(profiles, on="Cluster", how="left")
