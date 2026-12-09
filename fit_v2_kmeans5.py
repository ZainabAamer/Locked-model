"""Locked v2 model: k-means with k=5 vs the v1 k-means with k=3.

Run from the repo root:

    python fit_v2_kmeans5.py

Same data, same 3 features, same 70/30 split (random_state=42) and same
scaler as v1. Only k changes (3 -> 5). The dataset's User_Behavior_Class
column is never used to fit. It is only used afterwards as an answer key.
Costs per user are hypothetical assumptions, not real Locked costs.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
FEATURES = ["App_Usage_Time", "Screen_On_Time", "Number_of_Apps_Installed"]
CLASS_COL = "User_Behavior_Class"
ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "locked_screentime_full.csv"

# v1 costs, unchanged: light $0.20, moderate $0.50, strong $1.00 per user.
V1_COSTS = [0.20, 0.50, 1.00]
# v2 uses the same $0.20 to $1.00 range, spread evenly over 5 segments.
V2_COSTS = list(np.linspace(0.20, 1.00, 5))
BASELINE_COST = 1.00  # everyone gets the strong intervention


def run(name, k, costs, train_scaled, test_scaled, test_classes, scaler):
    model = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(train_scaled)
    labels = model.predict(test_scaled)
    centers = scaler.inverse_transform(model.cluster_centers_)
    order = list(np.argsort(centers[:, 1]))  # lowest screen time first
    cost_for = {int(cluster): costs[rank] for rank, cluster in enumerate(order)}
    total = sum(cost_for[int(label)] for label in labels)
    print(name)
    for rank, cluster in enumerate(order):
        c = centers[cluster]
        print(
            f"  segment {rank + 1}: app_min={c[0]:7.2f} screen_hrs={c[1]:6.2f}"
            f" apps={c[2]:6.2f} test_users={int((labels == cluster).sum()):3d}"
            f" cost=${costs[rank]:.2f}"
        )
    sil = silhouette_score(test_scaled, labels)
    ari = adjusted_rand_score(test_classes, labels)
    print(f"  test silhouette: {sil:.4f}")
    print(f"  agreement with dataset 1-5 class (1.0 = perfect): {ari:.4f}")
    print(f"  assumed cost on test users: ${total:.2f}")
    return total


def main():
    df = pd.read_csv(DATA_PATH)
    train, test = train_test_split(df, test_size=0.30, random_state=RANDOM_STATE)
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train[FEATURES])
    test_scaled = scaler.transform(test[FEATURES])
    n_test = len(test)
    baseline = BASELINE_COST * n_test

    print(f"train rows: {len(train)}  test rows: {n_test}")
    print()
    v1 = run("V1 k-means (k=3)", 3, V1_COSTS, train_scaled, test_scaled, test[CLASS_COL], scaler)
    print()
    v2 = run("V2 k-means (k=5)", 5, V2_COSTS, train_scaled, test_scaled, test[CLASS_COL], scaler)
    print()
    print(f"baseline (everyone gets strong): ${baseline:.2f}")
    print(f"v1 saves: ${baseline - v1:.2f} ({(baseline - v1) / baseline * 100:.2f}%)")
    print(f"v2 saves: ${baseline - v2:.2f} ({(baseline - v2) / baseline * 100:.2f}%)")


if __name__ == "__main__":
    main()
