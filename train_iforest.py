# train_iforest.py (minimal)
# pip install scikit-learn joblib numpy

import json
import joblib
import numpy as np
from sklearn.ensemble import IsolationForest

TRAIN_JSONL = "/Users/amangolani/Downloads/DatsetCF4VIT.jsonl"
FEATURE_KEYS_JSON = "iforest_feature_keys.json"

with open(FEATURE_KEYS_JSON, "r") as f:
    cfg = json.load(f)
FEATURE_KEYS = cfg["feature_keys"]

X = []
with open(TRAIN_JSONL, "r") as f:
    for line in f:
        rec = json.loads(line)
        feats = rec["derived_features"]
        X.append([feats[k] for k in FEATURE_KEYS])

X = np.array(X, dtype=float)

model = IsolationForest(n_estimators=300, contamination=0.2, random_state=42, n_jobs=-1,verbose=1)
model.fit(X)

joblib.dump(model, "isolation_forest_afterlogin_guard_v1.joblib")
print("Saved model to isolation_forest_afterlogin_guard_v1.joblib")
