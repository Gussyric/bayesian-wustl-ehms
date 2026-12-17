"""Leakage audit: how well can a single suspect column, or a forest on the cleaned columns, separate attack from normal?
Run from the folder holding wustl-ehms-2020_with_attacks_categories.csv:
    python3 leakage_audit.py 2>&1 | tee leakage_audit_log.txt
Outputs mean AUC over 5 folds (random stratified folds, seed 42; contiguous time-block folds)."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import roc_auc_score

raw = pd.read_csv("wustl-ehms-2020_with_attacks_categories.csv")    # rows are in capture order
y = raw["Label"].values
SUSPECT = {"SrcMac","Attack Category","Label","SrcAddr","DstAddr","DstMac","Sport","Packet_num"}
const = {c for c in raw.columns if raw[c].nunique() == 1}
clean = raw.drop(columns=[c for c in (const | SUSPECT) if c in raw.columns])
clean = pd.get_dummies(clean, columns=["Flgs"], dtype=float)

def folds(scheme):
    if scheme == "random": return StratifiedKFold(5, shuffle=True, random_state=42).split(raw, y)
    return KFold(5, shuffle=False).split(raw)

def mean_auc(X, scheme, model):
    out = []
    for tr, te in folds(scheme):
        m = model().fit(X.iloc[tr], y[tr])
        out.append(roc_auc_score(y[te], m.predict_proba(X.iloc[te])[:, 1]))
    return np.mean(out), np.std(out)

tree = lambda: DecisionTreeClassifier(random_state=42)
forest = lambda: RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
srcmac = pd.DataFrame({"SrcMac": raw["SrcMac"].astype("category").cat.codes})
pnum = raw[["Packet_num"]].astype(float)
print(f"rows {len(raw)}, attack rate {y.mean():.3f}")
knn = lambda: KNeighborsClassifier(n_neighbors=5)   # the model the paper uses for the row-position test
for name, X, mdl in [("SrcMac alone", srcmac, forest), ("Packet_num alone (kNN, k=5)", pnum, knn), ("Packet_num alone (forest)", pnum, forest)]:
    for s in ("random", "block"):
        m, sd = mean_auc(X, s, mdl); print(f"{name:28s} {s:7s} folds: AUC {m:.3f} ± {sd:.3f}")
cp = pd.concat([clean, pnum], axis=1)
for name, X in [("Forest, cleaned columns", clean), ("Forest, cleaned + Packet_num", cp)]:
    for s in ("random", "block"):
        m, sd = mean_auc(X, s, forest); print(f"{name:28s} {s:7s} folds: AUC {m:.3f} ± {sd:.3f}")
