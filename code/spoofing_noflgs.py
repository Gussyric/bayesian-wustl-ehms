"""Spoofing vs normal only, Flgs removed (no shortcut). Run: python spoofing_noflgs.py"""
import sys, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import KBinsDiscretizer
from sklearn.feature_selection import mutual_info_classif
from sklearn.naive_bayes import GaussianNB, CategoricalNB
from sklearn.metrics import (precision_score, recall_score, f1_score, roc_auc_score,
                             average_precision_score, roc_curve)

SKIP_BN = "--skip-bn" in sys.argv
if not SKIP_BN:
    try:
        from pgmpy.models import DiscreteBayesianNetwork as BN
    except ImportError:
        from pgmpy.models import BayesianNetwork as BN
    from pgmpy.estimators import HillClimbSearch, BayesianEstimator
    try:
        from pgmpy.estimators import BIC as SCORE
    except ImportError:
        from pgmpy.estimators import BicScore as SCORE

BIO = ["Temp", "SpO2", "Pulse_Rate", "SYS", "DIA", "Heart_rate", "Resp_Rate", "ST"]

df = pd.read_csv("wustl-ehms-2020_with_attacks_categories.csv")
df = df[df["Attack Category"].isin(["normal", "Spoofing"])].reset_index(drop=True)   # drop Data Alteration
y = df["Label"].reset_index(drop=True)
drop = {c for c in df.columns if df[c].nunique() == 1} | {
    "SrcMac","Attack Category","Label","SrcAddr","DstAddr","DstMac","Sport","Packet_num","Flgs"}   # Flgs removed
X = df.drop(columns=[c for c in drop if c in df.columns]).reset_index(drop=True)
print(f"Rows: {len(y)}  (Spoofing = {int(y.sum())}, {y.mean():.1%});  features: {X.shape[1]}  (Flgs removed)")

def bn_scores(Dtr, ytr, Dte):
    train = Dtr.copy(); train["Label"] = ytr.values
    dag = HillClimbSearch(train).estimate(scoring_method=SCORE(train), max_indegree=3, show_progress=False)
    m = BN(dag.edges()); m.add_nodes_from(train.columns)
    m.add_cpds(*BayesianEstimator(m, train).get_parameters(prior_type="BDeu", equivalent_sample_size=10))
    p = m.predict_probability(Dte)
    return p[[c for c in p.columns if c.endswith("1")][0]].values, sorted(set(m.get_parents("Label")) | set(m.get_children("Label")))

variants = ["NB (continuous, all features)", "NB (discretized, top-10)", "NB (discretized, top-10 + biometrics)"]
if not SKIP_BN: variants += ["BN (top-10)", "BN (top-10 + biometrics)"]
folds = {v: [] for v in variants}; oof = {v: np.zeros(len(y)) for v in variants}; blanket = {}

for k, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y), 1):
    print(f"fold {k}/5 ...", flush=True)
    ytr, yte = y.iloc[tr], y.iloc[te]
    disc = KBinsDiscretizer(n_bins=4, encode="ordinal", strategy="quantile")
    Dtr = pd.DataFrame(disc.fit_transform(X.iloc[tr]), columns=X.columns).astype(int)
    Dte = pd.DataFrame(disc.transform(X.iloc[te]),     columns=X.columns).astype(int)
    mi = pd.Series(mutual_info_classif(Dtr, ytr, discrete_features=True, random_state=42), index=X.columns)
    top = mi.sort_values(ascending=False).head(10).index.tolist()
    topbio = top + [b for b in BIO if b not in top]
    sc = {variants[0]: GaussianNB().fit(X.iloc[tr], ytr).predict_proba(X.iloc[te])[:, 1]}
    for name, cols in (("NB (discretized, top-10)", top), ("NB (discretized, top-10 + biometrics)", topbio)):
        sc[name] = CategoricalNB(min_categories=Dtr[cols].max().values + 1).fit(Dtr[cols], ytr).predict_proba(Dte[cols])[:, 1]
    if not SKIP_BN:
        for name, cols in (("BN (top-10)", top), ("BN (top-10 + biometrics)", topbio)):
            sc[name], mb = bn_scores(Dtr[cols], ytr, Dte[cols]); blanket.setdefault(name, []).append(mb)
    for n, s in sc.items():
        p = (s >= 0.5).astype(int); oof[n][te] = s
        folds[n].append([precision_score(yte, p, zero_division=0), recall_score(yte, p), f1_score(yte, p),
                         roc_auc_score(yte, s), average_precision_score(yte, s)])

# ---- Table 1: 5-fold mean ± std ----
cols = ["Precision (0.5)", "Recall (0.5)", "F1 (0.5)", "AUC", "Avg precision"]
t1 = pd.DataFrame([{"Model": n, **{c: f"{np.mean(np.array(folds[n])[:, i]):.3f} ± {np.std(np.array(folds[n])[:, i]):.3f}"
                                   for i, c in enumerate(cols)}} for n in variants])
print(f"\nSpoofing vs normal, no Flgs (no-skill avg precision = attack rate = {y.mean():.3f}):\n", t1.to_string(index=False))
t1.to_csv("spoofing_cv_results.csv", index=False)

# ---- Table 2: recall at a fixed, acceptable false-alarm rate ----
rows = []
for n in variants:
    fpr, tpr, _ = roc_curve(y, oof[n])
    rows.append({"Model": n, **{f"Recall @ {int(f*100)}% false alarms": round(float(tpr[fpr <= f].max()), 3) for f in (0.01, 0.05, 0.10)}})
t2 = pd.DataFrame(rows); print("\nRecall when false alarms are capped (pooled out-of-fold):\n", t2.to_string(index=False))
t2.to_csv("spoofing_fixed_fpr.csv", index=False)

for n, mb in blanket.items():
    print(f"\n{n}: features directly linked to Label in each fold:")
    for i, m in enumerate(mb, 1): print(f"  fold {i}: {m}")