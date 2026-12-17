"""Per-attack-type recall, with and without biometric features. Run: python error_analysis.py"""
import sys, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import KBinsDiscretizer
from sklearn.feature_selection import mutual_info_classif
from sklearn.naive_bayes import CategoricalNB
from sklearn.metrics import precision_score, recall_score, roc_auc_score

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
y = df["Label"].reset_index(drop=True)
cat = df["Attack Category"].reset_index(drop=True)          # used ONLY to report results, never as a feature
drop = {c for c in df.columns if df[c].nunique() == 1} | {
    "SrcMac","Attack Category","Label","SrcAddr","DstAddr","DstMac","Sport","Packet_num"}
X = df.drop(columns=[c for c in drop if c in df.columns]).reset_index(drop=True)
X["Flgs"] = X["Flgs"].astype("category").cat.codes
print("Attack categories:", cat.value_counts().to_dict())

def bn_scores(Dtr, ytr, Dte):
    train = Dtr.copy(); train["Label"] = ytr.values
    dag = HillClimbSearch(train).estimate(scoring_method=SCORE(train), max_indegree=3, show_progress=False)
    m = BN(dag.edges()); m.add_nodes_from(train.columns)
    m.add_cpds(*BayesianEstimator(m, train).get_parameters(prior_type="BDeu", equivalent_sample_size=10))
    p = m.predict_probability(Dte)
    return p[[c for c in p.columns if c.endswith("1")][0]].values, list(m.get_parents("Label"))

variants = ["NB: network top-10", "NB: network top-10 + biometrics"]
if not SKIP_BN: variants += ["BN: network top-10", "BN: network top-10 + biometrics"]
oof = {v: np.zeros(len(y)) for v in variants}
parents = {}

for k, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y), 1):
    print(f"fold {k}/5 ...", flush=True)
    ytr = y.iloc[tr]
    disc = KBinsDiscretizer(n_bins=4, encode="ordinal", strategy="quantile")
    Dtr = pd.DataFrame(disc.fit_transform(X.iloc[tr]), columns=X.columns).astype(int)
    Dte = pd.DataFrame(disc.transform(X.iloc[te]),     columns=X.columns).astype(int)
    mi = pd.Series(mutual_info_classif(Dtr, ytr, discrete_features=True, random_state=42), index=X.columns)
    top = mi.sort_values(ascending=False).head(10).index.tolist()
    sets = {"network top-10": top, "network top-10 + biometrics": top + [b for b in BIO if b not in top]}
    for name, cols in sets.items():
        a, b = Dtr[cols], Dte[cols]
        nb = CategoricalNB(min_categories=a.max().values + 1).fit(a, ytr)
        oof["NB: " + name][te] = nb.predict_proba(b)[:, 1]
        if not SKIP_BN:
            s, par = bn_scores(a, ytr, b)
            oof["BN: " + name][te] = s; parents.setdefault("BN: " + name, []).append(par)

# ---- Results: overall + recall per attack type ----
rows = []
for v in variants:
    for t in (0.5, 0.1):
        p = (oof[v] >= t).astype(int)
        r = {"Model": v, "Threshold": t,
             "Precision": round(precision_score(y, p, zero_division=0), 3),
             "Recall (all)": round(recall_score(y, p), 3),
             "Recall: Spoofing": round(p[cat == "Spoofing"].mean(), 3),
             "Recall: Data Alteration": round(p[cat == "Data Alteration"].mean(), 3),
             "False alarms": int(p[cat == "normal"].sum()),
             "AUC": round(roc_auc_score(y, oof[v]), 3)}
        rows.append(r)
res = pd.DataFrame(rows); print("\n", res.to_string(index=False)); res.to_csv("error_analysis.csv", index=False)
for v, ps in parents.items():
    print(f"\n{v}: parents of Label in each fold:", ps)