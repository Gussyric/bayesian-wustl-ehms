"""5-fold CV for three models + threshold sweep. Run: python cv_compare.py"""
import sys, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import KBinsDiscretizer
from sklearn.feature_selection import mutual_info_classif
from sklearn.naive_bayes import GaussianNB, CategoricalNB
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, precision_recall_curve

SKIP_BN = "--skip-bn" in sys.argv          # for quick testing without pgmpy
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

# ---- Load + clean ----
df = pd.read_csv("wustl-ehms-2020_with_attacks_categories.csv")
y = df["Label"].reset_index(drop=True)
drop = {c for c in df.columns if df[c].nunique() == 1} | {
    "SrcMac","Attack Category","Label","SrcAddr","DstAddr","DstMac","Sport","Packet_num"}
base = df.drop(columns=[c for c in drop if c in df.columns]).reset_index(drop=True)
X_cont = pd.get_dummies(base, columns=["Flgs"], dtype=float)         # for Gaussian NB
X_code = base.copy(); X_code["Flgs"] = X_code["Flgs"].astype("category").cat.codes  # for binning

def fit_bn_scores(Dtr, ytr, Dte):
    train = Dtr.copy(); train["Label"] = ytr.values
    dag = HillClimbSearch(train).estimate(scoring_method=SCORE(train), max_indegree=3, show_progress=False)
    model = BN(dag.edges()); model.add_nodes_from(train.columns)
    model.add_cpds(*BayesianEstimator(model, train).get_parameters(prior_type="BDeu", equivalent_sample_size=10))
    probs = model.predict_probability(Dte)
    return probs[[c for c in probs.columns if c.endswith("1")][0]].values

names = ["NB (continuous, 36 feat)", "NB (discretized, top-10)"] + ([] if SKIP_BN else ["Bayesian network (pgmpy)"])
rows = {n: [] for n in names}
oof = {n: np.zeros(len(y)) for n in names}      # out-of-fold scores, for the threshold sweep

skf = StratifiedKFold(5, shuffle=True, random_state=42)
for k, (tr, te) in enumerate(skf.split(X_code, y), 1):
    print(f"fold {k}/5 ...", flush=True)
    ytr, yte = y.iloc[tr], y.iloc[te]
    # binning + feature selection fit on the TRAIN fold only
    disc = KBinsDiscretizer(n_bins=4, encode="ordinal", strategy="quantile")
    Dtr = pd.DataFrame(disc.fit_transform(X_code.iloc[tr]), columns=X_code.columns).astype(int)
    Dte = pd.DataFrame(disc.transform(X_code.iloc[te]),     columns=X_code.columns).astype(int)
    mi = pd.Series(mutual_info_classif(Dtr, ytr, discrete_features=True, random_state=42), index=X_code.columns)
    top = mi.sort_values(ascending=False).head(10).index.tolist()
    Dtr, Dte = Dtr[top], Dte[top]

    scores = {names[0]: GaussianNB().fit(X_cont.iloc[tr], ytr).predict_proba(X_cont.iloc[te])[:, 1],
              names[1]: CategoricalNB(min_categories=Dtr.max().values + 1).fit(Dtr, ytr).predict_proba(Dte)[:, 1]}
    if not SKIP_BN:
        scores[names[2]] = fit_bn_scores(Dtr, ytr, Dte)
    for n, s in scores.items():
        p = (s >= 0.5).astype(int); oof[n][te] = s
        rows[n].append([precision_score(yte, p, zero_division=0), recall_score(yte, p),
                        f1_score(yte, p), roc_auc_score(yte, s)])

# ---- Table 1: mean ± std over folds (threshold 0.5) ----
out = []
for n in names:
    a = np.array(rows[n]); m, s = a.mean(0), a.std(0)
    out.append({"Model": n, **{c: f"{m[i]:.3f} ± {s[i]:.3f}" for i, c in enumerate(["Precision","Recall","F1","AUC"])}})
table = pd.DataFrame(out); print("\n5-fold cross-validation (threshold 0.5):\n", table.to_string(index=False))
table.to_csv("cv_results.csv", index=False)

# ---- Threshold sweep on pooled out-of-fold scores ----
print("\nThreshold sweep (pooled out-of-fold predictions):")
sweep = []
for n in names:
    for t in [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]:
        p = (oof[n] >= t).astype(int)
        sweep.append({"Model": n, "Threshold": t, "Precision": round(precision_score(y, p, zero_division=0), 3),
                      "Recall": round(recall_score(y, p), 3), "Flagged": int(p.sum())})
sw = pd.DataFrame(sweep); sw.to_csv("threshold_sweep.csv", index=False)
print(sw.to_string(index=False))

# ---- Precision-recall plot ----
plt.figure(figsize=(6.5, 4.5))
for n in names:
    pr, rc, _ = precision_recall_curve(y, oof[n]); plt.plot(rc, pr, label=n)
plt.axhline(y.mean(), ls=":", c="gray", label="No-skill (attack rate)")
plt.xlabel("Recall (attacks caught)"); plt.ylabel("Precision"); plt.title("Precision-recall, pooled 5-fold predictions")
plt.legend(fontsize=8); plt.tight_layout(); plt.savefig("pr_curves.png", dpi=200)
print("\nSaved: cv_results.csv, threshold_sweep.csv, pr_curves.png")