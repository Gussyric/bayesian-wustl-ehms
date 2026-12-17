"""Robustness check: random shuffled folds vs contiguous time-block folds.
Run:  python block_cv.py            (both settings, both fold schemes; takes a while)
      python block_cv.py --skip-pgmpy   (quick test: Naive Bayes only)
Outputs: block_cv_results.csv (summary) and block_cv_folds.csv (AUC per fold)."""
import sys, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.preprocessing import KBinsDiscretizer
from sklearn.feature_selection import mutual_info_classif
from sklearn.naive_bayes import GaussianNB, CategoricalNB
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve

SKIP = "--skip-pgmpy" in sys.argv
if not SKIP:
    try:
        from pgmpy.models import DiscreteBayesianNetwork as BN
    except ImportError:
        from pgmpy.models import BayesianNetwork as BN
    from pgmpy.estimators import HillClimbSearch, TreeSearch, BayesianEstimator
    try:
        from pgmpy.estimators import BIC as SCORE
    except ImportError:
        from pgmpy.estimators import BicScore as SCORE

BIO = ["Temp","SpO2","Pulse_Rate","SYS","DIA","Heart_rate","Resp_Rate","ST"]
raw = pd.read_csv("wustl-ehms-2020_with_attacks_categories.csv")   # rows are in capture order

def prepare(setting):
    d = raw[raw["Attack Category"].isin(["normal","Spoofing"])] if setting == "spoofing" else raw
    d = d.reset_index(drop=True)             # keeps original row order
    drop = {c for c in d.columns if d[c].nunique() == 1} | {
        "SrcMac","Attack Category","Label","SrcAddr","DstAddr","DstMac","Sport","Packet_num"}
    if setting == "spoofing": drop |= {"Flgs"}
    base = d.drop(columns=[c for c in drop if c in d.columns])
    Xc = pd.get_dummies(base, columns=["Flgs"], dtype=float) if "Flgs" in base else base.astype(float)
    Xd = base.copy()
    if "Flgs" in Xd: Xd["Flgs"] = Xd["Flgs"].astype("category").cat.codes
    return Xc, Xd, d["Label"]

def bn_scores(kind, Dtr, ytr, Dte):
    train = Dtr.copy(); train["Label"] = ytr.values
    if kind == "BIC":
        dag = HillClimbSearch(train).estimate(scoring_method=SCORE(train), max_indegree=3, show_progress=False)
    else:
        dag = TreeSearch(train).estimate(estimator_type="tan", class_node="Label", show_progress=False)
    m = BN(dag.edges()); m.add_nodes_from(train.columns)
    m.add_cpds(*BayesianEstimator(m, train).get_parameters(prior_type="BDeu", equivalent_sample_size=10))
    p = m.predict_probability(Dte)
    return p[[c for c in p.columns if c.endswith("1")][0]].values

def run(setting, scheme):
    Xc, Xd, y = prepare(setting)
    cv = StratifiedKFold(5, shuffle=True, random_state=42).split(Xd, y) if scheme == "random" else KFold(5, shuffle=False).split(Xd)
    names = ["NB continuous (all features)", "NB top-10", "NB top-10 + biometrics"]
    if not SKIP: names += ["BIC network top-10", "BIC network top-10 + biometrics", "TAN top-10", "TAN top-10 + biometrics"]
    perfold = {n: [] for n in names}; oof = {n: np.zeros(len(y)) for n in names}
    print(f"\n=== {setting} / {scheme} folds: rows {len(y)}, attack rate {y.mean():.3f} ===", flush=True)
    for k, (tr, te) in enumerate(cv, 1):
        ytr, yte = y.iloc[tr], y.iloc[te]
        print(f"  fold {k}/5 (test attack rate {yte.mean():.3f}) ...", flush=True)
        disc = KBinsDiscretizer(n_bins=4, encode="ordinal", strategy="quantile")
        Dtr = pd.DataFrame(disc.fit_transform(Xd.iloc[tr]), columns=Xd.columns).astype(int)
        Dte = pd.DataFrame(disc.transform(Xd.iloc[te]),     columns=Xd.columns).astype(int)
        mi = pd.Series(mutual_info_classif(Dtr, ytr, discrete_features=True, random_state=42), index=Xd.columns)
        top = mi.sort_values(ascending=False).head(10).index.tolist()
        sets = {"top-10": top, "top-10 + biometrics": top + [b for b in BIO if b not in top and b in Xd.columns]}
        sc = {names[0]: GaussianNB().fit(Xc.iloc[tr], ytr).predict_proba(Xc.iloc[te])[:,1]}
        for tag, cols in sets.items():
            sc["NB " + tag] = CategoricalNB(min_categories=Dtr[cols].max().values + 1).fit(Dtr[cols], ytr).predict_proba(Dte[cols])[:,1]
            if not SKIP:
                sc["BIC network " + tag] = bn_scores("BIC", Dtr[cols], ytr, Dte[cols])
                sc["TAN " + tag] = bn_scores("TAN", Dtr[cols], ytr, Dte[cols])
        for n, s in sc.items():
            oof[n][te] = s; perfold[n].append((roc_auc_score(yte, s), average_precision_score(yte, s)))
    rows, frows = [], []
    for n in names:
        a = np.array(perfold[n]); fpr, tpr, _ = roc_curve(y, oof[n])
        rows.append({"Setting": setting, "Folds": scheme, "Model": n,
                     "AUC": f"{a[:,0].mean():.3f} ± {a[:,0].std():.3f}", "Avg precision": f"{a[:,1].mean():.3f} ± {a[:,1].std():.3f}",
                     **{f"Recall @ {int(f*100)}% FP": round(float(tpr[fpr <= f].max()), 3) for f in (0.01,0.05,0.10)}})
        frows.append({"Setting": setting, "Folds": scheme, "Model": n, **{f"AUC fold {i+1}": round(v[0],3) for i, v in enumerate(perfold[n])}})
    return rows, frows

summary, folds = [], []
for setting in ("spoofing", "full"):
    for scheme in ("random", "block"):
        r, f = run(setting, scheme); summary += r; folds += f
S = pd.DataFrame(summary); F = pd.DataFrame(folds)
S.to_csv("block_cv_results.csv", index=False); F.to_csv("block_cv_folds.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
for setting in ("spoofing", "full"):
    print(f"\n##### {setting.upper()} #####")
    print(S[S.Setting == setting].drop(columns="Setting").to_string(index=False))
    print("\nAUC per fold:"); print(F[F.Setting == setting].drop(columns="Setting").to_string(index=False))