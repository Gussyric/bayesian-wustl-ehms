"""Tree-augmented Naive Bayes (TAN) vs Naive Bayes. Run: python tan_experiment.py [--also-full]
Default: Spoofing vs normal, Flgs removed. --also-full additionally runs the full dataset (all attacks, Flgs kept)."""
import sys, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import KBinsDiscretizer
from sklearn.feature_selection import mutual_info_classif
from sklearn.naive_bayes import CategoricalNB
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve

SKIP_TAN = "--skip-tan" in sys.argv          # quick test without pgmpy
if not SKIP_TAN:
    try:
        from pgmpy.models import DiscreteBayesianNetwork as BN
    except ImportError:
        from pgmpy.models import BayesianNetwork as BN
    from pgmpy.estimators import TreeSearch, BayesianEstimator

BIO = ["Temp", "SpO2", "Pulse_Rate", "SYS", "DIA", "Heart_rate", "Resp_Rate", "ST"]
raw = pd.read_csv("wustl-ehms-2020_with_attacks_categories.csv")

def prepare(setting):
    d = raw[raw["Attack Category"].isin(["normal", "Spoofing"])] if setting == "spoofing" else raw
    d = d.reset_index(drop=True)
    drop = {c for c in d.columns if d[c].nunique() == 1} | {
        "SrcMac","Attack Category","Label","SrcAddr","DstAddr","DstMac","Sport","Packet_num"}
    if setting == "spoofing": drop |= {"Flgs"}
    X = d.drop(columns=[c for c in drop if c in d.columns])
    if "Flgs" in X: X["Flgs"] = X["Flgs"].astype("category").cat.codes
    return X, d["Label"]

def tan_scores(Dtr, ytr, Dte, show_edges=False):
    train = Dtr.copy(); train["Label"] = ytr.values
    dag = TreeSearch(train).estimate(estimator_type="tan", class_node="Label", show_progress=False)
    m = BN(dag.edges()); m.add_nodes_from(train.columns)
    m.add_cpds(*BayesianEstimator(m, train).get_parameters(prior_type="BDeu", equivalent_sample_size=10))
    if show_edges:
        print("  TAN edges among features (fold 1):", [e for e in dag.edges() if "Label" not in e])
    p = m.predict_probability(Dte)
    return p[[c for c in p.columns if c.endswith("1")][0]].values

def run(setting):
    X, y = prepare(setting)
    print(f"\n=== {setting.upper()}: rows {len(y)}, attack rate {y.mean():.3f}, features {X.shape[1]} ===")
    names = ["NB (top-10)", "NB (top-10 + biometrics)"] + ([] if SKIP_TAN else ["TAN (top-10)", "TAN (top-10 + biometrics)"])
    folds = {n: [] for n in names}; oof = {n: np.zeros(len(y)) for n in names}
    for k, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y), 1):
        print(f"fold {k}/5 ...", flush=True)
        ytr, yte = y.iloc[tr], y.iloc[te]
        disc = KBinsDiscretizer(n_bins=4, encode="ordinal", strategy="quantile")
        Dtr = pd.DataFrame(disc.fit_transform(X.iloc[tr]), columns=X.columns).astype(int)
        Dte = pd.DataFrame(disc.transform(X.iloc[te]),     columns=X.columns).astype(int)
        mi = pd.Series(mutual_info_classif(Dtr, ytr, discrete_features=True, random_state=42), index=X.columns)
        top = mi.sort_values(ascending=False).head(10).index.tolist()
        sets = {"(top-10)": top, "(top-10 + biometrics)": top + [b for b in BIO if b not in top and b in X.columns]}
        sc = {}
        for tag, cols in sets.items():
            sc["NB " + tag] = CategoricalNB(min_categories=Dtr[cols].max().values + 1).fit(Dtr[cols], ytr).predict_proba(Dte[cols])[:, 1]
            if not SKIP_TAN:
                sc["TAN " + tag] = tan_scores(Dtr[cols], ytr, Dte[cols], show_edges=(k == 1 and tag == "(top-10)"))
        for n, s in sc.items():
            oof[n][te] = s; folds[n].append([roc_auc_score(yte, s), average_precision_score(yte, s)])
    rows = []
    for n in names:
        a = np.array(folds[n]); fpr, tpr, _ = roc_curve(y, oof[n])
        rows.append({"Model": n, "AUC": f"{a[:,0].mean():.3f} ± {a[:,0].std():.3f}",
                     "Avg precision": f"{a[:,1].mean():.3f} ± {a[:,1].std():.3f}",
                     **{f"Recall @ {int(f*100)}% FP": round(float(tpr[fpr <= f].max()), 3) for f in (0.01, 0.05, 0.10)}})
    t = pd.DataFrame(rows)
    print(f"\n{setting} (no-skill avg precision = {y.mean():.3f}):\n", t.to_string(index=False))
    t.to_csv(f"tan_{setting}.csv", index=False)

run("spoofing")
if "--also-full" in sys.argv: run("full")