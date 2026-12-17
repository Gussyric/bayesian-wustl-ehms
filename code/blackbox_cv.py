"""Black-box reference model (gradient-boosted trees) using the SAME protocol as block_cv.py.

Purpose: measure what interpretability costs. Same rows, same cleaned columns, same folds, same
4-bin quantile discretization, same mutual-information top-10, same metrics as block_cv.py.
The preprocessing below is copied from block_cv.py (prepare / discretize / top-10 / recall@FP).

Run from the folder holding wustl-ehms-2020_with_attacks_categories.csv:
    PYTHONHASHSEED=0 python3 blackbox_cv.py 2>&1 | tee blackbox_log.txt
Needs only pandas, numpy, scikit-learn (no pgmpy). Takes a few minutes.

SELF-CHECK: it reruns the three Naive Bayes models from block_cv.py and compares all 12 AUCs with
your pinned results (pinned1.csv). PASS on all 12 means the inputs are identical and the gradient-
boosting numbers are a fair comparison.

Gradient boosting settings are FIXED, not tuned:
HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, early_stopping=False, random_state=42).

Outputs: blackbox_cv_results.csv, blackbox_cv_folds.csv, blackbox_cv_by_type.csv
"""
import sys, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.preprocessing import KBinsDiscretizer
from sklearn.feature_selection import mutual_info_classif
from sklearn.naive_bayes import GaussianNB, CategoricalNB
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve

BIO = ["Temp","SpO2","Pulse_Rate","SYS","DIA","Heart_rate","Resp_Rate","ST"]
args = [a for a in sys.argv[1:] if not a.startswith("--")]
CSV = args[0] if args else "wustl-ehms-2020_with_attacks_categories.csv"
raw = pd.read_csv(CSV)                                   # rows are in capture order
print(f"Loaded {CSV}: {raw.shape[0]} rows, {raw.shape[1]} columns")

# Pinned block_cv.py results (pinned1.csv): AUC mean for the three Naive Bayes models
EXPECTED = {
    ("spoofing","random","NB continuous (all features)"): 0.666, ("spoofing","random","NB top-10"): 0.703, ("spoofing","random","NB top-10 + biometrics"): 0.710,
    ("spoofing","block","NB continuous (all features)"): 0.641,  ("spoofing","block","NB top-10"): 0.692,  ("spoofing","block","NB top-10 + biometrics"): 0.682,
    ("full","random","NB continuous (all features)"): 0.729,     ("full","random","NB top-10"): 0.809,     ("full","random","NB top-10 + biometrics"): 0.810,
    ("full","block","NB continuous (all features)"): 0.726,      ("full","block","NB top-10"): 0.807,      ("full","block","NB top-10 + biometrics"): 0.808,
}

def prepare(setting):                                    # copied from block_cv.py
    d = raw[raw["Attack Category"].isin(["normal","Spoofing"])] if setting == "spoofing" else raw
    d = d.reset_index(drop=True)
    drop = {c for c in d.columns if d[c].nunique() == 1} | {
        "SrcMac","Attack Category","Label","SrcAddr","DstAddr","DstMac","Sport","Packet_num"}
    if setting == "spoofing": drop |= {"Flgs"}
    base = d.drop(columns=[c for c in drop if c in d.columns])
    Xc = pd.get_dummies(base, columns=["Flgs"], dtype=float) if "Flgs" in base else base.astype(float)
    Xd = base.copy()
    if "Flgs" in Xd: Xd["Flgs"] = Xd["Flgs"].astype("category").cat.codes
    return Xc, Xd, d["Label"], d["Attack Category"]

def gbt(Atr, ytr, Ate):
    m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, early_stopping=False, random_state=42)
    m.fit(Atr, ytr)
    return m.predict_proba(Ate)[:, 1]

NAMES = ["NB continuous (all features)", "NB top-10", "NB top-10 + biometrics",
         "GBT top-10 (same inputs as the networks)", "GBT top-10 + biometrics",
         "GBT all features (continuous)", "GBT all features without biometrics (continuous)"]

def run(setting, scheme):
    Xc, Xd, y, kind = prepare(setting)
    cv = StratifiedKFold(5, shuffle=True, random_state=42).split(Xd, y) if scheme == "random" else KFold(5, shuffle=False).split(Xd)
    perfold = {n: [] for n in NAMES}; oof = {n: np.zeros(len(y)) for n in NAMES}
    nobio_cols = [c for c in Xc.columns if c not in BIO]
    print(f"\n=== {setting} / {scheme} folds: rows {len(y)}, attack rate {y.mean():.3f}, "
          f"features {Xd.shape[1]} (discretized view) / {Xc.shape[1]} (continuous view) ===", flush=True)
    for k, (tr, te) in enumerate(cv, 1):
        ytr, yte = y.iloc[tr], y.iloc[te]
        print(f"  fold {k}/5 (test attack rate {yte.mean():.3f}) ...", flush=True)
        disc = KBinsDiscretizer(n_bins=4, encode="ordinal", strategy="quantile")
        Dtr = pd.DataFrame(disc.fit_transform(Xd.iloc[tr]), columns=Xd.columns).astype(int)
        Dte = pd.DataFrame(disc.transform(Xd.iloc[te]),     columns=Xd.columns).astype(int)
        mi = pd.Series(mutual_info_classif(Dtr, ytr, discrete_features=True, random_state=42), index=Xd.columns)
        top = mi.sort_values(ascending=False).head(10).index.tolist()
        sets = {"top-10": top, "top-10 + biometrics": top + [b for b in BIO if b not in top and b in Xd.columns]}
        sc = {NAMES[0]: GaussianNB().fit(Xc.iloc[tr], ytr).predict_proba(Xc.iloc[te])[:, 1]}
        for tag, cols in sets.items():
            sc["NB " + tag] = CategoricalNB(min_categories=Dtr[cols].max().values + 1).fit(Dtr[cols], ytr).predict_proba(Dte[cols])[:, 1]
        sc[NAMES[3]] = gbt(Dtr[sets["top-10"]].to_numpy(), ytr, Dte[sets["top-10"]].to_numpy())
        sc[NAMES[4]] = gbt(Dtr[sets["top-10 + biometrics"]].to_numpy(), ytr, Dte[sets["top-10 + biometrics"]].to_numpy())
        sc[NAMES[5]] = gbt(Xc.iloc[tr].to_numpy(), ytr, Xc.iloc[te].to_numpy())
        sc[NAMES[6]] = gbt(Xc.iloc[tr][nobio_cols].to_numpy(), ytr, Xc.iloc[te][nobio_cols].to_numpy())
        for n, s in sc.items():
            oof[n][te] = s; perfold[n].append((roc_auc_score(yte, s), average_precision_score(yte, s)))
    rows, frows, trows = [], [], []
    for n in NAMES:
        a = np.array(perfold[n]); fpr, tpr, thr = roc_curve(y, oof[n])
        rows.append({"Setting": setting, "Folds": scheme, "Model": n,
                     "AUC": f"{a[:,0].mean():.3f} ± {a[:,0].std():.3f}", "Avg precision": f"{a[:,1].mean():.3f} ± {a[:,1].std():.3f}",
                     **{f"Recall @ {int(f*100)}% FP": round(float(tpr[fpr <= f].max()), 3) for f in (0.01, 0.05, 0.10)}})
        frows.append({"Setting": setting, "Folds": scheme, "Model": n, **{f"AUC fold {i+1}": round(v[0], 3) for i, v in enumerate(perfold[n])}})
        if setting == "full":
            t5 = thr[np.where(fpr <= 0.05)[0].max()]
            trows.append({"Folds": scheme, "Model": n,
                          "Spoofing recall @ 5% FP": round(float((oof[n][(kind == "Spoofing").to_numpy()] >= t5).mean()), 3),
                          "Data Alteration recall @ 5% FP": round(float((oof[n][(kind == "Data Alteration").to_numpy()] >= t5).mean()), 3)})
    return rows, frows, trows

summary, folds, bytype = [], [], []
for setting in ("spoofing", "full"):
    for scheme in ("random", "block"):
        r, f, t = run(setting, scheme); summary += r; folds += f; bytype += t
S = pd.DataFrame(summary); F = pd.DataFrame(folds); T = pd.DataFrame(bytype)
S.to_csv("blackbox_cv_results.csv", index=False); F.to_csv("blackbox_cv_folds.csv", index=False); T.to_csv("blackbox_cv_by_type.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20); pd.set_option("display.max_colwidth", 70)
for setting in ("spoofing", "full"):
    print(f"\n##### {setting.upper()} #####")
    print(S[S.Setting == setting].drop(columns="Setting").to_string(index=False))
    print("\nAUC per fold:"); print(F[F.Setting == setting].drop(columns="Setting").to_string(index=False))
print("\n##### FULL DATASET: recall by attack type at 5% false alarms #####")
print(T.to_string(index=False))

print("\n================ SELF-CHECK: the three NB models vs your pinned block_cv.py results ================")
ok = True
for (setting, scheme, model), exp in EXPECTED.items():
    got = float(S[(S.Setting == setting) & (S.Folds == scheme) & (S.Model == model)]["AUC"].iloc[0].split()[0])
    flag = "PASS" if abs(got - exp) <= 0.0015 else "CHECK"
    ok &= flag == "PASS"
    print(f"  {setting:9s} {scheme:6s} {model:30s} expected {exp:.3f}  got {got:.3f}  {flag}")
print("\nSelf-check:", "ALL 12 PASS - inputs identical to block_cv.py; the GBT numbers are a fair comparison."
      if ok else "MISMATCH - do NOT use the GBT numbers; paste this output back so it can be diagnosed.")
print("\nSaved: blackbox_cv_results.csv, blackbox_cv_folds.csv, blackbox_cv_by_type.csv")