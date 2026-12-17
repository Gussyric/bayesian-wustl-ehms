import warnings; warnings.filterwarnings("ignore")
import pandas as pd, numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import KBinsDiscretizer
from sklearn.feature_selection import mutual_info_classif
from sklearn.naive_bayes import CategoricalNB
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

def report(name, y, pred, score):
    print(f"\n{name}\n  precision {precision_score(y,pred):.3f}  recall {recall_score(y,pred):.3f}  "
          f"F1 {f1_score(y,pred):.3f}  AUC {roc_auc_score(y,score):.3f}")
    print("  [[TN FP],[FN TP]]:", confusion_matrix(y, pred).tolist())

# ---- Load + clean (same as nb_baseline.py) ----
df = pd.read_csv("wustl-ehms-2020_with_attacks_categories.csv")
y = df["Label"]
const = [c for c in df.columns if df[c].nunique() == 1]
drop = set(const) | {"SrcMac","Attack Category","Label","SrcAddr","DstAddr","DstMac","Sport","Packet_num"}
X = df.drop(columns=[c for c in drop if c in df.columns])
X["Flgs"] = X["Flgs"].astype("category").cat.codes     # categorical -> integer code

# ---- SAME split as the Naive Bayes baseline ----
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)

# ---- Discretize into 4 quantile bins (fit on train only) ----
disc = KBinsDiscretizer(n_bins=4, encode="ordinal", strategy="quantile")
Dtr = pd.DataFrame(disc.fit_transform(Xtr), columns=X.columns, index=Xtr.index).astype(int)
Dte = pd.DataFrame(disc.transform(Xte),     columns=X.columns, index=Xte.index).astype(int)

# ---- Keep the 10 features most informative about Label (keeps the network small + readable) ----
mi = pd.Series(mutual_info_classif(Dtr, ytr, discrete_features=True, random_state=42), index=X.columns)
top = mi.sort_values(ascending=False).head(10).index.tolist()
print("Top 10 features by mutual information:\n", mi[top].round(4).to_string())
Dtr, Dte = Dtr[top], Dte[top]

# ---- Fair baseline: Naive Bayes on the SAME discretized 10 features ----
nb = CategoricalNB(min_categories=Dtr.max().values + 1).fit(Dtr, ytr)
report("Naive Bayes (discretized, top-10)", yte, nb.predict(Dte), nb.predict_proba(Dte)[:,1])

# ---- Structured Bayesian network (pgmpy) ----
try:
    from pgmpy.models import DiscreteBayesianNetwork as BN
except ImportError:
    from pgmpy.models import BayesianNetwork as BN
from pgmpy.estimators import HillClimbSearch, BayesianEstimator
try:
    from pgmpy.estimators import BIC as SCORE
except ImportError:
    from pgmpy.estimators import BicScore as SCORE

train = Dtr.copy(); train["Label"] = ytr.values
print("\nLearning structure (hill climbing, BIC score, max 3 parents)...")
dag = HillClimbSearch(train).estimate(scoring_method=SCORE(train), max_indegree=3, show_progress=False)
print("Learned edges:")
for e in dag.edges(): print("  ", e[0], "->", e[1])

model = BN(dag.edges()); model.add_nodes_from(train.columns)
est = BayesianEstimator(model, train)
cpds = est.get_parameters(prior_type="BDeu", equivalent_sample_size=10)
model.add_cpds(*cpds)

probs = model.predict_probability(Dte)             # P(Label | evidence) for each test row
col = [c for c in probs.columns if c.endswith("1")][0]
score = probs[col].values
pred = (score >= 0.5).astype(int)
report("Structured Bayesian network (pgmpy)", yte, pred, score)

print("\nLabel's parents/children in the learned network:",
      "parents =", list(model.get_parents("Label")),
      "| children =", list(model.get_children("Label")))