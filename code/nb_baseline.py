import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix)

# ---- Load ----
df = pd.read_csv("wustl-ehms-2020_with_attacks_categories.csv")
print("shape:", df.shape)
print(df["Label"].value_counts())

# ---- Clean: drop leakage, constants, identifiers ----
y = df["Label"]
const = [c for c in df.columns if df[c].nunique() == 1]
leak  = ["SrcMac", "Attack Category", "Label"]   # SrcMac perfectly determines Label
ident = ["SrcAddr", "DstAddr", "DstMac", "Sport", "Packet_num"]
X = df.drop(columns=[c for c in set(const) | set(leak) | set(ident) if c in df.columns])
X = pd.get_dummies(X, columns=["Flgs"], dtype=float)   # encode the one categorical column
print("features used:", X.shape[1])

# ---- Split (stratified, fixed seed) ----
Xtr, Xte, ytr, yte = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=42)

# ---- Naive Bayes baseline ----
model = GaussianNB().fit(Xtr, ytr)
pred  = model.predict(Xte)
score = model.predict_proba(Xte)[:, 1]

print("\nPrecision: %.3f" % precision_score(yte, pred))
print("Recall:    %.3f" % recall_score(yte, pred))
print("F1:        %.3f" % f1_score(yte, pred))
print("AUC:       %.3f" % roc_auc_score(yte, score))
print("Accuracy:  %.3f (always-normal baseline = %.3f)" % ((pred == yte).mean(), 1 - yte.mean()))
print("Confusion matrix [[TN FP],[FN TP]]:\n", confusion_matrix(yte, pred))

# ---- 5-fold CV AUC, to check the result isn't a lucky split ----
cv = StratifiedKFold(5, shuffle=True, random_state=42)
aucs = cross_val_score(GaussianNB(), X, y, cv=cv, scoring="roc_auc")
print("\n5-fold AUC: %.3f ± %.3f" % (aucs.mean(), aucs.std()))