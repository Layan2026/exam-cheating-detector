# %% [markdown]
# # TabDPT — Cheating detection from head pose + gaze
# Same data, same split and same features as the SVM (svm_head_gaze.pkl),
# so the accuracies can be compared directly.
#
# Install once in the VS Code terminal (not in this file):
#     pip install tabdpt pandas scikit-learn matplotlib joblib
#
# The first run downloads the TabDPT weights from Hugging Face (internet
# needed, no account required). TabDPT only accepts NumPy arrays, so the
# DataFrames are converted with .to_numpy() below.

# %% Cell 1 — imports and settings
import time
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)

from tabdpt import TabDPTClassifier

CSV_PATH     = "data/Students_head_gaze_encoded.csv"
SVM_PATH     = "svm_head_gaze.pkl"     # your trained SVM, for comparison
FEATURES     = ["head_pose", "gaze_direction"]
TARGET       = "label"                 # 1 = cheating, 0 = not cheating
TEST_SIZE    = 0.2                     # same as the SVM
RANDOM_STATE = 42                      # same as the SVM
MAX_CONTEXT  = 2048                    # rows TabDPT looks at per prediction (keeps CPU fast)
N_ENSEMBLES  = 4                       # TabDPT runs averaged per prediction (default 8)

# Names of the encoded values (must match the SVM training encoding)
HEAD_NAMES = {0: "forward", 1: "right", 2: "left", 3: "down"}
GAZE_NAMES = {0: "right-side", 1: "left-side", 2: "center"}

# %% Cell 2 — load the dataset
df = pd.read_csv(CSV_PATH)
print("Shape:", df.shape)
print("\nClass counts:\n", df[TARGET].value_counts())
df.head()

# %% Cell 3 — train/test split (identical to the SVM)
X = df[FEATURES]
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
)

print(f"Train: {len(X_train)} rows | Test: {len(X_test)} rows")

# %% Cell 4 — create and fit TabDPT
model = TabDPTClassifier(
    device="cpu",                     # change to "cuda" if you have an NVIDIA GPU
    context_reduction="subsample-balanced",   # equal cheating / not-cheating rows in the context
    verbose=False,
)

t0 = time.time()
model.fit(X_train.to_numpy(dtype=float), y_train.to_numpy())   # stores the rows, no real training
print(f"fit() took {time.time() - t0:.1f} s")

# TabDPT returns class positions (0, 1, ...); map them back to your labels
CLASSES = np.unique(y_train.to_numpy())

def dpt_predict_proba(X_df):
    return model.ensemble_predict_proba(
        X_df.to_numpy(dtype=float), n_ensembles=N_ENSEMBLES,
        context_size=min(MAX_CONTEXT, len(X_train)), seed=RANDOM_STATE,
    )

def dpt_predict(X_df):
    return CLASSES[dpt_predict_proba(X_df).argmax(axis=1)]

# %% Cell 5 — evaluate on the test set
t0 = time.time()
y_pred = dpt_predict(X_test)
print(f"predict() on {len(X_test)} rows took {time.time() - t0:.1f} s\n")

tabdpt_acc = accuracy_score(y_test, y_pred)
print(f"TabDPT accuracy: {tabdpt_acc:.4f}\n")
print(classification_report(y_test, y_pred,
                            target_names=["NOT CHEATING", "CHEATING"]))

ConfusionMatrixDisplay(confusion_matrix(y_test, y_pred),
                       display_labels=["NOT CHEATING", "CHEATING"]).plot(cmap="Blues")
plt.title("TabDPT — confusion matrix")
plt.show()

# %% Cell 6 — compare with your SVM on the same test set
try:
    svm = joblib.load(SVM_PATH)
    svm_acc = accuracy_score(y_test, svm.predict(X_test))
except FileNotFoundError:
    svm_acc = None
    print(f"{SVM_PATH} not found — put it next to this file to compare.")

comparison = pd.DataFrame({
    "model":    ["SVM (RBF)", "TabDPT"],
    "accuracy": [svm_acc, tabdpt_acc],
})
print(comparison.to_string(index=False))

# %% Cell 7 — what the model predicts for every (head, gaze) combination
combos = pd.DataFrame(
    [(h, g) for h in HEAD_NAMES for g in GAZE_NAMES], columns=FEATURES
)
proba = dpt_predict_proba(combos)
cheat_col = list(CLASSES).index(1)

table = pd.DataFrame({
    "head":          combos["head_pose"].map(HEAD_NAMES),
    "gaze":          combos["gaze_direction"].map(GAZE_NAMES),
    "P(cheating)":   proba[:, cheat_col].round(3),
    "verdict":       np.where(proba[:, cheat_col] >= 0.5, "CHEATING", "NOT CHEATING"),
})
print(table.to_string(index=False))

# %% Cell 8 — speed of ONE prediction (why the webcam keeps using the SVM)
one_row = combos.iloc[[0]]
t0 = time.time(); dpt_predict(one_row); tabdpt_ms = (time.time() - t0) * 1000
print(f"TabDPT: {tabdpt_ms:.0f} ms per frame")
if svm_acc is not None:
    t0 = time.time(); svm.predict(one_row); svm_ms = (time.time() - t0) * 1000
    print(f"SVM:    {svm_ms:.1f} ms per frame")

# %% Cell 9 — save results for the report
table.to_csv("results/tabdpt_combinations.csv", index=False)
comparison.to_csv("results/tabdpt_vs_svm.csv", index=False)
print("Saved tabdpt_combinations.csv and tabdpt_vs_svm.csv")
