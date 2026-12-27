"""
Builds pretrained_models.json for the GUI (cheating_detector_gui.py).

1. Tests all six models on the same 852 test rows (80/20 split, random_state=42).
2. Asks TabPFN, TabICL and TabDPT once for each of the 12 possible inputs
   (4 head poses x 3 gaze directions) and saves their answers, because on a CPU
   they need 10-20 seconds per prediction - too slow to run on live video.
3. Measures the time of one prediction for every model.

Run once (VS Code terminal or Kaggle; Kaggle's GPU is faster):
    pip install tabpfn tabicl tabdpt
    python build_pretrained_models.py
The first run downloads the model weights from Hugging Face (internet needed).
"""
import time, json, warnings, numpy as np, pandas as pd, joblib
warnings.filterwarnings("ignore")
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, root_mean_squared_error
df = pd.read_csv("data/Students_head_gaze_encoded.csv")
X, y = df[["head_pose","gaze_direction"]], df["label"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
combos = pd.DataFrame([(h,g) for h in range(4) for g in range(3)], columns=X.columns)
def metrics(p, pr):
    return {"Accuracy":accuracy_score(yte,p),"Precision":precision_score(yte,p),"Recall":recall_score(yte,p),
            "F1 score":f1_score(yte,p),"RMSE":root_mean_squared_error(yte,p),"AUC-ROC":roc_auc_score(yte,p),"AUC-ROC (proba)":roc_auc_score(yte,pr)}
res, lut, speed = {}, {}, {}
def run(name, proba_fn):
    pr = proba_fn(Xte); p = (pr >= 0.5).astype(int)
    res[name] = metrics(p, pr); lut[name] = proba_fn(combos).round(4).tolist()
    t=time.time(); proba_fn(combos.iloc[[0]]); speed[name]=round((time.time()-t)*1000,1)
    print(name, round(res[name]["Accuracy"],4), "ms/frame", speed[name], flush=True)
# from scratch (same settings as notebooks; SVM retrained on this split like TabPFN.ipynb)
from sklearn.svm import SVC; from sklearn.pipeline import Pipeline; from sklearn.preprocessing import StandardScaler
svm = Pipeline([("scaler",StandardScaler()),("svm",SVC(C=1.0,kernel="rbf",gamma="scale",probability=True,random_state=42))]).fit(Xtr,ytr)
run("SVM", lambda Z: svm.predict_proba(Z)[:,1])
rf = joblib.load("rf_head_gaze.pkl"); run("Random Forest", lambda Z: rf.predict_proba(Z)[:,1])
from sklearn.preprocessing import OneHotEncoder; from sklearn.neural_network import MLPClassifier
mlp = Pipeline([("onehot",OneHotEncoder(categories=[[0,1,2,3],[0,1,2]],handle_unknown="ignore")),
  ("mlp",MLPClassifier(hidden_layer_sizes=(8,),activation="relu",solver="adam",learning_rate_init=0.001,alpha=1e-4,max_iter=2000,tol=1e-5,n_iter_no_change=20,random_state=42))]).fit(Xtr,ytr)
run("MLP", lambda Z: mlp.predict_proba(Z)[:,1])
from tabpfn import TabPFNClassifier; from tabpfn.constants import ModelVersion
pfn = TabPFNClassifier.create_default_for_version(ModelVersion.V2, device="cpu", ignore_pretraining_limits=True, random_state=42).fit(Xtr,ytr)
run("TabPFN", lambda Z: pfn.predict_proba(Z)[:, list(pfn.classes_).index(1)])
from tabicl import TabICLClassifier
icl = TabICLClassifier(n_estimators=8, device="cpu", random_state=42).fit(Xtr,ytr)
run("TabICL", lambda Z: icl.predict_proba(Z)[:, list(icl.classes_).index(1)])
from tabdpt import TabDPTClassifier
dpt = TabDPTClassifier(device="cpu", context_reduction="subsample-balanced", verbose=False)
dpt.fit(Xtr.to_numpy(dtype=float), ytr.to_numpy())
run("TabDPT", lambda Z: dpt.ensemble_predict_proba(Z.to_numpy(dtype=float), n_ensembles=4, context_size=min(2048,len(Xtr)), seed=42)[:,1])
metrics = pd.DataFrame(res).round(4)
print(metrics)
info = {
    "about": "Made by build_pretrained_models.py. p_cheating = each model's probability of cheating "
             "for the 12 (head_pose, gaze_direction) inputs. metrics = scores on the same 852 test rows.",
    "combos": combos.values.tolist(),
    "p_cheating": {k: lut[k] for k in ("TabPFN", "TabICL", "TabDPT")},
    "ms_per_frame": speed,
    "metrics": {c: metrics[c].to_dict() for c in metrics.columns},
}
with open("pretrained_models.json", "w") as f:
    json.dump(info, f, indent=1)
print("Saved pretrained_models.json")
